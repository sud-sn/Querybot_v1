"""
gateway/web_adapter.py

WebSocket adapter for the internal chat UI.

Implements the same PlatformAdapter interface as Zoom/Teams/Slack.
The bot core (main.py / dispatch / handle_query) never changes — only
the delivery mechanism changes: messages go to a browser WebSocket
instead of the Zoom/Teams API.

Charts are sent as structured JSON so the browser can render them inline
with an interactive library such as ECharts.
"""

import logging
from typing import Optional

from fastapi import WebSocket
from gateway.base import PlatformAdapter, PlatformEvent

log = logging.getLogger("querybot.web_adapter")


class WebAdapter(PlatformAdapter):
    """Adapter for browser WebSocket connections."""

    platform_type = "web"

    def __init__(self, websocket: WebSocket, account_id: str, user_id: str):
        super().__init__(credentials={})
        self.ws = websocket
        self._account = account_id
        self._user_id = user_id
        # Per-session result cache for action buttons and "why" follow-ups
        self.last_result: dict | None = None
        self.last_question_id: str | None = None   # stable ID linking a question to all its follow-ups

    def cache_result(
        self,
        rows: list[dict],
        question: str,
        sql: str,
        db_cfg: dict | None = None,
        rag_context: str = "",
        question_id: str | None = None,
    ) -> None:
        """Cache the last query result for insight follow-ups."""
        self.last_result = {
            "rows":        rows,
            "question":    question,
            "sql":         sql,
            "db_cfg":      db_cfg,
            "rag_context": rag_context,
        }
        # Persist the parent question_id so drilldowns can reference it.
        # If no id is provided (legacy callers) we generate one here so the
        # first follow-up at least has something consistent to attach to.
        if question_id:
            self.last_question_id = question_id

    async def verify_request(self, body: bytes, headers: dict) -> bool:
        return True

    def parse_event(self, body: bytes, headers: dict) -> Optional[PlatformEvent]:
        return None

    def handle_challenge(self, body: bytes) -> Optional[dict]:
        return None

    async def send_message(self, event: PlatformEvent, text: str) -> None:
        try:
            await self.ws.send_json({
                "type": "message",
                "role": "assistant",
                "content": text,
            })
        except Exception as e:
            log.error("WebSocket send_message failed: %s", e)

    async def send_status(self, event: PlatformEvent, stage: str, label: str, detail: str = "") -> None:
        try:
            await self.ws.send_json({
                "type": "status",
                "stage": stage,
                "label": label,
                "detail": detail,
            })
        except Exception as e:
            log.error("WebSocket send_status failed: %s", e)

    async def send_chart(self, event: PlatformEvent, chart: dict) -> None:
        try:
            await self.ws.send_json({
                "type": "chart",
                "role": "assistant",
                "chart": chart,
            })
        except Exception as e:
            log.error("WebSocket send_chart failed: %s", e)

    async def send_assistant_response(self, event: PlatformEvent, payload: dict) -> None:
        try:
            await self.ws.send_json(payload)
        except Exception as e:
            log.error("WebSocket send_assistant_response failed: %s", e)

    async def send_analysis_response(self, event: PlatformEvent, payload: dict) -> None:
        try:
            await self.ws.send_json(payload)
        except Exception as e:
            log.error("WebSocket send_analysis_response failed: %s", e)


    async def send_clarification_prompt(self, event: PlatformEvent, question: str, options: list[dict], pending_id: str | None = None) -> None:
        try:
            await self.ws.send_json({
                "type": "clarification_prompt",
                "question": question,
                "options": options,
                "pending_id": pending_id or "",
            })
        except Exception as e:
            log.error("WebSocket send_clarification_prompt failed: %s", e)

    async def upload_file(
        self,
        event: PlatformEvent,
        file_bytes: bytes,
        filename: str,
        mime_type: str = "image/png",
    ) -> None:
        # Legacy path for non-interactive image uploads. Kept for compatibility.
        try:
            await self.ws.send_json({
                "type": "file_unavailable",
                "role": "assistant",
                "filename": filename,
                "mime_type": mime_type,
            })
        except Exception as e:
            log.error("WebSocket upload_file failed: %s", e)

    def make_event(self, text: str, channel_id: str = "web") -> PlatformEvent:
        return PlatformEvent(
            account_id=self._account,
            user_id=self._user_id,
            channel_id=channel_id,
            text=text,
            platform="web",
            raw={},
        )

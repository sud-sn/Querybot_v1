"""
Admin-only export of QueryBot logs into a configured production database.

The application continues writing logs to local SQLite first. When enabled on
an admin database connection, this module provisions a log schema/tables in the
target database and copies new local rows into those tables on demand or daily.
"""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime, timezone
from typing import Any

import store
from store.db import get_db

from core.schema import _az_connect, _ora_connect, _sf_connect

log = logging.getLogger("querybot.log_export")

QUERY_TABLE = "QUERY_LOG"
LLM_TABLE = "LLM_CALL_LOG"
DEFAULT_LOG_SCHEMA = "LOGS"
DEFAULT_EXPORT_TIME = "02:00"
_IDENT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,62}$")

QUERY_COLUMNS = [
    "SOURCE_ID", "ACCOUNT_ID", "PORTAL_USER_ID", "ZOOM_USER_ID", "QUESTION",
    "SQL_GENERATED", "ROW_COUNT", "SUCCESS", "ERROR_MSG", "LLM_PROVIDER",
    "LLM_MODEL", "TOKENS_IN", "TOKENS_OUT", "COST_USD", "DURATION_MS",
    "CREATED_AT",
]

LLM_COLUMNS = [
    "SOURCE_ID", "ACCOUNT_ID", "QUESTION_ID", "REQUEST_ID", "QUESTION",
    "COMPONENT", "LLM_PROVIDER", "LLM_MODEL", "STATUS", "PAYLOAD_HASH",
    "PAYLOAD_PREVIEW_SANITIZED", "PROMPT_CHARS", "ERROR_MSG", "CREATED_AT",
]


def is_log_export_enabled(credentials: dict) -> bool:
    return str(credentials.get("log_export_enabled", "")).strip().lower() in {
        "1", "true", "yes", "on",
    }


def get_export_state(db_config_id: int) -> dict | None:
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM external_log_export_state WHERE db_config_id = ?",
            (db_config_id,),
        ).fetchone()
    return dict(row) if row else None


def provision_external_log_store(db_cfg: dict, *, record_state: bool = True) -> dict:
    """Create the target log schema/tables for one saved DB config."""
    db_id = int(db_cfg.get("id") or 0)
    try:
        conn, db_type, schema = _connect_for_export(db_cfg)
        try:
            cur = conn.cursor()
            if db_type == "snowflake":
                _provision_snowflake(cur, schema)
            elif db_type == "azure_sql":
                _provision_azure_sql(cur, schema)
            elif db_type == "oracle":
                _provision_oracle(cur, schema)
            else:
                raise ValueError(f"Unsupported database type for log export: {db_type}")
            _commit(conn)
        finally:
            _close(conn)

        result = {
            "schema": schema,
            "query_table": f"{schema}.{QUERY_TABLE}",
            "llm_table": f"{schema}.{LLM_TABLE}",
        }
        if record_state and db_id:
            _write_export_state(
                db_id,
                status="provisioned",
                message=f"Log tables ready in {schema}",
            )
        return result
    except Exception as exc:
        if record_state and db_id:
            _write_export_state(db_id, status="failed", message=str(exc))
        raise


def sync_external_logs(db_cfg: dict, *, limit: int = 10000) -> dict:
    """
    Provision, then copy new local query/LLM logs to the external log tables.
    Uses SOURCE_ID from local SQLite and only exports rows higher than the
    target table's current max SOURCE_ID.
    """
    db_id = int(db_cfg.get("id") or 0)
    started_at = _now_utc()
    if db_id:
        _write_export_state(db_id, status="running", message="Export running", started_at=started_at)

    try:
        provision_external_log_store(db_cfg, record_state=False)
        conn, db_type, schema = _connect_for_export(db_cfg)
        try:
            cur = conn.cursor()
            query_last_id = _target_max_source_id(cur, db_type, schema, QUERY_TABLE)
            llm_last_id = _target_max_source_id(cur, db_type, schema, LLM_TABLE)
            query_rows = _fetch_query_rows_after(query_last_id, limit)
            llm_rows = _fetch_llm_rows_after(llm_last_id, limit)
            _insert_rows(cur, db_type, schema, QUERY_TABLE, QUERY_COLUMNS, query_rows)
            _insert_rows(cur, db_type, schema, LLM_TABLE, LLM_COLUMNS, llm_rows)
            _commit(conn)
        finally:
            _close(conn)

        max_query_id = max([query_last_id] + [int(r[0]) for r in query_rows if r[0] is not None])
        max_llm_id   = max([llm_last_id]   + [int(r[0]) for r in llm_rows   if r[0] is not None])
        result = {
            "schema": schema,
            "query_count": len(query_rows),
            "llm_count": len(llm_rows),
            "last_query_id": max_query_id,
            "last_llm_id": max_llm_id,
        }
        if db_id:
            _write_export_state(
                db_id,
                status="success",
                message=f"Exported {len(query_rows)} query rows and {len(llm_rows)} LLM rows",
                started_at=started_at,
                finished_at=_now_utc(),
                run_date=datetime.now().date().isoformat(),
                query_count=len(query_rows),
                llm_count=len(llm_rows),
                last_query_id=max_query_id,
                last_llm_id=max_llm_id,
            )
        return result
    except Exception as exc:
        if db_id:
            _write_export_state(
                db_id,
                status="failed",
                message=str(exc),
                started_at=started_at,
                finished_at=_now_utc(),
                run_date=datetime.now().date().isoformat(),
            )
        raise


def run_due_exports_once(now: datetime | None = None) -> list[dict]:
    """Run enabled exports whose configured daily server time has passed."""
    now = now or datetime.now()
    results: list[dict] = []
    for db_cfg in store.list_db_configs():
        creds = db_cfg.get("credentials", {})
        if not is_log_export_enabled(creds):
            continue
        state = get_export_state(int(db_cfg["id"]))
        if not _is_due(creds, state, now):
            continue
        try:
            result = sync_external_logs(db_cfg)
            results.append({"db_config_id": db_cfg["id"], "status": "success", **result})
        except Exception as exc:
            log.warning("Scheduled log export failed for db_config_id=%s: %s", db_cfg["id"], exc)
            results.append({"db_config_id": db_cfg["id"], "status": "failed", "message": str(exc)})
    return results


async def scheduled_log_export_loop(poll_seconds: int = 60) -> None:
    while True:
        try:
            await asyncio.to_thread(run_due_exports_once)
        except Exception as exc:
            log.warning("Scheduled log export loop error: %s", exc)
        await asyncio.sleep(poll_seconds)


def _connect_for_export(db_cfg: dict):
    db_type = db_cfg["db_type"]
    creds = db_cfg.get("credentials", {})
    schema = _log_schema(db_type, creds)
    db_creds = {k: v for k, v in creds.items() if not k.startswith("log_")}
    if db_type == "snowflake":
        return _sf_connect(db_creds), db_type, schema
    if db_type == "azure_sql":
        return _az_connect(db_creds), db_type, schema
    if db_type == "oracle":
        return _ora_connect(db_creds), db_type, schema
    raise ValueError(f"Unsupported database type for log export: {db_type}")


def _log_schema(db_type: str, credentials: dict) -> str:
    default = credentials.get("user") if db_type == "oracle" else DEFAULT_LOG_SCHEMA
    raw = credentials.get("log_schema") or default or DEFAULT_LOG_SCHEMA
    return _safe_ident(raw, DEFAULT_LOG_SCHEMA)


def _safe_ident(value: Any, default: str = DEFAULT_LOG_SCHEMA) -> str:
    candidate = str(value or default).strip()
    if not _IDENT_RE.match(candidate):
        raise ValueError(
            "Log schema/table names may contain only letters, numbers, and underscores, "
            "and must start with a letter."
        )
    return candidate.upper()


def _provision_snowflake(cur, schema: str) -> None:
    cur.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
    cur.execute(f"""
        CREATE TABLE IF NOT EXISTS "{schema}"."{QUERY_TABLE}" (
            SOURCE_ID NUMBER NOT NULL PRIMARY KEY,
            ACCOUNT_ID VARCHAR,
            PORTAL_USER_ID NUMBER,
            ZOOM_USER_ID VARCHAR,
            QUESTION VARCHAR,
            SQL_GENERATED VARCHAR,
            ROW_COUNT NUMBER,
            SUCCESS BOOLEAN,
            ERROR_MSG VARCHAR,
            LLM_PROVIDER VARCHAR,
            LLM_MODEL VARCHAR,
            TOKENS_IN NUMBER,
            TOKENS_OUT NUMBER,
            COST_USD FLOAT,
            DURATION_MS NUMBER,
            CREATED_AT VARCHAR,
            EXPORTED_AT TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP()
        )
    """)
    cur.execute(f"""
        CREATE TABLE IF NOT EXISTS "{schema}"."{LLM_TABLE}" (
            SOURCE_ID NUMBER NOT NULL PRIMARY KEY,
            ACCOUNT_ID VARCHAR,
            QUESTION_ID VARCHAR,
            REQUEST_ID VARCHAR,
            QUESTION VARCHAR,
            COMPONENT VARCHAR,
            LLM_PROVIDER VARCHAR,
            LLM_MODEL VARCHAR,
            STATUS VARCHAR,
            PAYLOAD_HASH VARCHAR,
            PAYLOAD_PREVIEW_SANITIZED VARCHAR,
            PROMPT_CHARS NUMBER,
            ERROR_MSG VARCHAR,
            CREATED_AT VARCHAR,
            EXPORTED_AT TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP()
        )
    """)


def _provision_azure_sql(cur, schema: str) -> None:
    cur.execute(
        f"IF NOT EXISTS (SELECT 1 FROM sys.schemas WHERE name = N'{schema}') "
        f"EXEC(N'CREATE SCHEMA [{schema}]')"
    )
    cur.execute(f"""
        IF OBJECT_ID(N'[{schema}].[{QUERY_TABLE}]', N'U') IS NULL
        BEGIN
            CREATE TABLE [{schema}].[{QUERY_TABLE}] (
                SOURCE_ID BIGINT NOT NULL PRIMARY KEY,
                ACCOUNT_ID NVARCHAR(255) NULL,
                PORTAL_USER_ID BIGINT NULL,
                ZOOM_USER_ID NVARCHAR(255) NULL,
                QUESTION NVARCHAR(MAX) NULL,
                SQL_GENERATED NVARCHAR(MAX) NULL,
                ROW_COUNT BIGINT NULL,
                SUCCESS BIT NULL,
                ERROR_MSG NVARCHAR(MAX) NULL,
                LLM_PROVIDER NVARCHAR(100) NULL,
                LLM_MODEL NVARCHAR(200) NULL,
                TOKENS_IN BIGINT NULL,
                TOKENS_OUT BIGINT NULL,
                COST_USD DECIMAL(18,8) NULL,
                DURATION_MS BIGINT NULL,
                CREATED_AT NVARCHAR(40) NULL,
                EXPORTED_AT DATETIME2 NOT NULL DEFAULT SYSUTCDATETIME()
            )
        END
    """)
    cur.execute(f"""
        IF OBJECT_ID(N'[{schema}].[{LLM_TABLE}]', N'U') IS NULL
        BEGIN
            CREATE TABLE [{schema}].[{LLM_TABLE}] (
                SOURCE_ID BIGINT NOT NULL PRIMARY KEY,
                ACCOUNT_ID NVARCHAR(255) NULL,
                QUESTION_ID NVARCHAR(255) NULL,
                REQUEST_ID NVARCHAR(255) NULL,
                QUESTION NVARCHAR(MAX) NULL,
                COMPONENT NVARCHAR(100) NULL,
                LLM_PROVIDER NVARCHAR(100) NULL,
                LLM_MODEL NVARCHAR(200) NULL,
                STATUS NVARCHAR(50) NULL,
                PAYLOAD_HASH NVARCHAR(128) NULL,
                PAYLOAD_PREVIEW_SANITIZED NVARCHAR(MAX) NULL,
                PROMPT_CHARS BIGINT NULL,
                ERROR_MSG NVARCHAR(MAX) NULL,
                CREATED_AT NVARCHAR(40) NULL,
                EXPORTED_AT DATETIME2 NOT NULL DEFAULT SYSUTCDATETIME()
            )
        END
    """)


def _provision_oracle(cur, schema: str) -> None:
    try:
        cur.execute("SELECT COUNT(*) FROM ALL_USERS WHERE USERNAME = :owner", {"owner": schema})
        exists = int(cur.fetchone()[0] or 0)
    except Exception:
        exists = 1
    if not exists:
        raise ValueError(
            f"Oracle schema '{schema}' does not exist. "
            f"Create the Oracle user/schema first with:\n"
            f"  CREATE USER {schema} IDENTIFIED BY <password>;\n"
            f"  GRANT CONNECT, RESOURCE TO {schema};\n"
            f"Or set log_schema to the name of an existing Oracle user "
            f"(the connected user is always safe to use)."
        )
    if not _oracle_table_exists(cur, schema, QUERY_TABLE):
        cur.execute(f"""
            CREATE TABLE "{schema}"."{QUERY_TABLE}" (
                SOURCE_ID NUMBER NOT NULL PRIMARY KEY,
                ACCOUNT_ID VARCHAR2(255),
                PORTAL_USER_ID NUMBER,
                ZOOM_USER_ID VARCHAR2(255),
                QUESTION CLOB,
                SQL_GENERATED CLOB,
                ROW_COUNT NUMBER,
                SUCCESS NUMBER(1),
                ERROR_MSG CLOB,
                LLM_PROVIDER VARCHAR2(100),
                LLM_MODEL VARCHAR2(200),
                TOKENS_IN NUMBER,
                TOKENS_OUT NUMBER,
                COST_USD NUMBER(18,8),
                DURATION_MS NUMBER,
                CREATED_AT VARCHAR2(40),
                EXPORTED_AT TIMESTAMP DEFAULT SYSTIMESTAMP
            )
        """)
    if not _oracle_table_exists(cur, schema, LLM_TABLE):
        cur.execute(f"""
            CREATE TABLE "{schema}"."{LLM_TABLE}" (
                SOURCE_ID NUMBER NOT NULL PRIMARY KEY,
                ACCOUNT_ID VARCHAR2(255),
                QUESTION_ID VARCHAR2(255),
                REQUEST_ID VARCHAR2(255),
                QUESTION CLOB,
                COMPONENT VARCHAR2(100),
                LLM_PROVIDER VARCHAR2(100),
                LLM_MODEL VARCHAR2(200),
                STATUS VARCHAR2(50),
                PAYLOAD_HASH VARCHAR2(128),
                PAYLOAD_PREVIEW_SANITIZED CLOB,
                PROMPT_CHARS NUMBER,
                ERROR_MSG CLOB,
                CREATED_AT VARCHAR2(40),
                EXPORTED_AT TIMESTAMP DEFAULT SYSTIMESTAMP
            )
        """)


def _oracle_table_exists(cur, schema: str, table: str) -> bool:
    cur.execute(
        "SELECT COUNT(*) FROM ALL_TABLES WHERE OWNER = :owner AND TABLE_NAME = :table_name",
        {"owner": schema, "table_name": table},
    )
    return int(cur.fetchone()[0] or 0) > 0


def _target_max_source_id(cur, db_type: str, schema: str, table: str) -> int:
    if db_type == "snowflake":
        cur.execute(f'SELECT COALESCE(MAX(SOURCE_ID), 0) FROM "{schema}"."{table}"')
    elif db_type == "azure_sql":
        cur.execute(f"SELECT COALESCE(MAX(SOURCE_ID), 0) FROM [{schema}].[{table}]")
    elif db_type == "oracle":
        cur.execute(f'SELECT NVL(MAX(SOURCE_ID), 0) FROM "{schema}"."{table}"')
    else:
        raise ValueError(f"Unsupported database type for log export: {db_type}")
    row = cur.fetchone()
    return int(row[0] or 0) if row else 0


def _fetch_query_rows_after(last_id: int, limit: int) -> list[tuple]:
    with get_db() as conn:
        rows = conn.execute("""
            SELECT id, account_id, portal_user_id, zoom_user_id, question,
                   sql_generated, row_count, success, error_msg, llm_provider,
                   llm_model, tokens_in, tokens_out, cost_usd, duration_ms,
                   created_at
              FROM query_log
             WHERE id > ?
             ORDER BY id
             LIMIT ?
        """, (int(last_id), int(limit))).fetchall()
    return [tuple(r) for r in rows]


def _fetch_llm_rows_after(last_id: int, limit: int) -> list[tuple]:
    with get_db() as conn:
        rows = conn.execute("""
            SELECT id, account_id, question_id, request_id, question, component,
                   llm_provider, llm_model, status, payload_hash,
                   payload_preview_sanitized, prompt_chars, error_msg, created_at
              FROM llm_call_log
             WHERE id > ?
             ORDER BY id
             LIMIT ?
        """, (int(last_id), int(limit))).fetchall()
    return [tuple(r) for r in rows]


def _insert_rows(cur, db_type: str, schema: str, table: str, columns: list[str], rows: list[tuple]) -> None:
    if not rows:
        return
    column_sql = ", ".join(columns)
    if db_type == "snowflake":
        placeholders = ", ".join(["%s"] * len(columns))
        sql = f'INSERT INTO "{schema}"."{table}" ({column_sql}) VALUES ({placeholders})'
        for row in rows:
            cur.execute(sql, row)
    elif db_type == "azure_sql":
        placeholders = ", ".join(["?"] * len(columns))
        sql = f"INSERT INTO [{schema}].[{table}] ({column_sql}) VALUES ({placeholders})"
        for row in rows:
            cur.execute(sql, row)
    elif db_type == "oracle":
        bind_sql = ", ".join([f":{col}" for col in columns])
        sql = f'INSERT INTO "{schema}"."{table}" ({column_sql}) VALUES ({bind_sql})'
        for row in rows:
            cur.execute(sql, {col: value for col, value in zip(columns, row)})
    else:
        raise ValueError(f"Unsupported database type for log export: {db_type}")


def _is_due(credentials: dict, state: dict | None, now: datetime) -> bool:
    hour, minute = _parse_time(credentials.get("log_export_time") or DEFAULT_EXPORT_TIME)
    if now.hour < hour or (now.hour == hour and now.minute < minute):
        return False
    today = now.date().isoformat()
    return not state or state.get("last_run_date") != today


def _parse_time(value: str) -> tuple[int, int]:
    try:
        hour_s, minute_s = str(value or DEFAULT_EXPORT_TIME).split(":", 1)
        hour = max(0, min(23, int(hour_s)))
        minute = max(0, min(59, int(minute_s)))
        return hour, minute
    except Exception:
        return 2, 0


def _write_export_state(
    db_config_id: int,
    *,
    status: str,
    message: str = "",
    started_at: str = "",
    finished_at: str = "",
    run_date: str = "",
    query_count: int = 0,
    llm_count: int = 0,
    last_query_id: int = 0,
    last_llm_id: int = 0,
) -> None:
    message = (message or "")[:500]
    with get_db() as conn:
        conn.execute("""
            INSERT INTO external_log_export_state
                (db_config_id, last_run_date, last_started_at, last_finished_at,
                 last_status, last_message, last_query_id, last_llm_id,
                 last_query_count, last_llm_count, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
            ON CONFLICT(db_config_id) DO UPDATE SET
                last_run_date = COALESCE(NULLIF(excluded.last_run_date, ''), external_log_export_state.last_run_date),
                last_started_at = COALESCE(NULLIF(excluded.last_started_at, ''), external_log_export_state.last_started_at),
                last_finished_at = COALESCE(NULLIF(excluded.last_finished_at, ''), external_log_export_state.last_finished_at),
                last_status = excluded.last_status,
                last_message = excluded.last_message,
                last_query_id = CASE WHEN excluded.last_query_id > 0 THEN excluded.last_query_id ELSE external_log_export_state.last_query_id END,
                last_llm_id = CASE WHEN excluded.last_llm_id > 0 THEN excluded.last_llm_id ELSE external_log_export_state.last_llm_id END,
                last_query_count = excluded.last_query_count,
                last_llm_count = excluded.last_llm_count,
                updated_at = excluded.updated_at
        """, (
            int(db_config_id), run_date, started_at, finished_at, status, message,
            int(last_query_id), int(last_llm_id), int(query_count), int(llm_count),
        ))


def _now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _commit(conn) -> None:
    if hasattr(conn, "commit"):
        conn.commit()


def _close(conn) -> None:
    if hasattr(conn, "close"):
        conn.close()

"""
store/config_store.py

All read/write operations against the SQLite config store.
Every credential field is stored encrypted — callers get plain dicts.
"""

import json
import logging
from typing import Optional
from datetime import datetime, timezone

from store.db import get_db
from store.crypto import encrypt, decrypt, decrypt_json

log = logging.getLogger("querybot.store")

# ── LLM cost rates (USD per 1M tokens) ───────────────────────────────────────
# Keep updated as pricing changes
LLM_COST_RATES: dict[str, dict] = {
    "claude-sonnet-4-6":  {"in": 3.00,  "out": 15.00},
    "claude-opus-4-5":    {"in": 15.00, "out": 75.00},
    "claude-haiku-4-5":   {"in": 0.80,  "out": 4.00},
    "gpt-4o":             {"in": 5.00,  "out": 15.00},
    "gpt-4o-mini":        {"in": 0.15,  "out": 0.60},
}


def calculate_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    rates = LLM_COST_RATES.get(model, {"in": 3.00, "out": 15.00})
    return (tokens_in * rates["in"] + tokens_out * rates["out"]) / 1_000_000


# ══════════════════════════════════════════════════════════════════════════════
# System config
# ══════════════════════════════════════════════════════════════════════════════

SYSTEM_KEYS = {
    "anthropic_api_key",
    "openai_api_key",
    # Azure OpenAI (optional — use instead of openai if you have Azure credits)
    "azure_openai_api_key",
    "azure_openai_endpoint",    # https://yourresource.openai.azure.com
    "azure_openai_api_version", # e.g. 2024-02-01
    "default_llm_provider",     # "anthropic" | "openai" | "azure_openai"
    "default_llm_model",        # model name or Azure deployment name
    "kb_llm_model",             # used once for KB generation
    "admin_password_hash",
}


def set_system(key: str, value: str) -> None:
    if key not in SYSTEM_KEYS:
        raise ValueError(f"Unknown system key: {key!r}")
    with get_db() as conn:
        conn.execute("""
            INSERT INTO system_config (key, value_encrypted, updated_at)
            VALUES (?, ?, datetime('now'))
            ON CONFLICT(key) DO UPDATE SET
                value_encrypted = excluded.value_encrypted,
                updated_at      = excluded.updated_at
        """, (key, encrypt(value)))


def get_system(key: str, default: str = "") -> str:
    with get_db() as conn:
        row = conn.execute(
            "SELECT value_encrypted FROM system_config WHERE key = ?", (key,)
        ).fetchone()
    return decrypt(row["value_encrypted"]) if row else default


def get_all_system() -> dict[str, str]:
    with get_db() as conn:
        rows = conn.execute("SELECT key, value_encrypted FROM system_config").fetchall()
    return {r["key"]: decrypt(r["value_encrypted"]) for r in rows}


# ══════════════════════════════════════════════════════════════════════════════
# Platform config
# ══════════════════════════════════════════════════════════════════════════════

PLATFORM_FIELDS: dict[str, list[str]] = {
    "zoom":  ["client_id", "client_secret", "bot_jid", "webhook_secret"],
    "teams": ["app_id", "app_password", "tenant_id"],
    "slack": ["bot_token", "signing_secret", "app_id"],
}

PLATFORM_LABELS = {"zoom": "Zoom Team Chat", "teams": "Microsoft Teams", "slack": "Slack"}


def save_platform(
    platform_type: str, name: str, credentials: dict,
    platform_id: Optional[int] = None,
) -> int:
    _validate_fields(platform_type, credentials, PLATFORM_FIELDS)
    enc = encrypt(credentials)
    with get_db() as conn:
        if platform_id:
            conn.execute("""
                UPDATE platform_config
                SET name=?, platform_type=?, credentials_encrypted=?, updated_at=datetime('now')
                WHERE id=?
            """, (name, platform_type, enc, platform_id))
            return platform_id
        cur = conn.execute("""
            INSERT INTO platform_config (platform_type, name, is_active, credentials_encrypted)
            VALUES (?, ?, 1, ?)
        """, (platform_type, name, enc))
        log.info("Created platform_config id=%d (%s)", cur.lastrowid, platform_type)
        return cur.lastrowid


def get_platform(platform_id: int) -> Optional[dict]:
    with get_db() as conn:
        row = conn.execute("SELECT * FROM platform_config WHERE id=?", (platform_id,)).fetchone()
    return _platform_row(row) if row else None


def list_platforms(platform_type: Optional[str] = None) -> list[dict]:
    with get_db() as conn:
        if platform_type:
            rows = conn.execute(
                "SELECT * FROM platform_config WHERE platform_type=? ORDER BY id",
                (platform_type,)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM platform_config ORDER BY platform_type, id"
            ).fetchall()
    return [_platform_row(r) for r in rows]


def delete_platform(platform_id: int) -> None:
    with get_db() as conn:
        conn.execute("DELETE FROM platform_config WHERE id=?", (platform_id,))


def _platform_row(row) -> dict:
    d = dict(row)
    d["credentials"] = decrypt_json(d.pop("credentials_encrypted"))
    d["label"] = PLATFORM_LABELS.get(d["platform_type"], d["platform_type"])
    return d


# ══════════════════════════════════════════════════════════════════════════════
# DB config
# ══════════════════════════════════════════════════════════════════════════════

DB_REQUIRED_FIELDS: dict[str, list[str]] = {
    "snowflake": ["account", "user", "password", "warehouse"],
    "oracle":    ["user", "password", "dsn"],
    "azure_sql": ["server", "user", "password"],   # database is optional — omit to browse all DBs on the server
}

DB_DIALECT: dict[str, str] = {
    "snowflake": "snowflake",
    "oracle":    "oracle",
    "azure_sql": "tsql",
}

DB_LABEL: dict[str, str] = {
    "snowflake": "Snowflake",
    "oracle":    "Oracle",
    "azure_sql": "Azure SQL",
}


def save_db_config(
    db_type: str, name: str, credentials: dict,
    db_id: Optional[int] = None,
) -> int:
    _validate_fields(db_type, credentials, DB_REQUIRED_FIELDS)
    enc = encrypt(credentials)
    with get_db() as conn:
        if db_id:
            conn.execute("""
                UPDATE db_config
                SET name=?, db_type=?, credentials_encrypted=?, updated_at=datetime('now')
                WHERE id=?
            """, (name, db_type, enc, db_id))
            return db_id
        cur = conn.execute("""
            INSERT INTO db_config (name, db_type, credentials_encrypted)
            VALUES (?, ?, ?)
        """, (name, db_type, enc))
        log.info("Created db_config id=%d (%s)", cur.lastrowid, db_type)
        return cur.lastrowid


def get_db_config(db_id: int) -> Optional[dict]:
    with get_db() as conn:
        row = conn.execute("SELECT * FROM db_config WHERE id=?", (db_id,)).fetchone()
    return _db_row(row) if row else None


def list_db_configs() -> list[dict]:
    with get_db() as conn:
        rows = conn.execute("SELECT * FROM db_config ORDER BY db_type, id").fetchall()
    return [_db_row(r) for r in rows]


def delete_db_config(db_id: int) -> None:
    with get_db() as conn:
        conn.execute("DELETE FROM db_config WHERE id=?", (db_id,))


def _db_row(row) -> dict:
    d = dict(row)
    d["credentials"] = decrypt_json(d.pop("credentials_encrypted"))
    d["dialect"] = DB_DIALECT.get(d["db_type"], "snowflake")
    d["label"]   = DB_LABEL.get(d["db_type"], d["db_type"])
    return d


# ══════════════════════════════════════════════════════════════════════════════
# Client registry
# ══════════════════════════════════════════════════════════════════════════════

def upsert_client(account_id: str, platform_type: str) -> None:
    """Register a new client or touch updated_at if already exists."""
    with get_db() as conn:
        conn.execute("""
            INSERT INTO client (account_id, platform_type)
            VALUES (?, ?)
            ON CONFLICT(account_id) DO UPDATE SET updated_at = datetime('now')
        """, (account_id, platform_type))


def get_client(account_id: str) -> Optional[dict]:
    with get_db() as conn:
        row = conn.execute("SELECT * FROM client WHERE account_id=?", (account_id,)).fetchone()
    return dict(row) if row else None


def list_clients(search: Optional[str] = None) -> list[dict]:
    with get_db() as conn:
        if search:
            rows = conn.execute("""
                SELECT * FROM client
                WHERE client_name LIKE ? OR account_id LIKE ?
                ORDER BY created_at DESC
            """, (f"%{search}%", f"%{search}%")).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM client ORDER BY created_at DESC"
            ).fetchall()
    return [dict(r) for r in rows]


def update_client_state(
    account_id: str,
    state: str,
    state_data: Optional[dict] = None,
    business_desc: Optional[str] = None,
) -> None:
    with get_db() as conn:
        if business_desc is not None:
            conn.execute("""
                UPDATE client SET state=?, state_data=?, business_desc=?, updated_at=datetime('now')
                WHERE account_id=?
            """, (state, json.dumps(state_data or {}), business_desc, account_id))
        else:
            conn.execute("""
                UPDATE client SET state=?, state_data=?, updated_at=datetime('now')
                WHERE account_id=?
            """, (state, json.dumps(state_data or {}), account_id))


def update_client_meta(
    account_id: str,
    client_name: Optional[str] = None,
    db_config_id: Optional[int] = None,
    platform_config_id: Optional[int] = None,
    llm_provider: Optional[str] = None,
    llm_model: Optional[str] = None,
    query_limit_monthly: Optional[int] = None,
    chat_ui_enabled: Optional[int] = None,
    enable_llm_audit: Optional[int] = None,
    portal_only: Optional[int] = None,
) -> None:
    """Update one or more metadata fields on a client row."""
    fields, params = [], []
    if client_name is not None:
        fields.append("client_name = ?"); params.append(client_name)
    if db_config_id is not None:
        fields.append("db_config_id = ?"); params.append(db_config_id)
    if platform_config_id is not None:
        fields.append("platform_config_id = ?"); params.append(platform_config_id)
    if llm_provider is not None:
        fields.append("llm_provider = ?"); params.append(llm_provider)
    if llm_model is not None:
        fields.append("llm_model = ?"); params.append(llm_model)
    if query_limit_monthly is not None:
        fields.append("query_limit_monthly = ?"); params.append(query_limit_monthly)
    if chat_ui_enabled is not None:
        fields.append("chat_ui_enabled = ?"); params.append(chat_ui_enabled)
    if enable_llm_audit is not None:
        fields.append("enable_llm_audit = ?"); params.append(enable_llm_audit)
    if portal_only is not None:
        fields.append("portal_only = ?"); params.append(portal_only)
    if not fields:
        return
    fields.append("updated_at = datetime('now')")
    params.append(account_id)
    with get_db() as conn:
        conn.execute(f"UPDATE client SET {', '.join(fields)} WHERE account_id = ?", params)


def delete_client(account_id: str) -> None:
    with get_db() as conn:
        conn.execute("DELETE FROM client WHERE account_id=?", (account_id,))


def get_monthly_query_count(account_id: str) -> int:
    """Queries run this calendar month for this client."""
    with get_db() as conn:
        row = conn.execute("""
            SELECT COUNT(*) AS cnt FROM query_log
            WHERE account_id = ?
              AND success = 1
              AND strftime('%Y-%m', created_at) = strftime('%Y-%m', 'now')
        """, (account_id,)).fetchone()
    return row["cnt"] if row else 0


# ══════════════════════════════════════════════════════════════════════════════
# Query log
# ══════════════════════════════════════════════════════════════════════════════

def log_query(
    account_id: str,
    question: str,
    sql_generated: str,
    row_count: int = 0,
    success: bool = True,
    error_msg: str = "",
    llm_provider: str = "",
    llm_model: str = "",
    tokens_in: int = 0,
    tokens_out: int = 0,
    duration_ms: int = 0,
    portal_user_id: Optional[int] = None,
    zoom_user_id: str = "",
) -> None:
    cost = calculate_cost(llm_model, tokens_in, tokens_out)
    with get_db() as conn:
        conn.execute("""
            INSERT INTO query_log
                (account_id, portal_user_id, zoom_user_id,
                 question, sql_generated, row_count,
                 success, error_msg, llm_provider, llm_model,
                 tokens_in, tokens_out, cost_usd, duration_ms)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (account_id, portal_user_id, zoom_user_id or "",
              question, sql_generated, row_count,
              1 if success else 0, error_msg, llm_provider, llm_model,
              tokens_in, tokens_out, cost, duration_ms))


def get_query_stats(account_id: Optional[str] = None, month: Optional[str] = None) -> dict:
    """
    Summary stats — optionally filtered by client and/or month (YYYY-MM).
    Returns dict with keys: total, succeeded, total_tokens_in, total_tokens_out,
    total_cost_usd, avg_duration_ms.
    """
    where_clauses, params = [], []
    if account_id:
        where_clauses.append("account_id = ?"); params.append(account_id)
    if month:
        where_clauses.append("strftime('%Y-%m', created_at) = ?"); params.append(month)
    where = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
    with get_db() as conn:
        row = conn.execute(f"""
            SELECT
                COUNT(*)                              AS total,
                SUM(CASE WHEN success=1 THEN 1 END)  AS succeeded,
                SUM(tokens_in)                        AS total_tokens_in,
                SUM(tokens_out)                       AS total_tokens_out,
                SUM(cost_usd)                         AS total_cost_usd,
                AVG(duration_ms)                      AS avg_duration_ms
            FROM query_log {where}
        """, params).fetchone()
    return dict(row) if row else {}


def get_recent_queries(account_id: str, limit: int = 50) -> list[dict]:
    with get_db() as conn:
        rows = conn.execute("""
            SELECT q.*,
                   COALESCE(u.name, '') AS user_name,
                   COALESCE(u.email, '') AS user_email
              FROM query_log q
              LEFT JOIN portal_user u ON u.id = q.portal_user_id
             WHERE q.account_id = ?
             ORDER BY q.created_at DESC
             LIMIT ?
        """, (account_id, limit)).fetchall()
    return [dict(r) for r in rows]


def log_llm_call(
    account_id: str,
    request_id: str,
    question: str,
    component: str,
    llm_provider: str,
    llm_model: str,
    status: str,
    payload_hash: str,
    payload_preview_sanitized: str,
    prompt_chars: int = 0,
    error_msg: str = "",
    question_id: str = "",
) -> None:
    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO llm_call_log
                (account_id, question_id, request_id, question, component,
                 llm_provider, llm_model, status, payload_hash,
                 payload_preview_sanitized, prompt_chars, error_msg)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                account_id,
                question_id or request_id,  # fall back to request_id so existing rows are never blank
                request_id,
                question,
                component,
                llm_provider,
                llm_model,
                status,
                payload_hash,
                payload_preview_sanitized,
                prompt_chars,
                error_msg,
            ),
        )


def get_recent_llm_calls(
    account_id: str,
    limit: int = 100,
    component: str = "",
    status: str = "",
) -> list[dict]:
    """
    Return llm_call_log rows for a client grouped by question_id so that
    all LLM calls for one user question (initial SQL, drilldown, follow-up
    analysis) appear as a single logical entry with child rows nested inside.

    Each dict has:
      question_id  — stable ID for the original question
      question     — the user's question text (sanitized)
      first_call   — created_at of the first LLM call in this group
      call_count   — total LLM calls in this group
      components   — comma-separated list of distinct component names
      total_chars  — sum of prompt_chars across all calls in this group
      any_error    — 1 if any call in this group had status='error'
      calls        — list of individual row dicts (id, component, model,
                     status, prompt_chars, payload_preview_sanitized,
                     error_msg, created_at, request_id)

    Filtered by component or status if provided — both apply to individual
    calls; a group is included if ANY of its calls match the filter.
    """
    # Build the per-call WHERE clause
    where = ["account_id = ?"]
    params: list = [account_id]
    if component:
        where.append("component = ?")
        params.append(component)
    if status:
        where.append("status = ?")
        params.append(status)

    where_clause = " AND ".join(where)

    with get_db() as conn:
        # Fetch flat matching rows, ordered oldest-first within each group
        rows = conn.execute(
            f"""
            SELECT *
              FROM llm_call_log
             WHERE {where_clause}
             ORDER BY question_id, created_at ASC, id ASC
            """,
            tuple(params),
        ).fetchall()

    if not rows:
        return []

    # Group into question buckets, preserving newest-first question order
    from collections import defaultdict, OrderedDict
    groups: dict[str, list] = OrderedDict()
    for row in rows:
        r = dict(row)
        qid = r.get("question_id") or r["request_id"]
        if qid not in groups:
            groups[qid] = []
        groups[qid].append(r)

    result = []
    for qid, calls in groups.items():
        first = calls[0]
        components_seen = []
        for c in calls:
            if c["component"] not in components_seen:
                components_seen.append(c["component"])
        result.append({
            "question_id":  qid,
            "question":     first.get("question", ""),
            "first_call":   first["created_at"],
            "last_call":    calls[-1]["created_at"],
            "call_count":   len(calls),
            "components":   ", ".join(components_seen),
            "total_chars":  sum(c.get("prompt_chars", 0) for c in calls),
            "any_error":    1 if any(c["status"] == "error" for c in calls) else 0,
            "calls":        calls,
        })

    # Sort groups newest-first (by first_call timestamp descending)
    result.sort(key=lambda g: g["first_call"], reverse=True)

    # Apply limit at the group level
    return result[:limit]


def purge_old_llm_calls(retention_days: int = 30) -> int:
    """
    Delete llm_call_log rows older than retention_days. Returns the number
    of rows deleted. Called on startup and safe to call repeatedly.
    """
    if retention_days <= 0:
        return 0
    with get_db() as conn:
        cur = conn.execute(
            "DELETE FROM llm_call_log WHERE created_at < datetime('now', ?)",
            (f"-{int(retention_days)} days",),
        )
        return cur.rowcount or 0


def get_monthly_breakdown(account_id: str) -> list[dict]:
    """Daily query counts + cost for the current month — for billing export."""
    with get_db() as conn:
        rows = conn.execute("""
            SELECT
                strftime('%Y-%m-%d', created_at) AS date,
                COUNT(*)                          AS total_queries,
                SUM(CASE WHEN success=1 THEN 1 END) AS successful,
                SUM(tokens_in)                    AS tokens_in,
                SUM(tokens_out)                   AS tokens_out,
                SUM(cost_usd)                     AS cost_usd
            FROM query_log
            WHERE account_id = ?
              AND strftime('%Y-%m', created_at) = strftime('%Y-%m', 'now')
            GROUP BY date ORDER BY date
        """, (account_id,)).fetchall()
    return [dict(r) for r in rows]


# ── Internal helper ───────────────────────────────────────────────────────────

def _validate_fields(type_key: str, credentials: dict, field_map: dict) -> None:
    required = field_map.get(type_key)
    if required is None:
        raise ValueError(f"Unknown type: {type_key!r}")
    missing = [f for f in required if not credentials.get(f)]
    if missing:
        raise ValueError(f"Missing required fields for {type_key}: {', '.join(missing)}")


def load_schema_tables(schema_dir: str) -> set[str]:
    """Return set of uppercase table names from _schema.json."""
    import json
    from pathlib import Path
    p = Path(schema_dir) / "_schema.json"
    if not p.exists():
        return set()
    return {t.upper() for t in json.loads(p.read_text(encoding="utf-8"))}


# ══════════════════════════════════════════════════════════════════════════════
# Metric registry — Step 3
# ══════════════════════════════════════════════════════════════════════════════

def save_metric(account_id: str, metric: dict) -> int:
    """
    Save a metric definition to the metric_registry table.
    metric dict keys: name, synonyms (comma-sep), sql_template, description
    Returns the new metric id.
    """
    from store.db import get_db
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS metric_registry (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                account_id   TEXT    NOT NULL,
                name         TEXT    NOT NULL,
                synonyms     TEXT    NOT NULL DEFAULT '',
                sql_template TEXT    NOT NULL,
                description  TEXT    DEFAULT '',
                is_active    INTEGER NOT NULL DEFAULT 1,
                created_at   TEXT    DEFAULT (datetime('now')),
                updated_at   TEXT    DEFAULT (datetime('now'))
            )
        """)
        cur = conn.execute("""
            INSERT INTO metric_registry
                (account_id, name, synonyms, sql_template, description)
            VALUES (?, ?, ?, ?, ?)
        """, (account_id, metric["name"], metric.get("synonyms", ""),
              metric["sql_template"], metric.get("description", "")))
        return cur.lastrowid


def list_metrics(account_id: str) -> list[dict]:
    from store.db import get_db
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS metric_registry (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                account_id   TEXT    NOT NULL,
                name         TEXT    NOT NULL,
                synonyms     TEXT    NOT NULL DEFAULT '',
                sql_template TEXT    NOT NULL,
                description  TEXT    DEFAULT '',
                is_active    INTEGER NOT NULL DEFAULT 1,
                created_at   TEXT    DEFAULT (datetime('now')),
                updated_at   TEXT    DEFAULT (datetime('now'))
            )
        """)
        rows = conn.execute(
            "SELECT * FROM metric_registry WHERE account_id=? AND is_active=1 ORDER BY name",
            (account_id,)
        ).fetchall()
    return [dict(r) for r in rows]


def get_metric(metric_id: int) -> dict | None:
    from store.db import get_db
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM metric_registry WHERE id=?", (metric_id,)
        ).fetchone()
    return dict(row) if row else None


def update_metric(metric_id: int, updates: dict) -> None:
    from store.db import get_db
    fields, params = [], []
    for key in ("name", "synonyms", "sql_template", "description", "is_active"):
        if key in updates:
            fields.append(f"{key}=?")
            params.append(updates[key])
    if not fields:
        return
    fields.append("updated_at=datetime('now')")
    params.append(metric_id)
    with get_db() as conn:
        conn.execute(
            f"UPDATE metric_registry SET {','.join(fields)} WHERE id=?", params
        )


def delete_metric(metric_id: int) -> None:
    from store.db import get_db
    with get_db() as conn:
        conn.execute("DELETE FROM metric_registry WHERE id=?", (metric_id,))


def match_metric(account_id: str, question: str) -> dict | None:
    """
    Check if the question matches any known metric by synonym lookup.
    Returns the metric dict if matched, None otherwise.
    Case-insensitive. Matches whole words only to avoid false positives.

    Skips metric registry when the question contains grouping/dimension keywords
    (by, per, grouped by, breakdown, each) — those need the LLM to generate a
    GROUP BY query, not a simple aggregate from the stored template SQL.
    """
    import re
    q_lower = question.lower()

    # Skip metric registry for grouping/dimension questions
    # These need LLM to generate GROUP BY — stored SQL won't have it
    grouping_patterns = [
        r"\bby\s+\w",        # "by prescriber", "by month", "by category"
        r"\bper\s+\w",       # "per doctor", "per department"
        r"\bgrouped\s+by\b", # "grouped by"
        r"\bbreakdown\b",     # "breakdown"
        r"\bsplit\s+by\b",   # "split by"
        r"\beach\s+\w",      # "each prescriber", "each department"
        r"\bfor\s+each\b",   # "for each"
    ]
    for pat in grouping_patterns:
        if re.search(pat, q_lower):
            return None  # Fall through to LLM for GROUP BY queries

    for metric in list_metrics(account_id):
        synonyms = [s.strip().lower() for s in metric["synonyms"].split(",") if s.strip()]
        synonyms.append(metric["name"].lower())
        for syn in synonyms:
            pattern = r"\b" + re.escape(syn) + r"\b"
            if re.search(pattern, q_lower):
                return metric
    return None


# ══════════════════════════════════════════════════════════════════════════════
# Validated examples store — Step 2
# ══════════════════════════════════════════════════════════════════════════════

def save_validated_example(account_id: str, question: str, sql: str, table_name: str = "") -> None:
    """Store a validated (question → SQL) pair for RAG retrieval."""
    from store.db import get_db
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS validated_examples (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                account_id  TEXT    NOT NULL,
                question    TEXT    NOT NULL,
                sql_query   TEXT    NOT NULL,
                table_name  TEXT    DEFAULT '',
                source      TEXT    DEFAULT 'kb_stage2',
                created_at  TEXT    DEFAULT (datetime('now'))
            )
        """)
        # Avoid exact duplicates
        existing = conn.execute(
            "SELECT id FROM validated_examples WHERE account_id=? AND question=?",
            (account_id, question)
        ).fetchone()
        if not existing:
            conn.execute("""
                INSERT INTO validated_examples (account_id, question, sql_query, table_name, source)
                VALUES (?, ?, ?, ?, ?)
            """, (account_id, question, sql, table_name, "kb_stage2"))


def get_validated_examples(account_id: str, limit: int = 200) -> list[dict]:
    from store.db import get_db
    with get_db() as conn:
        try:
            rows = conn.execute("""
                SELECT * FROM validated_examples
                WHERE account_id=?
                ORDER BY created_at DESC LIMIT ?
            """, (account_id, limit)).fetchall()
            return [dict(r) for r in rows]
        except Exception:
            return []


def harvest_successful_queries(account_id: str, days_back: int = 30) -> int:
    """
    Step 4 — Query log harvesting.
    Copy successful queries from query_log into validated_examples.
    Returns number of new examples added.
    """
    from store.db import get_db
    added = 0
    with get_db() as conn:
        rows = conn.execute("""
            SELECT question, sql_generated FROM query_log
            WHERE account_id=?
              AND success=1
              AND sql_generated != ''
              AND question != ''
              AND created_at >= datetime('now', ?)
            ORDER BY created_at DESC
        """, (account_id, f"-{days_back} days")).fetchall()

        for row in rows:
            existing = conn.execute(
                "SELECT id FROM validated_examples WHERE account_id=? AND question=?",
                (account_id, row["question"])
            ).fetchone()
            if not existing:
                try:
                    conn.execute("""
                        CREATE TABLE IF NOT EXISTS validated_examples (
                            id          INTEGER PRIMARY KEY AUTOINCREMENT,
                            account_id  TEXT    NOT NULL,
                            question    TEXT    NOT NULL,
                            sql_query   TEXT    NOT NULL,
                            table_name  TEXT    DEFAULT '',
                            source      TEXT    DEFAULT 'query_log',
                            created_at  TEXT    DEFAULT (datetime('now'))
                        )
                    """)
                    conn.execute("""
                        INSERT INTO validated_examples
                            (account_id, question, sql_query, source)
                        VALUES (?, ?, ?, 'query_log')
                    """, (account_id, row["question"], row["sql_generated"]))
                    added += 1
                except Exception:
                    pass
    return added

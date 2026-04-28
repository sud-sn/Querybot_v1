"""
admin/routes.py

Complete admin UI.

Pages:
  /admin               → dashboard
  /admin/setup         → first-run wizard
  /admin/login         → login
  /admin/platforms     → Zoom/Teams/Slack credentials
  /admin/databases     → Snowflake/Oracle/Azure SQL credentials
  /admin/system        → API keys, LLM models, password
  /admin/clients       → all tenants (searchable)
  /admin/clients/{id}  → detail: state, DB assign, LLM override, query limit
  /admin/clients/{id}/kb          → list/edit KB markdown files
  /admin/clients/{id}/billing     → usage + cost + CSV export
"""

import base64
import csv
import asyncio
import hashlib
import hmac
import io
import json
import logging
import os
from pathlib import Path
from typing import Optional
from urllib.parse import quote

from fastapi import APIRouter, Request, Form, HTTPException, BackgroundTasks
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse, JSONResponse
from fastapi.templating import Jinja2Templates

import store
from store.db import get_db as _get_db
from store.config_store import get_db_config
from core.llm_audit import llm_audit_scope, make_llm_audit_request_id
from core.log_export import (
    DEFAULT_EXPORT_TIME,
    DEFAULT_LOG_SCHEMA,
    get_export_state,
    is_log_export_enabled,
    provision_external_log_store,
    sync_external_logs,
)

log = logging.getLogger("querybot.admin")

router    = APIRouter(prefix="/admin")
templates = Jinja2Templates(
    directory=str(Path(__file__).parent / "templates")
)

_COOKIE = "querybot_session"

# ── LLM choices shown in dropdowns ───────────────────────────────────────────
QUERY_MODELS = [
    ("anthropic",    "claude-sonnet-4-6", "Claude Sonnet 4.6 — recommended"),
    ("anthropic",    "claude-haiku-4-5",  "Claude Haiku 4.5 — fast & cheap"),
    ("anthropic",    "claude-opus-4-6",   "Claude Opus 4.6 — most capable"),
    ("openai",       "gpt-4o",            "GPT-4o (OpenAI)"),
    ("openai",       "gpt-4o-mini",       "GPT-4o Mini (OpenAI) — cheapest"),
    ("azure_openai", "gpt-4o",            "GPT-4o (Azure OpenAI) — use your deployment name"),
    ("azure_openai", "gpt-4o-mini",       "GPT-4o Mini (Azure OpenAI) — use your deployment name"),
    ("azure_openai", "gpt-35-turbo",      "GPT-3.5 Turbo (Azure OpenAI)"),
]
KB_MODELS = [
    ("anthropic",    "claude-opus-4-5",  "Claude Opus 4.5 — best quality (recommended)"),
    ("anthropic",    "claude-sonnet-4-6","Claude Sonnet 4.6"),
    ("openai",       "gpt-4o",           "GPT-4o (OpenAI)"),
    ("azure_openai", "gpt-4o",           "GPT-4o (Azure) — use your deployment name"),
]


# ── Auth helpers ──────────────────────────────────────────────────────────────

def _hash(pw: str) -> str:
    return hashlib.sha256(pw.encode()).hexdigest()

def _session_secret() -> str:
    return os.getenv("ADMIN_SESSION_SECRET") or os.getenv("SESSION_SECRET") or "change-me-in-production"

def _sign_admin_session() -> str:
    payload = b"admin"
    sig = hmac.new(_session_secret().encode(), payload, hashlib.sha256).hexdigest()
    token = base64.urlsafe_b64encode(payload).decode().rstrip("=")
    return f"{token}.{sig}"

def _is_auth(request: Request) -> bool:
    raw = request.cookies.get(_COOKIE, "")
    if not raw:
        return False
    try:
        token, sig = raw.split(".", 1)
        padding = "=" * (-len(token) % 4)
        payload = base64.urlsafe_b64decode((token + padding).encode())
        expected = hmac.new(_session_secret().encode(), payload, hashlib.sha256).hexdigest()
        return payload == b"admin" and hmac.compare_digest(sig, expected)
    except Exception:
        return False

def _set_admin_cookie(resp: RedirectResponse, request: Request) -> None:
    resp.set_cookie(
        _COOKIE,
        _sign_admin_session(),
        httponly=True,
        samesite="lax",
        secure=request.url.scheme == "https",
    )

def _first_run() -> bool:
    return not store.get_system("admin_password_hash")

def _resp(request, name, ctx=None):
    return templates.TemplateResponse(request=request, name=name, context=ctx or {})


# ── Login / logout ────────────────────────────────────────────────────────────

@router.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    return _resp(request, "login.html", {"error": None})

@router.post("/login")
async def login_submit(request: Request, password: str = Form(...)):
    stored = store.get_system("admin_password_hash", "")
    if not stored:
        return RedirectResponse("/admin/setup", status_code=303)
    if _hash(password) != stored:
        return _resp(request, "login.html", {"error": "Incorrect password"})
    resp = RedirectResponse("/admin", status_code=303)
    _set_admin_cookie(resp, request)
    return resp

@router.get("/logout")
async def logout():
    resp = RedirectResponse("/admin/login", status_code=303)
    resp.delete_cookie(_COOKIE)
    return resp


# ── First-time setup ──────────────────────────────────────────────────────────

@router.get("/setup", response_class=HTMLResponse)
async def setup_page(request: Request):
    if not _first_run():
        return RedirectResponse("/admin", status_code=303)
    return _resp(request, "setup.html", {
        "error": None,
        "query_models": QUERY_MODELS,
        "kb_models": KB_MODELS,
    })

@router.post("/setup")
async def setup_submit(
    request: Request,
    admin_password: str = Form(...),
    anthropic_key:  str = Form(""),
    openai_key:     str = Form(""),
    default_provider: str = Form("anthropic"),
    default_model:  str = Form("claude-sonnet-4-6"),
    kb_model:       str = Form("claude-opus-4-5"),
):
    if len(admin_password) < 8:
        return _resp(request, "setup.html", {
            "error": "Password must be at least 8 characters",
            "query_models": QUERY_MODELS, "kb_models": KB_MODELS,
        })
    pw_hash = _hash(admin_password)
    store.set_system("admin_password_hash",   pw_hash)
    store.set_system("default_llm_provider",  default_provider)
    store.set_system("default_llm_model",     default_model)
    store.set_system("kb_llm_model",          kb_model)
    if anthropic_key:
        store.set_system("anthropic_api_key", anthropic_key)
    if openai_key:
        store.set_system("openai_api_key",    openai_key)
    resp = RedirectResponse("/admin", status_code=303)
    _set_admin_cookie(resp, request)
    return resp


# ── Dashboard ─────────────────────────────────────────────────────────────────

@router.get("", response_class=HTMLResponse)
@router.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    if _first_run():
        return RedirectResponse("/admin/setup", status_code=303)
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)

    clients   = store.list_clients()
    platforms = store.list_platforms()
    dbs       = store.list_db_configs()
    stats     = store.get_query_stats()

    plat_map = {p["id"]: p["name"] for p in platforms}
    db_map   = {d["id"]: f"{d['name']} ({d['label']})" for d in dbs}
    for c in clients:
        c["platform_name"] = plat_map.get(c["platform_config_id"], "—")
        c["db_name"]       = db_map.get(c["db_config_id"], "Not assigned")

    return _resp(request, "dashboard.html", {
        "clients": clients, "platforms": platforms,
        "dbs": dbs, "stats": stats,
    })


# ── System config ─────────────────────────────────────────────────────────────

@router.get("/system", response_class=HTMLResponse)
async def system_page(request: Request):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    cfg = store.get_all_system()
    masked = {k: (store.mask(v) if "key" in k or "password" in k else v)
              for k, v in cfg.items()}
    return _resp(request, "system.html", {
        "cfg": masked,
        "query_models": QUERY_MODELS,
        "kb_models":    KB_MODELS,
        "saved": request.query_params.get("saved"),
        "error": request.query_params.get("error"),
    })

@router.post("/system")
async def system_save(
    request: Request,
    anthropic_key:        str = Form(""),
    openai_key:           str = Form(""),
    azure_openai_key:     str = Form(""),
    azure_openai_endpoint:str = Form(""),
    azure_api_version:    str = Form(""),
    default_provider:     str = Form(""),
    default_model:        str = Form(""),
    kb_model:             str = Form(""),
):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    # Only update keys if they were actually changed (not blank or masked)
    if anthropic_key and not anthropic_key.startswith("•"):
        store.set_system("anthropic_api_key", anthropic_key)
    if openai_key and not openai_key.startswith("•"):
        store.set_system("openai_api_key", openai_key)
    if azure_openai_key and not azure_openai_key.startswith("•"):
        store.set_system("azure_openai_api_key", azure_openai_key)
    if azure_openai_endpoint.strip():
        store.set_system("azure_openai_endpoint", azure_openai_endpoint.strip())
    if azure_api_version.strip():
        store.set_system("azure_openai_api_version", azure_api_version.strip())
    if default_provider:
        store.set_system("default_llm_provider", default_provider)
    if default_model:
        store.set_system("default_llm_model", default_model)
    if kb_model:
        store.set_system("kb_llm_model", kb_model)
    return RedirectResponse("/admin/system?saved=1", status_code=303)

@router.post("/system/password")
async def system_password(
    request: Request,
    new_password:     str = Form(...),
    confirm_password: str = Form(...),
):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    cfg = store.get_all_system()
    masked = {k: (store.mask(v) if "key" in k or "password" in k else v)
              for k, v in cfg.items()}
    if new_password != confirm_password:
        return _resp(request, "system.html", {
            "cfg": masked, "query_models": QUERY_MODELS, "kb_models": KB_MODELS,
            "error": "Passwords do not match",
        })
    if len(new_password) < 8:
        return _resp(request, "system.html", {
            "cfg": masked, "query_models": QUERY_MODELS, "kb_models": KB_MODELS,
            "error": "Password must be at least 8 characters",
        })
    new_hash = _hash(new_password)
    store.set_system("admin_password_hash", new_hash)
    resp = RedirectResponse("/admin/system?saved=1", status_code=303)
    _set_admin_cookie(resp, request)
    return resp


# ── Platform configs ──────────────────────────────────────────────────────────

@router.get("/platforms", response_class=HTMLResponse)
async def platforms_page(request: Request):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    platforms = store.list_platforms()
    for p in platforms:
        p["creds_masked"] = {k: store.mask(v) for k, v in p["credentials"].items()}
    return _resp(request, "platforms.html", {
        "platforms": platforms,
        "platform_fields": store.PLATFORM_FIELDS,
        "saved": request.query_params.get("saved"),
        "error": request.query_params.get("error"),
    })

@router.post("/platforms/save")
async def platform_save(request: Request):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    form          = await request.form()
    platform_type = (form.get("platform_type") or "").strip()
    name          = (form.get("name") or "").strip()
    platform_id   = int(form.get("platform_id")) if form.get("platform_id") else None

    required = store.PLATFORM_FIELDS.get(platform_type, [])
    creds = {}
    for field in required:
        val = (form.get(field) or "").strip()
        if val and not val.startswith("•"):
            creds[field] = val
        elif platform_id:
            existing = store.get_platform(platform_id)
            creds[field] = (existing or {}).get("credentials", {}).get(field, "")
    try:
        store.save_platform(platform_type, name, creds, platform_id)
        return RedirectResponse("/admin/platforms?saved=1", status_code=303)
    except ValueError as e:
        return RedirectResponse(f"/admin/platforms?error={e}", status_code=303)

@router.post("/platforms/delete")
async def platform_delete(request: Request, platform_id: int = Form(...)):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    store.delete_platform(platform_id)
    return RedirectResponse("/admin/platforms", status_code=303)


# ── Database configs ──────────────────────────────────────────────────────────

def _normalize_table_ref(value) -> str:
    """Normalize a schema/table reference without guessing missing parts."""
    parts = [
        p.strip().strip('"').strip("'").strip("[]")
        for p in str(value or "").split(".")
        if p.strip().strip('"').strip("'").strip("[]")
    ]
    return ".".join(parts).upper()


def _parse_selected_schema_tables(raw) -> list[str]:
    """
    Parse selected KB table refs from JSON, CSV, or newline text.

    The admin schema pickers store fully qualified refs such as
    DB.SCHEMA.TABLE so non-default schemas can be discovered later.
    """
    if not raw:
        return []

    data = raw
    if isinstance(raw, str):
        raw = raw.strip()
        if not raw:
            return []
        try:
            data = json.loads(raw)
        except Exception:
            data = raw.replace("\r", "\n").replace(",", "\n").split("\n")

    if not isinstance(data, (list, tuple, set)):
        return []

    seen: set[str] = set()
    selected: list[str] = []
    for item in data:
        ref = _normalize_table_ref(item)
        if ref and ref not in seen:
            seen.add(ref)
            selected.append(ref)
    return selected


def _selected_schemas_from_tables(tables: list[str]) -> list[str]:
    seen: set[str] = set()
    schemas: list[str] = []
    for ref in tables:
        parts = ref.split(".")
        if len(parts) >= 3:
            schema_ref = ".".join(parts[:2])
        elif len(parts) == 2:
            schema_ref = parts[0]
        else:
            continue
        if schema_ref not in seen:
            seen.add(schema_ref)
            schemas.append(schema_ref)
    return schemas


def _db_connection_error_message(db_type: str, err: Exception | str) -> str:
    raw = str(err)
    low = raw.lower()
    if db_type == "azure_sql":
        if "can't open lib" in low or "odbc driver 18" in low and "file not found" in low:
            return (
                "Azure SQL ODBC Driver 18 is not available to the app process. "
                "Install msodbcsql18 on the VM, then restart QueryBot. Raw error: "
                f"{raw}"
            )
        if "hyt00" in low or "login timeout" in low or "timed out" in low:
            return (
                "Azure SQL login timed out. The VM could not reach the SQL server in time. "
                "Check Azure SQL firewall rules, private endpoint/VNet access, server name, "
                "port 1433, SQL authentication, and whether a serverless database is paused. "
                f"Raw error: {raw}"
            )
    return f"Connection failed: {raw}"


def _db_credentials_from_form(form) -> tuple[str, str, int | None, dict]:
    db_type = (form.get("db_type") or "").strip()
    name    = (form.get("name") or "").strip()
    db_id   = int(form.get("db_id")) if form.get("db_id") else None

    def g(k): return (form.get(k) or "").strip()

    if db_type == "snowflake":
        creds = {"account": g("sf_account"), "user": g("sf_user"),
                 "password": g("sf_password"), "warehouse": g("sf_warehouse"),
                 "database": g("sf_database"), "schema": g("sf_schema") or "PUBLIC",
                 "role": g("sf_role")}
    elif db_type == "oracle":
        creds = {"user": g("ora_user"), "password": g("ora_password"),
                 "dsn": g("ora_dsn"), "schema": g("ora_schema")}
    elif db_type == "azure_sql":
        creds = {"server": g("az_server"), "database": g("az_database"),
                 "user": g("az_user"), "password": g("az_password"),
                 "schema": g("az_schema") or "dbo",
                 "driver": g("az_driver") or "ODBC Driver 18 for SQL Server"}
    else:
        creds = {}
    if creds:
        creds.update({
            "log_export_enabled": "1" if form.get("log_export_enabled") else "0",
            "log_schema": g("log_schema") or DEFAULT_LOG_SCHEMA,
            "log_export_time": g("log_export_time") or DEFAULT_EXPORT_TIME,
        })
        selected_tables = _parse_selected_schema_tables(form.get("selected_schema_tables"))
        if selected_tables:
            creds["selected_schema_tables"] = selected_tables
            creds["selected_schemas"] = _selected_schemas_from_tables(selected_tables)
    return db_type, name, db_id, creds


def _preserve_existing_db_secret_values(db_id: int | None, creds: dict) -> dict:
    if not db_id:
        return creds
    existing = store.get_db_config(db_id)
    if existing:
        for k, v in creds.items():
            if not v:
                creds[k] = existing["credentials"].get(k, "")
    return creds


def _provision_log_store_background(db_id: int) -> None:
    raw = store.get_db_config(db_id)
    if not raw:
        return
    try:
        provision_external_log_store(raw)
    except Exception as e:
        log.warning("External log table provisioning failed for db_config_id=%s: %s", db_id, e)


@router.get("/databases", response_class=HTMLResponse)
async def databases_page(request: Request):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    dbs = store.list_db_configs()
    for d in dbs:
        creds = d["credentials"]
        d["creds_masked"] = {
            k: (store.mask(v) if k == "password" else v)
            for k, v in creds.items()
        }
        d["log_export_enabled"] = is_log_export_enabled(creds)
        d["log_schema"] = creds.get("log_schema") or DEFAULT_LOG_SCHEMA
        d["log_export_time"] = creds.get("log_export_time") or DEFAULT_EXPORT_TIME
        d["log_export_state"] = get_export_state(int(d["id"])) if d["log_export_enabled"] else None
        d["selected_schema_tables"] = _parse_selected_schema_tables(creds.get("selected_schema_tables"))
        d["selected_schema_count"] = len(d["selected_schema_tables"])
    return _resp(request, "databases.html", {
        "dbs": dbs,
        "saved": request.query_params.get("saved"),
        "error": request.query_params.get("error"),
    })

@router.post("/databases/save")
async def database_save(request: Request, bg: BackgroundTasks):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    form    = await request.form()
    db_type, name, db_id, creds = _db_credentials_from_form(form)

    if not db_type:
        return RedirectResponse("/admin/databases?error=Please+select+a+database+type",
                                status_code=303)
    if not name:
        return RedirectResponse("/admin/databases?error=Please+enter+a+friendly+name",
                                status_code=303)

    if db_type not in store.DB_REQUIRED_FIELDS:
        return RedirectResponse(f"/admin/databases?error=Unknown+type+{db_type}",
                                status_code=303)

    # Preserve existing encrypted values for blank fields when editing
    creds = _preserve_existing_db_secret_values(db_id, creds)

    try:
        saved_id = store.save_db_config(db_type, name, creds, db_id)
        if is_log_export_enabled(creds):
            bg.add_task(_provision_log_store_background, saved_id)
            saved_msg = "Database saved. Log table provisioning started."
        else:
            saved_msg = "Database saved successfully."
        return RedirectResponse(f"/admin/databases?saved={quote(saved_msg)}", status_code=303)
    except ValueError as e:
        return RedirectResponse(f"/admin/databases?error={quote(str(e))}", status_code=303)


@router.post("/databases/test")
async def database_test(request: Request):
    if not _is_auth(request):
        return JSONResponse({"status": "error", "message": "Not authenticated"}, status_code=401)

    form = await request.form()
    db_type, _name, db_id, creds = _db_credentials_from_form(form)
    if db_type not in store.DB_REQUIRED_FIELDS:
        return JSONResponse(
            {"status": "error", "message": "Please select a database type first."},
            status_code=400,
        )
    creds = _preserve_existing_db_secret_values(db_id, creds)

    missing = [field for field in store.DB_REQUIRED_FIELDS[db_type] if not creds.get(field)]
    if missing:
        return JSONResponse(
            {"status": "error", "message": "Missing required field(s): " + ", ".join(missing)},
            status_code=400,
        )

    try:
        from core.schema import test_connection
        loop = asyncio.get_running_loop()
        details = await asyncio.wait_for(
            loop.run_in_executor(None, test_connection, creds, db_type),
            # 25 s — comfortably above the 15 s ODBC connection timeout so
            # the driver can return a real error rather than us cancelling it.
            timeout=25,
        )
        return JSONResponse({
            "status": "ok",
            "message": "Connection successful.",
            "details": details,
        })
    except asyncio.TimeoutError:
        return JSONResponse({
            "status": "error",
            "message": _db_connection_error_message(
                db_type,
                "Connection test timed out (25 s). "
                "Check the server name, that the host is reachable from this VM, "
                "and that the firewall allows inbound connections from the VM's IP address.",
            ),
        })
    except Exception as e:
        log.warning("DB connection test failed (%s): %s", db_type, e)
        return JSONResponse({
            "status": "error",
            "message": _db_connection_error_message(db_type, e),
        })


@router.post("/databases/discover-schema")
async def database_discover_schema(request: Request):
    """Return a schema tree from the unsaved database form values."""
    if not _is_auth(request):
        return JSONResponse({"status": "error", "message": "Not authenticated"}, status_code=401)

    form = await request.form()
    db_type, _name, db_id, creds = _db_credentials_from_form(form)
    if db_type not in store.DB_REQUIRED_FIELDS:
        return JSONResponse(
            {"status": "error", "message": "Please select a database type first."},
            status_code=400,
        )
    creds = _preserve_existing_db_secret_values(db_id, creds)

    missing = [field for field in store.DB_REQUIRED_FIELDS[db_type] if not creds.get(field)]
    if missing:
        return JSONResponse(
            {"status": "error", "message": "Missing required field(s): " + ", ".join(missing)},
            status_code=400,
        )

    try:
        from core.schema_discovery import discover_schema_tree
        tree = await discover_schema_tree(db_type, creds, timeout_seconds=45)
        return JSONResponse({"status": "ok", "tree": tree})
    except TimeoutError:
        return JSONResponse({
            "status": "error",
            "message": _db_connection_error_message(db_type, "Schema discovery timed out."),
        })
    except Exception as e:
        log.warning("DB schema discovery failed (%s): %s", db_type, e)
        return JSONResponse({
            "status": "error",
            "message": _db_connection_error_message(db_type, e),
        })


@router.post("/databases/{db_id}/logs/provision")
async def database_logs_provision(request: Request, db_id: int):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    raw = store.get_db_config(db_id)
    if not raw:
        return RedirectResponse(
            f"/admin/databases?error={quote('Database connection not found')}",
            status_code=303,
        )
    try:
        loop = asyncio.get_running_loop()
        result = await asyncio.wait_for(
            loop.run_in_executor(None, provision_external_log_store, raw),
            timeout=90,
        )
        return RedirectResponse(
            f"/admin/databases?saved={quote('Log tables ready in ' + result['schema'])}",
            status_code=303,
        )
    except asyncio.TimeoutError:
        return RedirectResponse(
            f"/admin/databases?error={quote('Log table provisioning timed out')}",
            status_code=303,
        )
    except Exception as e:
        log.warning("External log table provisioning failed for db_config_id=%s: %s", db_id, e)
        return RedirectResponse(
            f"/admin/databases?error={quote('Log table provisioning failed: ' + str(e)[:160])}",
            status_code=303,
        )


@router.post("/databases/{db_id}/logs/sync")
async def database_logs_sync(request: Request, db_id: int):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    raw = store.get_db_config(db_id)
    if not raw:
        return RedirectResponse(
            f"/admin/databases?error={quote('Database connection not found')}",
            status_code=303,
        )
    try:
        loop = asyncio.get_running_loop()
        result = await asyncio.wait_for(
            loop.run_in_executor(None, sync_external_logs, raw),
            timeout=120,
        )
        msg = f"Synced {result['query_count']} query rows and {result['llm_count']} LLM rows to {result['schema']}"
        return RedirectResponse(f"/admin/databases?saved={quote(msg)}", status_code=303)
    except asyncio.TimeoutError:
        return RedirectResponse(
            f"/admin/databases?error={quote('Log sync timed out')}",
            status_code=303,
        )
    except Exception as e:
        log.warning("External log sync failed for db_config_id=%s: %s", db_id, e)
        return RedirectResponse(
            f"/admin/databases?error={quote('Log sync failed: ' + str(e)[:160])}",
            status_code=303,
        )


@router.post("/databases/delete")
async def database_delete(request: Request, db_id: int = Form(...)):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    store.delete_db_config(db_id)
    return RedirectResponse("/admin/databases", status_code=303)


# ── Clients ───────────────────────────────────────────────────────────────────

@router.get("/clients", response_class=HTMLResponse)
async def clients_page(request: Request):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    search  = request.query_params.get("q", "").strip()
    clients = store.list_clients(search or None)
    dbs     = store.list_db_configs()
    db_map  = {d["id"]: f"{d['name']} ({d['label']})" for d in dbs}
    for c in clients:
        c["db_name"] = db_map.get(c["db_config_id"], "Not assigned")
    return _resp(request, "clients.html", {
        "clients": clients, "search": search,
    })


@router.get("/clients/new", response_class=HTMLResponse)
async def client_new_page(request: Request):
    """Form to register a new client manually from the admin panel."""
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    dbs = store.list_db_configs()
    return _resp(request, "client_new.html", {
        "dbs":   dbs,
        "error": request.query_params.get("error"),
    })


@router.post("/clients/create")
async def client_create(
    request: Request,
    account_id:    str = Form(...),
    client_name:   str = Form(...),
    platform_type: str = Form(""),
    db_config_id:  str = Form(""),
    business_desc: str = Form(""),
    portal_only:   str = Form(""),
):
    """Create a client row (state = NEW) and redirect to the setup page."""
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)

    from urllib.parse import quote
    account_id    = account_id.strip()
    client_name   = client_name.strip()
    is_portal_only = bool(portal_only)

    if not account_id or not client_name:
        return RedirectResponse(
            f"/admin/clients/new?error={quote('Account ID and client name are required')}",
            status_code=303)

    if not is_portal_only and platform_type not in ("zoom", "teams", "slack"):
        return RedirectResponse(
            f"/admin/clients/new?error={quote('Select a platform or enable web-portal-only mode')}",
            status_code=303)

    if store.get_client(account_id):
        return RedirectResponse(
            f"/admin/clients/new?error={quote('A client with this account ID already exists')}",
            status_code=303)

    # portal-only clients have no chat platform. We store 'web' in the code
    # but must satisfy the existing DB CHECK constraint (zoom|teams|slack) on
    # older databases. Use 'zoom' as a neutral placeholder — platform_config_id
    # is NULL so platform_type is never used for portal-only clients anyway.
    effective_platform = "zoom" if is_portal_only else platform_type
    store.upsert_client(account_id, effective_platform)
    store.update_client_meta(
        account_id,
        client_name   = client_name,
        db_config_id  = int(db_config_id) if db_config_id else None,
        portal_only   = 1 if is_portal_only else 0,
        chat_ui_enabled = 1 if is_portal_only else None,
    )

    # Seed the business description into state_data so the Setup page pre-fills it
    if business_desc.strip():
        store.update_client_state(
            account_id, "NEW",
            {"business_desc": business_desc.strip()},
            business_desc.strip(),
        )

    log.info("Admin registered new client %s (%s, portal_only=%s)",
             account_id, client_name, is_portal_only)
    return RedirectResponse(
        f"/admin/clients/{account_id}/setup?saved={quote('Client registered — run schema discovery to continue')}",
        status_code=303)


@router.get("/clients/{account_id}", response_class=HTMLResponse)
async def client_detail(request: Request, account_id: str):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    client  = store.get_client(account_id)
    if not client:
        return RedirectResponse("/admin/clients", status_code=303)

    queries       = store.get_recent_queries(account_id, limit=50)
    # Fix #6 — filters on the LLM audit tab
    audit_component = (request.query_params.get("audit_component") or "").strip()
    audit_status    = (request.query_params.get("audit_status") or "").strip()
    llm_calls     = store.get_recent_llm_calls(
        account_id,
        limit=100,
        component=audit_component,
        status=audit_status,
    )
    stats         = store.get_query_stats(account_id)
    all_dbs       = store.list_db_configs()
    monthly_count = store.get_monthly_query_count(account_id)
    limit         = client.get("query_limit_monthly") or 500
    limit_pct     = min(round(monthly_count / limit * 100), 100)

    # Failed queries for error panel
    failed_queries = [q for q in queries if not q["success"]][:10]

    # Top questions frequency map
    from collections import Counter
    q_counter = Counter(
        q["question"] for q in queries if q.get("question") and q["success"]
    )
    top_questions = q_counter.most_common(5)

    # KB / schema file counts
    state_data       = __import__("json").loads(client.get("state_data") or "{}")
    kb_dir           = state_data.get("kb_dir", "")
    schema_dir       = state_data.get("schema_dir", "")
    kb_file_count    = len(list(Path(kb_dir).glob("*.md")))    if kb_dir    and Path(kb_dir).exists()    else 0
    schema_file_count= len(list(Path(schema_dir).glob("*.md")))if schema_dir and Path(schema_dir).exists() else 0
    semantic_pending_count = store.count_semantic_field_feedback(account_id)

    # DB name for display
    db_map   = {d["id"]: f"{d['name']} ({d['label']})" for d in all_dbs}
    db_name  = db_map.get(client.get("db_config_id"), "Not assigned")

    # System model for display
    system_model = store.get_system("default_llm_model", "claude-sonnet-4-6")

    return _resp(request, "client_detail.html", {
        "client":          client,
        "queries":         queries,
        "llm_calls":       llm_calls,
        "audit_component": audit_component,
        "audit_status":    audit_status,
        "stats":           stats,
        "all_dbs":         all_dbs,
        "query_models":    QUERY_MODELS,
        "saved":           request.query_params.get("saved"),
        "cost_rates":      store.LLM_COST_RATES,
        "monthly_count":   monthly_count,
        "limit_pct":       limit_pct,
        "failed_queries":  failed_queries,
        "top_questions":   top_questions,
        "kb_file_count":   kb_file_count,
        "schema_file_count": schema_file_count,
        "semantic_pending_count": semantic_pending_count,
        "db_name":         db_name,
        "system_model":    system_model,
    })


@router.post("/clients/{account_id}/update")
async def client_update(
    request: Request,
    account_id: str,
    client_name:         str = Form(""),
    db_config_id:        str = Form(""),
    llm_provider:        str = Form(""),
    llm_model:           str = Form(""),
    query_limit_monthly: str = Form(""),
    enable_llm_audit:    str = Form(""),
    portal_only:         str = Form(""),
):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    is_portal_only = 1 if portal_only else 0
    store.update_client_meta(
        account_id,
        client_name         = client_name.strip() or None,
        db_config_id        = int(db_config_id) if db_config_id else None,
        llm_provider        = llm_provider or None,
        llm_model           = llm_model or None,
        query_limit_monthly = int(query_limit_monthly) if query_limit_monthly else None,
        enable_llm_audit    = 1 if enable_llm_audit else 0,
        portal_only         = is_portal_only,
        # Portal-only clients always have the internal chat UI enabled
        chat_ui_enabled     = 1 if is_portal_only else None,
    )
    return RedirectResponse(f"/admin/clients/{account_id}?saved=1", status_code=303)


@router.post("/clients/{account_id}/reset")
async def client_reset(request: Request, account_id: str):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    import shutil
    shutil.rmtree(Path("clients") / account_id, ignore_errors=True)
    store.delete_client(account_id)
    log.info("Admin reset client %s", account_id)
    return RedirectResponse("/admin/clients", status_code=303)


# ── KB editor ─────────────────────────────────────────────────────────────────

@router.get("/clients/{account_id}/kb", response_class=HTMLResponse)
async def kb_list(request: Request, account_id: str):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    client = store.get_client(account_id)
    if not client:
        return RedirectResponse("/admin/clients", status_code=303)
    state_data = json.loads(client.get("state_data") or "{}")
    kb_dir     = state_data.get("kb_dir", "")
    schema_dir = state_data.get("schema_dir", "")

    kb_files     = sorted(Path(kb_dir).glob("*.md"))     if kb_dir     and Path(kb_dir).exists()     else []
    schema_files = sorted(Path(schema_dir).glob("*.md")) if schema_dir and Path(schema_dir).exists() else []
    feedback_status = (request.query_params.get("feedback_status") or "pending").strip().lower()
    if feedback_status not in {"pending", "approved", "rejected", "all"}:
        feedback_status = "pending"
    semantic_feedback = store.list_semantic_field_feedback(
        account_id,
        status=None if feedback_status == "all" else feedback_status,
        limit=250,
    )

    return _resp(request, "client_kb.html", {
        "client":       client,
        "kb_files":     [f.name for f in kb_files],
        "schema_files": [f.name for f in schema_files],
        "kb_dir":       kb_dir,
        "schema_dir":   schema_dir,
        "saved":        request.query_params.get("saved"),
        "file_view":    request.query_params.get("file"),
        "file_content": _read_kb_file(kb_dir, schema_dir,
                                      request.query_params.get("file", "")),
        "semantic_feedback": semantic_feedback,
        "semantic_feedback_status": feedback_status,
        "feedback_saved": request.query_params.get("feedback"),
        "feedback_msg":   request.query_params.get("feedback_msg", ""),
    })


@router.post("/clients/{account_id}/semantic-feedback/{feedback_id}/review")
async def semantic_feedback_review(
    request: Request,
    account_id: str,
    feedback_id: int,
    status: str = Form(...),
    admin_note: str = Form(""),
):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    if status not in {"approved", "rejected"}:
        raise HTTPException(status_code=400, detail="Invalid review status")

    # Fetch the feedback item before updating so we have all field values
    all_items = store.list_semantic_field_feedback(account_id, limit=500)
    item = next((i for i in all_items if i["id"] == feedback_id), None)
    if not item:
        raise HTTPException(status_code=404, detail="Feedback item not found")

    if status == "approved":
        # ── Step 1: patch the KB file and re-embed ────────────────────────────
        client     = store.get_client(account_id)
        state_data = json.loads(client.get("state_data") or "{}")
        kb_dir     = state_data.get("kb_dir", "")

        if not kb_dir:
            return RedirectResponse(
                f"/admin/clients/{account_id}/kb"
                f"?feedback=error&feedback_msg=KB+directory+not+configured"
                f"&feedback_status=pending#semantic-feedback",
                status_code=303,
            )

        from core.semantic_kb_patch import apply_approved_feedback
        success, msg = apply_approved_feedback(
            account_id=account_id,
            kb_dir=kb_dir,
            table_fqn=item["table_fqn"],
            table_name=item["table_name"],
            schema_name=item.get("schema_name", ""),
            column_name=item["column_name"],
            approved_meaning=item["suggested_meaning"],
            approved_use_case=item.get("suggested_use_case", ""),
            user_comment=item.get("user_comment", ""),
        )

        if not success:
            # KB patch failed — do NOT mark as approved, keep pending
            from urllib.parse import quote
            return RedirectResponse(
                f"/admin/clients/{account_id}/kb"
                f"?feedback=error&feedback_msg={quote(msg)}"
                f"&feedback_status=pending#semantic-feedback",
                status_code=303,
            )

        log.info("Semantic KB patch applied for %s / %s: %s",
                 account_id, item["column_name"], msg)

    # ── Step 2: update SQLite status ─────────────────────────────────────────
    ok = store.review_semantic_field_feedback(
        feedback_id,
        account_id,
        status=status,
        admin_note=admin_note,
    )
    if not ok:
        raise HTTPException(status_code=404, detail="Feedback item not found")

    return RedirectResponse(
        f"/admin/clients/{account_id}/kb"
        f"?feedback={status}&feedback_status=pending#semantic-feedback",
        status_code=303,
    )


@router.post("/clients/{account_id}/kb/save")
async def kb_save(
    request: Request,
    account_id: str,
    filename:    str = Form(...),
    content:     str = Form(...),
    file_type:   str = Form("kb"),
):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    client     = store.get_client(account_id)
    state_data = json.loads(client.get("state_data") or "{}")

    if file_type == "schema":
        target_dir = state_data.get("schema_dir", "")
    else:
        target_dir = state_data.get("kb_dir", "")

    if not target_dir:
        return RedirectResponse(f"/admin/clients/{account_id}/kb?saved=error",
                                status_code=303)

    filepath = Path(target_dir) / filename
    filepath.write_text(content, encoding="utf-8")

    # Re-embed only for KB files (schema MDs don't go into Qdrant)
    if file_type == "kb":
        try:
            from core.knowledge import re_embed_file
            re_embed_file(target_dir, account_id, filename)
        except Exception as e:
            log.warning("Re-embed failed for %s: %s", filename, e)

    log.info("Admin edited %s for client %s", filename, account_id)
    return RedirectResponse(
        f"/admin/clients/{account_id}/kb?saved=1&file={filename}",
        status_code=303
    )


def _read_kb_file(kb_dir: str, schema_dir: str, filename: str) -> str:
    if not filename:
        return ""
    for d in [kb_dir, schema_dir]:
        if d:
            p = Path(d) / filename
            if p.exists():
                return p.read_text(encoding="utf-8")
    return ""


# ── Billing export ────────────────────────────────────────────────────────────

@router.get("/clients/{account_id}/billing", response_class=HTMLResponse)
async def billing_page(request: Request, account_id: str):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    client    = store.get_client(account_id)
    month     = request.query_params.get("month", "")
    stats     = store.get_query_stats(account_id, month or None)
    breakdown = store.get_monthly_breakdown(account_id)
    return _resp(request, "billing.html", {
        "client": client, "stats": stats,
        "breakdown": breakdown, "month": month,
        "cost_rates": store.LLM_COST_RATES,
    })


@router.get("/clients/{account_id}/billing/export.csv")
async def billing_export(request: Request, account_id: str):
    if not _is_auth(request):
        raise HTTPException(status_code=401)

    client    = store.get_client(account_id) or {}
    breakdown = store.get_monthly_breakdown(account_id)
    stats     = store.get_query_stats(account_id)

    buf = io.StringIO()
    writer = csv.writer(buf)

    # Header block
    writer.writerow(["QueryBot — Usage Report"])
    writer.writerow(["Client", client.get("client_name", account_id)])
    writer.writerow(["Account ID", account_id])
    writer.writerow(["Report generated", __import__("datetime").datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")])
    writer.writerow([])

    # Summary
    writer.writerow(["Summary"])
    writer.writerow(["Total queries", stats.get("total", 0)])
    writer.writerow(["Successful", stats.get("succeeded", 0)])
    writer.writerow(["Total tokens in", stats.get("total_tokens_in", 0)])
    writer.writerow(["Total tokens out", stats.get("total_tokens_out", 0)])
    writer.writerow(["Total cost (USD)", f"${(stats.get('total_cost_usd') or 0):.4f}"])
    writer.writerow([])

    # Daily breakdown
    writer.writerow(["Date", "Queries", "Successful", "Tokens In", "Tokens Out", "Cost (USD)"])
    for row in breakdown:
        writer.writerow([
            row["date"], row["total_queries"], row["successful"],
            row["tokens_in"], row["tokens_out"],
            f"${(row['cost_usd'] or 0):.4f}",
        ])

    buf.seek(0)
    filename = f"querybot_usage_{account_id[:12]}.csv"
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


# ── Status API ────────────────────────────────────────────────────────────────

@router.get("/api/status")
async def api_status(request: Request):
    if not _is_auth(request):
        raise HTTPException(status_code=401)
    clients = store.list_clients()
    stats   = store.get_query_stats()
    return {
        "clients_total": len(clients),
        "clients_ready": sum(1 for c in clients if c["state"] == "READY"),
        "total_queries": stats.get("total", 0),
        "total_cost_usd": round(stats.get("total_cost_usd") or 0, 4),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Groups management
# ══════════════════════════════════════════════════════════════════════════════

@router.get("/clients/{account_id}/groups", response_class=HTMLResponse)
async def groups_page(request: Request, account_id: str):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    client     = store.get_client(account_id)
    if not client:
        return RedirectResponse("/admin/clients", status_code=303)
    groups     = store.list_groups(account_id)
    state_data = json.loads(client.get("state_data") or "{}")
    schema_dir = state_data.get("schema_dir", "")
    # Load all discovered table names for the assignment checkboxes
    all_tables = sorted(store.load_schema_tables(schema_dir)) if schema_dir else []
    # Attach current table list to each group
    for g in groups:
        g["tables"] = store.get_group_tables(g["id"])
    return _resp(request, "client_groups.html", {
        "client":     client,
        "groups":     groups,
        "all_tables": all_tables,
        "saved":      request.query_params.get("saved"),
        "error":      request.query_params.get("error"),
    })


@router.post("/clients/{account_id}/groups/create")
async def group_create(
    request:     Request,
    account_id:  str,
    name:        str = Form(...),
    description: str = Form(""),
):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    if not name.strip():
        return RedirectResponse(f"/admin/clients/{account_id}/groups?error=Name+required", status_code=303)
    store.create_group(account_id, name.strip(), description.strip())
    return RedirectResponse(f"/admin/clients/{account_id}/groups?saved=1", status_code=303)


@router.post("/clients/{account_id}/groups/{group_id}/tables")
async def group_save_tables(
    request:    Request,
    account_id: str,
    group_id:   int,
):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    form   = await request.form()
    tables = [v for k, v in form.multi_items() if k == "tables"]
    store.set_group_tables(group_id, account_id, tables)
    return RedirectResponse(f"/admin/clients/{account_id}/groups?saved=1", status_code=303)


@router.post("/clients/{account_id}/groups/{group_id}/delete")
async def group_delete(request: Request, account_id: str, group_id: int):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    store.delete_group(group_id)
    return RedirectResponse(f"/admin/clients/{account_id}/groups", status_code=303)


# ══════════════════════════════════════════════════════════════════════════════
# Users management
# ══════════════════════════════════════════════════════════════════════════════

@router.get("/clients/{account_id}/users", response_class=HTMLResponse)
async def users_page(request: Request, account_id: str):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    client = store.get_client(account_id)
    if not client:
        return RedirectResponse("/admin/clients", status_code=303)
    users  = store.list_users(account_id)
    groups = store.list_groups(account_id)
    return _resp(request, "client_users.html", {
        "client":    client,
        "users":     users,
        "groups":    groups,
        "saved":     request.query_params.get("saved"),
        "new_user":  request.query_params.get("new_user"),
        "temp_pw":   request.query_params.get("temp_pw"),
        "error":     request.query_params.get("error"),
    })


@router.post("/clients/{account_id}/users/create")
async def user_create(
    request:    Request,
    account_id: str,
    name:       str = Form(...),
    email:      str = Form(...),
    group_id:   str = Form(""),
    role:       str = Form("analyst"),
    password:   str = Form(""),
    confirm_password: str = Form(""),
):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    if not name.strip() or not email.strip():
        return RedirectResponse(
            f"/admin/clients/{account_id}/users?error=Name+and+email+required",
            status_code=303)

    # If admin supplied an explicit password, validate it matches and is strong enough
    explicit_pw = password.strip()
    if explicit_pw:
        if explicit_pw != confirm_password.strip():
            return RedirectResponse(
                f"/admin/clients/{account_id}/users?error=Passwords+do+not+match",
                status_code=303)
        if len(explicit_pw) < 8:
            return RedirectResponse(
                f"/admin/clients/{account_id}/users?error=Password+must+be+at+least+8+characters",
                status_code=303)

    try:
        gid  = int(group_id) if group_id else None
        # Pass the explicit password if provided; None triggers a temp-pw flow
        uid, plain_pw = store.create_user(
            account_id, name.strip(), email.strip(), gid, role,
            password=explicit_pw or None,
        )
        from urllib.parse import quote
        # is_temp: if no explicit password was provided a temp one was generated
        is_temp = "0" if explicit_pw else "1"
        return RedirectResponse(
            f"/admin/clients/{account_id}/users?saved=1&new_user={quote(name)}"
            f"&temp_pw={quote(plain_pw)}&is_temp={is_temp}",
            status_code=303)
    except Exception as e:
        from urllib.parse import quote
        return RedirectResponse(
            f"/admin/clients/{account_id}/users?error={quote(str(e))}",
            status_code=303)


@router.post("/clients/{account_id}/users/{user_id}/update")
async def user_update(
    request:    Request,
    account_id: str,
    user_id:    int,
    name:       str = Form(""),
    group_id:   str = Form(""),
    role:       str = Form(""),
    is_active:  str = Form(""),
):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    store.update_user(
        user_id,
        name     = name.strip() or None,
        group_id = int(group_id) if group_id else None,
        role     = role or None,
        is_active= int(is_active) if is_active in ("0","1") else None,
    )
    return RedirectResponse(f"/admin/clients/{account_id}/users?saved=1", status_code=303)


@router.post("/clients/{account_id}/users/{user_id}/reset-password")
async def user_reset_password(request: Request, account_id: str, user_id: int):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    temp_pw = store.reset_user_password(user_id)
    user    = store.get_user(user_id)
    from urllib.parse import quote
    return RedirectResponse(
        f"/admin/clients/{account_id}/users?saved=1"
        f"&new_user={user['name'] if user else ''}&temp_pw={quote(temp_pw)}",
        status_code=303)


@router.post("/clients/{account_id}/users/{user_id}/delete")
async def user_delete(request: Request, account_id: str, user_id: int):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    store.delete_user(user_id)
    return RedirectResponse(f"/admin/clients/{account_id}/users", status_code=303)


# ══════════════════════════════════════════════════════════════════════════════
# Metric registry — Step 3
# ══════════════════════════════════════════════════════════════════════════════

@router.get("/clients/{account_id}/metrics", response_class=HTMLResponse)
async def metrics_page(request: Request, account_id: str):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    client  = store.get_client(account_id)
    if not client:
        return RedirectResponse("/admin/clients", status_code=303)
    metrics = store.list_metrics(account_id)
    return _resp(request, "client_metrics.html", {
        "client":  client,
        "metrics": metrics,
        "saved":   request.query_params.get("saved"),
        "error":   request.query_params.get("error"),
    })


@router.post("/clients/{account_id}/metrics/create")
async def metric_create(
    request:      Request,
    account_id:   str,
    name:         str = Form(...),
    synonyms:     str = Form(""),
    sql_template: str = Form(...),
    description:  str = Form(""),
):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    if not name.strip() or not sql_template.strip():
        from urllib.parse import quote
        return RedirectResponse(
            f"/admin/clients/{account_id}/metrics?error={quote('Name and SQL are required')}",
            status_code=303)
    store.save_metric(account_id, {
        "name":         name.strip(),
        "synonyms":     synonyms.strip(),
        "sql_template": sql_template.strip(),
        "description":  description.strip(),
    })
    return RedirectResponse(f"/admin/clients/{account_id}/metrics?saved=1", status_code=303)


@router.post("/clients/{account_id}/metrics/{metric_id}/update")
async def metric_update(
    request:      Request,
    account_id:   str,
    metric_id:    int,
    name:         str = Form(...),
    synonyms:     str = Form(""),
    sql_template: str = Form(...),
    description:  str = Form(""),
    is_active:    str = Form("1"),
):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    store.update_metric(metric_id, {
        "name":         name.strip(),
        "synonyms":     synonyms.strip(),
        "sql_template": sql_template.strip(),
        "description":  description.strip(),
        "is_active":    int(is_active),
    })
    return RedirectResponse(f"/admin/clients/{account_id}/metrics?saved=1", status_code=303)


@router.post("/clients/{account_id}/metrics/{metric_id}/delete")
async def metric_delete(request: Request, account_id: str, metric_id: int):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    store.delete_metric(metric_id)
    return RedirectResponse(f"/admin/clients/{account_id}/metrics", status_code=303)


# ══════════════════════════════════════════════════════════════════════════════
# Business glossary (semantic layer) — CRUD + auto-populate
# ══════════════════════════════════════════════════════════════════════════════

@router.get("/clients/{account_id}/glossary", response_class=HTMLResponse)
async def glossary_page(request: Request, account_id: str):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    client = store.get_client(account_id)
    if not client:
        return RedirectResponse("/admin/clients", status_code=303)
    terms = store.list_terms(account_id, active_only=False)
    # Parse clarification_options JSON for each term so template can render
    import json as _json
    for t in terms:
        opts_raw = t.get("clarification_options") or ""
        if opts_raw:
            try:
                t["clarification_options_parsed"] = _json.loads(opts_raw)
            except Exception:
                t["clarification_options_parsed"] = []
        else:
            t["clarification_options_parsed"] = []
    stats = store.glossary_stats(account_id)
    return _resp(request, "client_glossary.html", {
        "client": client,
        "terms":  terms,
        "stats":  stats,
        "saved":  request.query_params.get("saved"),
        "error":  request.query_params.get("error"),
    })


@router.post("/clients/{account_id}/glossary/create")
async def glossary_create(
    request:              Request,
    account_id:           str,
    term:                 str = Form(...),
    kind:                 str = Form("metric"),
    canonical_expression: str = Form(""),
    tables_involved:      str = Form(""),
    aliases:              str = Form(""),
    definition:           str = Form(""),
    requires_clarification: str = Form("0"),
    clarification_options_json: str = Form(""),
):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    from urllib.parse import quote
    if not term.strip():
        return RedirectResponse(
            f"/admin/clients/{account_id}/glossary?error={quote('Term is required')}",
            status_code=303)
    # Parse optional JSON-formatted clarification options
    import json as _json
    opts = None
    if clarification_options_json.strip():
        try:
            opts = _json.loads(clarification_options_json)
            if not isinstance(opts, list):
                opts = None
        except Exception:
            return RedirectResponse(
                f"/admin/clients/{account_id}/glossary?error={quote('Clarification options must be valid JSON array')}",
                status_code=303)
    try:
        store.save_term(
            account_id=account_id,
            term=term.strip(),
            kind=kind.strip() or "metric",
            canonical_expression=canonical_expression.strip(),
            tables_involved=tables_involved.strip(),
            aliases=aliases.strip(),
            definition=definition.strip(),
            requires_clarification=(requires_clarification == "1"),
            clarification_options=opts,
            source="manual",
        )
    except Exception as e:
        log.error("glossary_create failed: %s", e)
        return RedirectResponse(
            f"/admin/clients/{account_id}/glossary?error={quote(str(e)[:100])}",
            status_code=303)
    return RedirectResponse(
        f"/admin/clients/{account_id}/glossary?saved=1", status_code=303)


@router.post("/clients/{account_id}/glossary/{term_id}/update")
async def glossary_update(
    request:              Request,
    account_id:           str,
    term_id:              int,
    term:                 str = Form(...),
    kind:                 str = Form("metric"),
    canonical_expression: str = Form(""),
    tables_involved:      str = Form(""),
    aliases:              str = Form(""),
    definition:           str = Form(""),
    requires_clarification: str = Form("0"),
    clarification_options_json: str = Form(""),
    is_active:            str = Form("1"),
):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    from urllib.parse import quote
    import json as _json
    opts = None
    if clarification_options_json.strip():
        try:
            opts = _json.loads(clarification_options_json)
            if not isinstance(opts, list):
                opts = None
        except Exception:
            return RedirectResponse(
                f"/admin/clients/{account_id}/glossary?error={quote('Clarification options must be valid JSON array')}",
                status_code=303)
    # Mark as manual when the admin edits — otherwise a KB rebuild would overwrite
    store.save_term(
        account_id=account_id,
        term=term.strip(),
        kind=kind.strip() or "metric",
        canonical_expression=canonical_expression.strip(),
        tables_involved=tables_involved.strip(),
        aliases=aliases.strip(),
        definition=definition.strip(),
        requires_clarification=(requires_clarification == "1"),
        clarification_options=opts,
        source="manual",
        term_id=term_id,
    )
    store.set_term_active(term_id, account_id, is_active == "1")
    return RedirectResponse(
        f"/admin/clients/{account_id}/glossary?saved=1", status_code=303)


@router.post("/clients/{account_id}/glossary/{term_id}/delete")
async def glossary_delete(request: Request, account_id: str, term_id: int):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    store.delete_term(term_id, account_id)
    return RedirectResponse(
        f"/admin/clients/{account_id}/glossary", status_code=303)


@router.post("/clients/{account_id}/glossary/auto-populate")
async def glossary_auto_populate(request: Request, account_id: str):
    """Re-run term extraction from Stage 1 KB markdown files.
    
    Does NOT overwrite manually-edited entries (source='manual').
    Only refreshes source='kb_extracted' rows.
    """
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    from urllib.parse import quote
    client = store.get_client(account_id)
    if not client:
        return RedirectResponse("/admin/clients", status_code=303)
    state_data = json.loads(client.get("state_data") or "{}")
    kb_dir = state_data.get("kb_dir", "")
    if not kb_dir:
        return RedirectResponse(
            f"/admin/clients/{account_id}/glossary?error={quote('KB has not been built for this client yet')}",
            status_code=303)
    try:
        count = store.extract_terms_from_kb(account_id, kb_dir)
        msg = f"Auto-populated {count} terms from the Knowledge Base"
        return RedirectResponse(
            f"/admin/clients/{account_id}/glossary?saved={quote(msg)}",
            status_code=303)
    except Exception as e:
        log.error("glossary auto-populate failed: %s", e)
        return RedirectResponse(
            f"/admin/clients/{account_id}/glossary?error={quote(str(e)[:100])}",
            status_code=303)


@router.post("/clients/{account_id}/metrics/harvest")
async def metrics_harvest(request: Request, account_id: str):
    """Step 4 — Trigger manual query log harvest from admin panel."""
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    client     = store.get_client(account_id)
    state_data = json.loads(client.get("state_data") or "{}")
    chroma_dir = state_data.get("chroma_dir", "")
    if chroma_dir:
        from core.examples import harvest_and_embed
        added = harvest_and_embed(account_id, chroma_dir)
        from urllib.parse import quote
        return RedirectResponse(
            f"/admin/clients/{account_id}/metrics?saved=1",
            status_code=303)
    return RedirectResponse(f"/admin/clients/{account_id}/metrics", status_code=303)


# ══════════════════════════════════════════════════════════════════════════════
# Internal chat UI toggle — per client
# ══════════════════════════════════════════════════════════════════════════════

@router.post("/clients/{account_id}/toggle-chat-ui")
async def toggle_chat_ui(request: Request, account_id: str):
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    client  = store.get_client(account_id) or {}
    current = client.get("chat_ui_enabled", 0)
    store.update_client_meta(account_id, chat_ui_enabled=0 if current else 1)
    return RedirectResponse(f"/admin/clients/{account_id}?saved=1", status_code=303)


# ══════════════════════════════════════════════════════════════════════════════
# Admin KB generation — schema discovery + KB build from browser
# ══════════════════════════════════════════════════════════════════════════════

@router.get("/clients/{account_id}/setup", response_class=HTMLResponse)
async def client_setup_page(request: Request, account_id: str):
    """Schema discovery + KB generation admin page."""
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    client = store.get_client(account_id)
    if not client:
        return RedirectResponse("/admin/clients", status_code=303)

    state_data   = json.loads(client.get("state_data") or "{}")
    schema_dir   = state_data.get("schema_dir", "")
    kb_dir       = state_data.get("kb_dir", "")
    state        = client.get("state", "NEW")
    db_cfg       = None
    kb_tables    = _parse_selected_schema_tables(state_data.get("kb_tables"))
    kb_table_source = "client" if kb_tables else "database"

    raw_db = store.list_db_configs()
    db_map = {d["id"]: d for d in raw_db}
    if client.get("db_config_id"):
        raw = db_map.get(client["db_config_id"])
        if raw:
            default_tables = _parse_selected_schema_tables(raw["credentials"].get("selected_schema_tables"))
            if not kb_tables:
                kb_tables = default_tables
            db_cfg = {
                "db_type": raw["db_type"],
                "name": raw["name"],
                "default_table_count": len(default_tables),
            }

    # Count files
    from pathlib import Path as _Path
    schema_files = sorted(_Path(schema_dir).glob("*.md")) if schema_dir and _Path(schema_dir).exists() else []
    kb_files     = sorted(_Path(kb_dir).glob("*.md"))     if kb_dir     and _Path(kb_dir).exists()     else []

    # Business description stored in state
    biz_desc = state_data.get("business_desc", client.get("business_desc", ""))

    # Build schema breakdown from selected tables so admin can see which
    # schemas are included in the KB scope before running discovery/build.
    schema_breakdown: dict[str, int] = {}
    for fqn in (kb_tables or []):
        parts = fqn.split(".")
        if len(parts) >= 2:
            schema_name = parts[-2].upper()
            schema_breakdown[schema_name] = schema_breakdown.get(schema_name, 0) + 1

    return _resp(request, "client_setup.html", {
        "client":           client,
        "state":            state,
        "db_cfg":           db_cfg,
        "schema_files":     schema_files,
        "kb_files":         kb_files,
        "kb_tables":        kb_tables,
        "kb_table_count":   len(kb_tables),
        "kb_table_source":  kb_table_source if kb_tables else "none",
        "schema_breakdown": schema_breakdown,   # {schema_name: table_count}
        "biz_desc":         biz_desc,
        "saved":            request.query_params.get("saved"),
        "error":            request.query_params.get("error"),
    })


@router.get("/clients/{account_id}/schema-tree")
async def admin_schema_tree(request: Request, account_id: str, refresh: str = "0"):
    """
    Return the full database → schema → {tables, views} catalogue for a
    client's connected database as JSON.  Used by the admin panel to populate
    the schema-browser UI without a page reload.

    Query params:
      refresh=1   bypass the 24-hour in-memory cache and re-query the DB

    Response shapes:
      200  { "status": "ok",      "tree": { ... } }
      202  { "status": "cached",  "tree": { ... } }   (served from cache)
      400  { "status": "error",   "message": "..." }
    """
    if not _is_auth(request):
        raise HTTPException(status_code=401, detail="Not authenticated")

    client = store.get_client(account_id)
    if not client:
        return JSONResponse({"status": "error", "message": "Client not found"}, status_code=404)

    db_cfg_id = client.get("db_config_id")
    if not db_cfg_id:
        return JSONResponse(
            {"status": "error", "message": "No database assigned to this client — set one in Settings first"},
            status_code=400,
        )

    raw = get_db_config(db_cfg_id)
    if not raw:
        return JSONResponse({"status": "error", "message": "DB config not found"}, status_code=400)

    from core.schema_discovery import discover_schema_tree, get_cached_tree, set_cached_tree

    # Serve from cache unless caller explicitly requests a refresh
    force_refresh = (refresh == "1")
    if not force_refresh:
        cached = get_cached_tree(db_cfg_id)
        if cached is not None:
            return JSONResponse({"status": "cached", "tree": cached})

    creds   = raw["credentials"]
    db_type = raw["db_type"]

    try:
        tree = await discover_schema_tree(db_type, creds, timeout_seconds=45)
    except TimeoutError as e:
        return JSONResponse({"status": "error", "message": _db_connection_error_message(db_type, e)})
    except Exception as e:
        log.error("Schema tree discovery failed for %s: %s", account_id, e)
        return JSONResponse(
            {"status": "error", "message": _db_connection_error_message(db_type, e)},
        )

    set_cached_tree(db_cfg_id, tree)

    # Count totals for the log
    total = sum(
        len(objs["tables"]) + len(objs["views"])
        for db in tree.values()
        for objs in db.values()
    )
    log.info("Schema tree: %s → %d databases, %d total objects", account_id, len(tree), total)
    return JSONResponse({"status": "ok", "tree": tree})


@router.post("/clients/{account_id}/kb-tables")
async def admin_save_kb_tables(
    request: Request,
    account_id: str,
):
    """
    Save the admin's table selection for KB generation.
    Body: JSON  { "tables": ["TABLE_A", "TABLE_B", ...] }
    Tables are stored as uppercase refs, preferably DB.SCHEMA.TABLE, in
    state_data.kb_tables.
    Returns JSON { "status": "ok", "count": N }
    """
    if not _is_auth(request):
        raise HTTPException(status_code=401, detail="Not authenticated")

    client = store.get_client(account_id)
    if not client:
        return JSONResponse({"status": "error", "message": "Client not found"}, status_code=404)

    try:
        body = await request.json()
        tables = _parse_selected_schema_tables(body.get("tables") or [])
    except Exception:
        return JSONResponse({"status": "error", "message": "Invalid JSON body"}, status_code=400)

    if not tables:
        return JSONResponse({"status": "error", "message": "No tables provided"}, status_code=400)

    # Merge into existing state_data — don't overwrite schema_dir / kb_dir etc.
    state_data = json.loads(client.get("state_data") or "{}")
    state_data["kb_tables"] = tables
    store.update_client_state(
        account_id,
        client.get("state") or "PENDING",
        state_data,
    )

    log.info("KB tables saved for %s: %d tables — %s",
             account_id, len(tables), ", ".join(tables[:8]) + ("…" if len(tables) > 8 else ""))
    return JSONResponse({"status": "ok", "count": len(tables), "tables": tables})


@router.get("/clients/{account_id}/kb-tables")
async def admin_get_kb_tables(request: Request, account_id: str):
    """Return the currently saved KB table selection for a client."""
    if not _is_auth(request):
        raise HTTPException(status_code=401, detail="Not authenticated")
    client = store.get_client(account_id)
    if not client:
        return JSONResponse({"status": "error", "message": "Client not found"}, status_code=404)
    state_data = json.loads(client.get("state_data") or "{}")
    tables = _parse_selected_schema_tables(state_data.get("kb_tables"))
    source = "client" if tables else "none"
    if not tables and client.get("db_config_id"):
        raw = get_db_config(client["db_config_id"])
        if raw:
            tables = _parse_selected_schema_tables(raw["credentials"].get("selected_schema_tables"))
            source = "database" if tables else "none"
    return JSONResponse({"status": "ok", "tables": tables, "count": len(tables), "source": source})


@router.post("/clients/{account_id}/setup/discover")
async def admin_discover_schema(
    request: Request,
    account_id: str,
    bg: BackgroundTasks,
):
    """Trigger schema discovery from admin panel."""
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    client = store.get_client(account_id)
    if not client:
        return RedirectResponse("/admin/clients", status_code=303)

    db_cfg_id = client.get("db_config_id")
    if not db_cfg_id:
        from urllib.parse import quote
        return RedirectResponse(
            f"/admin/clients/{account_id}/setup?error={quote('No database assigned — go to Settings first')}",
            status_code=303)

    raw = get_db_config(db_cfg_id)
    if not raw:
        return RedirectResponse(
            f"/admin/clients/{account_id}/setup?error=DB+config+not+found",
            status_code=303)

    creds   = raw["credentials"]   # already decrypted by get_db_config()
    db_type = raw["db_type"]
    schema_dir = str(Path("clients") / account_id / "schema")

    # Read the admin's table selection — None means "all tables" (legacy fallback)
    state_data_existing = json.loads(client.get("state_data") or "{}")
    db_default_tables   = _parse_selected_schema_tables(creds.get("selected_schema_tables"))
    kb_tables_selected  = (
        _parse_selected_schema_tables(state_data_existing.get("kb_tables"))
        or db_default_tables
        or None
    )
    allowed_set         = set(kb_tables_selected) if kb_tables_selected else None

    async def _do_discover():
        try:
            from core.schema import discover_and_write
            from main import save_state
            # Clean the schema dir so tables removed from the source DB don't
            # linger on disk from a previous discovery run.
            sp = Path(schema_dir)
            if sp.exists():
                for f in sp.iterdir():
                    if f.is_file():
                        try:
                            f.unlink()
                        except Exception:
                            pass
            count = discover_and_write(creds, db_type, schema_dir, allowed_tables=allowed_set)
            next_state = dict(state_data_existing)
            next_state["schema_dir"] = schema_dir
            if kb_tables_selected:
                next_state.setdefault("kb_tables", kb_tables_selected)
            save_state(account_id, "SCHEMA_READY", next_state)
            if allowed_set:
                log.info("Admin schema discovery: %d/%d selected tables written for %s",
                         count, len(allowed_set), account_id)
            else:
                log.info("Admin schema discovery: %d tables for %s (all tables)", count, account_id)
        except Exception as e:
            log.error("Admin schema discovery failed for %s: %s", account_id, e)

    bg.add_task(_do_discover)
    from urllib.parse import quote
    return RedirectResponse(
        f"/admin/clients/{account_id}/setup?saved={quote('Schema discovery started — refresh in 60 seconds')}",
        status_code=303)


@router.post("/clients/{account_id}/setup/build-kb")
async def admin_build_kb(
    request: Request,
    account_id: str,
    bg: BackgroundTasks,
    business_desc: str = Form(...),
):
    """Build Knowledge Base from admin panel with a business description."""
    if not _is_auth(request):
        return RedirectResponse("/admin/login", status_code=303)
    client = store.get_client(account_id)
    if not client:
        return RedirectResponse("/admin/clients", status_code=303)
    from urllib.parse import quote

    if not business_desc.strip():
        return RedirectResponse(
            f"/admin/clients/{account_id}/setup?error={quote('Business description is required')}",
            status_code=303)

    state_data = json.loads(client.get("state_data") or "{}")
    schema_dir = state_data.get("schema_dir", "")

    if not schema_dir or not Path(schema_dir).exists():
        return RedirectResponse(
            f"/admin/clients/{account_id}/setup?error={quote('Run schema discovery first')}",
            status_code=303)

    db_cfg_id = client.get("db_config_id")
    raw       = get_db_config(db_cfg_id) if db_cfg_id else None
    if not raw:
        return RedirectResponse(
            f"/admin/clients/{account_id}/setup?error={quote('No database assigned')}",
            status_code=303)

    creds   = raw["credentials"]   # already decrypted by get_db_config()
    db_type = raw["db_type"]
    kb_dir  = str(Path("clients") / account_id / "kb")
    # chroma_dir is kept in state_data for backward-compat reads but Qdrant
    # uses account_id as the tenant key — no filesystem path needed.
    chroma_dir = account_id

    async def _do_build():
        try:
            from main import save_state, _run_example_validation, _run_log_harvest
            from core.knowledge import build_kb
            from core.llm import resolve_provider

            # ── Full replacement: wipe previous KB files and any stored
            # validated examples so stale tables / queries do not linger.
            kp = Path(kb_dir)
            if kp.exists():
                for f in kp.iterdir():
                    if f.is_file():
                        try:
                            f.unlink()
                        except Exception:
                            pass

            # Clear validated_examples rows for this account. The ChromaDB
            # validated_examples collection will be re-upserted by
            # _run_example_validation below. The kb_store collection is
            # dropped & recreated by core.knowledge._embed_kb_files.
            try:
                with _get_db() as _conn:
                    _conn.execute(
                        "DELETE FROM validated_examples WHERE account_id=?",
                        (account_id,))
            except Exception as _e:
                log.warning("Could not clear validated_examples for %s: %s",
                            account_id, _e)

            building_state = dict(state_data)
            building_state.update({
                "schema_dir": schema_dir,
                "kb_dir": kb_dir,
                "chroma_dir": chroma_dir,
                "business_desc": business_desc,
            })
            save_state(account_id, "KB_BUILDING", building_state)

            provider, model, api_key, az_kw = resolve_provider(client, purpose="kb")
            with llm_audit_scope(
                account_id=account_id,
                question=f"KB build for {client.get('client_name') or account_id}",
                enabled=bool(client.get("enable_llm_audit")),
                request_id=make_llm_audit_request_id(),
                component="kb_build",
            ):
                count = await build_kb(
                    schema_dir=schema_dir, kb_dir=kb_dir, chroma_dir=chroma_dir,
                    business_desc=business_desc, provider=provider, model=model,
                    api_key=api_key, extra_kwargs=az_kw,
                )
            ready_state = dict(building_state)
            ready_state.update({
                "schema_dir": schema_dir,
                "kb_dir": kb_dir,
                "chroma_dir": chroma_dir,
                "business_desc": business_desc,
            })
            save_state(account_id, "READY", ready_state, business_desc)

            # Auto-extract business terms from Stage 1 KB docs into the
            # semantic glossary. Safe to re-run — manual entries are never
            # overwritten, only 'kb_extracted' entries refresh.
            try:
                import store as _store
                term_count = _store.extract_terms_from_kb(account_id, kb_dir)
                log.info("Glossary auto-populated: %d terms for %s",
                         term_count, account_id)
            except Exception as _e:
                log.warning("Glossary auto-populate failed for %s: %s",
                            account_id, _e)

            # Build suggestion cache so portal has questions from day 1
            try:
                from core.suggestions import build_suggestion_cache as _bsc
                _bsc(kb_dir)
            except Exception as _e:
                log.debug("Suggestion cache (admin): %s", _e)

            # Step 2: Validate examples + Step 4: Harvest
            db_for_val = {"credentials": creds, "db_type": db_type, "id": db_cfg_id}
            await _run_example_validation(account_id, kb_dir, chroma_dir, db_for_val)
            await _run_log_harvest(account_id, chroma_dir)

            log.info("Admin KB build complete: %d tables for %s", count, account_id)
        except Exception as e:
            log.error("Admin KB build failed for %s: %s", account_id, e)
            failed_state = dict(state_data)
            failed_state["schema_dir"] = schema_dir
            save_state(account_id, "SCHEMA_READY", failed_state)

    bg.add_task(_do_build)
    return RedirectResponse(
        f"/admin/clients/{account_id}/setup?saved={quote('KB generation started — takes 5-10 minutes. Refresh to check status.')}",
        status_code=303)

"""
api/main.py — FastAPI application: webhook receiver + read endpoints.

Webhook idempotency:
  generic gateway can redeliver the same webhook. The UNIQUE constraint on
  payment_events.event_id catches duplicates at the DB layer.
  db.insert_payment_event() returns None for a duplicate; the endpoint
  returns 200 immediately without reprocessing.

Concurrency note (documented limitation):
  The webhook receiver and the batch runner both write through the same
  pipeline. For this buildathon demo they are designed to run sequentially
  — do not fire live webhooks while a batch run is in progress. This is a
  known limitation, not a bug, and is documented in the README.
"""

import hashlib
import hmac
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv

from api.console import router as console_router
from recova import db
from recova.pipeline import process_failed_payment
from recova.rag import search_policy

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


def _json_or_value(value):
    if value is None:
        return None
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return value

WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET", "")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise DB on startup."""
    db.init_db()
    logger.info("[main] ReCova API started")
    yield
    logger.info("[main] ReCova API shutting down")


app = FastAPI(
    title="ReCova — AI Revenue Recovery Agent",
    description="Detects, classifies, and recovers failed generic gateway subscription payments.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

WEB = Path(__file__).parent.parent / "web"
app.include_router(console_router)
app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.get("/", include_in_schema=False)
async def console():
    """The web console."""
    return FileResponse(WEB / "index.html")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _verify_webhook_signature(body: bytes, signature: str, secret: str) -> bool:
    """
    Verify generic gateway webhook signature.
    HMAC-SHA256 of the raw request body using the webhook secret.
    """
    if not secret:
        logger.warning("[webhook] WEBHOOK_SECRET not set — skipping signature check")
        return True  # allow in dev mode
    expected = hmac.new(
        key=secret.encode("utf-8"),
        msg=body,
        digestmod=hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(expected, signature)


def _extract_event_data(event_type: str, payload: dict, raw_body: str) -> dict:
    """Extract structured fields from a generic gateway webhook payload."""
    payment = payload.get("payment", {}).get("entity", {})
    subscription = payload.get("subscription", {}).get("entity", {})

    error = payment.get("error_code") and {
        "code": payment.get("error_code"),
        "description": payment.get("error_description"),
        "reason": payment.get("error_reason"),
        "source": payment.get("error_source"),
        "step": payment.get("error_step"),
    }

    return {
        "event_id": payload.get("id") or f"evt_{payment.get('id', 'unknown')}",
        "payment_id": payment.get("id"),
        "subscription_id": (
            payment.get("subscription_id")
            or subscription.get("id")
        ),
        "customer_id": payment.get("customer_id"),
        "amount": payment.get("amount"),
        "currency": payment.get("currency", "INR"),
        "status": "failed" if event_type == "payment.failed" else "captured",
        "error_code": (error or {}).get("code"),
        "error_description": (error or {}).get("description"),
        "error_reason": (error or {}).get("reason"),
        "error_source": (error or {}).get("source"),
        "error_step": (error or {}).get("step"),
        "raw_payload": raw_body,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health", tags=["ops"])
async def health():
    """Liveness check."""
    return {"status": "ok", "service": "recova"}


@app.post("/webhook", tags=["webhook"])
async def receive_webhook(request: Request):
    """
    generic gateway webhook receiver.

    Handles:
      - payment.failed   → classify → decide → execute recovery action
      - payment.captured → record only (for comparison/metrics)

    Returns 200 immediately in all cases (generic gateway will retry on non-2xx).
    """
    body = await request.body()
    signature = request.headers.get("X-Webhook-Signature", "")

    if not _verify_webhook_signature(body, signature, WEBHOOK_SECRET):
        logger.warning("[webhook] Invalid signature — rejected")
        raise HTTPException(status_code=400, detail="Invalid webhook signature")

    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    event_type: str = data.get("event", "")
    payload: dict = data.get("payload", {})

    if event_type not in ("payment.failed", "payment.captured"):
        logger.debug("[webhook] Ignored event type: %s", event_type)
        return Response(status_code=200)

    event_data = _extract_event_data(event_type, payload, body.decode("utf-8"))
    if not event_data.get("subscription_id"):
        raise HTTPException(status_code=422, detail="subscription_id is required")

    # Insert — returns None if this is a duplicate delivery
    event_id = db.insert_payment_event(event_data)
    if event_id is None:
        logger.info(
            "[webhook] Duplicate event %s — skipped",
            event_data["event_id"],
        )
        return {"status": "duplicate", "skipped": True}

    logger.info(
        "[webhook] Stored event %s (type=%s payment=%s)",
        event_data["event_id"], event_type, event_data["payment_id"],
    )

    # Process failed payments through the full pipeline
    if event_type == "payment.failed":
        result = process_failed_payment(event_id)
        if result.error:
            # Pipeline error is logged but we still return 200 so generic gateway doesn't retry
            logger.error("[webhook] Pipeline error for event %d: %s", event_id, result.error)
        return {
            "status": "processed",
            "event_id": event_id,
            "classification_id": result.classification_id,
            "decision_id": result.decision_id,
            "action_log_id": result.action_log_id,
            "pipeline_error": result.error,
        }

    # If a payment is captured, automatically resolve any pending recovery on that subscription/payment
    if event_type == "payment.captured":
        recovered_action_id = db.record_recovery(
            subscription_id=event_data.get("subscription_id"),
            payment_id=event_data.get("payment_id"),
            detail=f"Recovered via payment.captured ({event_data.get('payment_id')})",
        )
        return {
            "status": "recorded",
            "event_id": event_id,
            "recovered_action_id": recovered_action_id,
        }

    return {"status": "recorded", "event_id": event_id}


@app.get("/events", tags=["data"])
async def get_events(limit: int = 50):
    """
    Return the last N events with their full pipeline chain.
    Used by the Streamlit dashboard for its live feed.
    """
    rows = db.get_full_pipeline_view(limit=limit)
    return [dict(r) for r in rows]


@app.get("/metrics", tags=["data"])
async def get_metrics():
    """Return aggregate recovery metrics. Used by the dashboard KPI tiles."""
    return db.get_summary_metrics()


@app.post("/simulate", tags=["simulation"])
async def simulate_event(payload: dict):
    """
    Simulate a payment failure event programmatically and run it through the pipeline.
    """
    import uuid
    payment_id = payload.get("payment_id") or f"pay_sim_{uuid.uuid4().hex[:14]}"
    event_id = payload.get("event_id") or f"evt_sim_{uuid.uuid4().hex[:14]}"
    event_data = {
        "event_id": event_id,
        "payment_id": payment_id,
        "subscription_id": payload.get("subscription_id") or f"sub_sim_{uuid.uuid4().hex[:8]}",
        "customer_id": payload.get("customer_id") or "cust_sim_user",
        "amount": int(payload.get("amount", 99900)),
        "currency": payload.get("currency", "INR"),
        "status": "failed",
        "error_code": payload.get("error_code", "insufficient_funds"),
        "error_description": payload.get("error_description", "Payment failed simulation"),
        "error_reason": payload.get("error_reason", payload.get("error_code", "insufficient_funds")),
        "error_source": payload.get("error_source", "bank"),
        "error_step": payload.get("error_step", "payment_authorization"),
        "raw_payload": json.dumps(payload),
    }
    event_id = db.insert_payment_event(event_data)
    if event_id is None:
        raise HTTPException(status_code=400, detail="Event ID already exists")

    result = process_failed_payment(event_id)
    cls_row = db.get_classification(result.classification_id) if result.classification_id else None
    dec_row = db.get_decision(result.decision_id) if result.decision_id else None

    return {
        "status": "processed",
        "event_id": event_id,
        "payment_id": payment_id,
        "classification": dict(cls_row) if cls_row else None,
        "decision": dict(dec_row) if dec_row else None,
        "action_log_id": result.action_log_id,
        "pipeline_error": result.error,
    }


@app.post("/recover", tags=["recovery"])
async def recover_payment(payload: dict):
    """
    Mark an active recovery intervention as recovered (e.g. customer completed payment link).
    """
    event_id = payload.get("event_id")
    subscription_id = payload.get("subscription_id")
    payment_id = payload.get("payment_id")
    note = payload.get("note", "Recovered via payment link / customer settlement")

    action_id = db.record_recovery(
        subscription_id=subscription_id,
        payment_id=payment_id,
        event_id=event_id,
        detail=note,
    )
    if action_id is None:
        raise HTTPException(status_code=404, detail="No matching pending recovery action found")

    return {
        "status": "recovered",
        "action_log_id": action_id,
        "detail": note,
    }


@app.get("/rules", tags=["rules"])
async def get_rules():
    """Return all deterministic decision rules and their execution statistics."""
    return db.get_rules_summary()


@app.get("/policy/search", tags=["policy"])
async def policy_search(q: str = Query(min_length=1), k: int = Query(default=5, ge=1, le=20)):
    """Search the locally built clause-level synthetic policy index."""
    try:
        return search_policy(q, k)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="Policy index is not built; run make index") from exc


@app.get("/decisions/{decision_id}/trace", tags=["data"])
async def decision_trace(decision_id: int):
    """Return the persisted decision, agent, LLM, guard, and citation audit."""
    with db.get_connection() as conn:
        decision = conn.execute("SELECT * FROM decisions WHERE id = ?", (decision_id,)).fetchone()
        if decision is None:
            raise HTTPException(status_code=404, detail="Decision not found")
        row = dict(decision)
        classification = conn.execute(
            "SELECT payment_event_id FROM classifications WHERE id = ?", (row["classification_id"],)
        ).fetchone()
        event_id = classification["payment_event_id"] if classification else None
        trace = conn.execute(
            "SELECT step, tool, args_json, result_json, created_at FROM agent_trace WHERE decision_id = ? ORDER BY step",
            (decision_id,),
        ).fetchall()
        calls = conn.execute(
            "SELECT purpose, provider, model, tokens_in, tokens_out, latency_ms, cost_usd FROM llm_calls WHERE event_id = ? ORDER BY id",
            (event_id,),
        ).fetchall() if event_id is not None else []
    return {
        "decision_id": decision_id,
        "rule_decision": _json_or_value(row["rule_decision"]),
        "llm_decision": _json_or_value(row["llm_decision"]),
        "final_decision": _json_or_value(row["final_decision"]) or row["decision"],
        "decision_source": row["decision_source"],
        "agent_trace": [{"step": r["step"], "tool": r["tool"], "args": _json_or_value(r["args_json"]),
                         "result": _json_or_value(r["result_json"]), "created_at": r["created_at"]} for r in trace],
        "llm_calls": [dict(r) for r in calls],
        "guard": {"violations": json.loads(row["guard_violations_json"] or "[]"),
                  "repairs": json.loads(row["guard_repair_json"] or "null"),
                  "overridden": row["decision_source"] == "guard_override"},
        "citations": {"total": row["citation_total"], "valid": row["citation_valid"]},
    }


@app.get("/llm/usage", tags=["data"])
async def llm_usage():
    """Return LLM usage totals grouped by purpose, provider, and model."""
    with db.get_connection() as conn:
        rows = conn.execute("""SELECT purpose, provider, model, COUNT(*) AS calls,
            SUM(tokens_in) AS tokens_in, SUM(tokens_out) AS tokens_out,
            SUM(latency_ms) AS latency_ms, SUM(cost_usd) AS cost_usd
            FROM llm_calls GROUP BY purpose, provider, model ORDER BY purpose, provider, model""").fetchall()
    return {"groups": [dict(r) for r in rows], "totals": {
        "calls": sum(r["calls"] for r in rows), "tokens_in": sum(r["tokens_in"] or 0 for r in rows),
        "tokens_out": sum(r["tokens_out"] or 0 for r in rows), "latency_ms": sum(r["latency_ms"] or 0 for r in rows),
        "cost_usd": sum(r["cost_usd"] or 0 for r in rows),
    }}


@app.get("/export/csv", tags=["export"])
async def export_csv(limit: int = 1000):
    """Export the full audit trail as a downloadable CSV."""
    import csv
    import io
    rows = db.get_full_pipeline_view(limit=limit)
    if not rows:
        return Response(content="", media_type="text/csv")

    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    for r in rows:
        writer.writerow(dict(r))

    csv_data = output.getvalue()
    return Response(
        content=csv_data,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=recova_audit_trail.csv"},
    )


@app.get("/export/json", tags=["export"])
async def export_json(limit: int = 1000):
    """Export the full audit trail as JSON."""
    rows = db.get_full_pipeline_view(limit=limit)
    return [dict(r) for r in rows]


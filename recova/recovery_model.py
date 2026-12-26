"""Safe prediction adapter for the optional calibrated recovery artifact."""
from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import pandas as pd
from joblib import load

from recova.model_features import FEATURE_COLUMNS

logger = logging.getLogger(__name__)
_WARNED_MISSING: set[str] = set()


@lru_cache(maxsize=4)
def _load_artifact(path: str) -> dict:
    return load(path)


def clear_model_cache() -> None:
    _load_artifact.cache_clear()
    _WARNED_MISSING.clear()


def predict_recovery(features: dict, model_path: str | Path | None = None) -> dict:
    path = str(model_path or os.getenv("RECOVERY_MODEL_PATH", "models/recovery_model.joblib"))
    if not Path(path).is_file():
        if path not in _WARNED_MISSING:
            logger.warning("[recovery-model] artifact missing at %s; probability tool unavailable", path)
            _WARNED_MISSING.add(path)
        return {"available": False, "reason": "recovery model artifact is not trained"}
    try:
        artifact = _load_artifact(path)
        row = {column: features[column] for column in FEATURE_COLUMNS}
        raw = artifact["model"].predict_proba(pd.DataFrame([row], columns=FEATURE_COLUMNS))[:, 1]
        probability = float(artifact["calibrator"].predict_proba(raw.reshape(-1, 1))[0, 1])
        probability = min(1.0, max(0.0, probability))
        return {"available": True, "probability": probability,
                "top_factors": artifact.get("top_factors", [])[:5]}
    except Exception as exc:
        logger.exception("[recovery-model] model prediction failed")
        return {"available": False, "reason": f"model prediction unavailable: {exc}"}


def _current_utc() -> datetime:
    """Use the simulated clock during evaluation, like the rules and the guard."""
    value = os.getenv("RECOVA_EVAL_NOW")
    return datetime.fromisoformat(value) if value else datetime.now(timezone.utc)


def event_features(event: dict, retry_count: int, retry_delay_hours: int = 24) -> dict:
    now = _current_utc()
    try:
        created = datetime.fromisoformat(str(event["created_at"]).replace("Z", "+00:00"))
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        age = max(0, (now - created).days)
    except (KeyError, TypeError, ValueError):
        age = 0
    customer = {}
    customer_id = event.get("customer_id")
    if customer_id:
        from recova import db
        with db.get_connection() as conn:
            found = conn.execute("SELECT * FROM sim_customers WHERE customer_id=?", (customer_id,)).fetchone()
        customer = dict(found) if found else {}
    amount = event.get("amount") or 0
    amount_bucket = "low" if amount < 50_000 else "medium" if amount < 100_000 else "high"
    subtype = (event.get("error_code") or "unknown").lower()
    return {
        "decline_subtype": subtype,
        "amount_bucket": amount_bucket,
        "retry_count": retry_count,
        "retry_delay_hours": retry_delay_hours,
        "day_of_month": now.day,
        "hour": now.hour,
        "days_since_failure": age,
        "customer_tenure_days": customer.get("tenure_days", 0),
        "past_failure_count": customer.get("past_failures", 0),
        "customer_segment": customer.get("segment", "standard"),
    }

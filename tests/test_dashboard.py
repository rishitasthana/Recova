"""Smoke test: every dashboard tab renders with the timestamp formats the pipeline stores."""
import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from recova import db
from recova.pipeline import process_failed_payment

APP = Path(__file__).parent.parent / "dashboard" / "app.py"


def test_dashboard_renders_with_mixed_timestamp_formats(tmp_path, monkeypatch):
    monkeypatch.setenv("BATCH_RESULTS_PATH", str(tmp_path / "missing.json"))
    db.init_db(str(tmp_path / "dashboard.sqlite3"))
    try:
        # batch_runner.py stores "YYYY-MM-DD HH:MM:SS"; live events use ISO 8601 with an offset.
        for i, created_at in enumerate(("2026-12-24 19:23:24", "2026-12-24T22:23:13.254458+00:00")):
            event_id = db.insert_payment_event({
                "event_id": f"evt_dash_{i}", "payment_id": f"pay_dash_{i}",
                "subscription_id": f"sub_dash_{i}", "customer_id": f"cust_dash_{i}",
                "amount": 49900, "currency": "INR", "status": "failed",
                "error_code": "insufficient_funds", "error_description": "test",
                "error_reason": "insufficient_funds", "error_source": "bank",
                "error_step": "payment_authorization", "raw_payload": json.dumps({}),
            })
            with db.get_connection() as conn:
                conn.execute("UPDATE payment_events SET created_at=? WHERE id=?", (created_at, event_id))
            assert process_failed_payment(event_id).error is None
        app = AppTest.from_file(str(APP), default_timeout=60).run()
        assert not app.exception
        assert len(app.tabs) == 8
        assert "Policy Library" in [s.value for s in app.subheader]
    finally:
        db.reset_db_path()

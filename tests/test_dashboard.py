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


def _app(tmp_path, monkeypatch):
    monkeypatch.setenv("BATCH_RESULTS_PATH", str(tmp_path / "missing.json"))
    monkeypatch.setenv("DECISION_MODE", "rules")
    monkeypatch.chdir(tmp_path)  # No eval/results here unless the test writes one.
    return AppTest.from_file(str(APP), default_timeout=60)


def test_sandbox_prior_retries_count_for_that_payment_only(tmp_path, monkeypatch):
    db.init_db(str(tmp_path / "sandbox.sqlite3"))
    try:
        app = _app(tmp_path, monkeypatch).run()
        next(s for s in app.slider if s.label.startswith("Prior Retries")).set_value(3)
        next(b for b in app.button if b.label == "Run Through ReCova Pipeline").click()
        app.run()
        assert not app.exception
        with db.get_connection() as conn:
            rows = conn.execute(
                "SELECT d.decision FROM decisions d JOIN classifications c ON c.id=d.classification_id "
                "JOIN payment_events p ON p.id=c.payment_event_id WHERE p.status='failed'").fetchall()
        assert [r["decision"] for r in rows] == ["escalate_promise_to_pay"]
        assert db.get_summary_metrics()["total_events"] == 1

        # A second run starts clean instead of inheriting the first run's retries.
        next(s for s in app.slider if s.label.startswith("Prior Retries")).set_value(0)
        next(b for b in app.button if b.label == "Run Through ReCova Pipeline").click()
        app.run()
        with db.get_connection() as conn:
            assert conn.execute("SELECT decision FROM decisions ORDER BY id DESC LIMIT 1").fetchone()[0] == "retry_now"
    finally:
        db.reset_db_path()


def test_evaluation_tab_flags_unfinished_runs_and_chance_results(tmp_path, monkeypatch):
    pair = {"compliant_recovery_ci95": [-0.03, 0.18], "compliant_recovery_difference_mean": 0.06}
    out = tmp_path / "eval" / "results" / "run1"
    out.mkdir(parents=True)
    (out / "results.json").write_text(json.dumps({
        "metadata": {"provider": "openai-compatible", "model": "m", "seeds": [90001], "n_per_seed": 5, "partial": True},
        "metrics": {"hybrid": {"recovery_rate": 0.5, "compliant_recovery_rate": 0.5, "bound_violation_rate": 0.0}},
        "paired_vs_rules": {"hybrid": {"primary_vs_rules_guarded": pair}},
    }), encoding="utf-8")
    db.init_db(str(tmp_path / "eval.sqlite3"))
    try:
        app = _app(tmp_path, monkeypatch).run()
        assert not app.exception
        assert any("Unfinished run" in w.value for w in app.warning)
        table = next(d.value for d in app.dataframe if "Reading" in d.value.columns)
        assert list(table["Reading"]) == ["Could be chance"]
    finally:
        db.reset_db_path()

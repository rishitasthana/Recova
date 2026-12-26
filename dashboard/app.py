"""
dashboard/app.py: ReCova Streamlit dashboard.

Tabs: Overview, Agent Trace, Evaluation, Sandbox, Rules, Messages, Policy Library, Export.

USAGE:
  streamlit run dashboard/app.py
"""

import html
import io
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# Allow importing recova package from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from recova import db
from recova.decision_engine import (
    LOW_RISK_RETRY_THRESHOLD_PAISE,
    MAX_RETRIES,
    NO_CONTACT_AFTER_DAYS,
    RETRY_BACKOFF_HOURS,
)
from recova.messages import LIMITS, _fallback as template_message, validate_message
from recova.pipeline import process_failed_payment
from recova.rag import search_policy

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ReCova: payment recovery agent",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

BATCH_RESULTS_PATH = os.getenv("BATCH_RESULTS_PATH", "data/batch_results.json")

# ─────────────────────────────────────────────────────────────────────────────
# Styling
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.main { background-color: #0d1117; color: #e6edf3; }

.header-container {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 16px;
    padding: 1.8rem 2.2rem;
    margin-bottom: 1.2rem;
}

.header-title {
    font-size: 2rem;
    font-weight: 700;
    color: #e6edf3;
    margin: 0;
    display: flex;
    align-items: center;
    gap: 0.6rem;
}

.header-sub {
    color: #8b949e;
    font-size: 0.95rem;
    margin-top: 0.35rem;
}

.tag {
    display: inline-block;
    padding: 0.2rem 0.55rem;
    border-radius: 6px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.02em;
}

.tag-hard { background: #3d1515; color: #ff7b72; border: 1px solid #ff7b72; }
.tag-soft { background: #152a3d; color: #58a6ff; border: 1px solid #58a6ff; }
.tag-stop { background: #3d1515; color: #f85149; border: 1px solid #f85149; }
.tag-retry { background: #1a2f1a; color: #3fb950; border: 1px solid #3fb950; }
.tag-remind { background: #2b2415; color: #d29922; border: 1px solid #d29922; }
.tag-escalate { background: #2a1b3d; color: #d2a8ff; border: 1px solid #d2a8ff; }
.tag-success { background: #1a2f1a; color: #3fb950; }
.tag-failure { background: #3d1515; color: #ff7b72; }
.tag-logged { background: #1b2535; color: #79c0ff; }
.tag-skipped { background: #21262d; color: #8b949e; }

.invariant-pass {
    background: #0d2818;
    border: 1px solid #2ea043;
    border-radius: 8px;
    padding: 0.9rem 1.2rem;
    color: #3fb950;
    font-weight: 600;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

.invariant-fail {
    background: #3d1515;
    border: 1px solid #f85149;
    border-radius: 8px;
    padding: 0.9rem 1.2rem;
    color: #f85149;
    font-weight: 600;
}

.sandbox-step {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.8rem;
}

.sandbox-step-title {
    font-weight: 700;
    font-size: 0.95rem;
    color: #58a6ff;
    margin-bottom: 0.4rem;
}

.message-box {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 1.2rem 1.4rem;
    color: #e6edf3;
    line-height: 1.6;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Helper functions & Cached loaders
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(ttl=3)
def load_pipeline_data(limit: int = 500) -> pd.DataFrame:
    db.init_db()
    rows = db.get_full_pipeline_view(limit=limit)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame([dict(r) for r in rows])


@st.cache_data(ttl=3)
def load_metrics() -> dict:
    return db.get_summary_metrics()


@st.cache_data(ttl=5)
def load_batch_results() -> dict | None:
    if not Path(BATCH_RESULTS_PATH).exists():
        return None
    try:
        with open(BATCH_RESULTS_PATH) as f:
            return json.load(f)
    except Exception:
        return None


def fmt_inr(paise: int | float) -> str:
    inr = paise / 100
    if inr >= 100_000:
        return f"₹{inr/100_000:.2f}L"
    if inr >= 1_000:
        return f"₹{inr/1_000:.1f}K"
    return f"₹{inr:,.0f}"


PLOTLY_DARK = dict(
    paper_bgcolor="#0d1117",
    plot_bgcolor="#161b22",
    font=dict(color="#8b949e", family="Inter"),
)

DECISION_COLORS = {
    "retry_now": "#3fb950",
    "retry_scheduled": "#58a6ff",
    "send_reminder": "#d29922",
    "escalate_promise_to_pay": "#d2a8ff",
    "stop": "#f85149",
}

CLASSIFICATION_COLORS = {
    "soft": "#58a6ff",
    "hard": "#ff7b72",
    "unknown": "#8b949e",
}

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ReCova Control Panel")
    if st.button("Refresh Data", use_container_width=True, type="primary"):
        st.cache_data.clear()
        st.rerun()

    st.markdown("---")
    st.markdown("#### Settings in use")
    st.markdown(
        f"- **Decision mode:** `{os.getenv('DECISION_MODE', 'rules')}`\n"
        f"- **LLM provider:** `{os.getenv('LLM_PROVIDER', 'mock')}`\n"
        f"- **Max retries:** {MAX_RETRIES}\n"
        f"- **Stop after:** {NO_CONTACT_AFTER_DAYS} days"
    )

    st.markdown("---")
    st.markdown("#### Legend")
    st.markdown("""
- **Hard**: needs the customer to act, or can never be retried
- **Soft**: temporary failure that can be retried
- **retry_now**: first retry of a small payment (₹500 or less)
- **retry_scheduled**: later retry (1h, 24h, 72h)
- **send_reminder**: ask the customer to act
- **escalate_promise_to_pay**: hand over to a person
- **stop**: no further action
""")

    st.markdown("---")
    st.caption("All payments and outcomes are simulated.")


# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="header-container">
    <div class="header-title">ReCova</div>
    <div class="header-sub">
        Recovers failed subscription payments. An LLM agent proposes, a deterministic guard decides,
        and every step is logged. Simulated data only.
    </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab6, tab7, tab2, tab4, tab3, tab8, tab5 = st.tabs([
    "Overview",
    "Agent Trace",
    "Evaluation",
    "Sandbox",
    "Rules",
    "Messages",
    "Policy Library",
    "Export",
])

df = load_pipeline_data()
metrics = load_metrics()
batch = load_batch_results()

# =============================================================================
# TAB 1: Overview & Live Feed
# =============================================================================
with tab1:
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Failed payments", metrics.get("total_events", 0))
    with k2:
        st.metric("Revenue at risk", fmt_inr(metrics.get("revenue_at_risk_paise", 0)))
    with k3:
        st.metric("Recovered (simulated)", fmt_inr(metrics.get("recovered_paise", 0)))
    with k4:
        rate = metrics.get("recovery_rate", 0) * 100
        st.metric("Recovery rate", f"{rate:.1f}%")

    st.markdown("---")

    chart_col1, chart_col2, chart_col3 = st.columns(3)

    with chart_col1:
        st.markdown("#### Decisions")
        dec_counts = metrics.get("decision_counts", {})
        if dec_counts:
            counts = sorted(dec_counts.items(), key=lambda item: item[1])
            fig = px.bar(
                x=[n for _, n in counts],
                y=[name for name, _ in counts],
                color=[name for name, _ in counts],
                color_discrete_map=DECISION_COLORS,
                orientation="h",
                text=[n for _, n in counts],
                labels={"x": "Payments", "y": ""},
            )
            fig.update_layout(
                **PLOTLY_DARK,
                showlegend=False,
                margin=dict(l=10, r=10, t=10, b=10),
                height=260,
                xaxis=dict(gridcolor="#21262d"),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No decisions recorded yet.")

    with chart_col2:
        st.markdown("#### Recovery by decline type")
        rbt = metrics.get("recovery_by_type", [])
        if rbt:
            rbt_df = pd.DataFrame(rbt)
            rbt_df["recovery_rate_pct"] = rbt_df.apply(
                lambda r: round(r["recovered"] / r["at_risk"] * 100, 1) if r["at_risk"] > 0 else 0,
                axis=1,
            )
            rbt_df["classification"] = rbt_df["classification"].fillna("unknown")
            fig = px.bar(
                rbt_df,
                x="classification",
                y="recovery_rate_pct",
                color="classification",
                color_discrete_map=CLASSIFICATION_COLORS,
                text="recovery_rate_pct",
                labels={"recovery_rate_pct": "Recovery Rate (%)", "classification": "Decline Type"},
            )
            fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig.update_layout(
                **PLOTLY_DARK,
                showlegend=False,
                margin=dict(l=10, r=10, t=10, b=10),
                height=260,
                yaxis=dict(range=[0, 110], gridcolor="#21262d"),
                xaxis=dict(gridcolor="#21262d"),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No recovery data yet.")

    with chart_col3:
        st.markdown("#### Recovered by decline code")
        recovered = df[df["outcome"] == "success"] if not df.empty else df
        if not recovered.empty:
            by_code = (recovered.groupby("error_code")["amount"].sum() / 100).sort_values().reset_index()
            fig = px.bar(
                by_code, x="amount", y="error_code", orientation="h",
                labels={"amount": "₹ recovered", "error_code": ""},
            )
            fig.update_traces(marker_color="#3fb950")
            fig.update_layout(
                **PLOTLY_DARK,
                margin=dict(l=10, r=10, t=10, b=10),
                height=260,
                xaxis=dict(gridcolor="#21262d"),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No recoveries yet. Use the Sandbox to simulate one.")

    st.markdown("---")

    # Invariant check banner
    if batch:
        inv_passed = batch.get("invariant_check_passed", True)
        if inv_passed:
            st.markdown(
                '<div class="invariant-pass">Latest batch run: no hard decline was retried.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="invariant-fail">Latest batch run: a hard decline was retried. Check the audit trail.</div>',
                unsafe_allow_html=True,
            )

    st.markdown("### Audit trail")
    if not df.empty:
        filter_col1, filter_col2, filter_col3 = st.columns(3)
        with filter_col1:
            cls_filter = st.multiselect(
                "Filter Classification",
                options=list(df["classification"].dropna().unique()),
                default=list(df["classification"].dropna().unique()),
            )
        with filter_col2:
            dec_filter = st.multiselect(
                "Filter Decision",
                options=list(df["decision"].dropna().unique()),
                default=list(df["decision"].dropna().unique()),
            )
        with filter_col3:
            outcome_filter = st.multiselect(
                "Filter Outcome",
                options=list(df["outcome"].dropna().unique()),
                default=list(df["outcome"].dropna().unique()),
            )

        filtered_df = df[
            df["classification"].isin(cls_filter) &
            df["decision"].isin(dec_filter) &
            df["outcome"].isin(outcome_filter)
        ].copy()

        display_cols = [
            "payment_id", "amount", "error_code",
            "classification", "decision", "rule_triggered",
            "action_type", "outcome", "event_time",
        ]
        display_cols = [c for c in display_cols if c in filtered_df.columns]
        table_df = filtered_df[display_cols].copy()

        if "amount" in table_df.columns:
            table_df["amount"] = table_df["amount"].apply(lambda x: f"₹{x/100:,.0f}" if pd.notna(x) else "—")
        if "event_time" in table_df.columns:
            table_df["event_time"] = pd.to_datetime(table_df["event_time"], format="ISO8601", utc=True).dt.strftime("%m/%d %H:%M:%S")

        st.dataframe(table_df, use_container_width=True, height=350)
    else:
        st.info("No events in database. Use the Sandbox tab or run scripts/batch_runner.py.")

    if batch:
        with st.expander("Latest Batch Runner Diagnostics", expanded=False):
            st.json(batch)


# =============================================================================
# TAB 2: Interactive Sandbox
# =============================================================================
with tab2:
    st.markdown("### Sandbox")
    st.markdown(
        "Create a failed payment and see what the pipeline does with it, step by step. "
        "Nothing is sent to a real gateway or customer."
    )

    s_col1, s_col2 = st.columns(2)

    with s_col1:
        st.markdown("#### 1. Configure Payment Failure")
        sim_customer = st.text_input("Customer ID", value="cust_rahul_verma")
        sim_sub = st.text_input("Subscription ID", value="sub_recova_premium_01")
        sim_amount_inr = st.number_input("Amount (INR)", min_value=1, max_value=100000, value=499, step=50)

        error_options = [
            ("insufficient_funds", "insufficient_funds (Soft - Balance low)"),
            ("issuer_unavailable", "issuer_unavailable (Soft - Bank downtime)"),
            ("GATEWAY_ERROR", "GATEWAY_ERROR (Soft - Gateway timeout)"),
            ("card_expired", "card_expired (Hard - Expired card)"),
            ("lost_card", "lost_card (Hard - Permanent block/stolen)"),
            ("card_blacklisted", "card_blacklisted (Hard - Fraud blacklist)"),
            ("do_not_honor", "do_not_honor (Hard - Issuer blanket decline)"),
        ]
        selected_error = st.selectbox("Error Code", options=[e[0] for e in error_options], format_func=lambda x: dict(error_options).get(x, x))
        sim_age_days = st.slider("Payment Age (Days since failure)", min_value=0, max_value=25, value=1)
        sim_prior_retries = st.slider("Prior Retries on Subscription", min_value=0, max_value=5, value=0)

        btn_run = st.button("Run Through ReCova Pipeline", type="primary", use_container_width=True)

    with s_col2:
        st.markdown("#### 2. What the pipeline did")
        if btn_run:
            sim_payment_id = f"pay_sim_{uuid.uuid4().hex[:10]}"
            sim_event_id = f"evt_sim_{uuid.uuid4().hex[:10]}"
            amount_paise = int(sim_amount_inr * 100)
            # A fresh subscription per run, so earlier runs do not add to the retry count.
            run_sub = f"{sim_sub}_{uuid.uuid4().hex[:6]}"

            # Insert synthetic event with specified age
            raw_event = {
                "event_id": sim_event_id,
                "payment_id": sim_payment_id,
                "subscription_id": run_sub,
                "customer_id": sim_customer,
                "amount": amount_paise,
                "currency": "INR",
                "status": "failed",
                "error_code": selected_error,
                "error_description": f"Simulated error {selected_error}",
                "error_reason": selected_error,
                "error_source": "bank",
                "error_step": "payment_authorization",
                "raw_payload": json.dumps({"simulated": True, "age_days": sim_age_days}),
            }

            # If age > 0, backdate in DB
            created_row_id = db.insert_payment_event(raw_event)
            if sim_age_days > 0 and created_row_id:
                backdate = datetime.now(timezone.utc) - pd.Timedelta(days=sim_age_days)
                with db.get_connection() as conn:
                    conn.execute("UPDATE payment_events SET created_at = ? WHERE id = ?", (backdate.strftime("%Y-%m-%d %H:%M:%S"), created_row_id))

            # Earlier retries belong to an earlier attempt on this same subscription.
            if sim_prior_retries > 0 and created_row_id:
                prior_id = db.insert_payment_event(
                    {**raw_event, "event_id": f"{sim_event_id}_prior", "status": "prior_attempt"}
                )
                prior_class = db.insert_classification({
                    "payment_event_id": prior_id, "error_code": selected_error, "classification": "soft",
                    "confidence": 1.0, "reason": "sandbox history", "lookup_source": "sandbox",
                })
                prior_decision = db.insert_decision({
                    "classification_id": prior_class, "decision": "retry_scheduled", "retry_at": None,
                    "rule_triggered": "sandbox_history", "rule_explanation": "Earlier retry set up in the Sandbox",
                })
                for _ in range(sim_prior_retries):
                    db.insert_action_log({
                        "decision_id": prior_decision, "action_type": "retry_scheduled",
                        "outcome": "failure", "outcome_detail": "earlier retry set up in the Sandbox",
                    })

            # Run through pipeline
            result = process_failed_payment(created_row_id)
            cls_row = dict(db.get_classification(result.classification_id)) if result.classification_id else {}
            dec_row = dict(db.get_decision(result.decision_id)) if result.decision_id else {}

            st.session_state["last_sim_event_id"] = created_row_id
            st.session_state["last_sim_payment_id"] = sim_payment_id
            st.session_state["last_sim_sub_id"] = run_sub
            st.session_state["last_sim_amount"] = amount_paise

            # Step 1: Ingestion
            st.markdown(f"""
            <div class="sandbox-step">
                <div class="sandbox-step-title">Step 1: Event stored</div>
                <b>Payment ID:</b> <code>{sim_payment_id}</code> | <b>Event ID:</b> {created_row_id}<br/>
                <b>Amount:</b> ₹{sim_amount_inr:,.0f} | <b>Reported Error:</b> <code>{selected_error}</code>
            </div>
            """, unsafe_allow_html=True)

            # Step 2: Classification
            cls_val = cls_row.get("classification", "unknown")
            conf = cls_row.get("confidence", 0.0)
            src = cls_row.get("lookup_source", "unknown")
            tag_class = "tag-hard" if cls_val == "hard" else "tag-soft"
            st.markdown(f"""
            <div class="sandbox-step">
                <div class="sandbox-step-title">Step 2: Classification</div>
                <span class="tag {tag_class}">{cls_val.upper()} DECLINE</span> &nbsp;
                <b>Confidence:</b> {conf * 100:.0f}% &nbsp; <b>Lookup Source:</b> <code>{src}</code><br/>
                <small style="color:#8b949e">{cls_row.get('reason', '')}</small>
            </div>
            """, unsafe_allow_html=True)

            # Step 3: Decision Engine
            dec_val = dec_row.get("decision", "unknown")
            rule_trig = dec_row.get("rule_triggered", "unknown")
            expl = dec_row.get("rule_explanation", "")
            st.markdown(f"""
            <div class="sandbox-step">
                <div class="sandbox-step-title">Step 3: Decision</div>
                <b>Decision:</b> <code>{dec_val}</code><br/>
                <b>Triggered Rule:</b> <code>{rule_trig}</code><br/>
                <span style="color:#3fb950">{expl}</span>
            </div>
            """, unsafe_allow_html=True)

            # Step 4: Execution
            st.markdown(f"""
            <div class="sandbox-step">
                <div class="sandbox-step-title">Step 4: Action</div>
                Logged to the audit trail as action #{result.action_log_id}.
            </div>
            """, unsafe_allow_html=True)

        elif "last_sim_event_id" in st.session_state:
            st.info(f"Last simulated event: #{st.session_state['last_sim_event_id']} ({st.session_state.get('last_sim_payment_id')})")
        else:
            st.info("Select parameters on the left and click 'Run Through ReCova Pipeline' to see the trace.")

    st.markdown("---")
    st.markdown("#### 3. Mark a payment as recovered")
    st.caption("Simulates the customer paying after a reminder.")

    rec_c1, rec_c2 = st.columns([2, 1])
    with rec_c1:
        settle_event_id = st.number_input(
            "Event ID to Settle / Recover",
            min_value=1,
            value=st.session_state.get("last_sim_event_id", 1),
        )
    with rec_c2:
        st.write("")
        st.write("")
        if st.button("Simulate Customer Payment (Mark Recovered)", type="secondary", use_container_width=True):
            updated_id = db.record_recovery(
                event_id=settle_event_id,
                detail="Customer payment simulated in the Sandbox",
            )
            if updated_id:
                st.success(f"Event #{settle_event_id} marked as recovered.")
                st.cache_data.clear()
            else:
                st.warning(f"Could not find pending action for Event #{settle_event_id} (may already be recovered or not found).")


# =============================================================================
# TAB 3: Dunning & Notification Center
# =============================================================================
with tab3:
    st.markdown("### Customer messages")
    st.markdown(
        "These are the project's built-in message templates. In LLM modes the model drafts the text, and the "
        "template is used if the draft fails the same checks shown below. Nothing is sent."
    )
    m1, m2, m3 = st.columns(3)
    with m1:
        channel = st.radio("Channel", list(LIMITS), horizontal=True)
    with m2:
        segment = st.selectbox("Customer segment", ["standard", "high_value", "at_risk"])
    with m3:
        first_name = st.text_input("First name", value="Asha", max_chars=40)
    message = template_message(channel, first_name, segment)
    st.markdown(f'<div class="message-box">{html.escape(message)}</div>', unsafe_allow_html=True)
    st.caption(f"{len(message)} of {LIMITS[channel]} characters. {{{{PAYMENT_LINK}}}} is filled in when a message is sent.")
    problems = validate_message(channel, message)
    if problems:
        st.error("Checks failed: " + "; ".join(problems))
    else:
        st.success("Checks passed: length, payment link, no invented offers, no legal threats, no sensitive data.")


# =============================================================================
# TAB 4: Rules Explorer & Policy Matrix
# =============================================================================
with tab4:
    st.markdown("### Rules")
    st.markdown(
        "Rules are checked from top to bottom and the first match wins. In the LLM modes this is the fallback; "
        "in rules mode it is the decision."
    )

    rules_summary = db.get_rules_summary()

    rule_table_data = [
        {
            "Priority": 1,
            "Rule Name": "rule_1_stale_stop",
            "Condition": f"Payment age > {NO_CONTACT_AFTER_DAYS} days",
            "Action": "stop",
            "Triggers": next((r["trigger_count"] for r in rules_summary if r["rule"] == "rule_1_stale_stop"), 0),
            "Rationale": "The payment is too old to keep contacting the customer.",
        },
        {
            "Priority": 2,
            "Rule Name": "rule_2_hard_permanent_stop",
            "Condition": "Hard decline + permanent block (blacklisted, lost, stolen, pickup)",
            "Action": "stop",
            "Triggers": next((r["trigger_count"] for r in rules_summary if r["rule"] == "rule_2_hard_permanent_stop"), 0),
            "Rationale": "The card can never work again, so a retry is pointless.",
        },
        {
            "Priority": 3,
            "Rule Name": "rule_3_hard_other_remind",
            "Condition": "Hard decline + user-fixable code (card expired, do_not_honor)",
            "Action": "send_reminder",
            "Triggers": next((r["trigger_count"] for r in rules_summary if r["rule"] == "rule_3_hard_other_remind"), 0),
            "Rationale": "The customer has to act before another attempt can work.",
        },
        {
            "Priority": 4,
            "Rule Name": "rule_4_soft_max_retries_escalate",
            "Condition": f"Soft decline + retry_count ≥ {MAX_RETRIES}",
            "Action": "escalate_promise_to_pay",
            "Triggers": next((r["trigger_count"] for r in rules_summary if r["rule"] == "rule_4_soft_max_retries_escalate"), 0),
            "Rationale": "Retries are used up, so a person takes over.",
        },
        {
            "Priority": 5,
            "Rule Name": "rule_5_soft_low_amount_retry_now",
            "Condition": f"Soft decline + retry_count = 0 + amount ≤ ₹{LOW_RISK_RETRY_THRESHOLD_PAISE/100:.0f}",
            "Action": "retry_now",
            "Triggers": next((r["trigger_count"] for r in rules_summary if r["rule"] == "rule_5_soft_low_amount_retry_now"), 0),
            "Rationale": "A small first retry costs little.",
        },
        {
            "Priority": 6,
            "Rule Name": "rule_6_soft_retry_scheduled",
            "Condition": f"Soft decline + retry_count < {MAX_RETRIES}",
            "Action": "retry_scheduled",
            "Triggers": next((r["trigger_count"] for r in rules_summary if r["rule"] == "rule_6_soft_retry_scheduled"), 0),
            "Rationale": f"Temporary error; waits {RETRY_BACKOFF_HOURS} hours between attempts.",
        },
    ]

    st.dataframe(
        pd.DataFrame(rule_table_data),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Priority": st.column_config.NumberColumn("Priority", width="small"),
            "Rule Name": st.column_config.TextColumn("Rule Name", width="medium"),
            "Condition": st.column_config.TextColumn("Condition", width="large"),
            "Action": st.column_config.TextColumn("Action", width="medium"),
            "Triggers": st.column_config.NumberColumn("Times used", width="small"),
            "Rationale": st.column_config.TextColumn("Why", width="large"),
        },
    )


# =============================================================================
# TAB 5: Export & Compliance Center
# =============================================================================
with tab5:
    st.markdown("### Export")
    st.markdown(
        "Download the latest events with their classification, decision and outcome (up to 500 rows)."
    )

    if not df.empty:
        c1, c2 = st.columns(2)

        with c1:
            st.markdown("#### CSV Audit Trail")
            csv_buffer = io.StringIO()
            df.to_csv(csv_buffer, index=False)
            st.download_button(
                label="Download Audit Trail (CSV)",
                data=csv_buffer.getvalue(),
                file_name=f"recova_audit_trail_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True,
                type="primary",
            )
            st.caption(f"Contains {len(df)} records formatted for Excel / Google Sheets.")

        with c2:
            st.markdown("#### JSON Structured Logs")
            json_str = df.to_json(orient="records", indent=2)
            st.download_button(
                label="Download Audit Trail (JSON)",
                data=json_str,
                file_name=f"recova_audit_trail_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json",
                use_container_width=True,
            )
            st.caption("The same records as JSON.")

        st.markdown("---")
        st.markdown("#### Raw Event Inspection")
        selected_event_idx = st.selectbox("Select Record to Inspect Raw Payload", range(min(len(df), 50)), format_func=lambda i: f"Event #{df.iloc[i].get('event_id')} — {df.iloc[i].get('payment_id')} ({df.iloc[i].get('error_code')})")
        st.json(df.iloc[selected_event_idx].to_dict())
    else:
        st.info("No audit logs recorded yet.")

with tab6:
    st.subheader("Agent Trace")
    st.markdown("What the agent looked up, what it proposed, and what the guard did with it.")
    with db.get_connection() as conn:
        # Streamlit deep-copies widget options, which sqlite3.Row does not support.
        decisions = [dict(r) for r in conn.execute(
            """SELECT d.id, d.final_decision, d.decision, d.decision_source, p.error_code, p.amount
               FROM decisions d JOIN classifications c ON c.id = d.classification_id
               JOIN payment_events p ON p.id = c.payment_event_id
               WHERE p.status = 'failed' ORDER BY d.id DESC LIMIT 200""")]
    if decisions:
        selected = st.selectbox(
            "Decision", decisions,
            format_func=lambda r: f"#{r['id']} · {r['error_code']} · ₹{(r['amount'] or 0) / 100:,.0f} · "
                                  f"{r['final_decision'] or r['decision']} ({r['decision_source']})")
        with db.get_connection() as conn:
            row = conn.execute("SELECT * FROM decisions WHERE id=?", (selected["id"],)).fetchone()
            steps = conn.execute("SELECT step,tool,args_json,result_json FROM agent_trace WHERE decision_id=? ORDER BY step", (selected["id"],)).fetchall()
            call = conn.execute(
                """SELECT l.provider, l.model, l.tokens_in, l.tokens_out, l.latency_ms, l.output_json
                   FROM llm_calls l JOIN classifications c ON c.payment_event_id = l.event_id
                   WHERE c.id = ? AND l.purpose = 'intervention_advisor' AND l.validated = 1
                   ORDER BY l.id DESC LIMIT 1""", (row["classification_id"],)).fetchone()
        violations = json.loads(row["guard_violations_json"] or "[]")
        repair = json.loads(row["guard_repair_json"] or "null")
        t1, t2, t3 = st.columns(3)
        t1.metric("Rules would do", row["rule_decision"] or "none")
        t2.metric("Agent proposed", row["llm_decision"] or "not used")
        t3.metric("Final action", row["final_decision"] or row["decision"])

        llm_failed = any(v.startswith("LLM unavailable") for v in violations)
        if llm_failed:
            st.warning("The LLM could not be reached, so the rules decided.")
        elif row["decision_source"] == "guard_override":
            st.error("The guard overrode the proposal: " + "; ".join(violations))
        elif repair:
            when = datetime.fromisoformat(repair["repaired_timestamp"]).strftime("%d %b %Y, %H:%M UTC")
            st.warning(f"The guard moved the action to {when}: " + "; ".join(repair["reason"]))
        elif row["llm_decision"]:
            st.success("The guard allowed the proposal unchanged.")

        if call:
            if call["provider"] == "mock":
                st.error("Mock provider: a scripted stand-in, not a real LLM.")
            try:
                answer = json.loads(call["output_json"] or "{}")
            except json.JSONDecodeError:
                answer = {}
            st.markdown("#### Agent's reason")
            st.markdown(f'<div class="message-box">{html.escape(str(answer.get("rationale", "No reason recorded.")))}</div>', unsafe_allow_html=True)
            cited = ", ".join(answer.get("policy_citations") or []) or "none"
            st.caption(
                f"{call['model']} · {call['tokens_in']:,} tokens in, {call['tokens_out']:,} out · "
                f"{call['latency_ms'] / 1000:.1f} s · policy clauses cited: {cited} "
                f"({row['citation_valid'] or 0} of {row['citation_total'] or 0} exist)")
        if steps:
            st.markdown("#### Tools the agent used")
            for x in steps:
                with st.expander(f"{x['step']}. {x['tool']}", expanded=False):
                    st.caption("Input")
                    st.json(json.loads(x["args_json"] or "{}"))
                    st.caption("Result")
                    st.json(json.loads(x["result_json"] or "{}"))
        elif not llm_failed:
            st.info("This decision came from the rules alone. Set DECISION_MODE=hybrid to use the agent.")
    else:
        st.info("No decisions are recorded yet.")

with tab7:
    st.subheader("Evaluation")
    result_files = sorted(Path("eval/results").glob("**/results.json"), key=lambda p: p.stat().st_mtime, reverse=True) if Path("eval/results").exists() else []
    if not result_files:
        st.info("No evaluation results found. Run the offline mock evaluation to create eval/results/<timestamp>/results.json.")
    else:
        result_path = st.selectbox("Result file", result_files, format_func=lambda p: p.parent.name)
        result_data = json.loads(result_path.read_text(encoding="utf-8"))
        meta = result_data.get("metadata", {})
        if meta.get("provider") == "mock":
            st.error("PLUMBING CHECK ONLY - mock provider, not LLM performance.")
        if meta.get("partial"):
            st.warning("Unfinished run: systems cover different numbers of cases, so do not compare them yet.")
        seeds = meta.get("seeds") or []
        st.caption(
            f"Model: {meta.get('model', 'unknown')} · {meta.get('n_per_seed', '?')} cases for each of "
            f"{len(seeds)} seed(s) · commit {str(meta.get('git_commit', 'unknown'))[:7]} · simulated data")
        if result_data.get("metrics"):
            names = list(result_data["metrics"])
            normalized = pd.DataFrame(list(result_data["metrics"].values()), index=pd.Index(names, name="system"))
            # Only rates share a scale; summing them with paise totals would be meaningless.
            rates = {
                "recovery_rate": "Raw recovery",
                "compliant_recovery_rate": "Compliant recovery",
                "bound_violation_rate": "Bound violations",
            }
            shown = [name for name in rates if name in normalized.columns]
            if shown:
                summary = (normalized[shown] * 100).round(1).rename(columns={k: f"{v} (%)" for k, v in rates.items()})
                if "recovered_cases" in normalized.columns:
                    summary["Recovered cases"] = normalized["recovered_cases"]
                st.dataframe(summary, use_container_width=True)
                chart = (normalized[shown] * 100).rename(columns=rates)
                st.bar_chart(chart, stack=False, y_label="Percent")
                st.caption(
                    "Recovery is weighted by payment amount. Compliant recovery counts only cases where every action "
                    "stayed within the guard's limits.")
            comparisons = []
            for system, pairs in (result_data.get("paired_vs_rules") or {}).items():
                for label, pair in pairs.items():
                    low, high = (pair.get("compliant_recovery_ci95") or [None, None])[:2]
                    diff = pair.get("compliant_recovery_difference_mean")
                    if diff is None or low is None:
                        continue
                    comparisons.append({
                        "Comparison": f"{system} minus {label.split('vs_', 1)[-1]}",
                        "Difference (points)": round(diff * 100, 1),
                        "95% interval": f"{low * 100:.1f} to {high * 100:.1f}",
                        "Reading": "Could be chance" if low <= 0 <= high else ("Better" if low > 0 else "Worse"),
                    })
            if comparisons:
                st.markdown("#### Compliant recovery, compared on the same cases")
                st.dataframe(pd.DataFrame(comparisons), use_container_width=True, hide_index=True)
            with st.expander("All metrics and run details"):
                st.dataframe(pd.json_normalize([{"system": n, **v} for n, v in result_data["metrics"].items()]), use_container_width=True)
                st.json(meta)
        sweep_rows = result_data.get("sensitivity", [])
        if sweep_rows:
            st.markdown("#### Guard spacing sensitivity")
            st.dataframe(pd.DataFrame(sweep_rows), use_container_width=True)

with tab8:
    st.subheader("Policy Library")
    query = st.text_input("Search policy clauses")
    top_k = st.slider("Results", min_value=1, max_value=20, value=5)
    if query:
        try:
            policy_rows = search_policy(query, top_k)
            for policy in policy_rows:
                st.markdown(f"**{policy['id']}** · {policy['source_doc']} · score {policy['score']:.3f}")
                st.write(policy["text"])
        except FileNotFoundError:
            st.info("Policy index is not built. Run python scripts/build_policy_index.py first.")

# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center;color:#444d56;font-size:0.8rem;padding-bottom:1rem;">
    ReCova · simulated payments · the LLM proposes, the rules dispose
</div>
""", unsafe_allow_html=True)

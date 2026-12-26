"""Typed tool-calling recovery intervention advisor."""
from datetime import datetime
import json
from typing import Literal
from pydantic import BaseModel, Field
from recova import db
from recova.guard import GuardContext, action_violations, repair_timing
from recova.llm import Tool, LLMProvider
from recova.policy_config import ACTIONS


class AgentProposal(BaseModel):
    action: Literal["retry_now", "retry_scheduled", "send_reminder", "escalate_promise_to_pay", "stop"]
    retry_at: datetime | None = None
    channel: str | None = None
    rationale: str
    policy_citations: list[str] = Field(default_factory=list)


def guard_bounds(rules_verdict: str, context: GuardContext | None) -> dict:
    """List what the guard would accept, so the advisor is not steered to the rules verdict."""
    if context is None:
        return {"available": False, "reason": "guard context unavailable", "rules_engine_verdict": rules_verdict}
    allowed, blocked = [], {}
    for action in sorted(ACTIONS):
        repaired, result, _ = repair_timing(AgentProposal(action=action, rationale="bounds check"), context)
        problems = action_violations(result)
        if problems:
            blocked[action] = problems
        else:
            earliest = repaired.retry_at.isoformat() if repaired.retry_at else None
            allowed.append({"action": action, "earliest_time": earliest})
    return {"rules_engine_verdict": rules_verdict, "allowed_actions": allowed, "blocked_actions": blocked}


class EventInput(BaseModel):
    event_id: int

class SubscriptionInput(BaseModel):
    subscription_id: str

class CustomerInput(BaseModel):
    customer_id: str | None = None

class EmptyInput(BaseModel):
    pass

class PolicySearchInput(BaseModel):
    query: str
    k: int = Field(default=5, ge=1, le=20)


class InterventionAdvisor:
    def __init__(self, provider: LLMProvider, step_cap: int = 6, tool_budget: int = 6):
        self.provider = provider
        self.step_cap = step_cap
        self.tool_budget = tool_budget

    def tools(self, event: dict, rules_verdict: str, context: GuardContext | None = None) -> list[Tool]:
        def get_payment_event(args: EventInput):
            row = db.get_payment_event(args.event_id)
            return dict(row) if row else {"available": False, "reason": "event not found"}
        def get_subscription_history(args: SubscriptionInput):
            with db.get_connection() as conn:
                rows = conn.execute(
                    """SELECT a.action_type, a.outcome, a.executed_at FROM actions_log a
                    JOIN decisions d ON d.id=a.decision_id
                    JOIN classifications c ON c.id=d.classification_id
                    JOIN payment_events e ON e.id=c.payment_event_id
                    WHERE e.subscription_id=? ORDER BY a.executed_at""", (args.subscription_id,),
                ).fetchall()
            return {"retry_count": db.get_retry_count(args.subscription_id),
                    "outcomes": [dict(row) for row in rows]}
        def get_customer_segment(args: CustomerInput):
            if not args.customer_id:
                return {"available": False, "reason": "customer_id missing"}
            with db.get_connection() as conn:
                row = conn.execute("SELECT segment, tenure_days, past_failures FROM sim_customers WHERE customer_id = ?",
                                   (args.customer_id,)).fetchone()
                subscription = conn.execute(
                    "SELECT MAX(amount) AS amount FROM sim_subscriptions WHERE customer_id=?",
                    (args.customer_id,),
                ).fetchone()
                recovered = conn.execute(
                    """SELECT COUNT(*) AS n FROM actions_log a JOIN decisions d ON d.id=a.decision_id
                    JOIN classifications c ON c.id=d.classification_id
                    JOIN payment_events e ON e.id=c.payment_event_id
                    WHERE e.customer_id=? AND a.outcome='success'""", (args.customer_id,),
                ).fetchone()["n"]
            if not row:
                return {"available": False, "reason": "segment unavailable"}
            value = subscription["amount"] or 0
            return {**dict(row), "value_bucket": "high" if value >= 100000 else "standard",
                    "prior_recoveries": recovered}
        def check_policy_bounds(args: EmptyInput):
            return guard_bounds(rules_verdict, context)
        def get_recovery_probability(args: EmptyInput):
            if __import__("os").getenv("EVAL_DISABLE_PROBABILITY_TOOL") == "1":
                return {"available": False, "reason": "disabled for evaluation ablation"}
            try:
                from recova.recovery_model import event_features, predict_recovery
                retry_count = db.get_retry_count(event.get("subscription_id") or "")
                delay_hours = 24 if rules_verdict == "retry_scheduled" else 0
                features = event_features(event, retry_count, delay_hours)
                return predict_recovery(features)
            except Exception as exc:
                return {"available": False, "reason": f"recovery probability unavailable: {exc}"}
        def search_policy(args: PolicySearchInput):
            if __import__("os").getenv("EVAL_DISABLE_POLICY_SEARCH") == "1":
                return {"available": False, "reason": "disabled for evaluation ablation"}
            try:
                from recova.rag import search_policy as policy_search
                return {"available": True, "results": policy_search(args.query, args.k)}
            except (FileNotFoundError, OSError, ValueError) as exc:
                return {"available": False, "reason": f"Policy index unavailable: {exc}"}
        return [
            Tool("get_payment_event", "Read the payment event", EventInput, get_payment_event),
            Tool("get_subscription_history", "Read retry and outcome history", SubscriptionInput, get_subscription_history),
            Tool("get_customer_segment", "Read customer segment and tenure", CustomerInput, get_customer_segment),
            Tool("check_policy_bounds", "List every action the policy guard allows now, the earliest time for each, and why others are blocked", EmptyInput, check_policy_bounds),
            Tool("get_recovery_probability", "Predict recovery probability from observed historical outcomes",
                 EmptyInput, get_recovery_probability),
            Tool("search_policy", "Search synthetic payment recovery policy clauses", PolicySearchInput, search_policy),
        ]

    def propose(self, event: dict, rules_verdict: str, context: GuardContext,
                decision_id: int | None = None) -> AgentProposal:
        tools = self.tools(event, rules_verdict, context)
        tool_args = {
            "get_payment_event": {"event_id": event["id"]},
            "get_subscription_history": {"subscription_id": event["subscription_id"]},
            "get_customer_segment": {"customer_id": event.get("customer_id")},
            "get_recovery_probability": {}, "search_policy": {"query": "retry cadence and hard decline limits", "k": 5},
            "check_policy_bounds": {},
        }
        # Only the offline mock scripts its tool calls. A real LLM starts with no tool results and
        # chooses its own calls, so agent_trace records decisions the model actually made.
        sequence = [(name, tool_args[name]) for name in
                    getattr(self.provider, "tool_call_sequence", []) if name in tool_args]
        tool_results = []
        for step, (name, args) in enumerate(sequence[: min(self.step_cap, self.tool_budget)], 1):
            tool = next(t for t in tools if t.name == name)
            parsed_args = tool.input_model.model_validate(args)
            try:
                result = tool.function(parsed_args)
            except (ValueError, TypeError, KeyError) as exc:
                result = {"available": False, "reason": str(exc)}
            tool_results.append({"tool": name, "result": result})
            db.insert_agent_trace({"decision_id": decision_id, "step": step, "tool": name,
                                   "args_json": json.dumps(args, sort_keys=True),
                                   "result_json": json.dumps(result, default=str, sort_keys=True)})
        completion = self.provider.complete_json(
            "Propose the recovery action most likely to recover this payment within policy. "
            f"Investigate with the tools first, using at most {self.tool_budget} tool calls in total. "
            "The rules verdict is the safety fallback, not a required answer: you may choose any action "
            "check_policy_bounds allows. Cite only exact clause IDs returned by search_policy; never invent IDs. "
            "When done, return only a JSON object matching this schema: "
            + json.dumps(AgentProposal.model_json_schema(), sort_keys=True),
            [{"role": "user", "content": json.dumps({"event": event, "rules_verdict": rules_verdict,
                                                       "tools": tool_results}, default=str, sort_keys=True)}],
            AgentProposal, tools=tools, purpose="intervention_advisor", event_id=event["id"])
        for offset, call in enumerate(completion.tool_calls, start=len(tool_results) + 1):
            db.insert_agent_trace({"decision_id": decision_id, "step": offset, "tool": call["name"],
                                   "args_json": json.dumps(call.get("arguments", {}), sort_keys=True),
                                   "result_json": json.dumps(call.get("result", {}), default=str, sort_keys=True)})
        return completion.value

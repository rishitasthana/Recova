"""Opt-in live provider smoke test. Never run from pytest or CI."""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pydantic import BaseModel
from recova import db
from recova.llm import Tool
from recova.llm.providers import AnthropicProvider, OpenAICompatProvider


class SmokeOutput(BaseModel):
    ok: bool


class AddArgs(BaseModel):
    left: int
    right: int


class ToolOutput(BaseModel):
    result: int


def add(args: AddArgs) -> dict:
    return {"value": args.left + args.right}


def run_provider(label: str, provider) -> bool:
    print(f"{label}: running one structured-output call and one tool-call round trip")
    started = time.perf_counter()
    structured = provider.complete_json(
        "Return the JSON object {\"ok\":true} and no other content.",
        [{"role": "user", "content": "Return ok true."}], SmokeOutput, purpose="live_smoke_structured")
    structured_ms = round((time.perf_counter() - started) * 1000)
    tool = Tool("add_numbers", "Add two integers", AddArgs, add)
    started = time.perf_counter()
    result = provider.complete_json(
        "Call add_numbers with left=2 and right=3, then return JSON with result=5.",
        [{"role": "user", "content": "Use the add_numbers tool once with 2 and 3."}],
        ToolOutput, tools=[tool], purpose="live_smoke_tool")
    tool_ms = round((time.perf_counter() - started) * 1000)
    if not structured.value.ok or result.value.result != 5 or not result.tool_calls:
        raise RuntimeError(f"{label} smoke output invalid; tool_calls={result.tool_calls}")
    with db.get_connection() as conn:
        rows = conn.execute("SELECT purpose,cost_usd FROM llm_calls WHERE purpose IN (?,?) ORDER BY id DESC LIMIT 2",
                            ("live_smoke_structured", "live_smoke_tool")).fetchall()
    costs = {row["purpose"]: row["cost_usd"] for row in rows}
    print(f"  structured: latency_ms={structured_ms} tokens_in={structured.tokens_in} tokens_out={structured.tokens_out} cost_usd={costs.get('live_smoke_structured', 0):.8f}")
    print(f"  tool round trip: latency_ms={tool_ms} tokens_in={result.tokens_in} tokens_out={result.tokens_out} tool_calls={len(result.tool_calls)} cost_usd={costs.get('live_smoke_tool', 0):.8f}")
    return True


def main() -> int:
    db.init_db()
    attempted = False
    configs = [
        ("Anthropic", "ANTHROPIC_API_KEY", "ANTHROPIC_MODEL", AnthropicProvider),
        ("OpenAI-compatible", "OPENAI_API_KEY", "OPENAI_MODEL", OpenAICompatProvider),
    ]
    keyed = [(label, key_name, model_name, factory) for label, key_name, model_name, factory in configs
             if os.getenv(key_name, "")]
    if not keyed:
        print("skipped: no provider API key configured")
        return 0
    for label, key_name, model_name, factory in keyed:
        key = os.getenv(key_name, "")
        model = os.getenv(model_name) or os.getenv("LLM_MODEL", "")
        if not model:
            print(f"{label}: FAILED: set {model_name} or LLM_MODEL")
            return 1
        attempted = True
        try:
            run_provider(label, factory(api_key=key, model=model))
        except Exception as exc:
            print(f"{label}: FAILED: {type(exc).__name__}: {exc}")
            return 1
    if not attempted:
        print("skipped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Free-tier behaviour: pacing, bounded waits, and never scoring a rules fallback as an LLM answer."""
import json

import httpx
import pytest
from pydantic import BaseModel

from eval import run_eval
from recova.llm import LLMQuotaError, Tool
from recova.llm import providers


class Answer(BaseModel):
    ok: bool


class NoArgs(BaseModel):
    pass


@pytest.fixture
def server(monkeypatch):
    """Queue HTTP replies for the OpenAI-compatible provider and record requests and sleeps."""
    state = {"replies": [], "bodies": [], "sleeps": []}

    def handler(request):
        state["bodies"].append(json.loads(request.content))
        return state["replies"].pop(0)

    real_client = httpx.Client
    monkeypatch.setattr(providers.httpx, "Client",
                        lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs))
    monkeypatch.setattr(providers.time, "sleep", state["sleeps"].append)
    providers.reset_quota_state()
    yield state
    providers.reset_quota_state()


def _reply(content=None, tool_calls=None):
    message = {"content": content, "tool_calls": tool_calls}
    return httpx.Response(200, json={"choices": [{"message": message}], "usage": {}})


def _provider():
    return providers.OpenAICompatProvider(model="m", api_key="test", base_url="http://llm.test", cache_enabled=False)


def test_waits_for_a_short_rate_limit_then_succeeds(test_db, server):
    server["replies"] = [httpx.Response(429, headers={"retry-after": "7"}), _reply('```json\n{"ok": true}\n```')]
    assert _provider().complete_json("s", [{"role": "user", "content": "x"}], Answer).value.ok
    assert server["sleeps"] == [7.0]
    assert server["bodies"][0]["response_format"] == {"type": "json_object"}


def test_long_limit_stops_without_waiting_or_more_requests(test_db, server):
    server["replies"] = [httpx.Response(429, headers={"retry-after": "3600"})]
    for _ in range(2):
        with pytest.raises(LLMQuotaError):
            _provider().complete_json("s", [{"role": "user", "content": "x"}], Answer)
    assert server["sleeps"] == [] and len(server["bodies"]) == 1
    assert providers.quota_exhausted()


def test_tool_round_trip_returns_provider_extras_and_skips_json_mode(test_db, server):
    signature = {"google": {"thought_signature": "abc"}}
    server["replies"] = [
        _reply(tool_calls=[{"id": "1", "function": {"name": "ping", "arguments": "{}"}, "extra_content": signature}]),
        _reply('{"ok": true}'),
    ]
    tool = Tool("ping", "Ping", NoArgs, lambda args: {"pong": True})
    result = _provider().complete_json("s", [{"role": "user", "content": "x"}], Answer, tools=[tool])
    assert result.tool_calls[0]["result"] == {"pong": True}
    assert "response_format" not in server["bodies"][0]
    assert server["bodies"][1]["messages"][2]["tool_calls"][0]["extra_content"] == signature


def test_eval_drops_the_case_that_hit_the_quota(tmp_path, monkeypatch):
    from recova.rag import build_index

    build_index(index_dir=tmp_path / "index", embedder_name="hashing-tfidf")
    monkeypatch.setenv("POLICY_INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    real_run, count = run_eval._run_case, []

    def limited(case, system, robust, **kwargs):
        count.append(case["case_id"])
        if len(count) == 3:
            monkeypatch.setattr(providers, "_quota_exhausted", True)
        return real_run(case, system, robust, **kwargs)

    monkeypatch.setattr(run_eval, "_run_case", limited)
    for name in ("DECISION_MODE", "EVAL_GUARD_ENFORCEMENT", "MOCK_LLM_MODE", "RECOVA_EVAL_NOW", "EMBEDDER",
                 "EVAL_DISABLE_POLICY_SEARCH", "EVAL_DISABLE_PROBABILITY_TOOL"):
        monkeypatch.setenv(name, "cooperative" if name == "MOCK_LLM_MODE" else "")
    assert run_eval.main(["--n", "5", "--seeds", "90001", "--systems", "hybrid", "--allow-missing-model",
                          "--results-root", str(tmp_path / "out")]) == 2
    results = json.loads(next((tmp_path / "out").glob("*/results.json")).read_text(encoding="utf-8"))
    assert results["metadata"]["partial"] is True
    rows = next((tmp_path / "out").glob("*/per_case.csv")).read_text(encoding="utf-8").splitlines()
    assert len(count) == 3 and len(rows) == 3  # header plus two complete cases
    providers.reset_quota_state()

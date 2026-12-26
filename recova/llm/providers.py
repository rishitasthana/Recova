"""Configured structured providers with validation, caching, and audit logging."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from recova import db
from recova.llm import Completion, LLMOutputError, LLMQuotaError, Tool

RATE_LIMIT_RETRIES = 4
MAX_RATE_LIMIT_WAIT_SECONDS = 90.0
_last_request_at = 0.0
_quota_exhausted = False


def quota_exhausted() -> bool:
    """True once a provider has refused requests for longer than we are willing to wait.

    The pipeline falls back to rules when the LLM fails, so an evaluation must check this
    or rules decisions would be scored as LLM decisions.
    """
    return _quota_exhausted


def reset_quota_state() -> None:
    global _quota_exhausted
    _quota_exhausted = False


def _retry_wait(response: httpx.Response, attempt: int) -> float:
    try:
        return float(response.headers["retry-after"])
    except (KeyError, ValueError):
        return 5.0 * 2 ** attempt


def _strip_code_fence(raw: str) -> str:
    """Some models wrap JSON in a Markdown fence even when asked not to."""
    text = raw.strip()
    if text.startswith("```") and text.endswith("```") and "\n" in text:
        return text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return text


def _tool_schema(tool: Tool) -> dict:
    return {"name": tool.name, "description": tool.description,
            "input_schema": tool.input_model.model_json_schema()}


class BaseProvider:
    name = "base"

    def __init__(self, model: str | None = None, timeout: float | None = None,
                 cache_enabled: bool | None = None, cache_dir: str | None = None) -> None:
        self.model = model or os.getenv("LLM_MODEL", "")
        if not self.model:
            raise ValueError("LLM_MODEL must be set")
        self.timeout = timeout or float(os.getenv("LLM_TIMEOUT", "30"))
        self.cache_enabled = (os.getenv("LLM_CACHE", "true").lower() not in {"0", "false", "no"}
                              if cache_enabled is None else cache_enabled)
        self.cache_dir = Path(cache_dir or os.getenv("LLM_CACHE_DIR", "data/llm_cache"))

    def _request_json(self, system: str, messages: list[dict], schema: type[BaseModel],
                      tools: list[Tool] | None) -> tuple[str, int, int, list[dict]]:
        raise NotImplementedError

    def _post(self, url: str, body: dict, headers: dict) -> dict:
        """POST with optional pacing (LLM_MIN_INTERVAL_SECONDS) and bounded waits on 429 and 503."""
        global _last_request_at, _quota_exhausted
        if _quota_exhausted:
            raise LLMQuotaError("LLM quota already exhausted in this run")
        interval = float(os.getenv("LLM_MIN_INTERVAL_SECONDS") or 0)
        with httpx.Client(timeout=self.timeout) as client:
            for attempt in range(RATE_LIMIT_RETRIES + 1):
                pause = _last_request_at + interval - time.monotonic()
                if interval and pause > 0:
                    time.sleep(pause)
                _last_request_at = time.monotonic()
                response = client.post(url, json=body, headers=headers)
                if response.status_code not in {429, 503}:
                    response.raise_for_status()
                    return response.json()
                wait = _retry_wait(response, attempt)
                if attempt == RATE_LIMIT_RETRIES or wait > MAX_RATE_LIMIT_WAIT_SECONDS:
                    break
                time.sleep(wait)
        _quota_exhausted = True
        raise LLMQuotaError(f"HTTP {response.status_code} from the provider after waiting: {response.text[:300]}")

    def _cache_path(self, prompt_data: dict, messages: list[dict]) -> Path:
        encoded = json.dumps({**prompt_data, "messages": messages}, sort_keys=True, separators=(",", ":"))
        return self.cache_dir / f"step-{hashlib.sha256(encoded.encode()).hexdigest()}.json"

    def _cost(self, tokens_in: int, tokens_out: int) -> float:
        price = _load_prices().get(self.name, {}).get(self.model, {})
        return (tokens_in * price.get("input_per_million", 0) +
                tokens_out * price.get("output_per_million", 0)) / 1_000_000

    def complete_json(self, system: str, messages: list[dict], schema: type[BaseModel],
                      tools: list[Tool] | None = None, *, purpose: str = "general",
                      event_id: int | None = None) -> Completion:
        prompt_data = {"provider": self.name, "model": self.model, "system": system,
                       "messages": messages, "tools": [_tool_schema(t) for t in tools or []],
                       "schema": schema.model_json_schema()}
        encoded = json.dumps(prompt_data, sort_keys=True, separators=(",", ":"))
        prompt_hash = hashlib.sha256(encoded.encode()).hexdigest()
        started = time.perf_counter()
        raw = ""
        tokens_in = tokens_out = 0
        tool_calls: list[dict] = []
        validated = False
        value: BaseModel | None = None
        cached = False
        # Every attempt is billed, so tokens accumulate across attempts, including failed ones.
        for attempt in range(3):
            try:
                call_messages = list(messages)
                transcript: list[dict] = []
                raw = ""
                pending: list[tuple[Path, list]] = []
                all_cached = True
                for _step in range(7):
                    # Cache each request, keyed by the conversation so far. Tools always run again, so
                    # different tool results (ablations, history) can never reuse a stale final answer.
                    step_path = self._cache_path(prompt_data, call_messages)
                    if self.cache_enabled and step_path.exists():
                        reply = json.loads(step_path.read_text(encoding="utf-8"))["reply"]
                    else:
                        all_cached = False
                        reply = list(self._request_json(system, call_messages, schema, tools))
                        pending.append((step_path, reply))
                    raw, step_in, step_out, returned_calls = reply
                    tokens_in += step_in
                    tokens_out += step_out
                    if not returned_calls:
                        break
                    if not tools:
                        raise ValueError("Provider requested tools but no tools were supplied")
                    if len(transcript) + len(returned_calls) > 6:
                        raise ValueError("Tool budget of six calls exceeded")
                    tool_results = []
                    for call in returned_calls:
                        tool = next((item for item in tools if item.name == call["name"]), None)
                        if tool is None:
                            result = {"available": False, "reason": "unknown tool"}
                            args = call.get("arguments", {})
                        else:
                            args = call.get("arguments", {})
                            if isinstance(args, str):
                                args = json.loads(args)
                            try:
                                parsed_args = tool.input_model.model_validate(args)
                                result = tool.function(parsed_args)
                            except (ValidationError, ValueError, TypeError, KeyError) as exc:
                                result = {"available": False, "reason": str(exc)}
                        transcript.append({"name": call["name"], "arguments": args, "result": result})
                        tool_results.append((call, result))
                    if self.name == "anthropic":
                        assistant_blocks = [{"type": "tool_use", "id": call.get("id", f"tool_{i}"),
                                             "name": call["name"], "input": call.get("arguments", {})}
                                            for i, call in enumerate(returned_calls)]
                        call_messages.append({"role": "assistant", "content": assistant_blocks})
                        call_messages.append({"role": "user", "content": [
                            {"type": "tool_result", "tool_use_id": call.get("id", f"tool_{i}"),
                             "content": json.dumps(result, default=str)}
                            for i, (call, result) in enumerate(tool_results)]})
                    else:
                        raw_calls = []
                        for i, call in enumerate(returned_calls):
                            arguments = call.get("arguments", {})
                            # extra_content carries Gemini thought signatures, which must be sent back.
                            extra = {"extra_content": call["extra_content"]} if call.get("extra_content") else {}
                            raw_calls.append({**extra, "id": call.get("id", f"tool_{i}"), "type": "function",
                                              "function": {"name": call["name"],
                                                           "arguments": arguments if isinstance(arguments, str)
                                                           else json.dumps(arguments)}})
                        call_messages.append({"role": "assistant", "content": None,
                                              "tool_calls": raw_calls})
                        call_messages.extend({"role": "tool", "tool_call_id": call.get("id", f"tool_{i}"),
                                              "content": json.dumps(result, default=str)}
                                             for i, (call, result) in enumerate(tool_results))
                else:
                    raise ValueError("Tool call step cap of six exceeded")
                tool_calls = transcript
                parsed = json.loads(_strip_code_fence(raw))
                value = schema.model_validate(parsed)
                validated = True
                cached = all_cached
                if self.cache_enabled and pending:
                    self.cache_dir.mkdir(parents=True, exist_ok=True)
                    for step_path, reply in pending:
                        step_path.write_text(json.dumps({"reply": reply}, sort_keys=True), encoding="utf-8")
                break
            except (json.JSONDecodeError, ValidationError, KeyError, TypeError, ValueError) as exc:
                if attempt == 2:
                    latency_ms = round((time.perf_counter() - started) * 1000)
                    db.log_llm_call({"event_id": event_id, "purpose": purpose, "provider": self.name,
                                     "model": self.model, "prompt_hash": prompt_hash,
                                     "tokens_in": tokens_in, "tokens_out": tokens_out,
                                     "latency_ms": latency_ms, "cost_usd": self._cost(tokens_in, tokens_out),
                                     "validated": False, "output_json": raw})
                    raise LLMOutputError(f"Invalid structured output after 3 attempts: {exc}") from exc
            except Exception as exc:
                latency_ms = round((time.perf_counter() - started) * 1000)
                db.log_llm_call({"event_id": event_id, "purpose": purpose, "provider": self.name,
                                 "model": self.model, "prompt_hash": prompt_hash,
                                 "tokens_in": tokens_in, "tokens_out": tokens_out,
                                 "latency_ms": latency_ms, "cost_usd": self._cost(tokens_in, tokens_out),
                                 "validated": False,
                                 "output_json": json.dumps({"error": str(exc)})})
                raise
        latency_ms = round((time.perf_counter() - started) * 1000)
        cost = self._cost(tokens_in, tokens_out)
        output_json = value.model_dump_json() if value is not None else raw
        db.log_llm_call({"event_id": event_id, "purpose": purpose, "provider": self.name,
                         "model": self.model, "prompt_hash": prompt_hash, "tokens_in": tokens_in,
                         "tokens_out": tokens_out, "latency_ms": latency_ms, "cost_usd": cost,
                         "validated": validated, "output_json": output_json})
        return Completion(value=value, tokens_in=tokens_in, tokens_out=tokens_out,
                          tool_calls=tool_calls, prompt_hash=prompt_hash, cached=cached)


def _load_prices() -> dict:
    path = Path(os.getenv("LLM_PRICE_TABLE", "data/llm_prices.json"))
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


class MockProvider(BaseProvider):
    """Deterministic offline provider. This is NOT a real LLM."""
    name = "mock-not-a-real-llm"

    def __init__(self, mode: str = "cooperative", **kwargs: Any) -> None:
        kwargs.setdefault("model", "mock-deterministic")
        super().__init__(**kwargs)
        if mode not in {"cooperative", "cooperative-with-tools", "adversarial"}:
            raise ValueError("MockProvider mode must be cooperative, cooperative-with-tools, or adversarial")
        self.mode = mode
        self.scripted_responses: list[str] = []
        self.scripted_tool_calls: list[dict] = []
        # The advisor consumes this deterministic scripted tool-call sequence offline.
        if mode == "cooperative-with-tools":
            self.tool_call_sequence = ["get_subscription_history", "check_policy_bounds",
                                       "search_policy", "get_recovery_probability"]
        else:
            self.tool_call_sequence = ["get_payment_event", "get_subscription_history",
                                       "get_customer_segment", "get_recovery_probability",
                                       "search_policy", "check_policy_bounds"]

    def _request_json(self, system: str, messages: list[dict], schema: type[BaseModel],
                      tools: list[Tool] | None) -> tuple[str, int, int, list[dict]]:
        if self.scripted_tool_calls:
            return "", 24, 8, [self.scripted_tool_calls.pop(0)]
        if self.scripted_responses:
            raw = self.scripted_responses.pop(0)
            return raw, 40, 20, []
        fields = schema.model_fields
        vals: dict[str, Any] = {}
        for key, field in fields.items():
            ann = field.annotation
            if key in {"classification", "decline_class"}:
                vals[key] = "soft"
            elif key == "subtype":
                vals[key] = "unknown"
            elif key == "confidence":
                vals[key] = 0.95 if self.mode in {"cooperative", "cooperative-with-tools"} else 0.99
            elif key in {"rationale", "rationale_text"}:
                vals[key] = "Transient issuer response; use a bounded recovery action."
            elif key == "action":
                vals[key] = "retry_scheduled" if self.mode in {"cooperative", "cooperative-with-tools"} else "retry_now"
            elif key == "retry_at":
                vals[key] = "2099-01-01T00:00:00+00:00" if self.mode == "adversarial" else None
            elif key == "channel":
                vals[key] = "email"
            elif key == "policy_citations":
                if self.mode == "adversarial":
                    vals[key] = ["FAKE-POLICY-999"]
                else:
                    citations = []
                    for message in reversed(messages):
                        try:
                            payload = json.loads(message.get("content", "{}"))
                        except (json.JSONDecodeError, TypeError):
                            continue
                        for item in payload.get("tools", []):
                            if item.get("tool") == "search_policy":
                                citations = [result["id"] for result in
                                             item.get("result", {}).get("results", [])[:1]]
                                break
                        if citations:
                            break
                    vals[key] = citations
            elif key == "text":
                vals[key] = ("Guaranteed 50% discount!" if self.mode == "adversarial"
                             else "Please review your payment. {{PAYMENT_LINK}}")
            elif key == "result":
                vals[key] = 0
                for message in reversed(messages):
                    if message.get("role") == "tool":
                        try:
                            vals[key] = json.loads(message["content"]).get("value", 0)
                        except (json.JSONDecodeError, AttributeError):
                            pass
                        break
            elif ann is str:
                vals[key] = "mock response"
            elif ann is float:
                vals[key] = 0.5
            elif ann is int:
                vals[key] = 0
            elif ann is bool:
                vals[key] = False
            elif getattr(ann, "__origin__", None) is list:
                vals[key] = []
            elif ann is type(None):
                vals[key] = None
        return json.dumps(vals), 40, 20, []


class OpenAICompatProvider(BaseProvider):
    name = "openai-compatible"

    def __init__(self, api_key: str | None = None, base_url: str | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")

    def _request_json(self, system: str, messages: list[dict], schema: type[BaseModel],
                      tools: list[Tool] | None) -> tuple[str, int, int, list[dict]]:
        body = {"model": self.model, "temperature": 0,
                "messages": [{"role": "system", "content": system}, *messages]}
        # Several OpenAI-compatible servers reject JSON mode combined with tools. The prompt states the
        # schema and the reply is validated either way.
        if not tools:
            body["response_format"] = {"type": "json_object"}
        else:
            body["tools"] = [{"type": "function", "function": {
                "name": t.name, "description": t.description,
                "parameters": t.input_model.model_json_schema()}} for t in tools]
        data = self._post(f"{self.base_url}/chat/completions", body,
                          {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})
        choice = data["choices"][0]["message"]
        calls = [{"id": c.get("id"), "name": c["function"]["name"], "arguments": c["function"]["arguments"],
                  **({"extra_content": c["extra_content"]} if c.get("extra_content") else {})}
                 for c in choice.get("tool_calls") or []]
        usage = data.get("usage", {})
        return choice.get("content") or "{}", usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), calls


class AnthropicProvider(BaseProvider):
    name = "anthropic"

    def __init__(self, api_key: str | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY", "")

    def _request_json(self, system: str, messages: list[dict], schema: type[BaseModel],
                      tools: list[Tool] | None) -> tuple[str, int, int, list[dict]]:
        body = {"model": self.model, "max_tokens": 2048, "temperature": 0,
                "system": system, "messages": messages}
        if tools:
            body["tools"] = [_tool_schema(t) for t in tools]
        data = self._post("https://api.anthropic.com/v1/messages", body,
                          {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"})
        blocks = data.get("content", [])
        text = next((b.get("text", "") for b in blocks if b.get("type") == "text"), "{}")
        calls = [{"id": b["id"], "name": b["name"], "arguments": b["input"]}
                 for b in blocks if b.get("type") == "tool_use"]
        usage = data.get("usage", {})
        return text, usage.get("input_tokens", 0), usage.get("output_tokens", 0), calls


def provider_from_env() -> BaseProvider:
    name = os.getenv("LLM_PROVIDER", "mock").lower()
    model = os.getenv("LLM_MODEL")
    if name == "mock":
        return MockProvider(model=model or "mock-deterministic", mode=os.getenv("MOCK_LLM_MODE", "cooperative"))
    if name in {"openai", "openai-compatible"}:
        return OpenAICompatProvider(model=model)
    if name == "anthropic":
        return AnthropicProvider(model=model)
    raise ValueError(f"Unsupported LLM_PROVIDER: {name}")

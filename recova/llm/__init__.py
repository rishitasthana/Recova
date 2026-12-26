"""Provider contracts and structured completion metadata."""
from dataclasses import dataclass, field
from typing import Any, Protocol
from pydantic import BaseModel


class LLMOutputError(RuntimeError):
    """Provider output could not be parsed and validated after retries."""


class LLMQuotaError(RuntimeError):
    """The provider's rate or daily limit is exhausted; waiting briefly will not help."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_model: type[BaseModel]
    function: Any


@dataclass
class Completion:
    value: BaseModel
    tokens_in: int = 0
    tokens_out: int = 0
    tool_calls: list[dict] = field(default_factory=list)
    prompt_hash: str = ""
    cached: bool = False


class LLMProvider(Protocol):
    name: str
    model: str

    def complete_json(self, system: str, messages: list[dict], schema: type[BaseModel],
                      tools: list[Tool] | None = None, *, purpose: str = "general",
                      event_id: int | None = None) -> Completion: ...

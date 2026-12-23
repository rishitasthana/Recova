"""Provider interfaces. MockProvider is deterministic and is not a real LLM."""
from typing import Protocol

from pydantic import BaseModel


class LLMProvider(Protocol):
    name: str
    model: str

    def complete(self, prompt: str, output_type: type[BaseModel]) -> BaseModel: ...


class MockProvider:
    """Offline deterministic structured output provider; not a real LLM."""
    name = "mock"
    model = "mock-deterministic"

    def complete(self, prompt: str, output_type: type[BaseModel]) -> BaseModel:
        fields = output_type.model_fields
        values = {}
        for key, field in fields.items():
            if field.annotation is str:
                values[key] = "mock response"
            elif field.annotation is float:
                values[key] = 0.5
            elif field.annotation is int:
                values[key] = 0
            elif field.annotation is bool:
                values[key] = False
        return output_type.model_validate(values)

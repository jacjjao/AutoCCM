from __future__ import annotations

import json
from typing import Any

from autoccm.contracts import DeviceCodeRequest
from autoccm.llm_client import BaseLLMClient, LLMUnavailableError
from autoccm.models import LLMResponse


class FakeLLM(BaseLLMClient):
    """Return queued answers and record what would have been sent."""

    def __init__(self, *answers: Any) -> None:
        self.answers = list(answers)
        self.calls: list[dict[str, Any]] = []

    def generate(self, messages, *, json_schema=None, allow_web_search=False, spec_file=None) -> LLMResponse:
        self.calls.append(
            {
                "messages": [dict(item) for item in messages],
                "json_schema": json_schema,
                "allow_web_search": allow_web_search,
                "spec_file": spec_file,
            }
        )
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return LLMResponse(output=answer)

    def text(self, index: int = -1) -> str:
        return "\n".join(item["content"] for item in self.calls[index]["messages"])


UNAVAILABLE = LLMUnavailableError("the language model request failed")


def device_answer(source: str = "def Temperature_I():\n    return 25.0", **overrides: Any) -> str:
    return json.dumps(
        {
            "function_source": source,
            "module_imports": "",
            "python_packages": [],
            "missing_connection_info": [],
            "invalid_behavior": "",
            **overrides,
        }
    )


def device_arguments(**overrides: Any) -> dict[str, Any]:
    return {
        "workflow_id": "wf-1",
        "model": "Sensor",
        "feature": {
            "name": "Temperature-I",
            "kind": "IDF",
            "function_name": "Temperature_I",
            "parameters": [{"type": "float", "min": 0, "max": 100, "unit": "C"}],
        },
        "behavior": "Return a temperature",
        **overrides,
    }


def device_request(**overrides: Any) -> DeviceCodeRequest:
    return DeviceCodeRequest.model_validate(device_arguments(**overrides))

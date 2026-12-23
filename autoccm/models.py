from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class LLMAction:
    type: str
    queries: tuple[str, ...] = ()


@dataclass(frozen=True)
class LLMResponse:
    """Provider-neutral model answer; stays inside the process."""

    output: str = field(repr=False)
    actions: tuple[LLMAction, ...] = ()
    usage: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GeneratedDeviceCode:
    function_source: str
    module_imports: str = ""
    python_packages: tuple[str, ...] = ()
    missing_connection_info: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class GeneratedJoinFunction:
    code: str
    function_name: str

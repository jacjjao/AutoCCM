"""Environment-backed settings for the AutoCCM package and its MCP server."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_OPENAI_MODEL = "gpt-5.1"
DEFAULT_LLM_TIMEOUT_SECONDS = 90.0
DEFAULT_LLM_MAX_RETRIES = 1
DEFAULT_JF_TEST_TIMEOUT_SECONDS = 10


class ConfigError(ValueError):
    """An environment value is missing or malformed; the message names only the variable."""


@dataclass(frozen=True)
class AutoCCMConfig:
    openai_api_key: str = field(default="", repr=False)
    openai_model: str = DEFAULT_OPENAI_MODEL
    openai_base_url: str = ""
    llm_timeout_seconds: float = DEFAULT_LLM_TIMEOUT_SECONDS
    llm_max_retries: int = DEFAULT_LLM_MAX_RETRIES
    # Server-side switch.  A request must also ask for search; neither alone is enough.
    allow_web_search: bool = False

    @classmethod
    def from_env(cls) -> "AutoCCMConfig":
        return cls(
            openai_api_key=_secret("OPENAI_API_KEY"),
            openai_model=os.environ.get("OPENAI_MODEL", "").strip() or DEFAULT_OPENAI_MODEL,
            openai_base_url=os.environ.get("OPENAI_BASE_URL", "").strip(),
            llm_timeout_seconds=_number("AUTOCCM_LLM_TIMEOUT_SECONDS", DEFAULT_LLM_TIMEOUT_SECONDS, 1, 600),
            llm_max_retries=int(_number("AUTOCCM_LLM_MAX_RETRIES", DEFAULT_LLM_MAX_RETRIES, 0, 5)),
            allow_web_search=_flag("AUTOCCM_ALLOW_WEB_SEARCH"),
        )


def _secret(name: str) -> str:
    direct = os.environ.get(name, "").strip()
    path = os.environ.get(f"{name}_FILE", "").strip()
    if direct and path:
        raise ConfigError(f"conflicting secret sources: {name}")
    if not path:
        return direct
    try:
        value = Path(path).read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise ConfigError(f"unable to read secret file: {name}_FILE") from exc
    if not value:
        raise ConfigError(f"secret file is empty: {name}_FILE")
    return value


def _number(name: str, default: float, minimum: float, maximum: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"invalid configuration: {name}") from exc
    if not minimum <= value <= maximum:
        raise ConfigError(f"invalid configuration: {name}")
    return value


def _flag(name: str) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if raw in {"", "0", "false", "no", "off"}:
        return False
    if raw in {"1", "true", "yes", "on"}:
        return True
    raise ConfigError(f"invalid configuration: {name}")

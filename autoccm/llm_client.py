from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any

from .config import AutoCCMConfig
from .models import LLMAction, LLMResponse

logger = logging.getLogger(__name__)

Message = Mapping[str, str]


class LLMUnavailableError(RuntimeError):
    """The provider call failed.  The message never contains provider text."""


class BaseLLMClient(ABC):
    """
    所有 LLM 模型客戶端的抽象基底類別。
    新增其他模型（如 Gemini、Claude、地端模型）時繼承此類別，
    實作 generate 方法並統一回傳 LLMResponse。
    """

    @abstractmethod
    def generate(
        self,
        messages: Sequence[Message],
        *,
        json_schema: Mapping[str, Any] | None = None,
        allow_web_search: bool = False,
        spec_file: str | None = None,
    ) -> LLMResponse:
        """Return one answer or raise :class:`LLMUnavailableError`."""
        raise NotImplementedError


class OpenAIClient(BaseLLMClient):
    """OpenAI Responses API 的 LLM 客戶端實作。"""

    def __init__(self, config: AutoCCMConfig, *, client: Any = None) -> None:
        self.model = config.openai_model
        if client is not None:
            self._client = client
            return
        if not config.openai_api_key:
            raise LLMUnavailableError("OPENAI_API_KEY is not configured")
        from openai import OpenAI

        self._client = OpenAI(
            api_key=config.openai_api_key,
            base_url=config.openai_base_url or "https://api.openai.com/v1",
            timeout=config.llm_timeout_seconds,
            max_retries=config.llm_max_retries,
        )

    def generate(
        self,
        messages: Sequence[Message],
        *,
        json_schema: Mapping[str, Any] | None = None,
        allow_web_search: bool = False,
        spec_file: str | None = None,
    ) -> LLMResponse:
        """
        呼叫 Responses API。網路搜尋只在 allow_web_search 為 True 時啟用；
        提供 spec_file 時改用 file_search，並在結束後刪除雲端暫存資源。
        """
        vector_store_id = file_id = None
        try:
            # ``store=False``: the provider must not keep prompts or generated code.
            kwargs: dict[str, Any] = {
                "model": self.model,
                "input": [dict(item) for item in messages],
                "store": False,
            }
            if json_schema is not None:
                kwargs["text"] = {"format": dict(json_schema)}
            if spec_file:
                file_id, vector_store_id = self._upload_spec(spec_file)
                kwargs["tools"] = [{"type": "file_search", "vector_store_ids": [vector_store_id]}]
            elif allow_web_search:
                kwargs["tools"] = [{"type": "web_search"}]
            return _simplify_response(self._client.responses.create(**kwargs))
        except LLMUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001 - provider text must not cross this boundary
            logger.warning("LLM request failed: %s", type(exc).__name__)
            raise LLMUnavailableError("the language model request failed") from exc
        finally:
            self._release_spec(file_id, vector_store_id)

    def _upload_spec(self, spec_file: str) -> tuple[str, str]:
        with open(spec_file, "rb") as stream:
            file_id = self._client.files.create(file=stream, purpose="assistants").id
        vector_store_id = None
        try:
            vector_store_id = self._client.vector_stores.create(name="IoTtalk Temp Spec Store").id
            status = self._client.vector_stores.files.create_and_poll(
                vector_store_id=vector_store_id,
                file_id=file_id,
            ).status
            if status != "completed":
                raise LLMUnavailableError("the specification file could not be indexed")
        except Exception:
            self._release_spec(file_id, vector_store_id)
            raise
        return file_id, vector_store_id

    def _release_spec(self, file_id: str | None, vector_store_id: str | None) -> None:
        try:
            if vector_store_id:
                self._client.vector_stores.delete(vector_store_id)
            if file_id:
                self._client.files.delete(file_id)
        except Exception as exc:  # noqa: BLE001 - cleanup is best effort
            logger.warning("temporary provider resource was not deleted: %s", type(exc).__name__)


def _simplify_response(raw: Any) -> LLMResponse:
    data = raw.model_dump(warnings=False) if hasattr(raw, "model_dump") else raw
    if not isinstance(data, Mapping):
        raise LLMUnavailableError("the language model returned an unreadable response")
    if data.get("status") in {"failed", "cancelled"}:
        raise LLMUnavailableError("the language model did not complete the request")
    actions: list[LLMAction] = []
    text: list[str] = []
    for item in data.get("output") or []:
        if item.get("type") == "web_search_call":
            action = item.get("action") or {}
            actions.append(LLMAction(str(action.get("type") or "search"), tuple(action.get("queries") or ())))
        elif item.get("type") == "message" and item.get("role") == "assistant":
            text.extend(
                str(block.get("text") or "")
                for block in item.get("content") or []
                if block.get("type") == "output_text"
            )
    return LLMResponse(output="".join(text), actions=tuple(actions), usage=dict(data.get("usage") or {}))


def create_llm_client(config: AutoCCMConfig, provider: str = "openai") -> BaseLLMClient:
    """工廠函式：新增其他 provider 時於此擴充。"""
    if provider.strip().lower() == "openai":
        return OpenAIClient(config)
    raise ValueError(f"不支援的 LLM provider: {provider}")

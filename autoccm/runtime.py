"""State shared by the tools of one server process."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field

from .config import AutoCCMConfig
from .llm_client import BaseLLMClient, create_llm_client
from .services import DeviceHistory, JoinFunctionHistory
from .storage import DeviceRecord, JoinFunctionRecord, WorkflowHistory


@dataclass
class ServerRuntime:
    config: AutoCCMConfig
    client_factory: Callable[[AutoCCMConfig], BaseLLMClient] = create_llm_client
    device_history: DeviceHistory = field(default_factory=WorkflowHistory[DeviceRecord])
    join_function_history: JoinFunctionHistory = field(default_factory=WorkflowHistory[JoinFunctionRecord])
    _client: BaseLLMClient | None = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def llm_client(self) -> BaseLLMClient:
        """Create the client on first use, so that the server starts without a key."""
        with self._lock:
            if self._client is None:
                self._client = self.client_factory(self.config)
            return self._client

    def clear(self) -> None:
        self.device_history.clear()
        self.join_function_history.clear()

"""Workflow-scoped, in-memory generation history.

Nothing is written to disk.  A record is reachable only through the workflow,
model, feature and generation ID that created it, so features with the same
name in different workflows (or models) never see or overwrite each other.
History disappears when the workflow is cleared, when it has been idle for
``ttl_seconds``, or when the process exits.
"""

from __future__ import annotations

import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Generic, TypeVar

from .models import GeneratedDeviceCode

DEFAULT_TTL_SECONDS = 3600.0
MAX_WORKFLOWS = 256
MAX_RECORDS_PER_ITEM = 10


class HistoryNotFoundError(LookupError):
    """The generation ID does not belong to this workflow item."""


@dataclass(frozen=True)
class DeviceRecord:
    generation_id: str
    code: GeneratedDeviceCode = field(repr=False)
    # The diagnostic that this record answers; empty for the first generation.
    error: str = field(default="", repr=False)


@dataclass(frozen=True)
class JoinFunctionRecord:
    generation_id: str
    code: str = field(repr=False)
    function_name: str = "run"
    error: str = field(default="", repr=False)
    error_type: str = "runtime_error"


RecordT = TypeVar("RecordT", DeviceRecord, JoinFunctionRecord)
ItemKey = tuple[str, ...]


def new_generation_id() -> str:
    return f"gen_{secrets.token_hex(8)}"


@dataclass
class _Workflow(Generic[RecordT]):
    touched_at: float
    items: dict[ItemKey, list[RecordT]] = field(default_factory=dict)


class WorkflowHistory(Generic[RecordT]):
    def __init__(
        self,
        *,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl = ttl_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._workflows: dict[str, _Workflow[RecordT]] = {}

    def start(self, workflow_id: str, key: ItemKey, record: RecordT) -> None:
        """Begin a new history for one item, replacing any earlier one."""
        with self._lock:
            self._workflow(workflow_id).items[key] = [record]

    def append(self, workflow_id: str, key: ItemKey, previous_id: str, record: RecordT) -> None:
        with self._lock:
            records = self._records(workflow_id, key, previous_id)
            records.append(record)
            # Keep the original generation and the most recent corrections.
            if len(records) > MAX_RECORDS_PER_ITEM:
                del records[1]

    def load(self, workflow_id: str, key: ItemKey, generation_id: str) -> tuple[RecordT, ...]:
        """Return the history that ends at ``generation_id``, which must be the latest."""
        with self._lock:
            return tuple(self._records(workflow_id, key, generation_id))

    def clear(self, workflow_id: str | None = None) -> None:
        with self._lock:
            if workflow_id is None:
                self._workflows.clear()
            else:
                self._workflows.pop(workflow_id, None)

    def _records(self, workflow_id: str, key: ItemKey, generation_id: str) -> list[RecordT]:
        self._purge()
        workflow = self._workflows.get(workflow_id)
        records = workflow.items.get(key) if workflow is not None else None
        if workflow is None or not records or records[-1].generation_id != generation_id:
            raise HistoryNotFoundError("generation history was not found")
        workflow.touched_at = self._clock()
        return records

    def _workflow(self, workflow_id: str) -> _Workflow[RecordT]:
        self._purge()
        workflow = self._workflows.get(workflow_id)
        if workflow is None:
            while len(self._workflows) >= MAX_WORKFLOWS:
                self._workflows.pop(min(self._workflows, key=lambda item: self._workflows[item].touched_at))
            workflow = self._workflows[workflow_id] = _Workflow(self._clock())
        workflow.touched_at = self._clock()
        return workflow

    def _purge(self) -> None:
        now = self._clock()
        for name in [name for name, item in self._workflows.items() if now - item.touched_at > self._ttl]:
            del self._workflows[name]

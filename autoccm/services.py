"""The six AutoCCM operations, independent of the MCP transport.

Each operation receives the language-model client and, where needed, the
history store explicitly.  Expected failures are returned as results with a
fixed ``error_code``; provider text never appears in them.
"""

from __future__ import annotations

from typing import Any, Literal

from .config import DEFAULT_JF_TEST_TIMEOUT_SECONDS
from .contracts import (
    DeviceCodeRequest,
    DeviceCodeResult,
    DeviceSearchResult,
    ErrorCode,
    JoinFunctionResult,
    JoinFunctionSpec,
    JoinFunctionTestResult,
    MissingConnectionInfo,
)
from .executor import run_jf_test
from .llm_client import BaseLLMClient, LLMUnavailableError
from .models import GeneratedDeviceCode
from .parsers import (
    InvalidBehaviorError,
    OutputContractError,
    find_main_functions,
    parse_device_code,
    parse_join_function_output,
    parse_url_list,
)
from .prompt_builder import Messages, build_device_messages, build_join_function_messages, build_search_messages
from .prompts import CODE_GENERATION_SCHEMA
from .storage import (
    DeviceRecord,
    HistoryNotFoundError,
    ItemKey,
    JoinFunctionRecord,
    WorkflowHistory,
    new_generation_id,
)

MAX_SEARCH_URLS = 3

DeviceHistory = WorkflowHistory[DeviceRecord]
JoinFunctionHistory = WorkflowHistory[JoinFunctionRecord]

_FAILURES: tuple[tuple[type[Exception], ErrorCode], ...] = (
    (InvalidBehaviorError, "invalid_behavior"),
    (OutputContractError, "generation_invalid"),
    (LLMUnavailableError, "llm_unavailable"),
    (HistoryNotFoundError, "history_not_found"),
)
_EXPECTED = tuple(kind for kind, _code in _FAILURES)
_SEARCH_DENIED = "web search is not authorized"


def _failure(exc: Exception) -> dict[str, Any]:
    code = next(code for kind, code in _FAILURES if isinstance(exc, kind))
    return {"success": False, "error_code": code, "error": str(exc)[:1000]}


def _device_key(request: DeviceCodeRequest) -> ItemKey:
    return (request.model, request.feature.kind, request.feature.name)


# =============================================================================
# Device Feature (IDF / ODF)
# =============================================================================


def search_device_urls(
    device: str,
    *,
    llm_client: BaseLLMClient,
    allow_web_search: bool,
) -> DeviceSearchResult:
    """Search for library examples first, then for the datasheet."""
    if not allow_web_search:
        return DeviceSearchResult(success=False, error_code="search_not_authorized", error=_SEARCH_DENIED)
    try:
        for search_type in ("code", "spec"):
            response = llm_client.generate(build_search_messages(device, search_type), allow_web_search=True)
            urls = parse_url_list(response.output)[:MAX_SEARCH_URLS]
            if urls:
                return DeviceSearchResult(success=True, urls=tuple(urls))
    except LLMUnavailableError as exc:
        return DeviceSearchResult(**_failure(exc))
    return DeviceSearchResult(success=False, error_code="search_empty", error="no source was found")


def generate_device_code(
    request: DeviceCodeRequest,
    *,
    llm_client: BaseLLMClient,
    history: DeviceHistory,
    spec_file: str | None = None,
) -> DeviceCodeResult:
    """Generate one function and begin a new history for this workflow item.

    ``spec_file`` is a local path and therefore only available to library users;
    the MCP server does not expose it.
    """
    try:
        code = _generate_device(request, build_device_messages(request), llm_client, spec_file)
    except _EXPECTED as exc:
        return DeviceCodeResult(**_failure(exc))
    record = DeviceRecord(new_generation_id(), code)
    history.start(request.workflow_id, _device_key(request), record)
    return _device_result(record)


def fix_device_code(
    request: DeviceCodeRequest,
    generation_id: str,
    error: str,
    *,
    llm_client: BaseLLMClient,
    history: DeviceHistory,
    spec_file: str | None = None,
) -> DeviceCodeResult:
    """Correct the latest generation of this workflow item from a validation diagnostic."""
    key = _device_key(request)
    try:
        records = history.load(request.workflow_id, key, generation_id)
        code = _generate_device(request, build_device_messages(request, records, error), llm_client, spec_file)
        record = DeviceRecord(new_generation_id(), code, error)
        history.append(request.workflow_id, key, generation_id, record)
    except _EXPECTED as exc:
        return DeviceCodeResult(**_failure(exc))
    return _device_result(record)


def _generate_device(
    request: DeviceCodeRequest,
    messages: Messages,
    llm_client: BaseLLMClient,
    spec_file: str | None,
) -> GeneratedDeviceCode:
    response = llm_client.generate(
        messages,
        json_schema=CODE_GENERATION_SCHEMA,
        allow_web_search=request.allow_web_search,
        spec_file=spec_file,
    )
    return parse_device_code(response.output, request.feature)


def _device_result(record: DeviceRecord) -> DeviceCodeResult:
    code = record.code
    return DeviceCodeResult(
        success=True,
        generation_id=record.generation_id,
        function_source=code.function_source,
        module_imports=code.module_imports,
        python_packages=code.python_packages,
        missing_connection_info=tuple(
            MissingConnectionInfo(name=name, hint=hint) for name, hint in code.missing_connection_info
        ),
    )


# =============================================================================
# Join Function
# =============================================================================


def generate_join_function(
    workflow_id: str,
    spec: JoinFunctionSpec,
    *,
    llm_client: BaseLLMClient,
    history: JoinFunctionHistory,
) -> JoinFunctionResult:
    try:
        code = parse_join_function_output(llm_client.generate(build_join_function_messages(spec)).output)
    except _EXPECTED as exc:
        return JoinFunctionResult(**_failure(exc))
    record = JoinFunctionRecord(new_generation_id(), code.code, code.function_name)
    history.start(workflow_id, (spec.name,), record)
    return _join_result(record)


def test_join_function(
    code: str,
    test_input: Any,
    expected_return: Any,
    *,
    function_name: str = "",
    timeout_seconds: float = DEFAULT_JF_TEST_TIMEOUT_SECONDS,
) -> JoinFunctionTestResult:
    """Run the code in a child process; without a name, test its main function."""
    name = function_name or next(iter(find_main_functions(code)), "run")
    return run_jf_test(code, test_input, expected_return, function_name=name, timeout_seconds=timeout_seconds)


def fix_join_function(
    workflow_id: str,
    spec: JoinFunctionSpec,
    generation_id: str,
    error: str,
    error_type: Literal["runtime_error", "misleading_behavior"],
    *,
    llm_client: BaseLLMClient,
    history: JoinFunctionHistory,
) -> JoinFunctionResult:
    key: ItemKey = (spec.name,)
    try:
        records = history.load(workflow_id, key, generation_id)
        messages = build_join_function_messages(spec, records, error, error_type)
        code = parse_join_function_output(llm_client.generate(messages).output)
        record = JoinFunctionRecord(new_generation_id(), code.code, code.function_name, error, error_type)
        history.append(workflow_id, key, generation_id, record)
    except _EXPECTED as exc:
        return JoinFunctionResult(**_failure(exc))
    return _join_result(record)


def _join_result(record: JoinFunctionRecord) -> JoinFunctionResult:
    return JoinFunctionResult(
        success=True,
        generation_id=record.generation_id,
        code=record.code,
        function_name=record.function_name,
    )

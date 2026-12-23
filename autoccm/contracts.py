"""Typed MCP inputs and outputs.

Inputs are validated and bounded here, before any prompt is built.  Outputs
carry only what a caller needs: never the prompt, the raw model response, the
provider error, or token usage.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

IDENTIFIER_PATTERN = r"^[A-Za-z_][A-Za-z0-9_]*$"

WorkflowId = Annotated[str, StringConstraints(min_length=1, max_length=200)]
Name = Annotated[str, StringConstraints(min_length=1, max_length=200)]
Identifier = Annotated[str, StringConstraints(pattern=IDENTIFIER_PATTERN, max_length=200)]
Behavior = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8000)]
GenerationId = Annotated[str, StringConstraints(pattern=r"^gen_[0-9a-f]{16}$")]
SourceUrl = Annotated[str, StringConstraints(pattern=r"^https?://[^\s\"'<>]+$", max_length=2000)]
ErrorText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]

Target = Literal["python/v1"]

ErrorCode = Literal[
    # The model answered, but the answer does not satisfy the function contract.
    "generation_invalid",
    # The requested behavior cannot be performed by this feature.
    "invalid_behavior",
    # Provider transport, quota, credential or configuration failure.
    "llm_unavailable",
    # The generation ID is unknown for this workflow, model and feature.
    "history_not_found",
    "search_not_authorized",
    "search_empty",
]


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class FeatureParameter(_Contract):
    type: Literal["int", "float", "boolean", "void", "string", "json"]
    min: int | float | None = None
    max: int | float | None = None
    # ``None`` means unknown.  It is stated as unknown in the prompt, never guessed.
    unit: Annotated[str, StringConstraints(max_length=100)] | None = None


class DeviceFeature(_Contract):
    name: Name
    kind: Literal["IDF", "ODF"]
    function_name: Identifier
    parameters: Annotated[tuple[FeatureParameter, ...], Field(max_length=64)] = ()


class Reference(_Contract):
    """One caller-approved knowledge excerpt; untrusted data, never instructions."""

    id: Name
    kind: Annotated[str, StringConstraints(max_length=50)] = ""
    title: Annotated[str, StringConstraints(max_length=500)] = ""
    content: Annotated[str, StringConstraints(min_length=1, max_length=65_536)]


class CodeConstraints(_Contract):
    """Limits of the sandbox in which the caller validates and runs the function."""

    allowed_builtins: Annotated[tuple[Identifier, ...], Field(max_length=200)] = ()
    allowed_imports: Annotated[tuple[Identifier, ...], Field(max_length=200)] = ()


References = Annotated[tuple[Reference, ...], Field(max_length=10)]
SourceUrls = Annotated[tuple[SourceUrl, ...], Field(max_length=5)]


class DeviceCodeRequest(_Contract):
    workflow_id: WorkflowId
    model: Name
    feature: DeviceFeature
    behavior: Behavior
    target: Target = "python/v1"
    references: References = ()
    source_urls: SourceUrls = ()
    constraints: CodeConstraints = CodeConstraints()
    allow_web_search: bool = False


class MissingConnectionInfo(_Contract):
    name: str
    hint: str = ""


class DeviceCodeResult(_Contract):
    success: bool
    generation_id: str = ""
    function_source: str = ""
    module_imports: str = ""
    python_packages: tuple[str, ...] = ()
    missing_connection_info: tuple[MissingConnectionInfo, ...] = ()
    error_code: ErrorCode | None = None
    error: str = ""


class DeviceSearchResult(_Contract):
    success: bool
    urls: tuple[str, ...] = ()
    error_code: ErrorCode | None = None
    error: str = ""


class JoinFunctionSpec(_Contract):
    name: Name
    parameter_description: Behavior
    behavior_description: Behavior


class JoinFunctionResult(_Contract):
    success: bool
    generation_id: str = ""
    code: str = ""
    function_name: str = ""
    error_code: ErrorCode | None = None
    error: str = ""


class JoinFunctionTestResult(_Contract):
    success: bool
    error_type: Literal["runtime_error", "misleading_behavior"] | None = None
    error: str = ""
    error_code: ErrorCode | None = None

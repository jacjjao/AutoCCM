"""MCP tools for Join Functions."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from mcp.server import MCPServer
from pydantic import Field, StringConstraints

from .. import services
from ..contracts import (
    Behavior,
    ErrorText,
    GenerationId,
    Identifier,
    JoinFunctionResult,
    JoinFunctionSpec,
    JoinFunctionTestResult,
    Name,
    WorkflowId,
)
from ..llm_client import LLMUnavailableError
from ..runtime import ServerRuntime

Code = Annotated[str, StringConstraints(min_length=1, max_length=60_000)]


def register(server: MCPServer, runtime: ServerRuntime) -> None:
    @server.tool(name="autoccm_generate_join_function")
    def generate_join_function(
        workflow_id: WorkflowId,
        name: Name,
        parameter_description: Behavior,
        behavior_description: Behavior,
    ) -> JoinFunctionResult:
        """Generate a Join Function named `run` from its parameters and behavior."""
        try:
            client = runtime.llm_client()
        except LLMUnavailableError as exc:
            return JoinFunctionResult(success=False, error_code="llm_unavailable", error=str(exc))
        spec = JoinFunctionSpec(
            name=name, parameter_description=parameter_description, behavior_description=behavior_description
        )
        return services.generate_join_function(
            workflow_id, spec, llm_client=client, history=runtime.join_function_history
        )

    @server.tool(name="autoccm_test_join_function")
    def test_join_function(
        code: Code,
        test_input: Any,
        expected_return: Any,
        function_name: Identifier = "run",
        timeout_seconds: Annotated[float, Field(gt=0, le=30)] = 10,
    ) -> JoinFunctionTestResult:
        """Run a Join Function in an isolated process and compare its return value.

        An object is passed by keyword and an array by position when the signature
        allows it; otherwise the value is passed as one argument.
        """
        return services.test_join_function(
            code, test_input, expected_return, function_name=function_name, timeout_seconds=timeout_seconds
        )

    @server.tool(name="autoccm_fix_join_function")
    def fix_join_function(
        workflow_id: WorkflowId,
        name: Name,
        parameter_description: Behavior,
        behavior_description: Behavior,
        generation_id: GenerationId,
        error: ErrorText,
        error_type: Literal["runtime_error", "misleading_behavior"] = "runtime_error",
    ) -> JoinFunctionResult:
        """Correct the latest generated Join Function from its test result."""
        try:
            client = runtime.llm_client()
        except LLMUnavailableError as exc:
            return JoinFunctionResult(success=False, error_code="llm_unavailable", error=str(exc))
        spec = JoinFunctionSpec(
            name=name, parameter_description=parameter_description, behavior_description=behavior_description
        )
        return services.fix_join_function(
            workflow_id,
            spec,
            generation_id,
            error,
            error_type,
            llm_client=client,
            history=runtime.join_function_history,
        )

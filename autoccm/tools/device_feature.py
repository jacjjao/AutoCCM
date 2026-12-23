"""MCP tools for device features (IDF / ODF)."""

from __future__ import annotations

from mcp.server import MCPServer

from .. import services
from ..contracts import (
    Behavior,
    CodeConstraints,
    DeviceCodeRequest,
    DeviceCodeResult,
    DeviceFeature,
    DeviceSearchResult,
    ErrorText,
    GenerationId,
    Name,
    References,
    SourceUrls,
    Target,
    WorkflowId,
)
from ..llm_client import LLMUnavailableError
from ..runtime import ServerRuntime


def register(server: MCPServer, runtime: ServerRuntime) -> None:
    def search_denied(request: DeviceCodeRequest) -> DeviceCodeResult | None:
        """Source URLs are only useful to a model that may open them."""
        wanted = request.allow_web_search or bool(request.source_urls)
        if not wanted or (request.allow_web_search and runtime.config.allow_web_search):
            return None
        return DeviceCodeResult(
            success=False, error_code="search_not_authorized", error="web search is not authorized"
        )

    @server.tool(name="autoccm_search_device_urls")
    def search_device_urls(device: Name, allow_web_search: bool = False) -> DeviceSearchResult:
        """Search the web for library examples or the datasheet of a hardware device.

        Requires allow_web_search=true and a server that permits web search.
        """
        try:
            return services.search_device_urls(
                device,
                llm_client=runtime.llm_client(),
                allow_web_search=allow_web_search and runtime.config.allow_web_search,
            )
        except LLMUnavailableError as exc:
            return DeviceSearchResult(success=False, error_code="llm_unavailable", error=str(exc))

    @server.tool(name="autoccm_generate_device_code")
    def generate_device_code(
        workflow_id: WorkflowId,
        model: Name,
        feature: DeviceFeature,
        behavior: Behavior,
        target: Target = "python/v1",
        references: References = (),
        source_urls: SourceUrls = (),
        constraints: CodeConstraints = CodeConstraints(),
        allow_web_search: bool = False,
    ) -> DeviceCodeResult:
        """Generate the Python function of one input (IDF) or output (ODF) device feature.

        The result is untrusted code: validate it before use, and do not install
        python_packages without approval.
        """
        request = DeviceCodeRequest(
            workflow_id=workflow_id,
            model=model,
            feature=feature,
            behavior=behavior,
            target=target,
            references=references,
            source_urls=source_urls,
            constraints=constraints,
            allow_web_search=allow_web_search,
        )
        if denied := search_denied(request):
            return denied
        try:
            client = runtime.llm_client()
        except LLMUnavailableError as exc:
            return DeviceCodeResult(success=False, error_code="llm_unavailable", error=str(exc))
        return services.generate_device_code(request, llm_client=client, history=runtime.device_history)

    @server.tool(name="autoccm_fix_device_code")
    def fix_device_code(
        workflow_id: WorkflowId,
        model: Name,
        feature: DeviceFeature,
        behavior: Behavior,
        generation_id: GenerationId,
        error: ErrorText,
        target: Target = "python/v1",
        references: References = (),
        source_urls: SourceUrls = (),
        constraints: CodeConstraints = CodeConstraints(),
        allow_web_search: bool = False,
    ) -> DeviceCodeResult:
        """Correct the latest generated function of a device feature from its validation error.

        generation_id must be the latest one returned for the same workflow, model and feature.
        """
        request = DeviceCodeRequest(
            workflow_id=workflow_id,
            model=model,
            feature=feature,
            behavior=behavior,
            target=target,
            references=references,
            source_urls=source_urls,
            constraints=constraints,
            allow_web_search=allow_web_search,
        )
        if denied := search_denied(request):
            return denied
        try:
            client = runtime.llm_client()
        except LLMUnavailableError as exc:
            return DeviceCodeResult(success=False, error_code="llm_unavailable", error=str(exc))
        return services.fix_device_code(
            request, generation_id, error, llm_client=client, history=runtime.device_history
        )

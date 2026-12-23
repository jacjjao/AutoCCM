"""Contract tests through the MCP protocol, in process and over real stdio."""

import asyncio
import os
import sys
from pathlib import Path

import pytest
from mcp import Client, StdioServerParameters

from autoccm.config import AutoCCMConfig
from autoccm.mcp_server import create_server
from autoccm.runtime import ServerRuntime
from support import UNAVAILABLE, FakeLLM, device_answer, device_arguments

ROOT = Path(__file__).resolve().parents[1]
TOOLS = {
    "autoccm_search_device_urls",
    "autoccm_generate_device_code",
    "autoccm_fix_device_code",
    "autoccm_generate_join_function",
    "autoccm_test_join_function",
    "autoccm_fix_join_function",
}
JF = {"workflow_id": "wf-1", "name": "Average", "parameter_description": "a, b", "behavior_description": "average"}


def session(llm, scenario, **config):
    runtime = ServerRuntime(AutoCCMConfig(**config), client_factory=lambda _config: llm)

    async def main():
        async with Client(create_server(runtime)) as client:
            return await scenario(client)

    return asyncio.run(main()), runtime


def test_six_tools_are_listed_with_schemas():
    async def scenario(client):
        return (await client.list_tools()).tools

    tools, _runtime = session(FakeLLM(), scenario)
    assert {tool.name for tool in tools} == TOOLS
    assert all(tool.output_schema for tool in tools)


def test_generate_and_fix_a_device_feature():
    async def scenario(client):
        first = await client.call_tool("autoccm_generate_device_code", device_arguments())
        arguments = device_arguments(generation_id=first.structured_content["generation_id"], error="bad range")
        return first, await client.call_tool("autoccm_fix_device_code", arguments)

    llm = FakeLLM(device_answer(), device_answer("def Temperature_I():\n    return 1.0"))
    (first, second), runtime = session(llm, scenario)
    assert first.structured_content["function_source"].endswith("25.0")
    assert second.structured_content["function_source"].endswith("1.0")
    # History lives exactly as long as the server.
    assert not runtime.device_history._workflows


def test_join_function_tools():
    async def scenario(client):
        first = (await client.call_tool("autoccm_generate_join_function", JF)).structured_content
        test = {"code": first["code"], "test_input": [10, 20], "expected_return": 15}
        failed = (await client.call_tool("autoccm_test_join_function", test)).structured_content
        fixed = await client.call_tool(
            "autoccm_fix_join_function",
            {**JF, "generation_id": first["generation_id"], "error": failed["error"], "error_type": failed["error_type"]},
        )
        test["code"] = fixed.structured_content["code"]
        return failed, (await client.call_tool("autoccm_test_join_function", test)).structured_content

    answers = ("def run(a, b):\n    return a + b", "def run(a, b):\n    return (a + b) / 2")
    (failed, passed), _runtime = session(FakeLLM(*answers), scenario)
    assert failed["error_type"] == "misleading_behavior" and passed["success"]


@pytest.mark.parametrize(
    ("server_allows", "arguments"),
    [(False, {"allow_web_search": True}), (True, {"source_urls": ["https://a.example/x"]})],
)
def test_search_needs_both_the_server_and_the_request(server_allows, arguments):
    async def scenario(client):
        search = await client.call_tool(
            "autoccm_search_device_urls", {"device": "DHT22", "allow_web_search": not server_allows}
        )
        return search, await client.call_tool("autoccm_generate_device_code", device_arguments(**arguments))

    llm = FakeLLM()
    results, _runtime = session(llm, scenario, allow_web_search=server_allows)
    assert [item.structured_content["error_code"] for item in results] == ["search_not_authorized"] * 2
    assert not llm.calls


def test_expected_failures_are_results_and_bad_input_is_an_error():
    async def scenario(client):
        unavailable = await client.call_tool("autoccm_generate_device_code", device_arguments())
        invalid = await client.call_tool("autoccm_generate_device_code", device_arguments(target="c/v1"))
        return unavailable, invalid

    (unavailable, invalid), _runtime = session(FakeLLM(UNAVAILABLE), scenario)
    assert unavailable.structured_content["error_code"] == "llm_unavailable" and not unavailable.is_error
    assert invalid.is_error


def test_stdio_server_starts_without_a_key_and_reports_it():
    async def main():
        parameters = StdioServerParameters(
            command=sys.executable,
            args=["-m", "autoccm.mcp_server"],
            env={"PYTHONPATH": str(ROOT)},
            cwd=os.getcwd(),
        )
        async with Client(parameters) as client:
            names = {tool.name for tool in (await client.list_tools()).tools}
            generated = await client.call_tool("autoccm_generate_device_code", device_arguments())
            tested = await client.call_tool(
                "autoccm_test_join_function", {"code": "def run(x): return x", "test_input": 1, "expected_return": 1}
            )
            return names, generated.structured_content, tested.structured_content

    names, generated, tested = asyncio.run(main())
    assert names == TOOLS
    assert generated["error_code"] == "llm_unavailable" and "OPENAI_API_KEY" in generated["error"]
    assert tested["success"]

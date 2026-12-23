import pytest

from autoccm import services
from autoccm.contracts import JoinFunctionSpec
from autoccm.storage import WorkflowHistory
from support import UNAVAILABLE, FakeLLM, device_answer, device_request

SPEC = JoinFunctionSpec(name="Average", parameter_description="a, b", behavior_description="Return the average.")


def test_generate_returns_only_the_code_and_an_id():
    llm = FakeLLM(device_answer(missing_connection_info=[{"name": "pin", "hint": "GPIO"}]))
    result = services.generate_device_code(device_request(), llm_client=llm, history=WorkflowHistory())
    assert result.success and result.generation_id.startswith("gen_")
    assert result.missing_connection_info[0].name == "pin"
    assert set(result.model_dump()) == {
        "success", "generation_id", "function_source", "module_imports", "python_packages",
        "missing_connection_info", "error_code", "error",
    }  # fmt: skip


def test_prompt_states_the_contract_and_never_guesses_a_unit():
    llm = FakeLLM(device_answer())
    request = device_request(
        feature={"name": "Temperature-I", "kind": "IDF", "function_name": "Temperature_I", "parameters": [{"type": "float"}]},
        references=[{"id": "ref-1", "content": "Range is 0-50."}],
        constraints={"allowed_builtins": ["len"], "allowed_imports": ["random"]},
    )
    services.generate_device_code(request, llm_client=llm, history=WorkflowHistory())
    text = llm.text()
    assert "def Temperature_I():" in text and '"unit": null' in text
    assert "Range is 0-50." in text and "only builtins are len" in text and "imported: random" in text
    assert llm.calls[0]["allow_web_search"] is False


def test_fix_continues_the_conversation_and_returns_a_new_id():
    llm, history = FakeLLM(device_answer(), device_answer("def Temperature_I():\n    return 1.0"), device_answer()), WorkflowHistory()
    first = services.generate_device_code(device_request(), llm_client=llm, history=history)
    second = services.fix_device_code(device_request(), first.generation_id, "returned a string", llm_client=llm, history=history)
    assert second.success and second.generation_id != first.generation_id
    services.fix_device_code(device_request(), second.generation_id, "out of range", llm_client=llm, history=history)
    text = llm.text()
    assert text.index("return 25.0") < text.index("returned a string") < text.index("return 1.0") < text.index("out of range")


@pytest.mark.parametrize(
    "change",
    [
        {"workflow_id": "wf-2"},
        {"model": "Other"},
        {"feature": {"name": "Humidity-I", "kind": "IDF", "function_name": "Humidity_I"}},
    ],
)
def test_history_is_isolated_by_workflow_model_and_feature(change):
    llm, history = FakeLLM(device_answer()), WorkflowHistory()
    first = services.generate_device_code(device_request(), llm_client=llm, history=history)
    result = services.fix_device_code(device_request(**change), first.generation_id, "x", llm_client=llm, history=history)
    assert result.error_code == "history_not_found"
    assert len(llm.calls) == 1


def test_same_feature_in_two_workflows_does_not_overwrite():
    llm, history = FakeLLM(device_answer(), device_answer("def Temperature_I():\n    return 2.0"), device_answer()), WorkflowHistory()
    first = services.generate_device_code(device_request(), llm_client=llm, history=history)
    services.generate_device_code(device_request(workflow_id="wf-2"), llm_client=llm, history=history)
    assert services.fix_device_code(device_request(), first.generation_id, "x", llm_client=llm, history=history).success
    assert "return 25.0" in llm.text() and "return 2.0" not in llm.text()


@pytest.mark.parametrize(
    ("answer", "code"),
    [
        ("not json", "generation_invalid"),
        (device_answer("", invalid_behavior="impossible"), "invalid_behavior"),
        (UNAVAILABLE, "llm_unavailable"),
    ],
)
def test_failures_have_a_code_and_no_history(answer, code):
    history = WorkflowHistory()
    result = services.generate_device_code(device_request(), llm_client=FakeLLM(answer), history=history)
    assert (result.success, result.error_code, result.generation_id) == (False, code, "")
    assert not history._workflows


def test_failed_fix_keeps_the_previous_generation():
    llm, history = FakeLLM(device_answer(), "not json", device_answer()), WorkflowHistory()
    first = services.generate_device_code(device_request(), llm_client=llm, history=history)
    assert not services.fix_device_code(device_request(), first.generation_id, "x", llm_client=llm, history=history).success
    assert services.fix_device_code(device_request(), first.generation_id, "x", llm_client=llm, history=history).success


def test_search_needs_authorization():
    llm = FakeLLM()
    result = services.search_device_urls("DHT22", llm_client=llm, allow_web_search=False)
    assert result.error_code == "search_not_authorized" and not llm.calls


def test_search_falls_back_to_the_datasheet():
    llm = FakeLLM("[]", '["https://a.example/1","https://a.example/2","https://a.example/3","https://a.example/4"]')
    result = services.search_device_urls("DHT22", llm_client=llm, allow_web_search=True)
    assert result.urls == ("https://a.example/1", "https://a.example/2", "https://a.example/3")
    assert "datasheet" in llm.text() and all(call["allow_web_search"] for call in llm.calls)
    assert services.search_device_urls("X", llm_client=FakeLLM("[]", "[]"), allow_web_search=True).error_code == "search_empty"


def test_join_function_generate_test_fix_and_retest():
    wrong, right = "```python\ndef run(a, b):\n    return a + b\n```", "```python\ndef run(a, b):\n    return (a + b) / 2\n```"
    llm, history = FakeLLM(wrong, right), WorkflowHistory()
    first = services.generate_join_function("wf-1", SPEC, llm_client=llm, history=history)
    tested = services.test_join_function(first.code, [10, 20], 15.0)
    assert tested.error_type == "misleading_behavior" and "Expected: 15.0" in tested.error
    fixed = services.fix_join_function(
        "wf-1", SPEC, first.generation_id, tested.error, tested.error_type, llm_client=llm, history=history
    )
    assert "logical errors" in llm.text()
    assert services.test_join_function(fixed.code, [10, 20], 15.0).success


def test_history_expires_and_can_be_cleared():
    now = [0.0]
    llm, history = FakeLLM(device_answer(), device_answer(), device_answer()), WorkflowHistory(ttl_seconds=10, clock=lambda: now[0])
    first = services.generate_device_code(device_request(), llm_client=llm, history=history)
    now[0] = 11
    assert services.fix_device_code(device_request(), first.generation_id, "x", llm_client=llm, history=history).error_code
    second = services.generate_device_code(device_request(), llm_client=llm, history=history)
    history.clear("wf-1")
    assert services.fix_device_code(device_request(), second.generation_id, "x", llm_client=llm, history=history).error_code

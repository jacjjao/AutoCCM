import pytest

from autoccm.contracts import DeviceFeature
from autoccm.parsers import (
    InvalidBehaviorError,
    OutputContractError,
    parse_device_code,
    parse_join_function_output,
    parse_url_list,
)
from support import device_answer

IDF = DeviceFeature(name="Temperature-I", kind="IDF", function_name="Temperature_I")
ODF = DeviceFeature(name="Display-O", kind="ODF", function_name="Display_O")


def test_device_code_accepts_one_function():
    code = parse_device_code(device_answer(python_packages=["smbus2", "smbus2", " "]), IDF)
    assert code.function_source == "def Temperature_I():\n    return 25.0"
    assert code.python_packages == ("smbus2",)


def test_device_code_moves_imports_out_of_the_source():
    source = "```python\nimport random\n\ndef Temperature_I():\n    # sample\n    return random.random()\n```"
    code = parse_device_code(device_answer(source, module_imports="import math\nimport random"), IDF)
    assert code.module_imports == "import math\nimport random"
    assert code.function_source.startswith("def Temperature_I():\n    # sample")


@pytest.mark.parametrize(
    "source",
    [
        "",
        "def Other():\n    return 1",
        "async def Temperature_I():\n    return 1",
        "X = 1\ndef Temperature_I():\n    return X",
        "def Temperature_I(data):\n    return 1",
        "def Temperature_I(*items):\n    return 1",
        "def Temperature_I():\n    return 1\ndef Temperature_I():\n    return 2",
        "def Temperature_I(:\n    return 1",
    ],
)
def test_device_code_rejects_other_shapes(source):
    with pytest.raises(OutputContractError):
        parse_device_code(device_answer(source), IDF)


def test_output_feature_requires_the_data_argument():
    assert parse_device_code(device_answer("def Display_O(data: list):\n    print(data[0])"), ODF)
    with pytest.raises(OutputContractError, match="signature"):
        parse_device_code(device_answer("def Display_O(data=None):\n    print(data)"), ODF)


@pytest.mark.parametrize(
    "answer",
    [
        "not json",
        "[]",
        device_answer(module_imports="import os\nos.system('x')"),
        device_answer(python_packages="smbus2"),
        device_answer(missing_connection_info=[{"hint": "pin"}]),
    ],
)
def test_device_code_rejects_malformed_answers(answer):
    with pytest.raises(OutputContractError):
        parse_device_code(answer, IDF)


def test_contract_errors_do_not_repeat_the_model_output():
    with pytest.raises(OutputContractError) as caught:
        parse_device_code(device_answer("def Temperature_I(:\n    'SECRET'"), IDF)
    assert "SECRET" not in str(caught.value)


def test_invalid_behavior_is_a_separate_outcome():
    with pytest.raises(InvalidBehaviorError):
        parse_device_code(device_answer("", invalid_behavior="a sensor cannot display"), IDF)


def test_join_function_keeps_helpers_and_drops_example_calls():
    code = parse_join_function_output("```python\ndef half(x):\n    return x / 2\ndef run(a):\n    return half(a)\nrun(1)\n```")
    assert code.function_name == "run"
    assert "half" in code.code and "run(1)" not in code.code


@pytest.mark.parametrize("answer", ["", "no code here", "```python\ndef run(:\n```"])
def test_join_function_rejects_answers_without_a_function(answer):
    with pytest.raises(OutputContractError):
        parse_join_function_output(answer)


def test_url_list_accepts_only_http_urls():
    answer = '```json\n["https://a.example/x", "javascript:alert(1)", "https://a.example/x", 3, "file:///etc"]\n```'
    assert parse_url_list(answer) == ["https://a.example/x"]
    assert parse_url_list("none") == []

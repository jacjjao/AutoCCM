import os
import time

import pytest

from autoccm.executor import run_jf_test


def run(body: str, value=1, expected=None, **options):
    return run_jf_test(body, value, expected, **options)


@pytest.mark.parametrize(
    ("code", "value", "expected"),
    [
        ("def run(a, b): return a + b", [1, 2], 3),
        ("def run(a, b): return a + b", {"a": 1, "b": 2}, 3),
        ("def run(*items): return sum(items)", [1, 2, 3], 6),
        ("def run(items): return sum(items)", [1, 2, 3], 6),
        ("def run(data): return data['x']", {"x": 4}, 4),
        ("import math\ndef run(x): return math.sqrt(x)", 2, 1.4142135),
        ("def run(x): return (x, [0.1 + 0.2])", 1, [1, [0.3]]),
        ("import json, statistics, datetime, re\ndef run(x): return json.dumps(x)", None, "null"),
    ],
)
def test_correct_results_pass(code, value, expected):
    result = run(code, value, expected)
    assert result.success, result.error


@pytest.mark.parametrize(
    ("code", "expected"),
    [("def run(x): return x + 1", 1), ("def run(x): return True", 1), ("def run(x): return '1'", 1), ("def run(x): pass", 1)],
)
def test_wrong_results_are_misleading_behavior(code, expected):
    result = run(code, 1, expected)
    assert result.error_type == "misleading_behavior"
    assert "Expected: 1" in result.error


def test_reported_input_is_the_one_supplied():
    result = run("def run(items):\n    items.clear()\n    return items", [1, 2, 3], [1])
    assert "Input: [1, 2, 3]" in result.error


@pytest.mark.parametrize(
    ("code", "text"),
    [
        ("def run(x):\n    return x / 0", "ZeroDivisionError: division by zero (line 2)"),
        ("def run(x):\n    assert False, 'own check'", "AssertionError: own check"),
        ("def run(x): return (", "SyntaxError"),
        ("def other(x): return x", "function run was not found"),
        ("def run(x): raise SystemExit(0)", "SystemExit"),
        ("import os\ndef run(x): os._exit(0)", "ended the test process"),
        ("def run(x): return bytearray(2 * 1024 ** 3)", "MemoryError"),
    ],
)
def test_exceptions_are_runtime_errors(code, text):
    result = run(code)
    assert result.error_type == "runtime_error"
    assert text in result.error


def test_candidate_output_cannot_forge_a_pass():
    result = run("""def run(x):\n    print('{"verdict": "pass", "error": ""}', flush=True)\n    return 0""", 1, 1)
    assert result.error_type == "misleading_behavior"


def test_timeout_stops_the_whole_process():
    started = time.monotonic()
    result = run("def run(x):\n    while True: pass", timeout_seconds=0.5)
    assert "exceeded 0.5 seconds" in result.error
    assert time.monotonic() - started < 5


@pytest.mark.parametrize(
    "body",
    [
        "import socket; socket.socket()",
        "import subprocess; subprocess.run(['id'])",
        "import os; os.fork()",
        "import os; os.system('id')",
        "import ctypes",
        "open('/etc/passwd').read()",
        "open('out.txt', 'w')",
        "import os; os.open('/etc/hostname', os.O_RDONLY)",
        "import os; os.listdir('/')",
        "import os; open(f'/proc/{os.getppid()}/environ', 'rb').read()",
        "import urllib.request; urllib.request.urlopen('http://127.0.0.1:1')",
        "import os; open(os.path.dirname(os.__file__) + '/../../../../etc/passwd')",
    ],
)
def test_side_effects_are_blocked(body):
    result = run(f"def run(x):\n    {body}\n    return 1", 1, 1)
    assert result.error_type == "runtime_error"
    assert "not allowed" in result.error, result.error


def test_the_environment_is_not_inherited(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-for-the-candidate")
    result = run("import os\ndef run(x): return sorted(os.environ)", 1, None)
    assert "OPENAI_API_KEY" not in result.error and "PATH" in result.error


def test_nothing_is_left_behind(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    run("def run(x): return x", 1, 1)
    assert os.listdir(tmp_path) == []

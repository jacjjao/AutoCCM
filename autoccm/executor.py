"""Run one Join Function test in a disposable, resource-limited child process."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

from .config import DEFAULT_JF_TEST_TIMEOUT_SECONDS
from .contracts import JoinFunctionTestResult

SANDBOX_PATH = Path(__file__).with_name("jf_sandbox.py")
MAX_CONCURRENT_TESTS = 4
MAX_VERDICT_BYTES = 64 * 1024

# Each test has its own directory and process, so tests may run side by side.
_slots = threading.BoundedSemaphore(MAX_CONCURRENT_TESTS)


def run_jf_test(
    code: str,
    test_input: Any,
    expected_return: Any,
    *,
    function_name: str = "run",
    timeout_seconds: float = DEFAULT_JF_TEST_TIMEOUT_SECONDS,
) -> JoinFunctionTestResult:
    """Call the function with a JSON value and compare what it returns.

    ``misleading_behavior`` means the function finished with a wrong result; any
    exception, violation, crash or timeout is a ``runtime_error``.
    """
    payload = json.dumps(
        {
            "code": code,
            "function_name": function_name,
            "test_input": test_input,
            "expected_return": expected_return,
            "cpu_seconds": max(1, int(timeout_seconds) + 1),
        }
    ).encode()
    with _slots, tempfile.TemporaryDirectory(prefix="autoccm-jf-") as directory:
        with tempfile.TemporaryFile() as output:
            process = subprocess.Popen(
                # -I ignores PYTHON* variables, the user site and the working directory.
                [sys.executable, "-I", "-B", str(SANDBOX_PATH)],
                stdin=subprocess.PIPE,
                stdout=output,
                stderr=subprocess.DEVNULL,
                cwd=directory,
                # The child must not inherit the provider key or any other setting.
                env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
                start_new_session=True,
            )
            try:
                process.communicate(payload, timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                return _runtime_error(f"execution exceeded {timeout_seconds:g} seconds")
            finally:
                _kill_group(process)
            output.seek(0)
            raw = output.read(MAX_VERDICT_BYTES)
    return _read_verdict(raw)


def _kill_group(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    process.wait()


def _read_verdict(raw: bytes) -> JoinFunctionTestResult:
    try:
        data = json.loads(raw)
        verdict, error = data["verdict"], str(data["error"])
    except (ValueError, KeyError, TypeError):
        return _runtime_error("the function ended the test process or exceeded a resource limit")
    if verdict == "pass":
        return JoinFunctionTestResult(success=True)
    if verdict == "misleading_behavior":
        return JoinFunctionTestResult(success=False, error_type="misleading_behavior", error=error)
    return _runtime_error(error)


def _runtime_error(message: str) -> JoinFunctionTestResult:
    return JoinFunctionTestResult(success=False, error_type="runtime_error", error=message)

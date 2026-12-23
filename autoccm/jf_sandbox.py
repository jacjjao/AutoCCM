"""Child-process harness for one Join Function test.

Run as a script by :mod:`autoccm.executor`; it must import only the standard
library.  The payload arrives as JSON on stdin and the verdict leaves as JSON on
the original stdout, which the candidate never sees.

The limits below contain mistakes and casual misuse by generated code.  They are
not a security boundary against a determined attacker: run the server itself in
a container without privileges.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import sys

MAX_TEXT = 1500
MEMORY_BYTES = 512 * 1024 * 1024
FILE_BYTES = 1024 * 1024

# Everything a pure data transformation has no reason to do.
BLOCKED_EVENTS = (
    "socket.",
    "subprocess.",
    "os.exec",
    "os.posix_spawn",
    "os.spawn",
    "os.fork",
    "os.forkpty",
    "os.system",
    "os.kill",
    "os.putenv",
    "os.remove",
    "os.rename",
    "os.rmdir",
    "os.mkdir",
    "os.link",
    "os.symlink",
    "os.chmod",
    "os.chown",
    "os.truncate",
    "shutil.",
    "ctypes.",
    "pty.",
    "signal.pthread_kill",
    "gc.",
    "sys._current_frames",
    "webbrowser.",
    "urllib.",
    "http.",
    "ftplib.",
    "smtplib.",
    "resource.setrlimit",
)
BLOCKED_IMPORTS = {"ctypes", "_ctypes", "socket", "_socket", "subprocess", "_posixsubprocess", "multiprocessing", "gc"}
READ_EVENTS = {"os.listdir", "os.scandir"}


class SandboxViolation(PermissionError):
    pass


def _set_limits(cpu_seconds: int) -> None:
    import resource

    for name, value in (
        ("RLIMIT_CPU", cpu_seconds),
        ("RLIMIT_AS", MEMORY_BYTES),
        ("RLIMIT_FSIZE", FILE_BYTES),
        ("RLIMIT_NOFILE", 32),
        ("RLIMIT_NPROC", 0),
        ("RLIMIT_CORE", 0),
    ):
        limit = getattr(resource, name, None)
        if limit is not None:
            resource.setrlimit(limit, (value, value))


def _install_audit_hook() -> None:
    roots = tuple(
        os.path.realpath(path) + os.sep for path in {os.path.dirname(os.__file__), *sys.path} if os.path.isdir(path)
    )
    realpath, fspath, fsdecode = os.path.realpath, os.fspath, os.fsdecode
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
    resolving = False

    def readable(path: object) -> bool:
        nonlocal resolving
        if not isinstance(path, (str, bytes, os.PathLike)):
            return False
        resolving = True
        try:
            return (realpath(fsdecode(fspath(path))) + os.sep).startswith(roots)
        finally:
            resolving = False

    def hook(event: str, args: tuple[object, ...]) -> None:
        if resolving:
            return
        if event.startswith(BLOCKED_EVENTS):
            raise SandboxViolation(f"operation is not allowed: {event}")
        if event == "import" and str(args[0]).partition(".")[0] in BLOCKED_IMPORTS:
            raise SandboxViolation(f"import is not allowed: {args[0]}")
        if event == "open":
            path, _mode, flags = args
            if (isinstance(flags, int) and flags & write_flags) or not readable(path):
                raise SandboxViolation("file access is not allowed")
        elif event in READ_EVENTS and not readable(args[0]):
            raise SandboxViolation("file access is not allowed")

    sys.addaudithook(hook)


def invoke(function: object, test_input: object) -> object:
    """Call ``run`` by keyword, by position, or with the whole value as one argument."""
    parameters = list(inspect.signature(function).parameters.values())  # type: ignore[arg-type]
    names = {item.name for item in parameters}
    var_positional = any(item.kind is item.VAR_POSITIONAL for item in parameters)
    var_keyword = any(item.kind is item.VAR_KEYWORD for item in parameters)
    if isinstance(test_input, dict) and (var_keyword or (test_input and set(test_input) <= names)):
        return function(**test_input)  # type: ignore[operator]
    if isinstance(test_input, list) and (var_positional or (len(parameters) > 1 and len(parameters) == len(test_input))):
        return function(*test_input)  # type: ignore[operator]
    return function(test_input)  # type: ignore[operator]


def matches(actual: object, expected: object) -> bool:
    """Compare JSON-shaped values; floats within tolerance, booleans never as numbers."""
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is type(expected) and actual == expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-9)
    if isinstance(actual, (list, tuple)) and isinstance(expected, list):
        return len(actual) == len(expected) and all(matches(left, right) for left, right in zip(actual, expected))
    if isinstance(actual, dict) and isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(matches(actual[key], expected[key]) for key in expected)
    return type(actual) is type(expected) and actual == expected


def _short(value: object) -> str:
    text = repr(value)
    return text if len(text) <= MAX_TEXT // 3 else text[: MAX_TEXT // 3] + "..."


def _runtime_error(exc: BaseException) -> dict[str, object]:
    line = getattr(exc, "lineno", None) if isinstance(exc, SyntaxError) else None
    trace = exc.__traceback__
    while trace is not None:
        if trace.tb_frame.f_code.co_filename == "<join_function>":
            line = trace.tb_lineno
        trace = trace.tb_next
    where = f" (line {line})" if line else ""
    return {"verdict": "runtime_error", "error": f"{type(exc).__name__}: {exc}{where}"[:MAX_TEXT]}


def evaluate(payload: dict[str, object]) -> dict[str, object]:
    namespace: dict[str, object] = {"__name__": "join_function"}
    try:
        exec(compile(str(payload["code"]), "<join_function>", "exec"), namespace)  # noqa: S102
        function = namespace.get(str(payload["function_name"]))
        if not callable(function):
            return {"verdict": "runtime_error", "error": f"function {payload['function_name']} was not found"}
        # The candidate may mutate its argument; report the value it was given.
        shown_input = _short(payload["test_input"])
        actual = invoke(function, payload["test_input"])
    except BaseException as exc:  # noqa: BLE001 - every candidate failure is a verdict, including SystemExit
        return _runtime_error(exc)
    expected = payload["expected_return"]
    try:
        if matches(actual, expected):
            return {"verdict": "pass", "error": ""}
        text = f"Input: {shown_input} | Expected: {_short(expected)} | Got: {_short(actual)}"
    except BaseException as exc:  # noqa: BLE001 - a returned object may define hostile dunder methods
        return _runtime_error(exc)
    return {"verdict": "misleading_behavior", "error": text}


def main() -> None:
    payload = json.loads(sys.stdin.buffer.read())
    verdict_stream = os.fdopen(os.dup(1), "w", encoding="utf-8")
    null = os.open(os.devnull, os.O_RDWR)
    for descriptor in (0, 1, 2):
        os.dup2(null, descriptor)
    os.close(null)
    _set_limits(int(payload["cpu_seconds"]))
    _install_audit_hook()
    verdict = evaluate(payload)
    verdict_stream.write(json.dumps(verdict))
    verdict_stream.flush()
    # Skip atexit handlers and finalizers that the candidate may have registered.
    os._exit(0)


if __name__ == "__main__":
    main()

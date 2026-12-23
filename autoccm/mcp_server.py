"""AutoCCM MCP server over stdio: ``python -m autoccm.mcp_server``.

stdout carries the protocol, so nothing in this package may print to it.
"""

from __future__ import annotations

import ctypes
import logging
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from mcp.server import MCPServer

from . import __version__
from .config import AutoCCMConfig, ConfigError
from .runtime import ServerRuntime
from .tools import device_feature, join_function

logger = logging.getLogger("autoccm")

INSTRUCTIONS = (
    "Generates, tests and corrects IoTtalk device-feature functions (IDF/ODF) and Join Functions. "
    "Generated code is untrusted until the caller validates it. "
    "History is kept in memory per workflow and is gone when the server stops."
)
PR_SET_DUMPABLE = 4


def create_server(runtime: ServerRuntime) -> MCPServer:
    @asynccontextmanager
    async def lifespan(_server: MCPServer) -> AsyncIterator[None]:
        try:
            yield None
        finally:
            runtime.clear()

    server = MCPServer(
        "autoccm",
        instructions=INSTRUCTIONS,
        version=__version__,
        log_level="WARNING",
        lifespan=lifespan,
    )
    device_feature.register(server, runtime)
    join_function.register(server, runtime)
    return server


def _hide_process_memory() -> None:
    """Keep same-user processes, such as a tested Join Function, out of /proc/<pid>/environ."""
    try:
        ctypes.CDLL(None).prctl(PR_SET_DUMPABLE, 0, 0, 0, 0)
    except (AttributeError, OSError):  # not Linux
        logger.debug("process memory protection is not available")


def main() -> int:
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
    _hide_process_memory()
    try:
        config = AutoCCMConfig.from_env()
    except ConfigError as exc:
        logger.error("%s", exc)
        return 2
    create_server(ServerRuntime(config)).run("stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

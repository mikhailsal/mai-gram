"""The ``bash`` tool of a chat with a self-managed context."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from mai_gram.context.files import SANDBOX_CONTEXT
from mai_gram.context.sandbox import DEFAULT_TIMEOUT, MAX_TIMEOUT, run_bash
from mai_gram.mcp_servers.messages_server import MCPToolSpec

if TYPE_CHECKING:
    from mai_gram.context.session import ContextSession

# Other chats of the bot may wait while a command runs.
TURN_SECONDS = 300

_DESCRIPTION = (
    f"Run a bash command (bash -lc) in {SANDBOX_CONTEXT}, inside a sandbox without network. "
    f"Files in {SANDBOX_CONTEXT} persist between calls; everything else is read-only or "
    "temporary. Returns combined stdout+stderr and the exit code; the command is killed after "
    f"timeout_s seconds (default {DEFAULT_TIMEOUT}). All commands of one answer share "
    f"{TURN_SECONDS} seconds. Background processes end with the command."
)


class BashMCPServer:
    """Expose the sandboxed shell of one chat's context directory."""

    def __init__(self, session: ContextSession) -> None:
        self._session = session
        self._seconds_left = float(TURN_SECONDS)

    async def list_tools(self) -> list[MCPToolSpec]:
        schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The command to run."},
                "timeout_s": {
                    "type": "integer",
                    "description": f"Seconds before the command is killed (default "
                    f"{DEFAULT_TIMEOUT}).",
                    "minimum": 1,
                    "maximum": MAX_TIMEOUT,
                },
            },
            "required": ["command"],
        }
        return [MCPToolSpec(name="bash", description=_DESCRIPTION, input_schema=schema)]

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        if tool_name != "bash":
            raise ValueError(f"Unknown tool: {tool_name}")
        command = arguments.get("command")
        if not isinstance(command, str) or not command.strip():
            raise ValueError("command must be a non-empty string")
        if "\0" in command:
            raise ValueError("command must not contain NUL characters")
        timeout_s = arguments.get("timeout_s", DEFAULT_TIMEOUT)
        if type(timeout_s) is not int or not 1 <= timeout_s <= MAX_TIMEOUT:
            raise ValueError(f"timeout_s must be a whole number from 1 to {MAX_TIMEOUT}")
        allowed = min(timeout_s, int(self._seconds_left))
        if allowed < 1:
            raise ValueError(
                f"the commands of this answer have used their {TURN_SECONDS} seconds; "
                "continue after the next user message"
            )
        started = time.monotonic()
        try:
            return await run_bash(
                self._session.paths, command, allowed, self._session.next_output_name()
            )
        finally:
            self._seconds_left -= time.monotonic() - started

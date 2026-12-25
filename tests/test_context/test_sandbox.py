"""The shell sandbox, on a real bubblewrap where the host allows it."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import time
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock

import pytest

from mai_gram.context import sandbox
from mai_gram.context.bash_server import BashMCPServer
from mai_gram.context.files import ContextPaths
from mai_gram.context.sandbox import run_bash
from mai_gram.context.session import ContextSession

if TYPE_CHECKING:
    from pathlib import Path


def _bubblewrap_works() -> bool:
    if shutil.which("bwrap") is None:
        return False
    command = ["bwrap", "--unshare-all", "--ro-bind", "/", "/", "true"]
    result = subprocess.run(command, capture_output=True, check=False)  # noqa: S603
    return result.returncode == 0


# CI sets the variable, so a runner that lost its sandbox fails instead of skipping.
needs_bubblewrap = pytest.mark.skipif(
    not os.getenv("REQUIRE_SANDBOX_TESTS") and not _bubblewrap_works(),
    reason="bubblewrap does not work on this host",
)


@pytest.fixture
def paths(tmp_path: Path) -> ContextPaths:
    result = ContextPaths.for_chat(tmp_path, "test-user@test-bot")
    result.prepare()
    return result


@needs_bubblewrap
async def test_command_edits_only_its_own_directory(
    paths: ContextPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "leaked-value")
    other_chats = paths.root.parent / "mai_gram.db"
    other_chats.write_text("other chats")
    image = paths.add_image(b"photo")
    command = (
        "echo edited > transcript.json; env; cat /proc/[0-9]*/environ; ls -A / /home /root; "
        f"cat {other_chats}; cat /etc/passwd; echo x > /usr/x; echo x > /x; echo x > {image}; "
        "exec 3<>/dev/tcp/1.1.1.1/53 && echo CONNECTED; exit 7"
    )
    output = await run_bash(paths, command, 20, "out.txt")

    assert paths.read_transcript() == b"edited\n"
    assert "[exit " in output.splitlines()[-1]
    for leaked in ("leaked-value", "other chats", "root:x:", "CONNECTED"):
        assert leaked not in output
    assert paths.read_image(image) == b"photo"


@needs_bubblewrap
async def test_nothing_outlives_the_timeout(paths: ContextPaths) -> None:
    started = time.monotonic()
    command = "(setsid sh -c 'sleep 2; echo late > late') & echo first; sleep 60"
    output = await run_bash(paths, command, 1, "out.txt")
    assert output == "first\n[killed after 1s timeout]"
    assert time.monotonic() - started < 10
    await asyncio.sleep(1.5)
    assert not (paths.context / "late").exists()


@needs_bubblewrap
async def test_long_output_keeps_both_ends_and_a_readable_file(paths: ContextPaths) -> None:
    output = await run_bash(paths, "seq 1 20000", 20, "long.txt")
    assert output.startswith("1\n2\n")
    assert "chars truncated; full output: /outputs/long.txt" in output
    assert "20000\n[exit 0" in output
    assert "9999" in await run_bash(paths, "grep -x 9999 /outputs/long.txt", 20, "next.txt")


@needs_bubblewrap
async def test_process_count_is_limited(paths: ContextPaths) -> None:
    fork_many = "for i in $(seq 200); do (exec sleep 2) & done; echo all-started"
    output = await run_bash(paths, fork_many, 2, "out.txt")
    assert "Resource temporarily unavailable" in output
    assert "all-started" not in output


async def test_file_size_is_limited(paths: ContextPaths) -> None:
    await run_bash(paths, "head -c 40000000 /dev/zero > big", 20, "out.txt")
    assert (paths.context / "big").stat().st_size == 32 * 1024 * 1024


async def test_missing_or_forbidden_sandbox_is_a_problem(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sandbox, "_working_proc_args", None)
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert await sandbox.sandbox_problem() == "bubblewrap (bwrap) is not installed"

    monkeypatch.setattr(shutil, "which", lambda name: name)
    process = MagicMock(returncode=1)
    process.communicate = AsyncMock(return_value=(None, b"Operation not permitted"))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=process))
    assert "Operation not permitted" in str(await sandbox.sandbox_problem())

    process.returncode = 0
    assert await sandbox.sandbox_problem() is None


async def test_tool_checks_its_arguments(
    paths: ContextPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = AsyncMock(return_value="ok")
    monkeypatch.setattr("mai_gram.context.bash_server.run_bash", run)
    server = BashMCPServer(ContextSession(paths, system_prompt=""))
    (spec,) = await server.list_tools()
    assert spec.name == "bash"

    assert await server.call_tool("bash", {"command": "ls"}) == "ok"
    run.assert_awaited_once_with(paths, "ls", 120, "t0_c1.txt")
    for arguments in (
        {},
        {"command": " "},
        {"command": "a\0b"},
        {"command": "ls", "timeout_s": 301},
        {"command": "ls", "timeout_s": True},
    ):
        with pytest.raises(ValueError):
            await server.call_tool("bash", arguments)
    with pytest.raises(ValueError):
        await server.call_tool("python", {"command": "ls"})


async def test_commands_of_one_answer_share_their_time(
    paths: ContextPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [0.0]

    async def run(_paths: ContextPaths, _command: str, timeout_s: int, _name: str) -> str:
        clock[0] += timeout_s
        return f"killed after {timeout_s}"

    monkeypatch.setattr("mai_gram.context.bash_server.run_bash", run)
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    server = BashMCPServer(ContextSession(paths, system_prompt=""))
    arguments = {"command": "sleep 999", "timeout_s": 200}
    assert await server.call_tool("bash", arguments) == "killed after 200"
    assert await server.call_tool("bash", arguments) == "killed after 100"
    with pytest.raises(ValueError, match="used their 300 seconds"):
        await server.call_tool("bash", arguments)

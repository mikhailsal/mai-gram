"""Run the model's ``bash`` in a bubblewrap sandbox.

The command sees the system read-only, one writable directory and no network. It does not
see the bot's process, environment, configuration, database or other chats. Without a
working sandbox nothing runs: there is no unprotected fallback.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import signal
import time
from pathlib import Path
from typing import TYPE_CHECKING

from mai_gram.context.files import SANDBOX_CONTEXT, SANDBOX_IMAGES, SANDBOX_OUTPUTS

if TYPE_CHECKING:
    from mai_gram.context.files import ContextPaths

DEFAULT_TIMEOUT = 120
MAX_TIMEOUT = 300
MAX_OUTPUT_CHARS = 40_000
_KEPT_OUTPUTS = 20
_PROBE_TIMEOUT = 10
# 32 MB per file (in 1024-byte blocks), 1 GB per process (in KB), 128 processes.
# Linux 5.14+ counts the processes per sandbox. It does not limit a bot that runs as root.
_LIMITS = 'ulimit -c 0 -f 32768 -v 1048576 -u 128; exec bash -lc "$1"'
_ENVIRONMENT = {
    "PATH": "/usr/local/bin:/usr/bin:/bin",
    "HOME": SANDBOX_CONTEXT,
    "LANG": "C.UTF-8",
}

_working_proc_args: list[str] | None = None


class SandboxUnavailableError(RuntimeError):
    """This host cannot isolate the model's commands."""


def _isolation_args() -> list[str]:
    args = ["--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL"]
    args += ["--ro-bind", "/usr", "/usr"]
    for name in ("bin", "sbin", "lib", "lib32", "lib64"):
        path = Path("/") / name
        if path.is_symlink():
            args += ["--symlink", str(path.readlink()), str(path)]
        elif path.is_dir():
            args += ["--ro-bind", str(path), str(path)]
    for name in ("ld.so.cache", "alternatives"):
        args += ["--ro-bind-try", f"/etc/{name}", f"/etc/{name}"]
    return [*args, "--dev", "/dev", "--tmpfs", "/tmp"]  # noqa: S108 - private to the sandbox


async def ensure_sandbox() -> list[str]:
    """Return the ``/proc`` arguments that work here, or raise if nothing isolates."""
    global _working_proc_args
    if _working_proc_args is not None:
        return _working_proc_args
    if shutil.which("bwrap") is None:
        raise SandboxUnavailableError("bubblewrap (bwrap) is not installed")
    reason = ""
    # A container may forbid mounting /proc even when it allows the namespaces.
    for proc_args in (["--proc", "/proc"], []):
        process = await asyncio.create_subprocess_exec(
            "bwrap",
            *_isolation_args(),
            *proc_args,
            *("bash", "-c", _LIMITS, "bash", "true | true"),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
            env=_ENVIRONMENT,
            start_new_session=True,
        )
        try:
            _, stderr = await asyncio.wait_for(process.communicate(), _PROBE_TIMEOUT)
        finally:
            _kill(process)
        if process.returncode == 0:
            _working_proc_args = proc_args
            return proc_args
        reason = stderr.decode("utf-8", errors="replace").strip()
    raise SandboxUnavailableError(f"bubblewrap cannot create a sandbox here: {reason[:300]}")


async def sandbox_problem() -> str | None:
    """Return why commands cannot be isolated on this host, or ``None`` if they can."""
    try:
        await ensure_sandbox()
    except (SandboxUnavailableError, OSError, asyncio.TimeoutError) as exc:
        return str(exc) or type(exc).__name__
    return None


async def run_bash(paths: ContextPaths, command: str, timeout_s: int, output_name: str) -> str:
    """Run *command* and return its combined output, ending with the exit status."""
    proc_args = await ensure_sandbox()
    paths.prepare()
    args = [
        *_isolation_args(),
        *proc_args,
        *("--bind", str(paths.context), SANDBOX_CONTEXT),
        *("--ro-bind", str(paths.images), SANDBOX_IMAGES),
        *("--ro-bind", str(paths.outputs), SANDBOX_OUTPUTS),
        *("--remount-ro", "/", "--chdir", SANDBOX_CONTEXT),
    ]
    output = paths.outputs / output_name
    started = time.monotonic()
    with output.open("wb") as handle:
        process = await asyncio.create_subprocess_exec(
            "bwrap",
            *args,
            *("bash", "-c", _LIMITS, "bash", command),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=handle,
            stderr=asyncio.subprocess.STDOUT,
            env=_ENVIRONMENT,
            start_new_session=True,
        )
    try:
        await asyncio.wait_for(process.wait(), timeout_s)
        status = f"[exit {process.returncode}, {time.monotonic() - started:.1f}s]"
    except asyncio.TimeoutError:
        status = f"[killed after {timeout_s}s timeout]"
    finally:
        # Killing bwrap ends the PID namespace, so nothing outlives the call.
        _kill(process)
        await asyncio.shield(process.wait())
    text = _collect_output(output, f"{SANDBOX_OUTPUTS}/{output_name}")
    _prune_outputs(paths.outputs)
    separator = "" if not text or text.endswith("\n") else "\n"
    return f"{text}{separator}{status}"


def _kill(process: asyncio.subprocess.Process) -> None:
    if process.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)


def _collect_output(path: Path, shown_as: str) -> str:
    """Return the output, keeping the file only when the middle had to be cut out."""
    text = path.read_bytes().decode("utf-8", errors="replace")
    removed = len(text) - MAX_OUTPUT_CHARS
    if removed <= 0:
        path.unlink()
        return text
    half = MAX_OUTPUT_CHARS // 2
    notice = f"…[{removed} chars truncated; full output: {shown_as}]…"
    return f"{text[:half]}\n{notice}\n{text[-half:]}"


def _prune_outputs(directory: Path) -> None:
    saved = sorted(directory.iterdir(), key=lambda path: path.stat().st_mtime_ns)
    for path in saved[:-_KEPT_OUTPUTS]:
        path.unlink(missing_ok=True)

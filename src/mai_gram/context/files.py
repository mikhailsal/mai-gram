"""Files behind a self-managed context.

The model controls everything inside ``context/``. The bot therefore never follows a link
there, reads regular files only, and keeps its own records in ``context-state/``.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import uuid4

Item = dict[str, Any]

SANDBOX_CONTEXT = "/context"
SANDBOX_IMAGES = "/images"
SANDBOX_OUTPUTS = "/outputs"
TRANSCRIPT_NAME = "transcript.json"
TRANSCRIPT_PATH = f"{SANDBOX_CONTEXT}/{TRANSCRIPT_NAME}"

MAX_TRANSCRIPT_BYTES = 32 * 1024 * 1024
MAX_IMAGE_BYTES = 20 * 1024 * 1024
_MAX_COPIED_BYTES = 256 * 1024 * 1024
# Archiving recurses into directories, and the model can nest them without limit.
_MAX_COPIED_DEPTH = 50


@dataclass(frozen=True, slots=True)
class ContextPaths:
    """Host directories of one chat's self-managed context."""

    root: Path

    @classmethod
    def for_chat(cls, data_dir: str | Path, chat_id: str) -> ContextPaths:
        return cls(Path(data_dir).resolve() / chat_id)

    @property
    def context(self) -> Path:
        """The only directory the model can write to."""
        return self.root / "context"

    @property
    def transcript(self) -> Path:
        return self.context / TRANSCRIPT_NAME

    @property
    def state(self) -> Path:
        return self.root / "context-state"

    @property
    def checkpoints(self) -> Path:
        return self.state / "checkpoints"

    @property
    def images(self) -> Path:
        return self.state / "images"

    @property
    def outputs(self) -> Path:
        return self.state / "outputs"

    def prepare(self) -> None:
        """Create the directories and undo a ``chmod`` the model may have run on its own."""
        for path in (self.context, self.checkpoints, self.images, self.outputs):
            path.mkdir(parents=True, exist_ok=True)
        self.context.chmod(0o700)
        self.state.chmod(0o700)

    def write(self, target: Path, data: bytes) -> None:
        """Replace *target* atomically, whatever the model left under that name."""
        temporary = self.state / f".tmp-{uuid4().hex}"
        temporary.write_bytes(data)
        if target.is_dir() and not target.is_symlink():
            remove_tree(target)
        temporary.replace(target)

    def read_transcript(self) -> bytes:
        return read_regular(self.context, TRANSCRIPT_NAME, MAX_TRANSCRIPT_BYTES)

    def read_image(self, reference: str) -> bytes:
        """Read an image the transcript refers to by its path inside the sandbox."""
        path = PurePosixPath(SANDBOX_CONTEXT) / reference.removeprefix("file://")
        for mount, host in ((SANDBOX_IMAGES, self.images), (SANDBOX_CONTEXT, self.context)):
            if path.is_relative_to(mount):
                return read_regular(host, str(path.relative_to(mount)), MAX_IMAGE_BYTES)
        raise ValueError(f"the path must be inside {SANDBOX_CONTEXT}")

    def add_image(self, data: bytes) -> str:
        """Store an image the user sent and return its path inside the sandbox."""
        name = hashlib.sha256(data).hexdigest()[:32]
        self.write(self.images / name, data)
        return f"{SANDBOX_IMAGES}/{name}"


def remove_tree(root: Path) -> None:
    """Delete a directory the model may have locked or nested without limit.

    ``shutil.rmtree`` fails on both: it recurses, and a deep path is too long for the system.
    Here every subdirectory is first moved up into *root*.
    """
    pending = [root]
    while pending:
        directory = pending.pop()
        directory.chmod(0o700)
        with os.scandir(directory) as entries:
            children = list(entries)
        for child in children:
            path = Path(child.path)
            if child.is_dir(follow_symlinks=False):
                # A directory can be moved only while it is writable.
                path.chmod(0o700)
                pending.append(path.rename(root / f".del-{uuid4().hex}"))
            else:
                path.unlink()
        if directory != root:
            directory.rmdir()
    root.rmdir()


def read_regular(root: Path, relative: str, limit: int) -> bytes:
    """Read a regular file below *root* without following any link on the way."""
    parts = PurePosixPath(relative).parts
    if not parts or ".." in parts or relative.startswith("/"):
        raise ValueError("invalid path")
    directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            os.close(directory)
            directory = child
        # O_NONBLOCK: opening a FIFO must not hang the bot.
        opened = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    finally:
        os.close(directory)
    with os.fdopen(opened, "rb") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("not a regular file")
        if info.st_size > limit:
            raise ValueError(f"the file is larger than {limit // (1024 * 1024)} MB")
        return handle.read(limit)


def copy_regular_files(source: Path, target: Path) -> list[str]:
    """Copy the regular files below *source* without following links; return what was left out.

    A file that cannot be read or named is left out. A failure to write, such as a full disk,
    is raised: the caller must not take what was copied until then for a backup.
    """
    skipped: list[str] = []
    copied = 0
    pending = [source] if source.is_dir() else []
    while pending:
        directory = pending.pop()
        try:
            directory.chmod(0o700)
            with os.scandir(directory) as entries:
                children = sorted(entries, key=lambda entry: entry.name)
        except OSError:
            skipped.append(repr(str(directory.relative_to(source))))
            continue
        for child in children:
            relative = Path(child.path).relative_to(source)
            if child.is_dir(follow_symlinks=False):
                if len(relative.parts) < _MAX_COPIED_DEPTH:
                    pending.append(source / relative)
                else:
                    skipped.append(f"everything in {str(relative)!r}")
                continue
            try:
                str(relative).encode("utf-8")
                data = read_regular(source, str(relative), MAX_TRANSCRIPT_BYTES)
            except (OSError, ValueError):
                skipped.append(repr(str(relative)))
                continue
            copied += len(data)
            if copied > _MAX_COPIED_BYTES:
                return [*skipped, f"everything after {str(relative)!r}"]
            if not _write_copy(target / relative, data):
                skipped.append(repr(str(relative)))
    return skipped


def _write_copy(target: Path, data: bytes) -> bool:
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    except OSError as exc:
        if exc.errno != errno.ENAMETOOLONG:
            raise
        return False
    return True


def dump_items(items: list[Item]) -> bytes:
    text = json.dumps({"items": items}, ensure_ascii=False, indent=1, allow_nan=False)
    return text.encode("utf-8")


def parse_items(raw: bytes) -> list[Item]:
    """Parse a transcript; raise ``ValueError`` for anything that could not be sent again."""
    try:
        data = json.loads(raw.decode("utf-8"))
        items = data.get("items") if isinstance(data, dict) else data
        if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
            raise ValueError('expected {"items": [ {...}, ... ]}')
        # NaN and lone surrogates parse, but no request can carry them.
        dump_items(items)
    except RecursionError as exc:
        raise ValueError("the JSON is nested too deeply") from exc
    return items


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()

"""The bot must survive anything the model does inside its own directory."""

from __future__ import annotations

import errno
import os
from typing import TYPE_CHECKING

import pytest

from mai_gram.context.files import (
    ContextPaths,
    copy_regular_files,
    dump_items,
    parse_items,
    remove_tree,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def paths(tmp_path: Path) -> ContextPaths:
    result = ContextPaths.for_chat(tmp_path, "test-user@test-bot")
    result.prepare()
    return result


def test_transcript_link_is_not_followed(paths: ContextPaths, tmp_path: Path) -> None:
    secret = tmp_path / "secret.json"
    secret.write_text('{"items": []}')
    paths.transcript.symlink_to(secret)

    with pytest.raises(OSError):
        paths.read_transcript()

    paths.write(paths.transcript, b"new")
    assert paths.read_transcript() == b"new"
    assert secret.read_text() == '{"items": []}'


def test_fifo_and_oversized_files_are_refused(
    paths: ContextPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    os.mkfifo(paths.transcript)
    with pytest.raises(ValueError, match="not a regular file"):
        paths.read_transcript()

    paths.write(paths.transcript, b"x" * 10)
    monkeypatch.setattr("mai_gram.context.files.MAX_TRANSCRIPT_BYTES", 9)
    with pytest.raises(ValueError, match="larger than"):
        paths.read_transcript()


def test_locked_directory_in_place_of_the_transcript_is_replaced(paths: ContextPaths) -> None:
    locked = paths.transcript / "inner"
    (locked / "deep").mkdir(parents=True)
    locked.chmod(0)
    paths.transcript.chmod(0)
    paths.context.chmod(0)

    paths.prepare()
    paths.write(paths.transcript, b"new")

    assert paths.read_transcript() == b"new"


def test_images_are_read_only_from_the_sandbox_directories(
    paths: ContextPaths, tmp_path: Path
) -> None:
    reference = paths.add_image(b"photo")
    (paths.context / "sub").mkdir()
    (paths.context / "sub" / "own").write_bytes(b"drawn")
    (tmp_path / "secret").write_bytes(b"secret")
    (paths.context / "out").symlink_to(tmp_path)

    assert paths.read_image(reference) == b"photo"
    assert paths.read_image("sub/own") == b"drawn"
    assert paths.read_image("file:///context/sub/own") == b"drawn"
    for escape in ("/etc/passwd", "../context-state/state.json", "/context/../secret", "/context"):
        with pytest.raises(ValueError):
            paths.read_image(escape)
    with pytest.raises(OSError):
        paths.read_image("out/secret")


@pytest.mark.parametrize(
    "raw",
    [
        b"{broken",
        b"\xff\xfe",
        b'{"items": "text"}',
        b'{"items": ["text"]}',
        b'{"items": [{"a": NaN}]}',
        b'{"items": [{"a": "\\ud800"}]}',
        b"[" * 200_000,
    ],
)
def test_transcripts_no_request_could_carry_are_refused(raw: bytes) -> None:
    with pytest.raises(ValueError):
        parse_items(raw)


def test_items_round_trip_and_a_bare_list_is_accepted() -> None:
    items = [{"role": "user", "content": "привет"}]
    assert parse_items(dump_items(items)) == items
    assert parse_items(b'[{"role": "user", "content": "x"}]') == [{"role": "user", "content": "x"}]


def _nest(root: Path, name: str, depth: int) -> None:
    """Create a chain of directories, longer than any path the system accepts."""
    directory = os.open(root, os.O_RDONLY)
    for _ in range(depth):
        os.mkdir(name, dir_fd=directory)
        child = os.open(name, os.O_RDONLY, dir_fd=directory)
        os.close(directory)
        directory = child
    os.close(directory)


def test_endless_directories_are_skipped_and_removed(paths: ContextPaths, tmp_path: Path) -> None:
    _nest(paths.context, "directory", 1200)
    (paths.context / "notes.md").write_text("notes")
    target = tmp_path / "copy"

    (skipped,) = copy_regular_files(paths.context, target)
    assert "everything in" in skipped
    assert [path.name for path in target.iterdir()] == ["notes.md"]
    remove_tree(paths.context)
    assert not paths.context.exists()


@pytest.mark.parametrize("code", [errno.ENOSPC, errno.EDQUOT, errno.EIO])
def test_failure_to_write_a_copy_is_not_hidden(
    paths: ContextPaths, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    (paths.context / "notes.md").write_text("notes")

    def fail(*_: object) -> int:
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr("pathlib.Path.write_bytes", fail)
    with pytest.raises(OSError):
        copy_regular_files(paths.context, tmp_path / "copy")

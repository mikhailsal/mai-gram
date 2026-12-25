"""The bot must survive anything the model does inside its own directory."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

from mai_gram.context.files import ContextPaths, dump_items, parse_items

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

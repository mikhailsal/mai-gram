"""What is undone, kept or repaired when the API refuses a transcript."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from mai_gram.context.files import ContextPaths, dump_items
from mai_gram.context.items import question_index
from mai_gram.context.session import ContextSession, HistoryRow
from mai_gram.llm.provider import (
    ChatMessage,
    LLMContextLengthError,
    LLMError,
    LLMProviderError,
    MessageRole,
    ToolCall,
)

if TYPE_CHECKING:
    from pathlib import Path

BAD = LLMProviderError("Request failed (400): bad item", status_code=400)
TOO_LONG = LLMProviderError("prompt is too long: 9 tokens > 5 maximum", status_code=400)


@pytest.fixture
def paths(tmp_path: Path) -> ContextPaths:
    result = ContextPaths.for_chat(tmp_path, "test-user@test-bot")
    result.prepare()
    return result


def _row(ref: str, text: str, role: str = "user") -> HistoryRow:
    return HistoryRow(ref, {"role": role, "content": text})


def _open(paths: ContextPaths, *rows: HistoryRow) -> ContextSession:
    session = ContextSession(paths, system_prompt="system")
    session.begin(list(rows))
    return session


def _photo(paths: ContextPaths, name: str, *text: str) -> dict[str, Any]:
    reference = paths.add_image(b"\xff\xd8\xff" + name.encode())
    parts: list[dict[str, Any]] = [{"type": "text", "text": value} for value in text]
    parts.append({"type": "image_url", "image_url": {"url": reference}})
    return {"role": "user", "content": parts}


def _tool_turn(session: ContextSession, ref: str, items: list[dict[str, Any]] | None) -> None:
    """Run one tool call that leaves *items* in the transcript file."""
    if items is not None:
        session.paths.transcript.write_bytes(dump_items(items))
    session.note_persisted(ref)
    call = ToolCall(id=ref, name="bash", arguments="{}")
    session.complete_tool_turn(
        [
            ChatMessage(role=MessageRole.ASSISTANT, content="", tool_calls=[call]),
            ChatMessage(role=MessageRole.TOOL, content="done", tool_call_id=ref),
        ]
    )


def _contents(session: ContextSession) -> list[Any]:
    return [item["content"] for item in session.items]


def test_unverified_edit_is_undone_after_the_chat_went_on_elsewhere(paths: ContextPaths) -> None:
    """An outage right after a bad edit, then a failed regeneration of an older answer."""
    asked = [_row("u1", "one"), _row("a1", "first", "assistant"), _row("u2", "two")]
    session = _open(paths, asked[0])
    session.accept(None, None)
    session.finish("first", None, "a1")
    session = _open(paths, *asked)
    session.accept(None, None)
    _tool_turn(session, "t2", [{"role": "tool", "content": "orphan"}])
    assert session.recover(LLMProviderError("down", status_code=500)) is False

    _open(paths, asked[0])
    stored = _row("t2", "", "assistant")
    following = _open(paths, *asked, stored, _row("u3", "three"))
    assert "orphan" in _contents(following)
    assert following.recover(BAD) is True
    assert "orphan" not in _contents(following)
    assert "one" in _contents(following)
    assert "three" in _contents(following)


def test_refused_photo_leaves_the_accepted_ones(paths: ContextPaths) -> None:
    old, new = _photo(paths, "old", "look"), _photo(paths, "new", "and this")
    session = _open(paths, HistoryRow("u1", old))
    session.accept(None, None)
    session.finish("nice", None, "a1")

    rows = [HistoryRow("u1", old), _row("a1", "nice", "assistant"), HistoryRow("u2", new)]
    session = _open(paths, *rows)
    assert session.recover(BAD) is True
    assert old in session.items
    assert new not in session.items
    # A model without image input refuses the old ones too.
    assert session.recover(BAD) is True
    assert old not in session.items
    assert session.recover(BAD) is False


def test_overflow_trims_before_it_touches_images(paths: ContextPaths) -> None:
    photo = _photo(paths, "photo", "look")
    rows = [_row(f"r{index}", "x" * 20_000) for index in range(4)]
    session = _open(paths, *rows, HistoryRow("u1", photo))
    assert session.recover(TOO_LONG) is True
    assert photo in session.items
    assert "were removed" in session.items[0]["content"]


@pytest.mark.parametrize(
    "error",
    [
        TOO_LONG,
        LLMProviderError("Payload Too Large", status_code=413),
        LLMContextLengthError("Context length exceeded: maximum context length is 9 tokens"),
    ],
)
def test_overflow_keeps_an_edit_that_made_room(paths: ContextPaths, error: LLMError) -> None:
    session = _open(paths, _row("u1", "long " * 2000), _row("u2", "question"))
    session.accept(None, None)
    notes = [{"role": "user", "content": text} for text in ("summary " * 200, "question")]
    _tool_turn(session, "t1", notes)
    assert session.recover(error) is True
    assert "long " * 2000 not in _contents(session)
    # With nothing left to drop, the edit goes as well, and the retries still end.
    assert sum(session.recover(error) for _ in range(40)) < 40


def test_overflow_undoes_an_edit_that_grew(paths: ContextPaths) -> None:
    session = _open(paths, _row("u1", "one"), _row("u2", "question"))
    session.accept(None, None)
    _tool_turn(session, "t1", [*session.items, {"role": "user", "content": "x" * 9000}])
    assert session.recover(TOO_LONG) is True
    assert _contents(session)[:2] == ["one", "question"]
    assert "x" * 9000 not in _contents(session)


@pytest.mark.parametrize(
    "error",
    [
        LLMContextLengthError("Context length exceeded: invalid content in this context"),
        LLMProviderError("messages.3.tool_calls.0.id: string too long", status_code=400),
    ],
)
def test_other_errors_are_not_taken_for_an_overflow(paths: ContextPaths, error: LLMError) -> None:
    session = _open(paths, _row("u1", "long " * 2000), _row("u2", "question"))
    session.accept(None, None)
    _tool_turn(session, "t1", [{"role": "user", "content": "broken"}])
    assert session.recover(error) is True
    assert _contents(session)[:2] == ["long " * 2000, "question"]


def test_unpaired_tool_items_do_not_block_the_chat(paths: ContextPaths) -> None:
    """One provider may take what the next model's provider refuses."""
    session = _open(paths, _row("u1", "one"))
    session.accept(None, None)
    orphan = {"role": "tool", "content": "orphan", "tool_call_id": "x"}
    _tool_turn(session, "t1", [orphan, {"role": "user", "content": "one"}])
    session.accept(None, None)
    assert session.recover(BAD) is True
    assert orphan not in session.items


def test_lost_retry_keeps_the_context_it_started_from(paths: ContextPaths) -> None:
    rows = [_row("u1", "one"), _row("t1", "", "assistant")]
    session = _open(paths, rows[0])
    session.accept(None, None)
    _tool_turn(session, "t1", [{"role": "user", "content": "compacted"}])
    session.accept(None, None)

    retry = _open(paths, *rows)
    retry.accept(None, None)
    _tool_turn(retry, "t2", None)  # its messages never reach the chat history

    again = _open(paths, *rows)
    assert _contents(again)[0] == "compacted"
    assert not any("no longer stored" in str(content) for content in _contents(again))


def test_first_message_has_no_lost_context_to_report(paths: ContextPaths) -> None:
    session = _open(paths, _row("u1", "one"))
    session.accept(None, None)
    _tool_turn(session, "t1", None)
    assert _contents(_open(paths, _row("u1", "one"))) == ["one"]


@pytest.mark.parametrize("question", ["look", ""])
def test_question_is_not_confused_with_an_added_image(paths: ContextPaths, question: str) -> None:
    items = [
        {"role": "user", "content": "before"},
        _photo(paths, "asked", question),
        _photo(paths, "added", "look at this plot"),
        _photo(paths, "unlabelled"),
        {"role": "user", "content": "[harness] note"},
    ]
    assert question_index(items, question) == 1
    assert question_index(items, "rewritten by the model") == 0

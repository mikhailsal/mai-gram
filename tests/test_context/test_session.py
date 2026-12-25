"""How a transcript changes between requests and between turns."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from mai_gram.context.files import ContextPaths, dump_items, parse_items
from mai_gram.context.items import question_index
from mai_gram.context.session import ContextSession, HistoryRow
from mai_gram.llm.provider import (
    ChatMessage,
    LLMContextLengthError,
    LLMError,
    LLMModelNotFoundError,
    LLMProviderError,
    MessageRole,
    TokenUsage,
    ToolCall,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def paths(tmp_path: Path) -> ContextPaths:
    return ContextPaths.for_chat(tmp_path, "test-user@test-bot")


def _user(text: str) -> dict[str, Any]:
    return {"role": "user", "content": text}


def _row(ref: str, text: str, role: str = "user") -> HistoryRow:
    return HistoryRow(ref, {"role": role, "content": text})


def _open(paths: ContextPaths, *rows: HistoryRow, window: int = 0) -> ContextSession:
    session = ContextSession(paths, system_prompt="system", window=window)
    session.begin(list(rows))
    return session


def _texts(items: list[dict[str, Any]]) -> list[str]:
    """Contents without the counters of the status line."""
    return [str(item["content"]).split(" | ")[0] for item in items]


def _file(paths: ContextPaths) -> list[dict[str, Any]]:
    return parse_items(paths.read_transcript())


def _edit(paths: ContextPaths, items: list[dict[str, Any]]) -> None:
    paths.transcript.write_bytes(dump_items(items))


def _tool_turn(call_id: str = "a", result: str = "done") -> list[ChatMessage]:
    call = ToolCall(id=call_id, name="bash", arguments="{}")
    return [
        ChatMessage(role=MessageRole.ASSISTANT, content="", tool_calls=[call]),
        ChatMessage(role=MessageRole.TOOL, content=result, tool_call_id=call_id),
    ]


def _answer(session: ContextSession, text: str, ref: str) -> None:
    session.accept(TokenUsage(100, 10, 110, cached_tokens=40), 0.25)
    session.finish(text, None, ref)


def test_every_turn_ends_with_a_status_line(paths: ContextPaths) -> None:
    session = _open(paths, _row("u1", "hi"), window=1000)
    _answer(session, "hello", "a1")

    assert _file(paths) == session.items
    assert session.items[:2] == [_user("hi"), {"role": "assistant", "content": "hello"}]
    status = session.items[2]["content"]
    assert status.startswith(
        "[harness] turn 1 | context 100 / 1,000 tokens | total in 100 (cached 40) out 10 | $0.25 | "
    )


def test_edit_replaces_what_the_model_saw_and_keeps_the_current_turn(paths: ContextPaths) -> None:
    session = _open(paths, _row("u1", "long"), _row("a1", "answer", "assistant"), _row("u2", "go"))
    session.accept(None, None)
    _edit(paths, [_user("summary"), _user("go")])
    session.complete_tool_turn(_tool_turn())

    assert _texts(session.items) == [
        "summary",
        "go",
        "",
        "done",
        "[harness] loaded your edited transcript.json (3 -> 2 items; the 2 items of the current "
        "turn were appended after them).",
        "[harness] turn 1",
    ]
    assert _file(paths) == session.items
    sent = [message.content for message in session.request_messages()]
    assert sent[:3] == ["system", "summary", "go"]


def test_edit_survives_into_the_next_message(paths: ContextPaths) -> None:
    session = _open(paths, _row("u1", "one"))
    session.accept(None, None)
    _edit(paths, [_user("short")])
    session.note_persisted("t1")
    session.complete_tool_turn(_tool_turn())
    _answer(session, "ok", "a1")

    rows = [_row("u1", "one"), _row("t1", "done", "tool"), _row("a1", "ok", "assistant")]
    following = _open(paths, *rows, _row("u2", "two"))

    assert "one" not in _texts(following.items)
    assert _texts(following.items)[0] == "short"
    assert following.items[-1] == _user("two")


def test_added_image_goes_after_the_turn_that_added_it(paths: ContextPaths) -> None:
    session = _open(paths, _row("u1", "show"))
    session.accept(None, None)
    image = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "/images/a"}}]}
    _edit(paths, [_user("show"), image])
    session.complete_tool_turn(_tool_turn())

    assert [item["role"] for item in session.items[:4]] == ["user", "assistant", "tool", "user"]
    assert session.items[3] == image


@pytest.mark.parametrize("broken", [b"{", b"[1]"])
def test_unreadable_edit_is_reported_and_ignored(paths: ContextPaths, broken: bytes) -> None:
    session = _open(paths, _row("u1", "hi"))
    session.accept(None, None)
    paths.transcript.write_bytes(broken)
    session.complete_tool_turn(_tool_turn())

    assert session.items[0] == _user("hi")
    assert "could not be loaded" in _texts(session.items)[3]
    assert _file(paths) == session.items


def test_deleted_transcript_is_written_again(paths: ContextPaths) -> None:
    session = _open(paths, _row("u1", "hi"))
    paths.transcript.unlink()
    session.complete_tool_turn(_tool_turn())
    assert _file(paths)[0] == _user("hi")


def test_rejected_edit_is_rolled_back_with_the_error(paths: ContextPaths) -> None:
    session = _open(paths, _row("u1", "hi"))
    session.accept(None, None)
    session.complete_tool_turn(_tool_turn("a"))
    accepted = list(session.items)
    session.accept(None, None)
    _edit(paths, [item for item in accepted if item["role"] != "assistant"])
    session.complete_tool_turn(_tool_turn("b"))

    error = LLMProviderError("tool result without a call", status_code=400)
    assert session.recover(error) is True
    assert session.items[: len(accepted)] == accepted
    # The edit is undone, not the call that has already run.
    assert _texts(session.items)[len(accepted) : -1] == ["", "done"]
    assert "Error: tool result without a call" in session.items[-1]["content"]
    assert session.recover(error) is False


@pytest.mark.parametrize(
    "error",
    [LLMProviderError("down", status_code=503), LLMProviderError("reset"), LLMError("other")],
)
def test_outage_does_not_undo_an_edit(paths: ContextPaths, error: LLMError) -> None:
    session = _open(paths, _row("u1", "hi"))
    _edit(paths, [_user("edited")])
    session.complete_tool_turn(_tool_turn())
    assert session.recover(error) is False
    assert session.items[0] == _user("edited")


def test_rejection_inside_the_stream_undoes_an_edit(paths: ContextPaths) -> None:
    session = _open(paths, _row("u1", "hi"))
    _edit(paths, [_user("edited")])
    session.complete_tool_turn(_tool_turn())
    assert session.recover(LLMProviderError("unexpected tool_use_id")) is True
    assert session.items[0] == _user("hi")


def test_overflow_drops_the_oldest_items_but_never_the_question(paths: ContextPaths) -> None:
    rows = [_row(f"r{index}", f"{index} " + "x" * 400) for index in range(8)]
    session = _open(paths, *rows)

    assert session.recover(LLMContextLengthError("too long")) is True
    assert "oldest items were removed" in session.items[0]["content"]
    assert session.items[-1] == rows[-1].item
    while session.recover(LLMContextLengthError("too long")):
        assert session.items[-1] == rows[-1].item
    assert len(session.items) == 2


def test_known_window_is_kept_before_the_request(paths: ContextPaths) -> None:
    rows = [_row(f"r{index}", "x" * 400) for index in range(10)]
    session = _open(paths, *rows, window=500)
    assert "were removed" in session.items[0]["content"]
    assert 2 <= len(session.items) < 6


def test_regenerated_answer_starts_from_the_context_of_its_question(paths: ContextPaths) -> None:
    question = [_row("u1", "one"), _row("a1", "first", "assistant"), _row("u2", "two")]
    _answer(_open(paths, question[0]), "first", "a1")
    session = _open(paths, *question)
    before = list(session.items)
    _answer(session, "second", "a2")

    again = _open(paths, *question)
    assert again.items == before
    _answer(again, "better", "a3")
    following = _open(paths, *question, _row("a3", "better", "assistant"), _row("u3", "three"))
    assert "second" not in _texts(following.items)
    assert "better" in _texts(following.items)


def test_interruption_is_reported_before_the_next_message(paths: ContextPaths) -> None:
    session = _open(paths, _row("u1", "one"))
    session.interrupted()
    following = _open(paths, _row("u1", "one"), _row("u2", "two"))
    assert _texts(following.items) == [
        "one",
        "[harness] the user interrupted your previous turn.",
        "two",
    ]


def test_edit_left_by_an_unfinished_turn_is_taken_up(paths: ContextPaths) -> None:
    _open(paths, _row("u1", "one"))
    _edit(paths, [_user("edited")])
    following = _open(paths, _row("u1", "one"), _row("u2", "two"))
    assert _texts(following.items) == [
        "edited",
        "[harness] loaded your edited transcript.json (1 -> 1 items).",
        "two",
    ]


def test_preview_writes_nothing(paths: ContextPaths) -> None:
    session = ContextSession(paths, system_prompt="system", prefill="<")
    session.preview([_row("u1", "one")])
    assert [message.content for message in session.request_messages()] == ["system", "one", "<"]
    assert not paths.root.exists()


@pytest.mark.parametrize("state", ["{", "[]", '{"unknown": 1}'])
def test_damaged_records_fall_back_to_the_history(paths: ContextPaths, state: str) -> None:
    _open(paths, _row("u1", "one"))
    (paths.state / "state.json").write_text(state)
    for checkpoint in paths.checkpoints.iterdir():
        checkpoint.write_text("broken")
    assert _texts(_open(paths, _row("u1", "one")).items) == ["one"]


def test_failed_regeneration_keeps_the_context_of_the_old_answer(paths: ContextPaths) -> None:
    question = [_row("u1", "one"), _row("u2", "two")]
    _open(paths, question[0])
    _edit(paths, [_user("edited")])
    session = _open(paths, *question)
    before = list(session.items)
    _answer(session, "old", "a2")

    _open(paths, *question)  # a regeneration that never produces an answer
    _open(paths, *question, _row("a2", "old", "assistant"), _row("u3", "three"))
    assert _open(paths, *question).items == before


def test_regeneration_failing_after_a_tool_turn_keeps_the_old_context(
    paths: ContextPaths,
) -> None:
    asked = [_row("u1", "one"), _row("t1", "", "assistant")]
    session = _open(paths, asked[0])
    _edit(paths, [_user("compacted")])
    session.note_persisted("t1")
    session.complete_tool_turn(_tool_turn())
    before = list(session.items)
    _answer(session, "old", "a1")

    failed = _open(paths, *asked)
    failed.note_persisted("t2")
    failed.complete_tool_turn(_tool_turn())
    following = _open(paths, *asked, _row("a1", "old", "assistant"), _row("u2", "two"))
    assert _texts(following.items)[0] == "compacted"
    assert "one" not in _texts(following.items)
    assert _open(paths, *asked).items == before


def test_accepted_edit_survives_a_turn_without_an_answer(paths: ContextPaths) -> None:
    question = _row("u1", "one")
    session = _open(paths, question)
    _edit(paths, [_user("edited")])
    session.complete_tool_turn(_tool_turn())
    session.accept(None, None)

    following = _open(paths, question, _row("u2", "two"))
    before = list(following.items)
    assert following.recover(LLMProviderError("bad", status_code=400)) is False
    assert following.items == before


def test_overflow_does_not_undo_an_edit_that_made_room(paths: ContextPaths) -> None:
    session = _open(paths, _row("u1", "long " * 2000), _row("u2", "question"))
    session.accept(None, None)
    _edit(paths, [_user("summary"), _user("question")])
    session.complete_tool_turn(_tool_turn())
    session.recover(LLMContextLengthError("too long"))
    assert "long " * 2000 not in _texts(session.items)
    assert "question" in _texts(session.items)


def test_regeneration_context_survives_many_turns(
    paths: ContextPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("mai_gram.context.session._KEPT_CHECKPOINTS", 10)
    rows: list[HistoryRow] = []
    contexts = []
    for index in range(12):
        rows.append(_row(f"u{index}", f"question {index}"))
        session = _open(paths, *rows)
        for step in range(3):
            session.note_persisted(f"t{index}-{step}")
            session.complete_tool_turn(_tool_turn(f"{index}-{step}"))
        rows += [_row(f"t{index}-{step}", "stored", "assistant") for step in range(3)]
        contexts.append((list(rows), _texts(session.items)))
        session.finish("answer", None, f"a{index}")
        rows.append(_row(f"a{index}", "answer", "assistant"))

    assert len(list(paths.checkpoints.iterdir())) == 10
    history, context = contexts[4]
    assert _texts(_open(paths, *history).items) == context
    forgotten = _open(paths, *contexts[0][0])
    assert "rebuilt from the full chat history" in forgotten.items[-1]["content"]


def _with_image(paths: ContextPaths, text: str = "") -> dict[str, Any]:
    image = {"type": "image_url", "image_url": {"url": paths.add_image(b"\xff\xd8\xff photo")}}
    return {"role": "user", "content": [{"type": "text", "text": text}, image]}


def test_refused_image_the_model_added_is_undone(paths: ContextPaths) -> None:
    session = _open(paths, _row("u1", "draw"))
    session.accept(None, None)
    _edit(paths, [*session.items, _with_image(paths)])
    session.complete_tool_turn(_tool_turn())
    assert session.recover(LLMProviderError("bad image", status_code=400)) is True
    assert _texts(session.items)[:3] == ["draw", "", "done"]
    assert all(isinstance(item["content"], str) for item in session.items)


@pytest.mark.parametrize("photo", [False, True])
def test_overflow_keeps_the_question_before_an_added_image(
    paths: ContextPaths, photo: bool
) -> None:
    paths.prepare()
    question = _with_image(paths, "current question") if photo else _user("current question")
    session = _open(paths, _row("u1", "old " * 500), HistoryRow("u2", question))
    session.accept(None, None)
    _edit(paths, [*session.items, _with_image(paths, "label")])
    session.complete_tool_turn(_tool_turn())
    session.accept(None, None)
    assert session.recover(LLMProviderError("refused image", status_code=400)) is True
    while session.recover(LLMContextLengthError("too long")):
        pass
    assert "old " * 500 not in _texts(session.items)
    assert any("current question" in text for text in _texts(session.items))


def test_refused_image_does_not_block_the_chat(paths: ContextPaths) -> None:
    paths.prepare()
    image = paths.add_image(b"\xff\xd8\xff photo")
    photo = {"type": "image_url", "image_url": {"url": image}}
    row = HistoryRow("u1", {"role": "user", "content": [{"type": "text", "text": ""}, photo]})
    error = LLMModelNotFoundError("Model not found: No endpoints found that support image input")

    failed = _open(paths, row)
    assert failed.recover(error) is True
    assert failed.recover(error) is False
    assert _file(paths) == [row.item]  # nothing is given up for a request that failed anyway

    session = _open(paths, row)
    assert session.recover(error) is True
    session.accept(None, None)
    (item,) = _file(paths)
    assert image in item["content"][1]["text"]
    assert "support image input" in item["content"][1]["text"]
    assert question_index([_user("before"), item, _user("[harness] note")], "") == 1


@pytest.mark.parametrize(
    "error",
    [
        LLMProviderError("Payload too large", status_code=413),
        LLMProviderError("prompt is too long: 9 tokens > 5 maximum", status_code=400),
    ],
)
def test_overflow_is_recognized_and_saved_once_accepted(
    paths: ContextPaths, error: LLMError
) -> None:
    rows = [_row(f"r{index}", "x" * 400) for index in range(8)]
    session = _open(paths, *rows)
    assert session.recover(error) is True
    assert len(_file(paths)) == 8
    session.accept(None, None)
    assert "were removed" in _file(paths)[0]["content"]


def test_short_chat_is_not_trimmed_after_a_long_answer(paths: ContextPaths) -> None:
    session = _open(paths, _row("u1", "hi"), window=128_000)
    # Most of these tokens are the system prompt and the tools, not the transcript.
    session.accept(TokenUsage(1500, 1500, 3000), None)
    session.finish("a" * 6000, None, "a1")
    rows = [_row("u1", "hi"), _row("a1", "a" * 6000, "assistant"), _row("u2", "more")]
    assert _open(paths, *rows, window=128_000).items[0] == _user("hi")


def test_measured_request_near_the_window_is_trimmed(paths: ContextPaths) -> None:
    rows = [_row(f"r{index}", "x" * 400) for index in range(10)]
    session = _open(paths, *rows, window=5000)
    session.accept(TokenUsage(4900, 10, 4910), None)
    session.finish("a" * 1200, None, "a1")
    assert "were removed" in session.items[0]["content"]
    assert session.items[-2]["content"] == "a" * 1200


def test_rollback_keeps_an_earlier_accepted_edit(paths: ContextPaths) -> None:
    session = _open(paths, _row("u1", "long"))
    for text in ("accepted", "rejected"):
        session.accept(None, None)
        _edit(paths, [_user(text)])
        session.complete_tool_turn(_tool_turn(text))
    assert session.recover(LLMProviderError("bad", status_code=400)) is True
    texts = _texts(session.items)
    assert texts[:3] == ["accepted", "", "done"]
    assert texts[-3:-1] == ["", "done"]

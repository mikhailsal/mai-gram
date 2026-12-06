"""Exercise Telegram stop updates and saved replies with offline transports."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import pytest

from mai_gram.llm.provider import StreamChunk
from mai_gram.mcp_servers.manager import MCPManager
from tests.test_integration.test_telegram_rich_inbound import _message
from tests.test_integration.test_telegram_rich_inbound import conversation as conversation

if TYPE_CHECKING:
    from tests.test_integration.test_telegram_rich_inbound import TelegramConversation


@pytest.mark.parametrize("conversation", ["empty"], indirect=True)
async def test_stop_on_thinking_indicator_publishes_nothing(conversation: TelegramConversation):
    provider_gate = asyncio.Event()
    conversation.before_chunks = provider_gate
    await conversation.enqueue(_message(1, text="Wait for me"))

    try:
        await asyncio.wait_for(conversation.provider_started.wait(), timeout=2)
        preview = await asyncio.wait_for(conversation.draft_requests.get(), timeout=2)
        assert preview["rich_message"] == {"blocks": [{"type": "thinking", "text": "Thinking…"}]}
        assert preview["can_stop"] is True
        assert preview["keep_on_stop"] is False
        await conversation.stop(preview["draft_id"])
        await conversation.drain()

        assert conversation.provider_closed.is_set()
        assert conversation.deliveries == ["draft"]
        assert await conversation.stored_user_turns() == ["Wait for me"]
        assert await conversation.stored_turns("assistant") == []
    finally:
        provider_gate.set()


@pytest.mark.parametrize("conversation", ["xml"], indirect=True)
async def test_stop_publishes_last_acknowledged_preview_before_queued_updates(
    conversation: TelegramConversation,
):
    conversation.chunks = [
        (0, StreamChunk(content="<thought>Private</thought><content>**Preview**")),
        (1.1, StreamChunk(content=" not yet acknowledged</content>", finish_reason="stop")),
    ]
    draft_gate = asyncio.Event()
    final_gate = asyncio.Event()
    conversation.draft_gates[2] = draft_gate
    conversation.final_gate = final_gate
    await conversation.enqueue(_message(1, text="Stop midway"))
    try:
        first = await asyncio.wait_for(conversation.draft_requests.get(), timeout=2)
        second = await asyncio.wait_for(conversation.draft_requests.get(), timeout=2)
        assert first["draft_id"] == second["draft_id"]
        assert first["can_stop"] is True
        assert first["keep_on_stop"] is True
        await conversation.enqueue(_message(2, rich_message={"blocks": [{"type": "unrecognized"}]}))
        await conversation.stop(first["draft_id"])
        await asyncio.wait_for(conversation.final_started.wait(), timeout=2)
        await conversation.stop(first["draft_id"])
        assert conversation.deliveries == ["draft", "draft", "rich"]
        final_gate.set()
        await conversation.drain()
        await conversation.stop(first["draft_id"])

        assert not draft_gate.is_set()
        assert conversation.deliveries == ["draft", "draft", "rich", "message"]
        assert conversation.provider_closed_on_publish == [True]
        assert conversation.final_params[0]["rich_message"]["markdown"] == "**Preview**"
        assert await conversation.stored_turns("assistant") == ["**Preview**"]
        published = conversation.rich_messages[0]
        assert conversation.handler._response_message_ids["100"] == [str(published["message_id"])]
        await conversation.press(published, "cut")
        assert conversation.plain_messages[-1]["reply_markup"]["inline_keyboard"]
    finally:
        draft_gate.set()
        final_gate.set()


@pytest.mark.parametrize("conversation", ["empty"], indirect=True)
async def test_stop_matches_chat_thread_and_draft(conversation: TelegramConversation):
    provider_gate = asyncio.Event()
    conversation.after_chunks = provider_gate
    await conversation.enqueue(_message(1, text="A topic question", message_thread_id=77))
    try:
        preview = await asyncio.wait_for(conversation.draft_requests.get(), timeout=2)
        draft_id = preview["draft_id"]
        assert preview["message_thread_id"] == 77
        await conversation.stop(draft_id, chat_id=999, thread_id=77)
        await conversation.stop(draft_id, thread_id=78)
        await conversation.stop(draft_id)
        await conversation.stop(draft_id + 1, thread_id=77)
        assert not conversation.provider_closed.is_set()
        await conversation.stop(draft_id, thread_id=77)
        await conversation.drain()

        assert conversation.final_params[0]["message_thread_id"] == 77
        assert conversation.provider_closed_on_publish == [True]
        assert await conversation.stored_turns("assistant") == ["Offline answer."]
    finally:
        provider_gate.set()


@pytest.mark.parametrize("conversation", ["empty"], indirect=True)
async def test_stop_during_final_publication_does_not_send_another_reply(
    conversation: TelegramConversation,
):
    final_gate = asyncio.Event()
    conversation.final_gate = final_gate
    await conversation.enqueue(_message(1, text="Finish the answer"))
    try:
        await asyncio.wait_for(conversation.final_started.wait(), timeout=2)
        draft_id = conversation.drafts[0]["draft_id"]
        await conversation.stop(draft_id)
        assert conversation.deliveries == ["draft", "rich"]
        assert conversation.rich_messages == []
        final_gate.set()
        await conversation.drain()
        await conversation.stop(draft_id)

        assert conversation.deliveries == ["draft", "rich"]
        assert len(conversation.rich_messages) == 1
        assert (
            conversation.final_params[0]["rich_message"]["markdown"]
            == "Offline answer.\n\n0/0 tokens"
        )
        assert await conversation.stored_turns("assistant") == ["Offline answer."]
    finally:
        final_gate.set()


@pytest.mark.parametrize("conversation", ["empty"], indirect=True)
async def test_stop_removes_an_interrupted_tool_turn(
    conversation: TelegramConversation, monkeypatch: pytest.MonkeyPatch
):
    started, closed, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def run_tool(*_args: Any) -> None:
        started.set()
        try:
            await release.wait()
        finally:
            closed.set()

    monkeypatch.setattr(MCPManager, "call_tool", run_tool)
    conversation.chunks = [
        (
            0,
            StreamChunk(
                content="Checking the wiki.",
                tool_calls_delta=[
                    {
                        "index": 0,
                        "id": "call_1",
                        "function": {"name": "wiki_list", "arguments": "{}"},
                    }
                ],
                finish_reason="tool_calls",
            ),
        )
    ]
    await conversation.enqueue(_message(1, text="Check the wiki"))
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        await conversation.stop(conversation.drafts[0]["draft_id"])
        await conversation.drain()

        assert closed.is_set()
        assert await conversation.stored_turns("assistant") == ["Checking the wiki."]
        assert await conversation.stored_turns("tool") == []
    finally:
        release.set()


@pytest.mark.parametrize("conversation", ["empty"], indirect=True)
@pytest.mark.parametrize("timed_out", [False, True])
async def test_stopped_regeneration_replaces_history_only_after_confirmed_publication(
    conversation: TelegramConversation, timed_out: bool
):
    await conversation.receive(_message(1, text="Show the totals"))
    conversation.draft_requests.get_nowait()
    await conversation.press(conversation.rich_messages[0], "regen")
    dialog = conversation.plain_messages[-1]
    conversation.chunks = [(0, StreamChunk(content="Partial revision."))]
    conversation.time_out_rich_final = timed_out
    stream_gate = asyncio.Event()
    conversation.after_chunks = stream_gate
    generation = asyncio.create_task(conversation.press(dialog, "confirm_regen"))
    try:
        preview = await asyncio.wait_for(conversation.draft_requests.get(), timeout=2)
        assert await conversation.stored_turns("assistant") == ["Offline answer."]
        await conversation.stop(preview["draft_id"])
        await asyncio.wait_for(generation, timeout=2)

        assert conversation.deliveries == ["draft", "rich", "message", "draft", "rich"]
        assert conversation.final_params[-1]["rich_message"]["markdown"] == "Partial revision."
        expected = "Offline answer." if timed_out else "Partial revision."
        assert await conversation.stored_turns("assistant") == [expected]
    finally:
        stream_gate.set()
        await asyncio.wait_for(generation, timeout=2)

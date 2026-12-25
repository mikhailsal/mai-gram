"""A self-managed context through real Telegram updates, SQLite and the bot handler."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import update

from mai_gram.bot.history_actions import CUT_DISABLED
from mai_gram.context.files import ContextPaths, dump_items, parse_items
from mai_gram.core.prompt_preview_service import PromptPreviewService
from mai_gram.db.database import get_session
from mai_gram.db.history import cut_history
from mai_gram.db.models import Chat
from mai_gram.llm.provider import StreamChunk
from tests.test_integration.test_telegram_rich_inbound import CHAT_ID, PHOTO, _message

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from tests.test_integration.test_telegram_rich_inbound import TelegramConversation

pytestmark = pytest.mark.integration


class _Script:
    """Give every request its own chunks."""

    def __init__(self, *turns: StreamChunk) -> None:
        self._turns = iter(turns)

    def __iter__(self) -> Iterator[tuple[float, StreamChunk]]:
        return iter([(0, next(self._turns))])


def _say(text: str) -> StreamChunk:
    return StreamChunk(content=text, finish_reason="stop")


def _bash(command: str) -> StreamChunk:
    function = {"name": "bash", "arguments": f'{{"command": "{command}"}}'}
    delta = {"index": 0, "id": "c1", "type": "function", "function": function}
    return StreamChunk(content="", finish_reason="tool_calls", tool_calls_delta=[delta])


@pytest.fixture
async def paths(conversation: TelegramConversation, tmp_path: Path) -> ContextPaths:
    async with get_session() as session:
        await session.execute(update(Chat).values(self_managed_context=True))
    return ContextPaths.for_chat(tmp_path, CHAT_ID)


@pytest.fixture
def shell(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[dict[str, Any]]]:
    """Stand-in shell: a command names the items it writes into the transcript."""
    commands: dict[str, list[dict[str, Any]]] = {}

    async def run(paths: ContextPaths, command: str, *_: Any) -> str:
        paths.transcript.write_bytes(dump_items(commands[command]))
        return "[exit 0, 0.0s]"

    monkeypatch.setattr("mai_gram.context.bash_server.run_bash", run)
    return commands


def _sent(conversation: TelegramConversation, index: int = -1) -> list[str]:
    return [message.content.split(" | ")[0] for message in conversation.prompts[index]]


async def test_model_forgets_what_it_deleted_and_the_chat_history_stays(
    conversation: TelegramConversation, paths: ContextPaths, shell: dict[str, Any]
) -> None:
    shell["shorten"] = [{"role": "user", "content": "Summary: greeted."}]
    conversation.chunks = _Script(_say("Hello."), _bash("shorten"), _say("Done."), _say("Next."))  # type: ignore[assignment]
    await conversation.receive(_message(1, text="A very long greeting"))
    await conversation.receive(_message(2, text="Tidy up"))
    await conversation.receive(_message(3, text="And now?"))

    assert "/context/transcript.json" in _sent(conversation)[0]
    assert _sent(conversation, 1)[1:] == [
        "A very long greeting",
        "Hello.",
        "[harness] turn 1",
        "Tidy up",
    ]
    assert _sent(conversation)[1:] == [
        "Summary: greeted.",
        "",
        "[exit 0, 0.0s]",
        "[harness] loaded your edited transcript.json (4 -> 1 items; the 2 items of the current "
        "turn were appended after them).",
        "[harness] turn 2",
        "Done.",
        "[harness] turn 3",
        "And now?",
    ]
    assert await conversation.stored_user_turns() == [
        "A very long greeting",
        "Tidy up",
        "And now?",
    ]


@pytest.mark.parametrize("conversation", ["empty"], indirect=True)
async def test_regeneration_starts_from_the_same_context(
    conversation: TelegramConversation, paths: ContextPaths, shell: dict[str, Any]
) -> None:
    shell["wipe"] = [{"role": "user", "content": "Wiped."}]
    conversation.chunks = _Script(
        _say("One."), _bash("wipe"), _say("Two."), _say("Better."), _say("Three.")
    )  # type: ignore[assignment]
    await conversation.receive(_message(1, text="First"))
    await conversation.receive(_message(2, text="Second"))
    await conversation.press(conversation.rich_messages[-1], "regen")
    await conversation.press(conversation.plain_messages[-1], "confirm_regen")

    # As in ordinary chats, the tool turn stays and only the final answer is repeated.
    assert _sent(conversation) == _sent(conversation, 2)
    await conversation.receive(_message(3, text="Third"))
    assert _sent(conversation)[1] == "Wiped."
    assert _sent(conversation)[-3:] == ["Better.", "[harness] turn 4", "Third"]
    assert "Two." not in _sent(conversation)


@pytest.mark.parametrize("conversation", ["empty"], indirect=True)
async def test_cut_is_off(conversation: TelegramConversation, paths: ContextPaths) -> None:
    conversation.chunks = _Script(_say("Hello."))  # type: ignore[assignment]
    await conversation.receive(_message(1, text="Hi"))
    reply = conversation.rich_messages[-1]
    [[button]] = reply["reply_markup"]["inline_keyboard"]
    action, _, ref = button["callback_data"].partition(":")
    assert action == "regen"

    # A button from elsewhere, such as an older message, must not move the boundary either.
    for stale in ("cut", "confirm_cut"):
        button["callback_data"] = f"{stale}:{ref}"
        await conversation.press(reply, stale)
        assert conversation.plain_messages[-1]["text"] == CUT_DISABLED
    async with get_session() as session:
        assert await cut_history(session, CHAT_ID, ref) is None
    assert await conversation.cut_target() is None


async def test_photo_is_a_file_in_the_transcript_and_an_image_in_the_request(
    conversation: TelegramConversation, paths: ContextPaths
) -> None:
    conversation.download.return_value = b"\xff\xd8\xff photo"
    await conversation.receive(_message(1, photo=[PHOTO], caption="What is it?"))
    await conversation.receive(_message(2, text="Sure?"))

    stored = parse_items(paths.read_transcript())[0]["content"]
    assert stored[1]["image_url"]["url"].startswith("/images/")
    raw = conversation.prompts[-1][1].raw
    assert raw is not None
    assert raw["content"][0]["text"] == "What is it?"
    assert raw["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


@pytest.mark.parametrize("conversation", ["empty"], indirect=True)
async def test_stop_is_reported_to_the_model(
    conversation: TelegramConversation, paths: ContextPaths
) -> None:
    conversation.after_chunks = asyncio.Event()
    await conversation.enqueue(_message(1, text="Long task"))
    preview = await asyncio.wait_for(conversation.draft_requests.get(), timeout=2)
    await conversation.stop(preview["draft_id"])
    await conversation.drain()

    conversation.after_chunks = None
    await conversation.receive(_message(2, text="Go on"))
    assert _sent(conversation)[1] == "Long task"
    assert _sent(conversation)[-2:] == [
        "[harness] the user interrupted your previous turn.",
        "Go on",
    ]


async def test_prompt_preview_shows_the_transcript_without_changing_it(
    conversation: TelegramConversation, paths: ContextPaths, tmp_path: Path
) -> None:
    await conversation.receive(_message(1, text="Hi"))
    before = paths.read_transcript()
    settings = MagicMock(wiki_context_limit=5, short_term_limit=50)
    settings.get_max_context_tokens.return_value = 0
    settings.get_tool_filter.return_value = (None, None)
    settings.get_prompt_config.return_value = None
    service = PromptPreviewService(
        MagicMock(count_tokens=AsyncMock(return_value=1)),
        settings,
        memory_data_dir=str(tmp_path),
        test_mode=True,
    )
    async with get_session() as session:
        preview = await service.build_preview(session, chat_id=CHAT_ID)

    assert [message.content for message in preview.context[1:3]] == ["Hi", "Offline answer."]
    assert "bash" in [tool.name for tool in preview.tools]
    assert paths.read_transcript() == before

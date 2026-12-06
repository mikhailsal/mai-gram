"""Tests for the temporary Telegram rich draft transport."""

import asyncio
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, Mock

import pytest
from telegram import Update
from telegram.error import BadRequest, RetryAfter, TimedOut

from mai_gram.messenger.base import OutgoingMessage
from mai_gram.messenger.telegram import TelegramMessenger


def _running_messenger(**options: Any) -> tuple[TelegramMessenger, AsyncMock]:
    messenger = TelegramMessenger("fake-token", **options)
    request = AsyncMock(return_value=True)
    bot = SimpleNamespace(do_api_request=request, bot=SimpleNamespace(api_kwargs={}))
    messenger._app = cast("Any", SimpleNamespace(bot=bot, running=True))
    return messenger, request


async def test_rich_draft_sends_markdown_through_public_request() -> None:
    messenger, request = _running_messenger(rich_drafts_enabled=True)
    markdown = "| Value |\n| --- |\n| **42** |"

    assert messenger.supports_rich_drafts("42")
    assert await messenger.send_rich_draft("42", 7, markdown)
    request.assert_awaited_once_with(
        "sendRichMessageDraft",
        api_kwargs={"chat_id": 42, "draft_id": 7, "rich_message": {"markdown": markdown}},
    )


async def test_stop_target_is_scoped_to_the_receiving_bot() -> None:
    first, _ = _running_messenger(rich_drafts_enabled=True)
    second, _ = _running_messenger(rich_drafts_enabled=True)
    first_stop, second_stop = Mock(), Mock()
    update = Update.de_json(
        {"update_id": 1, "stopped_message_generation": {"chat": {"id": 42}, "draft_id": 7}},
        first.bot,
    )
    assert update is not None

    with first.track_rich_draft("42", 7, first_stop), second.track_rich_draft("42", 7, second_stop):
        await first._handle_stop_update(update, cast("Any", None))

    await first._handle_stop_update(update, cast("Any", None))
    first_stop.assert_called_once_with()
    second_stop.assert_not_called()


async def test_rich_draft_requires_an_enabled_running_application_with_public_request() -> None:
    messenger, request = _running_messenger()
    no_app = TelegramMessenger("fake-token", rich_drafts_enabled=True)
    no_request, _ = _running_messenger(rich_drafts_enabled=True)
    starting, startup_request = _running_messenger(rich_drafts_enabled=True)
    cast("Any", no_request._app).bot.do_api_request = None
    cast("Any", starting._app).running = False

    for unsupported in (messenger, no_app, no_request, starting):
        assert not unsupported.supports_rich_drafts("42")
        assert not await unsupported.send_rich_draft("42", 7, "Draft")
    request.assert_not_awaited()
    startup_request.assert_not_awaited()


@pytest.mark.parametrize(
    "chat_id",
    [
        "0",
        "-10042",
        "@channel",
        " 42",
        "4_2",
        "\uff14\uff12",
        pytest.param("9" * 5000, id="overflow"),
    ],
)
async def test_rich_draft_rejects_non_private_chat_ids(chat_id: str) -> None:
    messenger, request = _running_messenger(rich_drafts_enabled=True)

    assert not messenger.supports_rich_drafts(chat_id)
    assert not await messenger.send_rich_draft(chat_id, 7, "Draft")
    request.assert_not_awaited()


@pytest.mark.parametrize("raw_flag", [False, True])
async def test_rich_draft_rejects_private_topic_mode(raw_flag: bool) -> None:
    messenger, request = _running_messenger(rich_drafts_enabled=True)
    bot_info = cast("Any", messenger._app).bot.bot
    if raw_flag:
        bot_info.api_kwargs = {"has_topics_enabled": True}
    else:
        bot_info.has_topics_enabled = True

    assert not messenger.supports_rich_drafts("42")
    assert not await messenger.send_rich_draft("42", 7, "Draft")
    request.assert_not_awaited()


async def test_rich_draft_rejects_invalid_payloads() -> None:
    messenger, request = _running_messenger(rich_drafts_enabled=True)

    assert not await messenger.send_rich_draft("42", 0, "Draft")
    assert not await messenger.send_rich_draft("42", 7, "")
    assert not await messenger.send_rich_draft("42", 7, "x" * 32_769)
    request.assert_not_awaited()
    assert await messenger.send_rich_draft("42", 7, "é" * 32_768)


async def test_rich_final_rejects_oversized_markdown_before_publication() -> None:
    messenger, request = _running_messenger(rich_drafts_enabled=True)
    message = OutgoingMessage(text="x" * 32_769, chat_id="42")

    assert await messenger.send_rich_message(message) is None
    request.assert_not_awaited()

    message.text = "é" * 32_768
    request.return_value = {"message_id": 7}
    result = await messenger.send_rich_message(message)
    assert result is not None and result.success and result.message_id == "7"


@pytest.mark.parametrize("ack", [{}, {"message_id": 0}, {"message_id": True}])
async def test_unusable_rich_final_acknowledgement_does_not_allow_fallback(ack: dict) -> None:
    messenger, request = _running_messenger(rich_drafts_enabled=True)
    request.return_value = ack

    result = await messenger.send_rich_message(OutgoingMessage(text="Answer", chat_id="42"))

    assert result is not None and not result.success and result.message_id is None
    request.assert_awaited_once()


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(None, id="false-result"),
        pytest.param(BadRequest("Private preview payload with fake-token"), id="bad-request"),
        pytest.param(RetryAfter(5), id="rate-limited"),
        pytest.param(TimedOut(), id="timeout"),
    ],
)
async def test_rich_draft_reports_rejection_without_retry(
    error: Exception | None, caplog: pytest.LogCaptureFixture
) -> None:
    messenger, request = _running_messenger(rich_drafts_enabled=True)
    request.return_value = False
    request.side_effect = error

    with caplog.at_level("DEBUG"):
        assert not await messenger.send_rich_draft("42", 7, "Private preview payload")
    request.assert_awaited_once()
    assert "Private preview payload" not in caplog.text
    assert "fake-token" not in caplog.text


async def test_rich_draft_stall_does_not_hold_up_the_final_reply(monkeypatch) -> None:
    messenger, request = _running_messenger(rich_drafts_enabled=True)
    monkeypatch.setattr("mai_gram.messenger.telegram._RICH_DRAFT_TIMEOUT", 0.01)
    blocked = asyncio.Event()

    async def stall(*_args, **_kwargs) -> None:
        await blocked.wait()

    request.side_effect = stall

    assert not await messenger.send_rich_draft("42", 7, "Temporary draft")
    request.assert_awaited_once()

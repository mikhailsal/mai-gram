"""Exercise real Telegram update dispatch through LLM prompt assembly offline."""

from __future__ import annotations

import json
from itertools import count
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import select
from telegram import Update
from telegram.ext import Updater
from telegram.request import HTTPXRequest

from mai_gram.bot.handler import BotHandler
from mai_gram.db.database import close_db, get_session, init_db
from mai_gram.db.migrations import run_migrations
from mai_gram.db.models import Chat, Message
from mai_gram.llm.provider import StreamChunk
from mai_gram.messenger.telegram import TelegramMessenger
from mai_gram.messenger.telegram_support import build_application

if TYPE_CHECKING:
    from mai_gram.llm.provider import ChatMessage
    from mai_gram.messenger.telegram_support import TelegramApplication

pytestmark = pytest.mark.integration

CHAT = {"id": 100, "type": "private", "first_name": "Example"}
USER = {"id": 100, "is_bot": False, "first_name": "Example"}
BOT = {"id": 123, "is_bot": True, "first_name": "Example", "username": "audit_bot"}
CHAT_ID = "100@audit_bot"
CELL = {"type": "bold", "text": "42 ₽"}
TABLE = {
    "type": "table",
    "cells": [
        [{"text": "Item", "is_header": True}, {"text": "Total", "is_header": True}],
        [{"text": "Tickets"}, {"text": CELL}],
        [{"text": "Fees | tax"}, {"text": "3 ₽\n(estimate)"}],
        [{}, {"text": "Subtotal"}],
    ],
}
PHOTO = {"file_id": "photo", "file_unique_id": "unique", "width": 1, "height": 1}


def _message(message_id: int, **fields: Any) -> dict[str, Any]:
    return {"message_id": message_id, "chat": CHAT, "from": USER, "date": 1_700_000_000, **fields}


class TelegramConversation:
    def __init__(self, app: TelegramApplication) -> None:
        self.app = app
        self.sent: list[str] = []
        self.prompts: list[list[ChatMessage]] = []
        self.download = AsyncMock(return_value=b"photo bytes")
        self.sent_ids = count(1000)

    async def telegram_response(self, url: str, **kwargs: Any) -> tuple[int, bytes]:
        match url.rsplit("/", 1)[-1]:
            case "getMe":
                result = BOT
            case "sendChatAction" | "setMyCommands":
                result = True
            case "sendMessage":
                text = kwargs["request_data"].parameters["text"]
                self.sent.append(text)
                result = _message(next(self.sent_ids), text=text)
            case "editMessageText":
                params = kwargs["request_data"].parameters
                result = _message(params["message_id"], text=params["text"])
            case _:
                pytest.fail(f"Unexpected Telegram request to {url.rsplit('/', 1)[-1]}")
        return 200, json.dumps({"ok": True, "result": result}).encode()

    async def generate(self, messages: list[ChatMessage], **_: Any):
        self.prompts.append(messages)
        yield StreamChunk(content="Offline answer.", finish_reason="stop")

    async def receive(self, payload: dict[str, Any]) -> None:
        update = Update.de_json(
            {"update_id": payload["message_id"], "message": payload}, self.app.bot
        )
        assert update is not None
        await self.app.process_update(update)

    async def stored_user_turns(self) -> list[str]:
        async with get_session() as session:
            return list(
                await session.scalars(
                    select(Message.content)
                    .where(Message.chat_id == CHAT_ID, Message.role == "user")
                    .order_by(Message.id)
                )
            )


@pytest.fixture
async def conversation(tmp_path, monkeypatch):
    app = build_application("123:offline")
    flow = TelegramConversation(app)
    monkeypatch.setattr("mai_gram.messenger.telegram.build_application", lambda _token: app)
    monkeypatch.setattr(Updater, "start_polling", AsyncMock())
    monkeypatch.setattr(HTTPXRequest, "do_request", flow.telegram_response)

    engine = await init_db(f"sqlite+aiosqlite:///{tmp_path / 'inbound.db'}")
    await run_migrations(engine)
    async with get_session() as session:
        session.add(
            Chat(
                id=CHAT_ID,
                user_id="100",
                bot_id="audit_bot",
                llm_model="test/model",
                system_prompt="Offline test assistant.",
                send_datetime=False,
            )
        )

    messenger = TelegramMessenger("123:offline", bot_id="audit_bot")
    monkeypatch.setattr(messenger, "download_file", flow.download)
    provider = MagicMock(count_tokens=AsyncMock(return_value=0), generate_stream=flow.generate)
    BotHandler(messenger, provider, test_mode=True, memory_data_dir=str(tmp_path))
    await messenger.start()
    try:
        yield flow
    finally:
        await messenger.stop()
        await close_db()


async def test_rich_table_and_selected_cell_reach_the_model(conversation: TelegramConversation):
    rich_source = _message(
        1,
        rich_message={
            "blocks": [
                {"type": "heading", "text": "Expenses", "size": 2},
                {"type": "paragraph", "text": ["Total for ", {"type": "italic", "text": "May"}]},
                {"type": "unrecognized", "text": "skip this"},
                TABLE,
                {
                    "type": "list",
                    "items": [{"label": "1.", "blocks": [{"type": "paragraph", "text": "Check"}]}],
                },
                {"type": "pre", "language": "python", "text": "if total:\n    print(total)"},
            ]
        },
    )
    await conversation.receive(rich_source)
    await conversation.receive(
        _message(
            2,
            text="What does this value mean?",
            reply_to_message=rich_source,
            quote={"text": "", "rich_texts": [CELL], "position": 6, "is_manual": True},
        )
    )

    assert len(conversation.prompts) == 2
    original, followup = [prompt[-1].content for prompt in conversation.prompts]
    assert original == (
        "## Expenses\n\nTotal for May\n\n"
        "| Item | Total |\n| Tickets | 42 ₽ |\n| Fees \\| tax | 3 ₽ <br> (estimate) |\n"
        "|  | Subtotal |\n\n"
        "1. Check\n\n```python\nif total:\n    print(total)\n```"
    )
    assert followup == "Quoted message:\n> 42 ₽\n\nWhat does this value mean?"
    assert await conversation.stored_user_turns() == [original, followup]


async def test_rich_quote_keeps_boundaries_between_texts(conversation: TelegramConversation):
    await conversation.receive(
        _message(
            1,
            text="Which amounts are these?",
            reply_to_message=_message(30, rich_message={"blocks": [TABLE]}),
            quote={
                "text": "",
                "rich_texts": [[{"type": "bold", "text": "42"}, " ₽"], "Fees | tax"],
                "position": 19,
                "is_manual": True,
            },
        )
    )

    text = "Quoted message:\n> 42 ₽\n> Fees | tax\n\nWhich amounts are these?"
    assert [prompt[-1].content for prompt in conversation.prompts] == [text]
    assert await conversation.stored_user_turns() == [text]


async def test_plain_quote_photo_text_and_command_dispatch_once(conversation: TelegramConversation):
    await conversation.receive(
        _message(
            1,
            text="What do you mean?",
            reply_to_message=_message(30, text="A note:\n  plain selection\nsecond line"),
            quote={"text": "  plain selection\nsecond line", "position": 8, "is_manual": True},
        )
    )
    await conversation.receive(_message(2, caption="Photo caption", photo=[PHOTO]))
    await conversation.receive(_message(3, text="Unquoted text"))
    await conversation.receive(
        _message(4, text="/help", entities=[{"type": "bot_command", "offset": 0, "length": 5}])
    )

    assert [prompt[-1].content for prompt in conversation.prompts] == [
        "Quoted message:\n>   plain selection\n> second line\n\nWhat do you mean?",
        "Photo caption",
        "Unquoted text",
    ]
    conversation.download.assert_awaited_once_with("photo")
    assert conversation.prompts[1][-1].image_urls
    assert sum(message.startswith("Available commands:") for message in conversation.sent) == 1


async def test_merged_table_keeps_spans_and_distinguishes_empty_cells(
    conversation: TelegramConversation,
):
    table = {
        "type": "table",
        "cells": [
            [
                {"text": "Category", "is_header": True},
                {"text": "Cost", "colspan": 2, "is_header": True},
                {"text": "Notes", "is_header": True},
            ],
            [
                {"text": "Travel & meals", "rowspan": 2},
                {"text": "12"},
                {"text": "10"},
                {"text": "Estimated"},
            ],
            [{"colspan": 2}, {"text": ""}, {"text": "Confirmed"}],
        ],
    }
    await conversation.receive(_message(1, rich_message={"blocks": [table]}))

    text = (
        '<table>\n<tr><th>Category</th><th colspan="2">Cost</th><th>Notes</th></tr>\n'
        '<tr><td rowspan="2">Travel &amp; meals</td><td>12</td><td>10</td><td>Estimated</td></tr>\n'
        "<tr><td></td><td></td><td>Confirmed</td></tr>\n</table>"
    )
    assert len(conversation.prompts) == 1
    assert conversation.prompts[0][-1].content == text
    assert await conversation.stored_user_turns() == [text]


async def test_rich_list_keeps_checkbox_state(conversation: TelegramConversation):
    item = {"has_checkbox": True, "blocks": [{"type": "paragraph", "text": "Review totals"}]}
    ordinary_item = {"label": "3.", "blocks": [{"type": "paragraph", "text": "Send report"}]}
    checkbox_only = {
        "has_checkbox": True,
        "is_checked": True,
        "blocks": [{"type": "anchor", "name": "report"}],
    }
    rich_message = {
        "blocks": [
            {
                "type": "list",
                "items": [{**item, "is_checked": True}, item, ordinary_item, checkbox_only],
            }
        ]
    }
    await conversation.receive(_message(1, rich_message=rich_message))

    text = "- [x] Review totals\n- [ ] Review totals\n3. Send report\n- [x]"
    assert [prompt[-1].content for prompt in conversation.prompts] == [text]
    assert await conversation.stored_user_turns() == [text]


async def test_unsupported_rich_message_gets_feedback(conversation: TelegramConversation):
    await conversation.receive(_message(1, rich_message={"blocks": [{"type": "unrecognized"}]}))

    assert conversation.sent == [
        "I couldn't read this formatted message. Please resend it as plain text."
    ]
    assert conversation.prompts == []
    assert await conversation.stored_user_turns() == []

"""Exercise real Telegram update dispatch through LLM prompt assembly offline."""

from __future__ import annotations

import asyncio
import json
from itertools import count
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import select
from telegram import Update
from telegram.error import TimedOut
from telegram.ext import Updater
from telegram.request import HTTPXRequest

from mai_gram.bot.handler import BotHandler
from mai_gram.config_loaders import BotConfig
from mai_gram.db.database import close_db, get_session, init_db
from mai_gram.db.migrations import run_migrations
from mai_gram.db.models import Chat, Message
from mai_gram.llm.provider import LLMProviderError, StreamChunk
from mai_gram.mcp_servers.manager import MCPManager
from mai_gram.messenger.telegram import TelegramMessenger
from mai_gram.messenger.telegram_support import build_application
from mai_gram.messenger.telegram_updates import StopAwareProcessor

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
        self.drafts: list[dict[str, Any]] = []
        self.deliveries: list[str] = []
        self.final_params: list[dict[str, Any]] = []
        self.rich_messages: list[dict[str, Any]] = []
        self.plain_messages: list[dict[str, Any]] = []
        self.edited_ids: list[int] = []
        self.deleted_ids: list[int] = []
        self.reject_drafts = False
        self.rich_final_error: int | None = None
        self.time_out_rich_final = False
        self.now = 10.0
        self.provider_started = asyncio.Event()
        self.provider_closed = asyncio.Event()
        self.before_chunks: asyncio.Event | None = None
        self.after_chunks: asyncio.Event | None = None
        self.draft_requests: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.draft_gates: dict[int, asyncio.Event] = {}
        self.final_started = asyncio.Event()
        self.final_gate: asyncio.Event | None = None
        self.provider_closed_on_publish: list[bool] = []
        self.stop_update_ids = count(90_000)
        self.chunks: list[tuple[float, StreamChunk | LLMProviderError]] = [
            (0, StreamChunk(content="Offline answer.", finish_reason="stop"))
        ]

    async def telegram_response(self, url: str, **kwargs: Any) -> tuple[int, bytes]:
        match url.rsplit("/", 1)[-1]:
            case "getMe":
                result = BOT
            case "sendChatAction" | "setMyCommands" | "answerCallbackQuery":
                result = True
            case "sendRichMessageDraft":
                params = kwargs["request_data"].parameters
                self.drafts.append(params)
                self.deliveries.append("draft")
                self.draft_requests.put_nowait(params)
                gate = self.draft_gates.get(len(self.drafts))
                if gate is not None:
                    await gate.wait()
                if self.reject_drafts:
                    return 400, b'{"ok":false,"error_code":400,"description":"Bad Request"}'
                result = True
            case "sendMessage":
                params = kwargs["request_data"].parameters
                self.final_params.append(params)
                self.deliveries.append("message")
                text = params["text"]
                self.sent.append(text)
                result = _message(
                    next(self.sent_ids), text=text, reply_markup=params.get("reply_markup")
                )
                self.plain_messages.append(result)
            case "sendRichMessage":
                params = kwargs["request_data"].parameters
                self.final_params.append(params)
                self.deliveries.append("rich")
                self.provider_closed_on_publish.append(self.provider_closed.is_set())
                self.final_started.set()
                if self.final_gate is not None:
                    await self.final_gate.wait()
                if self.rich_final_error is not None:
                    error: dict[str, Any] = {"ok": False, "error_code": self.rich_final_error}
                    if self.rich_final_error == 429:
                        error.update(description="Too Many Requests", parameters={"retry_after": 1})
                    return self.rich_final_error, json.dumps(error).encode()
                result = _message(
                    next(self.sent_ids),
                    rich_message={"blocks": [TABLE]},
                    reply_markup=params.get("reply_markup"),
                    **{"from": BOT},
                )
                self.rich_messages.append(result)
                if self.time_out_rich_final:
                    # The server can publish the message before the client times out.
                    raise TimedOut()
            case "editMessageText":
                params = kwargs["request_data"].parameters
                self.edited_ids.append(params["message_id"])
                result = _message(params["message_id"], text=params["text"])
            case "deleteMessage":
                self.deleted_ids.append(kwargs["request_data"].parameters["message_id"])
                result = True
            case _:
                pytest.fail(f"Unexpected Telegram request to {url.rsplit('/', 1)[-1]}")
        return 200, json.dumps({"ok": True, "result": result}).encode()

    async def generate(self, messages: list[ChatMessage], **_: Any):
        self.prompts.append(messages)
        self.provider_started.set()
        try:
            if self.before_chunks is not None:
                await self.before_chunks.wait()
            for delay, chunk in self.chunks:
                self.now += delay
                if isinstance(chunk, LLMProviderError):
                    raise chunk
                yield chunk
            if self.after_chunks is not None:
                await self.after_chunks.wait()
        finally:
            self.provider_closed.set()

    async def receive(self, payload: dict[str, Any]) -> None:
        update = Update.de_json(
            {"update_id": payload["message_id"], "message": payload}, self.app.bot
        )
        assert update is not None
        await self.app.process_update(update)

    async def stop(
        self, draft_id: int, *, chat_id: int = 100, thread_id: int | None = None
    ) -> None:
        stopped: dict[str, Any] = {"chat": {"id": chat_id, "type": "private"}, "draft_id": draft_id}
        if thread_id is not None:
            stopped["message_thread_id"] = thread_id
        update = Update.de_json(
            {"update_id": next(self.stop_update_ids), "stopped_message_generation": stopped},
            self.app.bot,
        )
        assert update is not None
        await self.app.update_queue.put(update)
        await asyncio.wait_for(self.app.update_queue.join(), timeout=2)

    async def enqueue(self, payload: dict[str, Any]) -> None:
        update = Update.de_json(
            {"update_id": payload["message_id"], "message": payload}, self.app.bot
        )
        assert update is not None
        await self.app.update_queue.put(update)

    async def drain(self) -> None:
        await asyncio.wait_for(self.app.update_queue.join(), timeout=2)
        processor = self.app.update_processor
        assert isinstance(processor, StopAwareProcessor)
        await asyncio.wait_for(asyncio.shield(processor.drain()), timeout=2)

    async def press(self, source: dict[str, Any], action: str) -> None:
        buttons = [button for row in source["reply_markup"]["inline_keyboard"] for button in row]
        data = next(
            button["callback_data"]
            for button in buttons
            if button["callback_data"].partition(":")[0] == action
        )
        update = Update.de_json(
            {
                "update_id": 10_000 + source["message_id"],
                "callback_query": {
                    "id": f"cb:{source['message_id']}:{action}",
                    "from": USER,
                    "chat_instance": "offline",
                    "message": source,
                    "data": data,
                },
            },
            self.app.bot,
        )
        assert update is not None
        await self.app.process_update(update)

    async def cut_target(self) -> str | None:
        async with get_session() as session:
            return await session.scalar(
                select(Message.content)
                .join(Chat, Chat.cut_above_message_id == Message.id)
                .where(Chat.id == CHAT_ID)
            )

    async def stored_user_turns(self) -> list[str]:
        return await self.stored_turns("user")

    async def stored_turns(self, role: str) -> list[str]:
        async with get_session() as session:
            return list(
                await session.scalars(
                    select(Message.content)
                    .where(Message.chat_id == CHAT_ID, Message.role == role)
                    .order_by(Message.id)
                )
            )


@pytest.fixture
async def conversation(tmp_path, monkeypatch, request):
    template = getattr(request, "param", None)
    app = build_application("123:offline", stop_enabled=template is not None)
    flow = TelegramConversation(app)
    monkeypatch.setattr("mai_gram.messenger.telegram.build_application", lambda _token, **_: app)
    polling = AsyncMock()
    monkeypatch.setattr(Updater, "start_polling", polling)
    monkeypatch.setattr(HTTPXRequest, "do_request", flow.telegram_response)
    monkeypatch.setattr(
        "mai_gram.bot.stream_display.time", SimpleNamespace(monotonic=lambda: flow.now)
    )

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
                show_reasoning=False,
                response_template=template or "empty",
                hidden_template_fields='["thought", "Thought"]',
            )
        )

    messenger = TelegramMessenger(
        "123:offline", bot_id="audit_bot", rich_drafts_enabled=template is not None
    )
    monkeypatch.setattr(messenger, "download_file", flow.download)
    provider = MagicMock(count_tokens=AsyncMock(return_value=0), generate_stream=flow.generate)
    flow.handler = BotHandler(
        messenger,
        provider,
        test_mode=True,
        memory_data_dir=str(tmp_path),
        bot_config=BotConfig("123:offline", allowed_users=[100]),
    )
    await messenger.start()
    try:
        if template is not None:
            assert "stopped_message_generation" in polling.await_args.kwargs["allowed_updates"]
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


@pytest.mark.parametrize("conversation", ["xml"], indirect=True)
async def test_rich_drafts_keep_formatting_and_hide_reasoning(conversation: TelegramConversation):
    table = "| Item | Total |\n| --- | --- |\n| Train | 42 |"
    code = "\n\n```python\nif total < 50:\n    print(total)"
    conversation.chunks = [
        (0, StreamChunk(content="<thought>Hidden template", reasoning="Hidden native reasoning")),
        (0, StreamChunk(content=" reasoning.</thought><content>" + table)),
        (0.2, StreamChunk(content="\n")),
        (1.0, StreamChunk(content=code)),
        (0.1, StreamChunk(content="\n```</content>", finish_reason="stop")),
    ]
    await conversation.receive(_message(1, text="Show me the totals"))

    assert conversation.deliveries == ["draft", "draft", "rich"]
    first, second = conversation.drafts
    assert first["draft_id"] == second["draft_id"]
    assert first["draft_id"] > 0
    assert first["rich_message"]["markdown"] == table
    assert second["rich_message"]["markdown"] == table + "\n" + code + "\n```"
    assert conversation.final_params[0]["rich_message"]["markdown"] == (
        table + "\n" + code + "\n```\n\n0/0 tokens"
    )
    assert len(await conversation.stored_turns("assistant")) == 1
    buttons = conversation.final_params[0]["reply_markup"]["inline_keyboard"]
    assert {button["callback_data"].split(":")[0] for button in buttons[0]} == {"cut", "regen"}


@pytest.mark.parametrize("conversation", ["empty"], indirect=True)
async def test_rich_draft_rejection_allows_one_final_answer(conversation: TelegramConversation):
    conversation.reject_drafts = True
    conversation.chunks = [
        (0, StreamChunk(content="The first part.")),
        (2.0, StreamChunk(content=" The last part.", finish_reason="stop")),
    ]
    await conversation.receive(_message(1, text="What happened?"))

    assert conversation.deliveries == ["draft", "message"]
    assert conversation.sent == ["The first part. The last part.\n\n0/0 tokens"]
    assert await conversation.stored_turns("assistant") == ["The first part. The last part."]


@pytest.mark.parametrize("conversation", ["json"], indirect=True)
async def test_rich_draft_does_not_expose_nested_json_content(conversation: TelegramConversation):
    conversation.chunks = [
        (0, StreamChunk(content='{"thought":"Private","metadata":{"content":"Private nested"}')),
        (2.0, StreamChunk(content=',"content":"Public answer"}', finish_reason="stop")),
    ]
    await conversation.receive(_message(1, text="Show the answer"))

    assert conversation.deliveries == ["draft", "rich"]
    assert conversation.drafts[0]["rich_message"]["markdown"] == "Public answer"
    assert conversation.final_params[0]["rich_message"]["markdown"] == "Public answer\n\n0/0 tokens"


@pytest.mark.parametrize("conversation", ["empty"], indirect=True)
async def test_provider_failure_after_a_rich_draft_sends_only_the_error(
    conversation: TelegramConversation,
):
    conversation.chunks = [
        (0, StreamChunk(content="Partial answer")),
        (2.0, LLMProviderError("Provider unavailable")),
    ]
    await conversation.receive(_message(1, text="Can you answer?"))

    assert conversation.deliveries == ["draft", "message"]
    assert "Partial answer" not in conversation.sent[0]
    assert await conversation.stored_turns("assistant") == []


@pytest.mark.parametrize("conversation", ["markdown_headers"], indirect=True)
async def test_rich_draft_uses_the_same_markdown_sections_as_the_final_answer(
    conversation: TelegramConversation,
):
    conversation.chunks = [
        (0, StreamChunk(content="## Thought\nPrivate thought\n\n## Content\nPublic answer")),
        (2.0, StreamChunk(content="\n\n## Extra\nPrivate note")),
        (2.0, StreamChunk(content="\n\n## Content\nDuplicate answer", finish_reason="stop")),
    ]
    await conversation.receive(_message(1, text="Show the answer"))

    assert conversation.deliveries == ["draft", "rich"]
    assert conversation.drafts[0]["rich_message"]["markdown"] == "Public answer"
    assert conversation.final_params[0]["rich_message"]["markdown"] == "Public answer\n\n0/0 tokens"


@pytest.mark.parametrize("conversation", ["empty"], indirect=True)
async def test_markup_after_a_draft_uses_ordinary_final_delivery(
    conversation: TelegramConversation,
):
    conversation.chunks = [
        (0, StreamChunk(content="A formatted answer")),
        (2.0, StreamChunk(content="\n\n<b>HTML example</b>", finish_reason="stop")),
    ]
    await conversation.receive(_message(1, text="Show an example"))

    assert conversation.deliveries == ["draft", "message"]
    assert conversation.drafts[0]["rich_message"]["markdown"] == "A formatted answer"
    assert await conversation.stored_turns("assistant") == [
        "A formatted answer\n\n<b>HTML example</b>"
    ]


@pytest.mark.parametrize("conversation", ["empty"], indirect=True)
async def test_history_controls_keep_the_rich_reply(conversation: TelegramConversation):
    await conversation.receive(_message(1, text="Show the totals"))
    answer = conversation.rich_messages[0]
    answer["text"] = "Plain fallback supplied with rich content"
    await conversation.press(answer, "cut")
    cut_dialog = conversation.plain_messages[-1]
    assert "Question: Show the totals" in cut_dialog["text"]
    await conversation.press(cut_dialog, "cancel_action")
    assert conversation.deleted_ids == [cut_dialog["message_id"]]
    assert await conversation.cut_target() is None

    await conversation.press(answer, "regen")
    regen_dialog = conversation.plain_messages[-1]
    assert "Response: Offline answer." in regen_dialog["text"]
    conversation.chunks = [(0, StreamChunk(content="Revised answer.", finish_reason="stop"))]
    await conversation.press(regen_dialog, "confirm_regen")
    assert await conversation.stored_turns("assistant") == ["Revised answer."]
    assert len(conversation.rich_messages) == 2

    revised = conversation.rich_messages[-1]
    revised["text"] = "Plain fallback supplied with rich content"
    await conversation.press(revised, "cut")
    confirm_cut = conversation.plain_messages[-1]
    assert "Response: Revised answer." in confirm_cut["text"]
    await conversation.press(confirm_cut, "confirm_cut")
    assert await conversation.cut_target() == "Revised answer."
    assert "History cut applied" in conversation.sent[-1]
    assert conversation.edited_ids == []
    assert all(
        message["message_id"] not in conversation.deleted_ids for message in (answer, revised)
    )


@pytest.mark.parametrize("conversation", ["empty"], indirect=True)
@pytest.mark.parametrize("status", [400, 404, 429])
async def test_rejected_rich_final_falls_back_once(conversation: TelegramConversation, status: int):
    conversation.rich_final_error = status
    await conversation.receive(_message(1, text="Show the totals"))

    assert conversation.deliveries == ["draft", "rich", "message"]
    assert conversation.rich_messages == []
    assert conversation.sent == ["Offline answer.\n\n0/0 tokens"]
    assert "reply_markup" in conversation.final_params[-1]


@pytest.mark.parametrize("conversation", ["empty"], indirect=True)
@pytest.mark.parametrize("indent", ["", " ", "   "])
async def test_usage_footer_stays_outside_an_unclosed_final_fence(
    conversation: TelegramConversation,
    indent: str,
):
    code = f"{indent}```py\n{indent}print(42)"
    conversation.chunks = [(0, StreamChunk(content=code, finish_reason="stop"))]
    await conversation.receive(_message(1, text="Show an example"))

    assert conversation.deliveries == ["draft", "rich"]
    assert conversation.final_params[0]["rich_message"]["markdown"] == (
        code + f"\n{indent}```\n\n0/0 tokens"
    )


@pytest.mark.parametrize("conversation", ["json"], indirect=True)
@pytest.mark.parametrize("visible_template_field", [False, True])
async def test_visible_reasoning_keeps_ordinary_delivery(
    conversation: TelegramConversation, visible_template_field: bool
):
    async with get_session() as session:
        chat = await session.get(Chat, CHAT_ID)
        assert chat is not None
        chat.show_reasoning = not visible_template_field
        if visible_template_field:
            chat.hidden_template_fields = "[]"
    conversation.chunks = [
        (
            0,
            StreamChunk(
                content='{"thought":"Template thought.","content":"Public answer."}',
                reasoning="Provider reasoning.",
                finish_reason="stop",
            ),
        )
    ]
    await conversation.receive(_message(1, text="Show the answer"))

    assert conversation.deliveries[:2] == ["draft", "message"]
    assert not conversation.rich_messages
    assert "Public answer." in conversation.sent[0]
    if visible_template_field:
        assert "Template thought." in conversation.sent[1]


@pytest.mark.parametrize("conversation", ["empty"], indirect=True)
async def test_timed_out_rich_final_is_not_published_again(conversation: TelegramConversation):
    conversation.time_out_rich_final = True
    await conversation.receive(_message(1, text="Show the totals"))

    assert conversation.deliveries == ["draft", "rich"]
    assert len(conversation.rich_messages) == 1
    assert await conversation.stored_turns("assistant") == ["Offline answer."]


@pytest.mark.parametrize("conversation", ["empty"], indirect=True)
async def test_timed_out_rich_regeneration_preserves_history(conversation: TelegramConversation):
    await conversation.receive(_message(1, text="Show the totals"))
    await conversation.press(conversation.rich_messages[0], "regen")
    dialog = conversation.plain_messages[-1]
    conversation.chunks = [(0, StreamChunk(content="Revised answer.", finish_reason="stop"))]
    conversation.time_out_rich_final = True
    await conversation.press(dialog, "confirm_regen")

    assert conversation.deliveries == ["draft", "rich", "message", "draft", "rich"]
    assert await conversation.stored_turns("assistant") == ["Offline answer."]
    assert conversation.deleted_ids == [dialog["message_id"]]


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

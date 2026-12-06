"""Telegram update dispatch for ordinary messages and draft stops."""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from collections.abc import Mapping
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

from telegram import Update
from telegram.ext import Application, BaseUpdateProcessor

if TYPE_CHECKING:
    from collections.abc import Awaitable

    from telegram import Bot

logger = logging.getLogger(__name__)
_STOP_UPDATE = "stopped_message_generation"
RICH_ALLOWED_UPDATES = [
    "message",
    "edited_message",
    "channel_post",
    "edited_channel_post",
    "callback_query",
    _STOP_UPDATE,
]
DraftKey = tuple[str, int | None, int]
_topic: ContextVar[tuple[Bot, str, int] | None] = ContextVar("telegram_topic", default=None)


def _stop_payload(update: Update) -> object:
    return getattr(update, _STOP_UPDATE, None) or update.api_kwargs.get(_STOP_UPDATE)


def _field(payload: object, key: str) -> Any:
    return payload.get(key) if isinstance(payload, Mapping) else getattr(payload, key, None)


def stopped_draft_key(update: Update) -> DraftKey | None:
    """Read the target from either a typed stop or PTB's preserved raw update."""
    payload = _stop_payload(update)
    chat_id = _field(_field(payload, "chat"), "id")
    thread_id = _field(payload, "message_thread_id")
    draft_id = _field(payload, "draft_id")
    if type(chat_id) is not int or type(draft_id) is not int or draft_id == 0:
        return None
    if thread_id is not None and type(thread_id) is not int:
        return None
    return str(chat_id), thread_id, draft_id


def thread_for_chat(bot: Bot, chat_id: str) -> int | None:
    """Return the source topic when sending back to the same bot and chat."""
    topic = _topic.get()
    return topic[2] if topic and topic[0] is bot and topic[1] == chat_id else None


class StopAwareProcessor(BaseUpdateProcessor):
    """Process stops promptly and keep ordinary updates in their original order."""

    def __init__(self) -> None:
        super().__init__(1)
        self._pending: deque[Awaitable[Any]] = deque()
        self._worker: asyncio.Task[None] | None = None

    async def do_process_update(self, update: object, coroutine: Awaitable[Any]) -> None:
        if isinstance(update, Update) and _stop_payload(update) is not None:
            await coroutine
        else:
            self._pending.append(coroutine)
            if self._worker is None or self._worker.done():
                self._worker = asyncio.create_task(self._process_pending())

    async def _process_pending(self) -> None:
        while self._pending:
            try:
                await self._pending.popleft()
            except Exception:
                logger.exception("Telegram update dispatch failed")

    async def initialize(self) -> None:
        """Start the ordinary-update worker lazily on the first update."""

    async def shutdown(self) -> None:
        await self.drain()

    async def drain(self) -> None:
        if self._worker is not None:
            await self._worker


class StopAwareApplication(Application[Any, Any, Any, Any, Any, Any]):
    """Expose the source topic to replies and drain queued work before bot shutdown."""

    async def process_update(self, update: object) -> None:
        message = update.effective_message if isinstance(update, Update) else None
        thread_id = getattr(message, "message_thread_id", None)
        topic = (self.bot, str(message.chat_id), thread_id) if message and thread_id else None
        token = _topic.set(topic)
        try:
            await super().process_update(update)
        finally:
            _topic.reset(token)

    async def stop(self) -> None:
        await super().stop()
        if isinstance(self.update_processor, StopAwareProcessor):
            await self.update_processor.drain()

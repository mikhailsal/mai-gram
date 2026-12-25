"""Stop a rich draft and publish the last acknowledged preview."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, TypeVar
from uuid import uuid4

from sqlalchemy.exc import SQLAlchemyError

from mai_gram.bot.executor_types import AssistantTurnResult
from mai_gram.bot.history_buttons import history_buttons
from mai_gram.bot.response_renderer import discard_failed_delivery
from mai_gram.messenger.base import OutgoingMessage

if TYPE_CHECKING:
    from collections.abc import Coroutine
    from typing import Any

    from mai_gram.bot.executor_types import AssistantTurnRequest, RichDraftState
    from mai_gram.messenger.base import Messenger

_T = TypeVar("_T")
_THINKING_DELAY = 1.0


class RichDraftStoppedError(Exception):
    """The user stopped generation before final publication began."""

    def __init__(self, markdown: str) -> None:
        super().__init__("Rich draft stopped")
        self.markdown = markdown


async def run_rich_generation(
    messenger: Messenger,
    chat_id: str,
    draft: RichDraftState | None,
    generation: Coroutine[Any, Any, _T],
) -> _T:
    """Allow a stop to interrupt generation while leaving publication with the caller."""
    if draft is None:
        return await generation

    task = asyncio.create_task(generation)
    thinking: asyncio.Task[None] | None = None
    stopped_markdown: str | None = None

    def stop() -> None:
        nonlocal stopped_markdown
        if stopped_markdown is None and not task.done():
            stopped_markdown = draft.last_markdown
            task.cancel()
            if thinking is not None:
                thinking.cancel()

    try:
        with messenger.track_rich_draft(chat_id, draft.draft_id, stop):
            thinking = asyncio.create_task(_show_thinking(messenger, chat_id, draft))
            # wait() leaves cancellation of the worker to this scope.
            await asyncio.wait({task})
    finally:
        workers = (task, thinking) if thinking is not None else (task,)
        if stopped_markdown is None:
            for worker in workers:
                if not worker.done():
                    worker.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
    if stopped_markdown is not None:
        if not task.cancelled():
            task.result()
        raise RichDraftStoppedError(stopped_markdown)
    return task.result()


async def _show_thinking(messenger: Messenger, chat_id: str, draft: RichDraftState) -> None:
    await asyncio.sleep(_THINKING_DELAY)
    async with draft.preview_lock:
        if draft.last_update is None and not draft.rejected:
            await messenger.send_rich_draft(chat_id, draft.draft_id, "")


async def publish_stopped_draft(
    messenger: Messenger,
    request: AssistantTurnRequest,
    markdown: str,
    sent_ids: list[str],
    *,
    show_buttons: bool,
) -> AssistantTurnResult:
    """Record a partial assistant turn only after Telegram confirms publication."""
    chat_id = request.telegram_chat_id
    persist = request.persist_generated
    if not markdown:
        if persist is not None:
            await discard_failed_delivery(messenger, chat_id, sent_ids)
        return AssistantTurnResult(sent_message_ids=sent_ids)

    history_ref = uuid4().hex
    buttons = history_buttons(history_ref, can_cut=not request.chat.self_managed_context)
    keyboard = messenger.build_inline_keyboard(buttons) if show_buttons else None
    result = await messenger.send_rich_message(
        OutgoingMessage(text=markdown, chat_id=chat_id, keyboard=keyboard)
    )
    if result is None or not result.success or result.message_id is None:
        if persist is not None:
            await discard_failed_delivery(messenger, chat_id, sent_ids)
        return AssistantTurnResult(sent_message_ids=sent_ids)

    sent_ids.append(result.message_id)
    try:
        saved = await request.message_store.save_message(
            request.chat.id,
            "assistant",
            markdown,
            timezone_name=request.timezone_name,
            show_datetime=request.show_datetime,
            history_ref=history_ref,
            commit=persist is None,
        )
        if persist is not None and not await persist():
            return AssistantTurnResult(sent_message_ids=sent_ids)
    except SQLAlchemyError:
        await discard_failed_delivery(
            messenger, chat_id, sent_ids if persist else [result.message_id]
        )
        raise
    return AssistantTurnResult(sent_message_ids=sent_ids, saved_message_id=saved.id)

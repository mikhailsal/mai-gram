"""Tool-call persistence and user-facing display helpers."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING

from mai_gram.memory.messages import parse_persisted_tool_calls
from mai_gram.messenger.base import OutgoingMessage

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine
    from typing import Any

    from mai_gram.bot.conversation_executor import AssistantTurnRequest
    from mai_gram.context.session import ContextSession
    from mai_gram.db.models import Message
    from mai_gram.llm.provider import ToolCall
    from mai_gram.messenger.base import Messenger


class ToolActivityHistory:
    """Track the pending retry target and any tool turn interrupted by a stop."""

    def __init__(
        self, retry_ref: str | None, managed_context: ContextSession | None = None
    ) -> None:
        self.retry_ref = retry_ref
        self._managed_context = managed_context
        self.incomplete: list[Message] = []
        self._pending_results: set[str] = set()

    def record(self, stored: Message) -> None:
        self.retry_ref = stored.history_ref if stored.role == "tool" else None
        if self._managed_context is not None:
            self._managed_context.note_persisted(stored.history_ref)
        if stored.role == "assistant":
            calls = parse_persisted_tool_calls(stored.tool_calls, message_id=stored.id) or []
            self._pending_results = {call.id for call in calls}
            self.incomplete = [stored] if self._pending_results else []
        elif (result_id := stored.tool_call_id) is not None and result_id in self._pending_results:
            self._pending_results.remove(result_id)
            self.incomplete.append(stored)
            if not self._pending_results:
                self.incomplete.clear()


async def _save_tool_activity(
    write: Coroutine[Any, Any, Message],
    on_persisted: Callable[[Message], None] | None,
    *,
    cancellable: bool,
) -> None:
    async def save() -> None:
        stored = await write
        if on_persisted is not None:
            on_persisted(stored)

    if not cancellable:
        await save()
        return

    # Finish any in-flight history write before the cancellation discards an incomplete turn.
    task = asyncio.create_task(save())
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        await task
        raise


class ToolActivityNotifier:
    """Persist tool activity and optionally surface it to the user."""

    def __init__(self, messenger: Messenger) -> None:
        self._messenger = messenger

    def build_callbacks(
        self,
        request: AssistantTurnRequest,
        sent_msg_ids: list[str],
        *,
        on_persisted: Callable[[Message], None] | None = None,
        cancellable: bool = False,
    ) -> tuple[
        Callable[..., Awaitable[None]],
        Callable[..., Awaitable[None]],
    ]:
        async def _on_tool_call_display(*, content: str, tool_calls: list[ToolCall]) -> None:
            write = request.message_store.save_message(
                request.chat.id,
                "assistant",
                content or "",
                tool_calls=tool_calls,
                timezone_name=request.timezone_name,
                show_datetime=request.show_datetime,
            )
            await _save_tool_activity(write, on_persisted, cancellable=cancellable)
            await self._maybe_send_tool_call_display(request, sent_msg_ids, tool_calls)

        async def _on_tool_result_display(
            *,
            tool_call_id: str,
            tool_name: str,
            arguments: str,
            result: object,
            content: str,
            error: str | None,
            server_name: str | None,
        ) -> None:
            del arguments, server_name
            write = request.message_store.save_message(
                request.chat.id,
                "tool",
                content,
                tool_call_id=tool_call_id,
                timezone_name=request.timezone_name,
                show_datetime=request.show_datetime,
            )
            await _save_tool_activity(write, on_persisted, cancellable=cancellable)
            await self._maybe_send_tool_result_display(
                request,
                sent_msg_ids,
                tool_name=tool_name,
                result=result,
                error=error,
            )

        return _on_tool_call_display, _on_tool_result_display

    async def _maybe_send_tool_call_display(
        self,
        request: AssistantTurnRequest,
        sent_msg_ids: list[str],
        tool_calls: list[ToolCall],
    ) -> None:
        if not request.show_tool_calls:
            return
        lines = self.tool_call_lines(tool_calls)
        if not lines:
            return
        result = await self._messenger.send_message(
            OutgoingMessage(text="\n".join(lines), chat_id=request.telegram_chat_id)
        )
        if result.success and result.message_id:
            sent_msg_ids.append(result.message_id)

    @staticmethod
    def tool_call_lines(tool_calls: list[ToolCall]) -> list[str]:
        if not tool_calls:
            return []
        lines: list[str] = []
        for tool_call in tool_calls:
            name = tool_call.name
            args = tool_call.arguments
            try:
                args_dict = json.loads(args) if isinstance(args, str) else args
                args_str = ", ".join(f"{key}={value!r}" for key, value in args_dict.items())
            except (json.JSONDecodeError, TypeError, AttributeError):
                args_str = str(args)
            lines.append(f"🔧 {name}({args_str})")
        return lines

    async def _maybe_send_tool_result_display(
        self,
        request: AssistantTurnRequest,
        sent_msg_ids: list[str],
        *,
        tool_name: str,
        result: object,
        error: str | None,
    ) -> None:
        if not request.show_tool_calls:
            return
        result_text = self.tool_result_text(tool_name=tool_name, result=result, error=error)
        tool_result = await self._messenger.send_message(
            OutgoingMessage(text=result_text, chat_id=request.telegram_chat_id)
        )
        if tool_result.success and tool_result.message_id:
            sent_msg_ids.append(tool_result.message_id)

    @staticmethod
    def tool_result_text(*, tool_name: str, result: object, error: str | None) -> str:
        if error:
            return f"❌ {tool_name}: {error}"
        result_str = str(result) if result is not None else ""
        if len(result_str) > 200:
            result_str = result_str[:200] + "…"
        return f"✅ {tool_name}: {result_str}" if result_str else f"✅ {tool_name}"

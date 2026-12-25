"""Shared assistant-turn execution for conversation and regenerate flows."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

from mai_gram.bot.executor_types import (
    AssistantTurnRequest,
    AssistantTurnResult,
    ConversationRenderer,
    ResponseDelivery,
    RichDraftState,
    StreamOutcome,
    StreamState,
    build_structured_parts,
    final_header_html,
    parse_hidden_fields,
    parse_template_params,
    replace_response_text,
    sanitize_and_validate,
)
from mai_gram.bot.history_buttons import history_buttons, retry_buttons
from mai_gram.bot.response_renderer import discard_failed_delivery
from mai_gram.bot.rich_draft import (
    RichDraftStoppedError,
    publish_stopped_draft,
    run_rich_generation,
)
from mai_gram.bot.tool_activity_notifier import ToolActivityHistory, ToolActivityNotifier
from mai_gram.context.loop import run_with_context_session
from mai_gram.llm.provider import LLMError, LLMProviderError, closing_stream
from mai_gram.mcp_servers.bridge import run_with_tools_stream
from mai_gram.messenger.base import OutgoingMessage
from mai_gram.response_templates._sanitize import llm_repair
from mai_gram.response_templates.registry import get_template

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from mai_gram.db.models import Message
    from mai_gram.llm.provider import LLMProvider, StreamChunk
    from mai_gram.messenger.base import Messenger
    from mai_gram.response_templates.base import ParsedResponse, ResponseTemplate

logger = logging.getLogger(__name__)

__all__ = [
    "AssistantTurnRequest",
    "AssistantTurnResult",
    "ConversationExecutor",
    "ConversationRenderer",
    "StreamOutcome",
    "StreamState",
]


class ConversationExecutor:
    """Execute one assistant turn against the shared LLM/tool pipeline."""

    _final_header_html = staticmethod(final_header_html)

    def __init__(
        self,
        messenger: Messenger,
        llm_provider: LLMProvider,
        *,
        tool_max_iterations: int,
        renderer: ConversationRenderer,
        format_repair_config: dict[str, Any] | None = None,
        show_buttons: bool = True,
        show_usage: bool = True,
    ) -> None:
        self._messenger = messenger
        self._llm = llm_provider
        self._tool_max_iterations = tool_max_iterations
        self._renderer = renderer
        self._show_buttons = show_buttons
        self._show_usage = show_usage
        self._tool_activity = ToolActivityNotifier(messenger)
        self._format_repair_config = format_repair_config or {
            "model": "openrouter/free",
            "temperature": 0.0,
            "max_tokens": 8192,
            "enabled": True,
        }
        from mai_gram.bot.stream_display import StreamDisplayManager

        self._stream_display = StreamDisplayManager(messenger, renderer)

    async def execute(
        self, request: AssistantTurnRequest, *, max_format_retries: int = 2
    ) -> AssistantTurnResult:
        sent_msg_ids: list[str] = []
        tool_history = ToolActivityHistory(request.retry_ref, request.managed_context)
        draft = self._stream_display.start_rich_draft(request.telegram_chat_id)
        tool_call_cb, tool_result_cb = self._tool_activity.build_callbacks(
            request, sent_msg_ids, on_persisted=tool_history.record, cancellable=draft is not None
        )
        template = get_template(request.chat.response_template, parse_template_params(request.chat))
        try:
            generation = self._stream_with_validation(
                request,
                sent_msg_ids,
                template=template,
                total_attempts=1 + max_format_retries,
                on_tool_call_display=tool_call_cb,
                on_tool_result_display=tool_result_cb,
                draft=draft,
            )
            outcome, parsed = await run_rich_generation(
                self._messenger, request.telegram_chat_id, draft, generation
            )
            saved_msg = await self._save_answer(request, outcome)
        except RichDraftStoppedError as exc:
            if tool_history.incomplete:
                await request.message_store.discard_messages(tool_history.incomplete)
            if request.managed_context is not None:
                request.managed_context.interrupted()
            return await publish_stopped_draft(
                self._messenger,
                request,
                exc.markdown,
                sent_msg_ids,
                show_buttons=self._show_buttons,
            )
        except (LLMError, RuntimeError, OSError, asyncio.TimeoutError) as exc:
            logger.exception(request.failure_log_message)
            if request.regenerate_target_id is not None:
                await discard_failed_delivery(
                    self._messenger, request.telegram_chat_id, sent_msg_ids
                )
            error_text = self._renderer._user_friendly_error(
                exc, can_cut=not request.chat.self_managed_context
            )
        else:
            return await self._complete_turn(
                request, sent_msg_ids, outcome, saved_msg, parsed, template
            )
        persist = request.persist_generated
        if request.regenerate_target_id is not None or persist is None or await persist():
            await self._deliver_error(request, sent_msg_ids, error_text, tool_history.retry_ref)
        return AssistantTurnResult(sent_message_ids=sent_msg_ids)

    async def _save_answer(self, request: AssistantTurnRequest, outcome: StreamOutcome) -> Message:
        saved = await request.message_store.save_message(
            request.chat.id,
            "assistant",
            outcome.response_text,
            reasoning=outcome.response_reasoning,
            timezone_name=request.timezone_name,
            show_datetime=request.show_datetime,
            commit=self._show_buttons and request.regenerate_target_id is None,
        )
        if request.managed_context is not None:
            request.managed_context.finish(saved.content, saved.reasoning, saved.history_ref)
        return saved

    async def _complete_turn(
        self,
        request: AssistantTurnRequest,
        sent_msg_ids: list[str],
        outcome: StreamOutcome,
        saved_msg: Message,
        parsed: ParsedResponse,
        template: ResponseTemplate,
    ) -> AssistantTurnResult:
        persist = request.persist_generated
        delivery = await self._finalize_response(
            request, sent_msg_ids, outcome, saved_msg.history_ref, parsed=parsed, template=template
        )
        if persist is not None and not delivery.content_delivered:
            await discard_failed_delivery(self._messenger, request.telegram_chat_id, sent_msg_ids)
            if not delivery.delivery_uncertain:
                await self._deliver_error(
                    request,
                    sent_msg_ids,
                    "Could not deliver the regenerated response.",
                    request.retry_ref,
                )
            return AssistantTurnResult(sent_message_ids=sent_msg_ids)
        if persist is not None:
            sent_msg_ids = list(dict.fromkeys(sent_msg_ids))
            if not await persist():
                return AssistantTurnResult(sent_message_ids=sent_msg_ids)
        return AssistantTurnResult(sent_message_ids=sent_msg_ids, saved_message_id=saved_msg.id)

    async def _stream_with_validation(
        self,
        request: AssistantTurnRequest,
        sent_msg_ids: list[str],
        *,
        template: ResponseTemplate,
        total_attempts: int,
        on_tool_call_display: Callable[..., Awaitable[None]],
        on_tool_result_display: Callable[..., Awaitable[None]],
        draft: RichDraftState | None = None,
    ) -> tuple[StreamOutcome, ParsedResponse]:
        """Stream response and validate against template, retrying on failure."""
        last_errors: list[str] = []
        prefill = template.assistant_prefill() or ""

        for attempt in range(1, total_attempts + 1):
            outcome = await self._stream_response(
                request,
                sent_msg_ids,
                template=template,
                on_tool_call_display=on_tool_call_display,
                on_tool_result_display=on_tool_result_display,
                draft=draft,
            )
            if prefill:
                outcome = replace_response_text(outcome, prefill + outcome.response_text)

            if outcome.finish_reason == "length":
                await self._stream_display.handle_truncated(
                    request, outcome.placeholder_msg_id, attempt, total_attempts
                )
                last_errors = ["response truncated by token limit (finish_reason=length)"]
                continue

            outcome, parsed, errors = sanitize_and_validate(request, outcome, template)
            if not errors:
                return outcome, parsed

            outcome, parsed, errors = await self._apply_tier2(request, outcome, template, errors)
            if not errors:
                return outcome, parsed

            last_errors = errors
            await self._notify_validation_fail(request, outcome, attempt, total_attempts, errors)

        raise LLMProviderError(
            f"Format error after {total_attempts} attempts: {'; '.join(last_errors)}"
        )

    async def _apply_tier2(
        self,
        request: AssistantTurnRequest,
        outcome: StreamOutcome,
        template: ResponseTemplate,
        errors: list[str],
    ) -> tuple[StreamOutcome, ParsedResponse, list[str]]:
        cfg = self._format_repair_config
        spec = template.llm_repair_prompt()
        if not (cfg["enabled"] and spec):
            return outcome, template.parse(outcome.response_text), errors

        logger.info("Tier 2 (LLM repair) for chat %s: %s", request.chat.id, "; ".join(errors))
        repaired = await llm_repair(
            self._llm,
            outcome.response_text,
            spec,
            model=cfg["model"],
            temperature=cfg["temperature"],
            max_tokens=cfg["max_tokens"],
            extra_params=cfg.get("extra_params"),
        )
        if repaired != outcome.response_text:
            outcome = replace_response_text(outcome, repaired)
            parsed = template.parse(outcome.response_text)
            errors = template.validate(parsed)
            if not errors:
                logger.info("Tier 2 (LLM) fixed format for chat %s", request.chat.id)
        return outcome, template.parse(outcome.response_text), errors

    async def _notify_validation_fail(
        self,
        request: AssistantTurnRequest,
        outcome: StreamOutcome,
        attempt: int,
        total_attempts: int,
        errors: list[str],
    ) -> None:
        logger.warning(
            "Template validation failed (%d/%d) for chat %s: %s",
            attempt,
            total_attempts,
            request.chat.id,
            "; ".join(errors),
        )
        if attempt < total_attempts and outcome.placeholder_msg_id:
            await self._messenger.edit_message(
                request.telegram_chat_id,
                outcome.placeholder_msg_id,
                "\u26a0\ufe0f Format error, retrying...",
            )

    def _open_stream(
        self, request: AssistantTurnRequest, **callbacks: Callable[..., Awaitable[None]]
    ) -> AsyncIterator[StreamChunk]:
        options: dict[str, Any] = {
            "model": request.model_for_api,
            "max_iterations": self._tool_max_iterations,
            "extra_params": request.extra_params or None,
            **callbacks,
        }
        if request.managed_context is not None:
            return run_with_context_session(
                self._llm, request.mcp_manager, request.managed_context, **options
            )
        return run_with_tools_stream(
            self._llm, request.mcp_manager, request.llm_messages, **options
        )

    async def _stream_response(
        self,
        request: AssistantTurnRequest,
        sent_msg_ids: list[str],
        *,
        template: ResponseTemplate | None = None,
        on_tool_call_display: Callable[..., Awaitable[None]],
        on_tool_result_display: Callable[..., Awaitable[None]],
        draft: RichDraftState | None = None,
    ) -> StreamOutcome:
        state = StreamState(rich_draft=draft)
        stream_usage = None
        stream_cost: float | None = None
        stream_is_byok = False
        stream_finish_reason: str | None = None

        async with closing_stream(
            self._open_stream(
                request,
                on_assistant_tool_call=on_tool_call_display,
                on_tool_result=on_tool_result_display,
            )
        ) as stream:
            async for chunk in stream:
                if chunk.usage is not None:
                    stream_usage, stream_cost = chunk.usage, chunk.cost
                    stream_is_byok = chunk.is_byok
                if chunk.finish_reason:
                    stream_finish_reason = chunk.finish_reason
                if chunk.turn_complete:
                    await self._stream_display.handle_turn_complete(request, state, sent_msg_ids)
                    continue
                if chunk.reasoning:
                    state.reasoning_parts.append(chunk.reasoning)
                if chunk.content:
                    state.content_parts.append(chunk.content)
                await self._stream_display.maybe_update_live_display(
                    request, state, sent_msg_ids, template=template
                )

        response_text = "".join(state.content_parts)
        if not response_text or not response_text.strip():
            raise LLMProviderError("The model returned an empty response")
        return StreamOutcome(
            response_text=response_text,
            response_reasoning="".join(state.reasoning_parts) or None,
            placeholder_msg_id=state.placeholder_msg_id,
            committed_content_offset=state.committed_content_offset,
            reasoning_committed=state.reasoning_committed,
            usage=stream_usage,
            cost=stream_cost,
            is_byok=stream_is_byok,
            finish_reason=stream_finish_reason,
            allow_rich=draft is not None and not draft.rejected,
        )

    async def _deliver_error(
        self,
        request: AssistantTurnRequest,
        sent_msg_ids: list[str],
        error_text: str,
        retry_ref: str | None,
    ) -> None:
        buttons = retry_buttons(request.regenerate_target_id, retry_ref)
        kb = self._messenger.build_inline_keyboard(buttons) if buttons else None
        await self._renderer._deliver_error(
            request.telegram_chat_id,
            error_text,
            placeholder_msg_id=None,
            keyboard=kb,
            sent_msg_ids=sent_msg_ids,
        )

    async def _finalize_response(
        self,
        request: AssistantTurnRequest,
        sent_msg_ids: list[str],
        outcome: StreamOutcome,
        history_ref: str,
        *,
        parsed: ParsedResponse | None = None,
        template: ResponseTemplate | None = None,
    ) -> ResponseDelivery:
        kb = None
        if self._show_buttons:
            can_cut = not request.chat.self_managed_context
            kb = self._messenger.build_inline_keyboard(
                history_buttons(history_ref, can_cut=can_cut)
            )
        footer = (
            self._renderer._format_usage_footer(outcome.usage, outcome.cost, outcome.is_byok)
            if self._show_usage
            else ""
        )
        if (
            template is not None
            and parsed is not None
            and template.name != "empty"
            and (outcome.allow_rich or len(parsed.fields) > 1)
        ):
            return await self._finalize_structured(
                request,
                sent_msg_ids,
                outcome,
                parsed=parsed,
                template=template,
                usage_footer=footer,
                keyboard=kb,
            )
        if outcome.placeholder_msg_id and outcome.response_text.strip():
            return await self._finalize_with_placeholder(request, sent_msg_ids, outcome, footer, kb)
        delivery = await self._renderer._deliver_response(
            request.telegram_chat_id,
            response_text=outcome.response_text,
            response_reasoning=outcome.response_reasoning,
            show_reasoning=request.show_reasoning,
            keyboard=kb,
            allow_rich=outcome.allow_rich,
            usage_footer=footer,
        )
        sent_msg_ids.extend(delivery.sent_message_ids)
        return delivery

    async def _finalize_with_placeholder(
        self,
        request: AssistantTurnRequest,
        sent_msg_ids: list[str],
        outcome: StreamOutcome,
        footer: str,
        kb: object,
    ) -> ResponseDelivery:
        remaining = outcome.response_text[outcome.committed_content_offset :]
        text = remaining + (f"\n\n{footer}" if footer else "")
        header = self._final_header_html(request, outcome)
        delivery = await self._renderer._finalize_placeholder(
            request.telegram_chat_id,
            outcome.placeholder_msg_id,  # type: ignore[arg-type]
            text,
            header_html=header,
            keyboard=kb,
        )
        sent_msg_ids.extend(delivery.sent_message_ids)
        sent_msg_ids.append(outcome.placeholder_msg_id)  # type: ignore[arg-type]
        return ResponseDelivery(
            delivery.sent_message_ids, bool(remaining.strip()) and delivery.content_delivered
        )

    async def _finalize_structured(
        self,
        request: AssistantTurnRequest,
        sent_msg_ids: list[str],
        outcome: StreamOutcome,
        *,
        parsed: ParsedResponse,
        template: ResponseTemplate,
        usage_footer: str,
        keyboard: object,
    ) -> ResponseDelivery:
        hidden = parse_hidden_fields(request.chat.hidden_template_fields)
        header_html, content_text = build_structured_parts(template, parsed, hidden)
        if outcome.placeholder_msg_id:
            sent_msg_ids.append(outcome.placeholder_msg_id)
        if not content_text:
            return ResponseDelivery([])
        if outcome.placeholder_msg_id:
            delivery = await self._renderer._finalize_placeholder(
                request.telegram_chat_id,
                outcome.placeholder_msg_id,
                content_text + (f"\n\n{usage_footer}" if usage_footer else ""),
                header_html=header_html,
                keyboard=keyboard,
            )
        else:
            delivery = await self._renderer._deliver_response(
                request.telegram_chat_id,
                response_text=content_text,
                keyboard=keyboard,
                allow_rich=outcome.allow_rich
                and not (header_html or self._final_header_html(request, outcome)),
                usage_footer=usage_footer,
            )
            if header_html and delivery.sent_message_ids:
                r = await self._messenger.send_message(
                    OutgoingMessage(
                        text=header_html,
                        chat_id=request.telegram_chat_id,
                        parse_mode="html",
                    )
                )
                if r.success and r.message_id:
                    sent_msg_ids.append(r.message_id)
        sent_msg_ids.extend(delivery.sent_message_ids)
        return delivery

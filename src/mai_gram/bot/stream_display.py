"""Live streaming display logic for assistant turns.

Handles the real-time message editing, overflow commit, and placeholder
management during LLM response streaming.
"""

from __future__ import annotations

import logging
import time
from secrets import randbelow
from typing import TYPE_CHECKING

from mai_gram.bot.executor_types import RichDraftState, parse_hidden_fields
from mai_gram.core.md_to_telegram_rich import prepare_draft_markdown
from mai_gram.messenger.base import OutgoingMessage

if TYPE_CHECKING:
    from mai_gram.bot.executor_types import (
        AssistantTurnRequest,
        ConversationRenderer,
        StreamState,
    )
    from mai_gram.messenger.base import Messenger
    from mai_gram.response_templates.base import ResponseTemplate, StreamingParseResult

logger = logging.getLogger(__name__)
_DRAFT_UPDATE_INTERVAL = 1.0


class StreamDisplayManager:
    """Manage live display updates during LLM response streaming."""

    def __init__(self, messenger: Messenger, renderer: ConversationRenderer) -> None:
        self._messenger = messenger
        self._renderer = renderer
        self._last_sent_text: str | None = None

    def start_rich_draft(self, chat_id: str) -> RichDraftState | None:
        if self._messenger.supports_rich_drafts(chat_id) is not True:
            return None
        return RichDraftState(draft_id=randbelow(2**31 - 1) + 1)

    async def handle_truncated(
        self, request: AssistantTurnRequest, placeholder_id: str | None, attempt: int, attempts: int
    ) -> None:
        logger.warning(
            "Response truncated (finish_reason=length) on attempt %d/%d for chat %s",
            attempt,
            attempts,
            request.chat.id,
        )
        if attempt < attempts and placeholder_id:
            await self._messenger.edit_message(
                request.telegram_chat_id,
                placeholder_id,
                "\u26a0\ufe0f Response truncated, retrying...",
            )

    async def handle_turn_complete(
        self,
        request: AssistantTurnRequest,
        state: StreamState,
        sent_msg_ids: list[str],
    ) -> None:
        if state.placeholder_msg_id:
            turn_text = self._renderer._build_intermediate_display(
                "".join(state.content_parts),
                "".join(state.reasoning_parts),
                request.show_reasoning,
            )
            if turn_text.strip():
                await self._messenger.edit_message(
                    request.telegram_chat_id,
                    state.placeholder_msg_id,
                    turn_text,
                )
            sent_msg_ids.append(state.placeholder_msg_id)
        state.content_parts.clear()
        state.reasoning_parts.clear()
        state.placeholder_msg_id = None
        state.last_edit_time = 0.0
        state.last_display_len = 0
        state.committed_content_offset = 0
        state.reasoning_committed = False
        state.template_fields_committed.clear()
        self._last_sent_text = None

    async def maybe_update_live_display(
        self,
        request: AssistantTurnRequest,
        state: StreamState,
        sent_msg_ids: list[str],
        *,
        template: ResponseTemplate | None = None,
    ) -> None:
        if state.rich_draft is not None:
            # A rejected preview still leaves the permanent send to finalization.
            await self._update_rich_draft(request, state, state.rich_draft, template)
            return

        current_reasoning = "".join(state.reasoning_parts)
        current_content = "".join(state.content_parts)
        display_len = len(current_reasoning) + len(current_content)
        now_mono = time.monotonic()
        chars_since_edit = display_len - state.last_display_len
        time_since_edit = now_mono - state.last_edit_time

        should_edit = (
            (current_content.strip() or current_reasoning.strip())
            and (time_since_edit >= 1.0 or chars_since_edit >= 60)
            and chars_since_edit > 0
        )
        if not should_edit:
            return

        rendered = self._choose_renderer(
            request,
            state,
            template,
            current_reasoning,
            current_content,
        )
        if rendered is None:
            return

        await self._apply_rendered(request, state, sent_msg_ids, rendered, current_content)
        state.last_edit_time = now_mono
        state.last_display_len = display_len

    async def _update_rich_draft(
        self,
        request: AssistantTurnRequest,
        state: StreamState,
        draft: RichDraftState,
        template: ResponseTemplate | None,
    ) -> None:
        if draft.rejected or not state.content_parts:
            return
        now = time.monotonic()
        if draft.last_update is not None and now - draft.last_update < _DRAFT_UPDATE_INTERVAL:
            return
        content = "".join(state.content_parts)
        if template is not None and template.name != "empty":
            content_field = template.content_field_name()
            if content_field in parse_hidden_fields(request.chat.hidden_template_fields):
                return
            source = (template.assistant_prefill() or "") + content
            if template.group in {"json", "markdown"}:
                # Use the final parser for top-level JSON keys and Markdown section boundaries.
                content = template.parse(source).fields.get(content_field, "")
            else:
                parsed = template.parse_streaming(source)
                content = (
                    parsed.active_content
                    if parsed.active_field == content_field
                    else parsed.completed_fields.get(content_field, "")
                )
        if not content.strip():
            return
        markdown = prepare_draft_markdown(content)
        if markdown is None:
            draft.rejected = True
            return
        if markdown == draft.last_markdown:
            return
        draft.last_update = now
        async with draft.preview_lock:
            if await self._messenger.send_rich_draft(
                request.telegram_chat_id, draft.draft_id, markdown
            ):
                draft.last_markdown = markdown
            else:
                draft.rejected = True

    def _choose_renderer(
        self,
        request: AssistantTurnRequest,
        state: StreamState,
        template: ResponseTemplate | None,
        current_reasoning: str,
        current_content: str,
    ) -> tuple[str, str, str, str] | None:
        use_template = (
            template is not None and template.name != "empty" and not current_reasoning.strip()
        )
        if use_template:
            return self._render_template_live_text(
                template=template,  # type: ignore[arg-type]
                current_content=current_content,
                state=state,
            )
        return self._render_live_text(
            current_reasoning=current_reasoning,
            current_content=current_content,
            committed_content_offset=state.committed_content_offset,
            show_reasoning=request.show_reasoning,
            reasoning_committed=state.reasoning_committed,
        )

    async def _apply_rendered(
        self,
        request: AssistantTurnRequest,
        state: StreamState,
        sent_msg_ids: list[str],
        rendered: tuple[str, str, str, str],
        current_content: str,
    ) -> None:
        live_text, fallback, header_html, remaining_content = rendered
        if len(live_text) > self._messenger.max_message_length:
            # Targeted rewrites need a delivery result for the full replacement body.
            if request.persist_generated is not None:
                return
            await self._handle_overflow(
                request,
                state,
                sent_msg_ids,
                header_html,
                remaining_content,
                current_content,
            )
        else:
            creating_placeholder = state.placeholder_msg_id is None
            state.placeholder_msg_id = await self._send_or_edit_placeholder(
                request,
                placeholder_msg_id=state.placeholder_msg_id,
                live_text=live_text,
                fallback=fallback,
            )
            if (
                request.persist_generated is not None
                and creating_placeholder
                and state.placeholder_msg_id is not None
            ):
                sent_msg_ids.append(state.placeholder_msg_id)

    async def _handle_overflow(
        self,
        request: AssistantTurnRequest,
        state: StreamState,
        sent_msg_ids: list[str],
        header_html: str,
        remaining_content: str,
        current_content: str,
    ) -> None:
        (
            state.committed_content_offset,
            state.placeholder_msg_id,
        ) = await self._renderer._commit_overflow(
            tg_chat_id=request.telegram_chat_id,
            header_html=header_html,
            reasoning_committed=state.reasoning_committed,
            placeholder_msg_id=state.placeholder_msg_id,
            sent_msg_ids=sent_msg_ids,
            remaining_content=remaining_content,
            current_content=current_content,
            committed_content_offset=state.committed_content_offset,
        )
        if header_html and not state.reasoning_committed:
            state.reasoning_committed = True

    def _render_live_text(
        self,
        *,
        current_reasoning: str,
        current_content: str,
        committed_content_offset: int,
        show_reasoning: bool,
        reasoning_committed: bool,
    ) -> tuple[str, str, str, str] | None:
        from mai_gram.core.md_to_telegram import (
            format_reasoning_html,
            markdown_to_html,
            stabilize_markdown_for_streaming,
        )

        remaining_content = current_content[committed_content_offset:]
        header_html = ""
        if show_reasoning and current_reasoning.strip() and not reasoning_committed:
            header_html = format_reasoning_html(
                stabilize_markdown_for_streaming(current_reasoning),
            )
        content_html = (
            markdown_to_html(stabilize_markdown_for_streaming(remaining_content))
            if remaining_content.strip()
            else ""
        )
        if header_html and content_html:
            live_text = header_html + "\n\n" + content_html + " ▍"
        elif header_html:
            live_text = header_html + " ▍"
        elif content_html:
            live_text = content_html + " ▍"
        else:
            return None

        max_len = self._messenger.max_message_length
        raw_fallback = remaining_content or current_reasoning
        fallback = raw_fallback[:max_len] + " ▍"
        return live_text, fallback, header_html, remaining_content

    def _render_template_live_text(
        self,
        *,
        template: ResponseTemplate,
        current_content: str,
        state: StreamState,
    ) -> tuple[str, str, str, str] | None:
        """Render live text using template-aware incremental parsing.

        Returns the same 4-tuple as ``_render_live_text`` so the caller
        can handle overflow and placeholder logic identically.
        """
        from mai_gram.core.md_to_telegram import markdown_to_html, stabilize_markdown_for_streaming

        prefill = template.assistant_prefill() or ""
        parse_input = prefill + current_content if prefill else current_content
        result = template.parse_streaming(parse_input)
        content_field = template.content_field_name()
        header_html = self._build_template_header(template, result, content_field, state)

        active_text, fallback_source, header_html = self._resolve_active_field(
            template,
            result,
            content_field,
            header_html,
        )

        remaining = active_text[state.committed_content_offset :]
        if remaining.strip() and result.active_field is not None:
            content_html = markdown_to_html(stabilize_markdown_for_streaming(remaining))
        elif remaining.strip():
            content_html = markdown_to_html(remaining)
        else:
            content_html = ""

        return self._assemble_live_text(
            header_html,
            content_html,
            remaining,
            fallback_source,
            result.preamble,
        )

    @staticmethod
    def _resolve_active_field(
        template: ResponseTemplate,
        result: StreamingParseResult,
        content_field: str,
        header_html: str,
    ) -> tuple[str, str, str]:
        """Determine body text, fallback source, and updated header from parse result.

        Returns ``(active_text, fallback_source, header_html)`` where
        ``fallback_source`` is always derived from parsed field content
        (never raw LLM output) so that the plain-text fallback sent when
        Telegram rejects HTML is free of XML template tags.
        """
        from mai_gram.core.md_to_telegram import stabilize_markdown_for_streaming

        if result.active_field is not None:
            if result.active_field == content_field:
                return result.active_content, result.active_content, header_html
            if result.active_content.strip():
                stabilized = stabilize_markdown_for_streaming(result.active_content)
                active_header = template.render_field_html(
                    result.active_field,
                    stabilized,
                    expandable=False,
                )
                header_html = header_html + "\n\n" + active_header if header_html else active_header
            return "", result.active_content, header_html
        if content_field in result.completed_fields:
            text = result.completed_fields[content_field]
            return text, text, header_html
        if result.preamble:
            return result.preamble, result.preamble, header_html
        return "", "", header_html

    @staticmethod
    def _build_template_header(
        template: ResponseTemplate,
        result: StreamingParseResult,
        content_field: str,
        state: StreamState,
    ) -> str:
        parts: list[str] = []
        for descriptor in sorted(template.get_fields(), key=lambda f: f.order):
            name = descriptor.name
            if name == content_field:
                continue
            value = result.completed_fields.get(name, "")
            if not value.strip() or name in state.template_fields_committed:
                continue
            parts.append(template.render_field_html(name, value, expandable=False))
        return "\n\n".join(parts) if parts else ""

    def _assemble_live_text(
        self,
        header_html: str,
        content_html: str,
        remaining: str,
        fallback_source: str,
        preamble: str,
    ) -> tuple[str, str, str, str] | None:
        from mai_gram.core.md_to_telegram import markdown_to_html

        max_len = self._messenger.max_message_length
        if header_html and content_html:
            live_text = header_html + "\n\n" + content_html + " ▍"
        elif header_html:
            live_text = header_html + " ▍"
        elif content_html:
            live_text = content_html + " ▍"
        elif preamble.strip():
            live_text = markdown_to_html(preamble) + " ▍"
            return live_text, preamble[:max_len] + " ▍", "", preamble
        else:
            return None
        fallback = (remaining or fallback_source)[:max_len] + " ▍"
        return live_text, fallback, header_html, remaining

    async def _send_or_edit_placeholder(
        self,
        request: AssistantTurnRequest,
        *,
        placeholder_msg_id: str | None,
        live_text: str,
        fallback: str,
    ) -> str | None:
        if placeholder_msg_id is None:
            return await self._send_new(request, live_text, fallback)
        return await self._edit_existing(request, placeholder_msg_id, live_text, fallback)

    async def _send_new(
        self,
        request: AssistantTurnRequest,
        live_text: str,
        fallback: str,
    ) -> str | None:
        result = await self._messenger.send_message(
            OutgoingMessage(text=live_text, chat_id=request.telegram_chat_id, parse_mode="html")
        )
        if result.success:
            self._last_sent_text = live_text
        else:
            result = await self._messenger.send_message(
                OutgoingMessage(text=fallback, chat_id=request.telegram_chat_id)
            )
        return result.message_id if result.success else None

    async def _edit_existing(
        self,
        request: AssistantTurnRequest,
        placeholder_msg_id: str,
        live_text: str,
        fallback: str,
    ) -> str | None:
        del fallback
        if live_text == self._last_sent_text:
            return placeholder_msg_id
        edit_result = await self._messenger.edit_message(
            request.telegram_chat_id,
            placeholder_msg_id,
            live_text,
            parse_mode="html",
        )
        if not edit_result.success:
            logger.warning(
                "HTML edit rejected (len=%d): %s",
                len(live_text),
                edit_result.error,
            )
        else:
            self._last_sent_text = live_text
        return placeholder_msg_id

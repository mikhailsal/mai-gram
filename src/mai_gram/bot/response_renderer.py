"""Telegram response rendering helpers for assistant replies."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import TYPE_CHECKING

from mai_gram.bot.executor_types import ResponseDelivery
from mai_gram.core.md_to_telegram_rich import prepare_draft_markdown
from mai_gram.llm.provider import (
    LLMAuthenticationError,
    LLMContextLengthError,
    LLMError,
    LLMModelNotFoundError,
    LLMProviderError,
    LLMRateLimitError,
)
from mai_gram.messenger.base import OutgoingMessage

if TYPE_CHECKING:
    from mai_gram.bot.middleware import MessageLogger
    from mai_gram.messenger.base import Messenger

logger = logging.getLogger(__name__)


async def discard_failed_delivery(messenger: Messenger, chat_id: str, sent_ids: list[str]) -> None:
    """Remove messages emitted by a replacement that could not be saved."""
    for message_id in dict.fromkeys(sent_ids):
        if not await messenger.delete_message(chat_id, message_id):
            logger.warning("Could not remove failed replacement message %s", message_id)
    sent_ids.clear()


class ResponseRenderer:
    """Render assistant responses into Telegram-safe message parts."""

    def __init__(self, messenger: Messenger, *, message_logger: MessageLogger) -> None:
        self._messenger = messenger
        self._message_logger = message_logger

    @staticmethod
    def _build_intermediate_display(content: str, reasoning: str, show_reasoning: bool) -> str:
        """Build display text for an intermediate turn before tool calls complete."""
        display = ""
        if show_reasoning and reasoning.strip():
            display = f"💭 Reasoning:\n{reasoning.strip()}"
            if content.strip():
                display += "\n\n───\n\n" + content
        elif content.strip():
            display = content
        return display

    @staticmethod
    def _format_usage_footer(usage: object, cost: float | None, is_byok: bool) -> str:
        """Build a compact token and cost footer string."""
        del is_byok
        if usage is None:
            return ""
        prompt_t = getattr(usage, "prompt_tokens", 0)
        comp_t = getattr(usage, "completion_tokens", 0)
        parts = [f"{prompt_t}/{comp_t} tokens"]
        if cost is not None and cost > 0:
            parts.append(f"${cost:.4f}")
        return " | ".join(parts)

    async def _deliver_error(
        self,
        chat_id: str,
        error_text: str,
        *,
        placeholder_msg_id: str | None,
        keyboard: object = None,
        sent_msg_ids: list[str],
        max_attempts: int = 5,
    ) -> None:
        """Deliver an error message to the user with retry on failure."""
        for attempt in range(1, max_attempts + 1):
            if placeholder_msg_id:
                result = await self._messenger.edit_message(
                    chat_id,
                    placeholder_msg_id,
                    error_text,
                    keyboard=keyboard,
                )
                if result.success:
                    sent_msg_ids.append(placeholder_msg_id)
                    return
            else:
                result = await self._messenger.send_message(
                    OutgoingMessage(text=error_text, chat_id=chat_id, keyboard=keyboard)
                )
                if result.success and result.message_id:
                    sent_msg_ids.append(result.message_id)
                    return
            if attempt < max_attempts:
                delay = 2.0 * attempt
                logger.warning(
                    "Failed to deliver error (attempt %d/%d), retrying in %.0fs",
                    attempt,
                    max_attempts,
                    delay,
                )
                await asyncio.sleep(delay)
        logger.error("Could not deliver error message after %d attempts", max_attempts)

    @staticmethod
    def _user_friendly_error(exc: BaseException, *, can_cut: bool = True) -> str:
        """Map an exception to a user-facing error message with actionable advice."""
        if isinstance(exc, LLMAuthenticationError):
            return (
                "⚠️ API authentication failed.\n\n"
                "The bot's API key is invalid or expired. "
                "Please contact the bot administrator."
            )
        if isinstance(exc, LLMRateLimitError):
            msg = "⏳ Rate limit reached — the AI provider is temporarily overloaded."
            if exc.retry_after is not None:
                msg += f"\n\nPlease wait ~{int(exc.retry_after)}s and try again."
            else:
                msg += "\n\nPlease wait a moment and tap Regenerate."
            return msg
        if isinstance(exc, LLMModelNotFoundError):
            return (
                "❌ The selected model is no longer available.\n\n"
                "Use /reset and /start to choose a different model."
            )
        if isinstance(exc, LLMContextLengthError):
            cut = (
                'Use "✂ Cut this & above" on a message to trim history, or ' if can_cut else "Use "
            )
            return (
                "❌ The conversation is too long for this model's context window.\n\n"
                f"{cut}/reset to start fresh."
            )
        if isinstance(exc, LLMProviderError):
            status = f" (HTTP {exc.status_code})" if exc.status_code else ""
            return (
                f"⚠️ AI provider error{status}.\n\n"
                "This is usually temporary. Tap Regenerate to retry."
            )
        if isinstance(exc, LLMError):
            return "⚠️ Something went wrong with the AI provider.\n\nTap Regenerate to retry."
        return (
            "❌ Unexpected error while generating a response.\n\n"
            "Tap Regenerate to retry, or use /reset if the problem persists."
        )

    async def _edit_or_send_part(
        self,
        chat_id: str,
        text: str,
        *,
        message_id: str | None,
        sent_msg_ids: list[str],
    ) -> None:
        """Edit an existing message or send a new one, falling back on edit failure."""
        if message_id:
            edited = await self._edit_part(chat_id, message_id, text)
            if edited:
                sent_msg_ids.append(message_id)
                return
        fallback_id = await self._send_part(chat_id, text)
        if fallback_id:
            sent_msg_ids.append(fallback_id)

    async def _commit_overflow(
        self,
        *,
        tg_chat_id: str,
        header_html: str,
        reasoning_committed: bool,
        placeholder_msg_id: str | None,
        sent_msg_ids: list[str],
        remaining_content: str,
        current_content: str,
        committed_content_offset: int,
    ) -> tuple[int, str | None]:
        """Commit overflowing streamed content into finalized messages."""
        max_len = self._messenger.max_message_length

        if header_html and not reasoning_committed:
            await self._edit_or_send_part(
                tg_chat_id,
                header_html,
                message_id=placeholder_msg_id,
                sent_msg_ids=sent_msg_ids,
            )
            placeholder_msg_id = None

        while remaining_content:
            chunk_text = self._overflow_chunk_text(remaining_content, max_length=max_len)
            await self._commit_overflow_chunk(
                tg_chat_id,
                chunk_text=chunk_text,
                message_id=placeholder_msg_id,
                sent_msg_ids=sent_msg_ids,
            )
            placeholder_msg_id = None
            committed_content_offset += len(chunk_text)
            remaining_content = current_content[committed_content_offset:]
            if len(remaining_content) <= max_len - 200:
                break

        new_placeholder = await self._create_overflow_placeholder(tg_chat_id, remaining_content)
        return committed_content_offset, new_placeholder

    @staticmethod
    def _overflow_chunk_text(remaining_content: str, *, max_length: int) -> str:
        chunk_text = remaining_content[: max_length - 200]
        para_break = chunk_text.rfind("\n\n")
        if para_break > len(chunk_text) // 3:
            return chunk_text[:para_break]
        newline_break = chunk_text.rfind("\n")
        if newline_break > len(chunk_text) // 3:
            return chunk_text[:newline_break]
        return chunk_text

    async def _commit_overflow_chunk(
        self,
        chat_id: str,
        *,
        chunk_text: str,
        message_id: str | None,
        sent_msg_ids: list[str],
    ) -> None:
        from mai_gram.core.md_to_telegram import markdown_to_html

        max_len = self._messenger.max_message_length
        chunk_html = markdown_to_html(chunk_text)
        if len(chunk_html) > max_len:
            chunk_html = chunk_html[: max_len - 10]
        await self._edit_or_send_part(
            chat_id,
            chunk_html,
            message_id=message_id,
            sent_msg_ids=sent_msg_ids,
        )

    async def _create_overflow_placeholder(
        self,
        chat_id: str,
        remaining_content: str,
    ) -> str | None:
        from mai_gram.core.md_to_telegram import markdown_to_html

        if not remaining_content.strip():
            return None
        content_html = markdown_to_html(remaining_content) + " ▍"
        result = await self._messenger.send_message(
            OutgoingMessage(
                text=content_html,
                chat_id=chat_id,
                parse_mode="html",
            )
        )
        return result.message_id if result.success else None

    async def _send_part(
        self,
        chat_id: str,
        text: str,
        *,
        keyboard: object = None,
    ) -> str | None:
        """Send a part and return its last accepted message ID."""
        delivery = await self._deliver_part(chat_id, text, keyboard=keyboard)
        return delivery.sent_message_ids[-1] if delivery.sent_message_ids else None

    async def _deliver_part(
        self, chat_id: str, text: str, *, keyboard: object = None
    ) -> ResponseDelivery:
        """Send one message part, falling back to plain text if HTML fails."""
        max_len = self._messenger.max_message_length
        result = await self._messenger.send_message(
            OutgoingMessage(text=text, chat_id=chat_id, parse_mode="html", keyboard=keyboard)
        )
        if result.success and result.message_id:
            return ResponseDelivery([result.message_id], True)

        error = (result.error or "").lower()
        if "too long" in error or "message is too long" in error:
            return await self._send_part_split(chat_id, text, keyboard=keyboard)
        if "parse entities" in error or "can't find end tag" in error:
            plain = re.sub(r"<[^>]+>", "", text)
            if len(plain) > max_len:
                return await self._send_part_split(chat_id, text, keyboard=keyboard)
            result = await self._messenger.send_message(
                OutgoingMessage(text=plain, chat_id=chat_id, keyboard=keyboard)
            )
            if result.success and result.message_id:
                return ResponseDelivery([result.message_id], True)
        return ResponseDelivery([])

    async def _send_part_split(
        self,
        chat_id: str,
        text: str,
        *,
        keyboard: object = None,
    ) -> ResponseDelivery:
        """Emergency split when a rendered part still exceeds the platform limit."""
        from mai_gram.core.telegram_limits import split_html_safe

        max_len = self._messenger.max_message_length
        plain = re.sub(r"<[^>]+>", "", text)
        chunks = split_html_safe(plain, max_len=max_len)
        sent_ids: list[str] = []
        for index, chunk in enumerate(chunks):
            is_last = index == len(chunks) - 1
            result = await self._messenger.send_message(
                OutgoingMessage(
                    text=chunk,
                    chat_id=chat_id,
                    keyboard=keyboard if is_last else None,
                )
            )
            if result.success and result.message_id:
                sent_ids.append(result.message_id)
        return ResponseDelivery(sent_ids, bool(chunks) and len(sent_ids) == len(chunks))

    async def _send_long_message(
        self,
        chat_id: str,
        raw_text: str,
        *,
        header_html: str = "",
        keyboard: object = None,
        placeholder_msg_id: str | None = None,
    ) -> ResponseDelivery:
        """Deliver answer chunks, optionally editing an existing placeholder first."""
        from mai_gram.core.md_to_telegram import markdown_to_html

        max_len = self._messenger.max_message_length
        raw_parts = self._split_raw_parts(raw_text, max_len=max_len, header_html=header_html)
        sent_ids: list[str] = []
        content_delivered = bool(raw_text.strip())

        for index, raw_part in enumerate(raw_parts):
            html_part = markdown_to_html(raw_part)
            if index == 0 and header_html:
                combined = header_html + "\n\n" + html_part
                if len(combined) <= max_len:
                    html_part = combined
                else:
                    header_edited = placeholder_msg_id and await self._edit_part(
                        chat_id, placeholder_msg_id, header_html
                    )
                    if not header_edited:
                        header_delivery = await self._deliver_part(chat_id, header_html)
                        sent_ids.extend(header_delivery.sent_message_ids)
                    placeholder_msg_id = None

            is_last = index == len(raw_parts) - 1
            part_keyboard = keyboard if is_last else None
            edited = False
            if placeholder_msg_id is not None:
                edited = await self._edit_part(
                    chat_id, placeholder_msg_id, html_part, keyboard=part_keyboard
                )
                placeholder_msg_id = None
            if not edited:
                delivery = await self._deliver_part(chat_id, html_part, keyboard=part_keyboard)
                sent_ids.extend(delivery.sent_message_ids)
                content_delivered &= delivery.content_delivered
        return ResponseDelivery(sent_ids, content_delivered)

    async def _edit_part(
        self,
        chat_id: str,
        message_id: str,
        text: str,
        *,
        keyboard: object = None,
    ) -> bool:
        """Edit one message part, falling back to plain text if HTML fails."""
        result = await self._messenger.edit_message(
            chat_id,
            message_id,
            text,
            parse_mode="html",
            keyboard=keyboard,
        )
        if result.success:
            return True

        error = (result.error or "").lower()
        if "parse entities" in error or "can't find end tag" in error:
            plain = re.sub(r"<[^>]+>", "", text)
            result = await self._messenger.edit_message(
                chat_id,
                message_id,
                plain,
                keyboard=keyboard,
            )
            return result.success
        return False

    async def _finalize_placeholder(
        self,
        chat_id: str,
        placeholder_msg_id: str,
        raw_text: str,
        *,
        header_html: str = "",
        keyboard: object = None,
    ) -> ResponseDelivery:
        """Finalize the placeholder and report whether Telegram accepted answer text."""
        return await self._send_long_message(
            chat_id,
            raw_text,
            header_html=header_html,
            keyboard=keyboard,
            placeholder_msg_id=placeholder_msg_id,
        )

    @staticmethod
    def _split_raw_parts(raw_text: str, *, max_len: int, header_html: str) -> list[str]:
        from mai_gram.core.telegram_limits import split_html_safe

        max_first = max_len // 2 if header_html else max_len
        raw_parts = split_html_safe(raw_text, max_len=max_first)
        if len(raw_parts) > 1:
            rest = split_html_safe("".join(raw_parts[1:]), max_len=max_len)
            raw_parts = [raw_parts[0], *rest]
        return raw_parts

    async def _send_response(
        self,
        chat_id: str,
        *,
        response_text: str | None,
        response_reasoning: str | None = None,
        show_reasoning: bool = False,
        keyboard: object = None,
    ) -> list[str]:
        """Send the final assistant response and return its new message IDs."""
        delivery = await self._deliver_response(
            chat_id,
            response_text=response_text,
            response_reasoning=response_reasoning,
            show_reasoning=show_reasoning,
            keyboard=keyboard,
        )
        return delivery.sent_message_ids

    async def _deliver_response(
        self,
        chat_id: str,
        *,
        response_text: str | None,
        response_reasoning: str | None = None,
        show_reasoning: bool = False,
        keyboard: object = None,
        allow_rich: bool = False,
        usage_footer: str = "",
    ) -> ResponseDelivery:
        """Deliver the final response and report acceptance of answer content."""
        if not response_text or not response_text.strip():
            return ResponseDelivery([])

        from mai_gram.core.md_to_telegram import format_reasoning_html

        header_html = ""
        if show_reasoning and response_reasoning and response_reasoning.strip():
            header_html = format_reasoning_html(response_reasoning, expandable=True)

        footer = f"\n\n{usage_footer}" if usage_footer else ""
        text = response_text + footer
        delivery = None
        if allow_rich and not header_html:
            markdown = prepare_draft_markdown(response_text, close_indented_fences=True)
            if markdown is not None:
                delivery = await self._deliver_rich_response(chat_id, markdown + footer, keyboard)
        if delivery is None:
            delivery = await self._send_long_message(
                chat_id, text, header_html=header_html, keyboard=keyboard
            )
        self._message_logger.log_outgoing(
            chat_id,
            text,
            success=delivery.content_delivered,
            message_id=delivery.sent_message_ids[-1] if delivery.sent_message_ids else None,
        )
        return delivery

    async def _deliver_rich_response(
        self, chat_id: str, markdown: str, keyboard: object
    ) -> ResponseDelivery | None:
        result = await self._messenger.send_rich_message(
            OutgoingMessage(text=markdown, chat_id=chat_id, keyboard=keyboard)
        )
        if result is None:
            return None
        if result.success and result.message_id:
            return ResponseDelivery([result.message_id], True)
        return ResponseDelivery([], delivery_uncertain=True)

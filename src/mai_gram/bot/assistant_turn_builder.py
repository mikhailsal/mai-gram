"""Build typed assistant-turn requests for conversation workflows."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from mai_gram.bot import custom_model
from mai_gram.bot.conversation_executor import AssistantTurnRequest
from mai_gram.context.assembly import open_context_session
from mai_gram.core.prompt_builder import PromptBuilder
from mai_gram.memory.knowledge_base import WikiStore
from mai_gram.memory.messages import MessageStore

if TYPE_CHECKING:
    from collections.abc import Callable

    from sqlalchemy.ext.asyncio import AsyncSession

    from mai_gram.config import Settings
    from mai_gram.db.models import Chat
    from mai_gram.llm.provider import LLMProvider
    from mai_gram.mcp_servers.manager import MCPManager


class AssistantTurnBuilder:
    """Build `AssistantTurnRequest` objects from persisted chat state."""

    def __init__(
        self,
        llm_provider: LLMProvider,
        settings: Settings,
        *,
        build_mcp_manager: Callable[[Chat, MessageStore, WikiStore], MCPManager],
        memory_data_dir: str,
        wiki_context_limit: int,
        short_term_limit: int,
        test_mode: bool,
        tool_calls_override: bool | None = None,
    ) -> None:
        self._llm = llm_provider
        self._settings = settings
        self._build_mcp_manager = build_mcp_manager
        self._memory_data_dir = memory_data_dir
        self._wiki_context_limit = wiki_context_limit
        self._short_term_limit = short_term_limit
        self._test_mode = test_mode
        self._tool_calls_override = tool_calls_override

    async def save_user_message_and_build_request(
        self,
        session: AsyncSession,
        *,
        chat: Chat,
        user_text: str,
        telegram_chat_id: str,
        failure_log_message: str,
        current_time: datetime | None = None,
        image_urls: list[str] | None = None,
    ) -> AssistantTurnRequest:
        now = current_time or datetime.now(timezone.utc)
        message_store, wiki_store = self._make_stores(session)
        saved = await message_store.save_message(
            chat.id,
            "user",
            user_text,
            timestamp=now,
            timezone_name=chat.timezone,
            show_datetime=chat.send_datetime,
        )
        return await self._build_request(
            chat=chat,
            message_store=message_store,
            wiki_store=wiki_store,
            telegram_chat_id=telegram_chat_id,
            failure_log_message=failure_log_message,
            current_time=now,
            retry_ref=saved.history_ref,
            image_urls=image_urls,
        )

    async def build_request(
        self,
        session: AsyncSession,
        *,
        chat: Chat,
        telegram_chat_id: str,
        failure_log_message: str,
        current_time: datetime | None = None,
        through_message_id: int | None = None,
    ) -> AssistantTurnRequest:
        now = current_time or datetime.now(timezone.utc)
        message_store = MessageStore(session, through_message_id=through_message_id)
        wiki_store = WikiStore(
            session, data_dir=self._memory_data_dir, commit_writes=through_message_id is not None
        )
        recent = await message_store.get_recent(chat.id, limit=1)
        pending = recent[0] if recent and recent[0].role in ("user", "tool") else None
        return await self._build_request(
            chat=chat,
            message_store=message_store,
            wiki_store=wiki_store,
            telegram_chat_id=telegram_chat_id,
            failure_log_message=failure_log_message,
            current_time=now,
            retry_ref=pending.history_ref if pending is not None else None,
        )

    def _make_stores(self, session: AsyncSession) -> tuple[MessageStore, WikiStore]:
        return MessageStore(session), WikiStore(session, data_dir=self._memory_data_dir)

    def _prompt_builder(
        self, message_store: MessageStore, wiki_store: WikiStore, window: int
    ) -> PromptBuilder:
        return PromptBuilder(
            self._llm,
            message_store,
            wiki_store,
            wiki_context_limit=self._wiki_context_limit,
            short_term_limit=self._short_term_limit,
            max_context_tokens=window,
            test_mode=self._test_mode,
        )

    def _extra_params(self, chat: Chat) -> dict[str, Any]:
        extra_params = custom_model.merge_extra_params(
            self._settings.get_model_params(chat.llm_model),
            custom_model.load_custom_params(chat.custom_model_params),
        )
        max_output = self._settings.get_max_output_tokens(chat.llm_model)
        if max_output and "max_tokens" not in extra_params:
            extra_params["max_tokens"] = max_output
        return extra_params

    async def _build_request(
        self,
        *,
        chat: Chat,
        message_store: MessageStore,
        wiki_store: WikiStore,
        telegram_chat_id: str,
        failure_log_message: str,
        current_time: datetime,
        retry_ref: str | None,
        image_urls: list[str] | None = None,
    ) -> AssistantTurnRequest:
        model_key = chat.llm_model
        window = self._settings.get_max_context_tokens(model_key)
        prompt_builder = self._prompt_builder(message_store, wiki_store, window)
        await wiki_store.sync_from_disk(chat.id)
        mcp_manager = self._build_mcp_manager(chat, message_store, wiki_store)
        managed_context = None
        if chat.self_managed_context:
            managed_context = await open_context_session(
                prompt_builder,
                mcp_manager,
                chat,
                data_dir=self._memory_data_dir,
                window=window,
                image_urls=image_urls,
            )
            llm_messages = managed_context.request_messages()
        else:
            llm_messages = await prompt_builder.build_context(
                chat,
                current_time=current_time,
                send_datetime=chat.send_datetime,
                chat_timezone=chat.timezone,
                cut_above_message_id=chat.cut_above_message_id,
                image_urls=image_urls,
            )
        show_tool_calls = (
            self._tool_calls_override
            if self._tool_calls_override is not None
            else chat.show_tool_calls
        )
        return AssistantTurnRequest(
            chat=chat,
            message_store=message_store,
            mcp_manager=mcp_manager,
            llm_messages=llm_messages,
            telegram_chat_id=telegram_chat_id,
            timezone_name=chat.timezone,
            show_datetime=chat.send_datetime,
            show_reasoning=chat.show_reasoning,
            show_tool_calls=show_tool_calls,
            extra_params=self._extra_params(chat),
            failure_log_message=failure_log_message,
            resolved_model=self._settings.get_model_id(model_key),
            retry_ref=retry_ref,
            managed_context=managed_context,
        )

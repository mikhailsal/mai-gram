"""Import workflow for JSON conversation uploads and replay."""

from __future__ import annotations

import asyncio
import enum
import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import select

from mai_gram.bot.context_setup import enabled_by_default
from mai_gram.bot.import_document import (
    download_and_parse,
    save_imported_chat,
    validate_import_document,
)
from mai_gram.db.database import get_session
from mai_gram.db.models import Chat, Message
from mai_gram.messenger.base import IncomingMessage, OutgoingMessage

if TYPE_CHECKING:
    from collections.abc import Callable

    from sqlalchemy.ext.asyncio import AsyncSession

    from mai_gram.config import BotConfig, Settings
    from mai_gram.core.import_chat_service import ImportedChatResult
    from mai_gram.messenger.base import Messenger
    from mai_gram.response_templates.base import ResponseTemplate

logger = logging.getLogger(__name__)


class ImportState(str, enum.Enum):
    """States in the import flow."""

    CHOOSING_MODEL = "choosing_model"
    CHOOSING_REASONING_TEMPLATE = "choosing_reasoning_template"
    CONFIGURING_REASONING_TEMPLATE_PARAMS = "configuring_reasoning_template_params"
    AWAITING_FILE = "awaiting_file"


@dataclass
class ImportSession:
    """Tracks the state of an ongoing import session."""

    user_id: str
    chat_id: str
    state: ImportState = ImportState.CHOOSING_MODEL
    selected_model: str = ""
    reasoning_template_name: str | None = None
    reasoning_template_params: dict[str, str] | None = None
    created_at: float = 0.0


class ImportWorkflow:
    """Own the /import state machine and document upload flow."""

    IMPORT_SESSION_TIMEOUT_SECONDS = 300

    def __init__(
        self,
        messenger: Messenger,
        settings: Settings,
        *,
        get_allowed_models: Callable[[], list[str]],
        resolve_chat_id: Callable[[IncomingMessage], str],
        bot_config: BotConfig | None = None,
    ) -> None:
        self._messenger = messenger
        self._bot_config = bot_config
        self._settings = settings
        self._get_allowed_models = get_allowed_models
        self._resolve_chat_id = resolve_chat_id
        self._sessions: dict[str, ImportSession] = {}
        self._replay_tasks: dict[str, asyncio.Task[None]] = {}

    def is_in_import(self, user_id: str) -> bool:
        session = self._sessions.get(user_id)
        if session is None:
            return False
        if time.monotonic() - session.created_at > self.IMPORT_SESSION_TIMEOUT_SECONDS:
            self._sessions.pop(user_id, None)
            return False
        return True

    def get_import_session(self, user_id: str) -> ImportSession | None:
        if not self.is_in_import(user_id):
            return None
        return self._sessions.get(user_id)

    def clear_import_session(self, user_id: str) -> None:
        self._sessions.pop(user_id, None)

    async def handle_import(self, message: IncomingMessage, *, in_setup: bool) -> None:
        """Start the import flow by validating preconditions and prompting for a model."""
        user_id = message.user_id
        if in_setup:
            await self._send(
                message.chat_id,
                "You are in the middle of a setup. Finish it first or use /reset.",
            )
            return

        if self.is_in_import(user_id):
            self.clear_import_session(user_id)
            logger.info("Cleared stale import session for user %s", user_id)

        chat_id = self._resolve_chat_id(message)
        async with get_session() as session:
            chat = await self._get_chat(session, chat_id)

        if chat:
            await self._send(
                message.chat_id,
                f"A chat already exists for this bot (model: {chat.llm_model}).\n"
                "Importing would conflict with existing history.\n\n"
                "Use /reset first to clear the existing chat, then try /import again.",
            )
            return

        import_session = ImportSession(
            user_id=user_id,
            chat_id=message.chat_id,
            created_at=time.monotonic(),
        )
        self._sessions[user_id] = import_session
        await self._show_import_model_selection(import_session)

    def _model_display_label(self, model_key: str) -> str:
        title = self._settings.get_model_title(model_key)
        if title:
            return title
        return model_key.split("/")[-1] if "/" in model_key else model_key

    async def _show_import_model_selection(self, session: ImportSession) -> None:
        session.state = ImportState.CHOOSING_MODEL
        keyboard_rows = []
        allowed_models = self._get_allowed_models()
        default_model = self._settings.get_default_model()
        for model in allowed_models:
            label = self._model_display_label(model)
            if model == default_model:
                label = f"{label} [default]"
            keyboard_rows.append([(label, f"import_model:{model}")])

        kb = self._messenger.build_inline_keyboard(keyboard_rows)
        await self._messenger.send_message(
            OutgoingMessage(
                text="📥 Import Mode\n\nChoose the LLM model for the imported conversation:",
                chat_id=session.chat_id,
                keyboard=kb,
            )
        )

    async def handle_import_callback(self, message: IncomingMessage) -> None:
        """Handle callback queries during the import flow."""
        session = self._sessions.get(message.user_id)
        if not session or not message.callback_data:
            return

        data = message.callback_data
        if data.startswith("import_model:"):
            await self._handle_model_callback(session, data)
        elif data.startswith("import_reasoning:"):
            await self._handle_reasoning_template_callback(session, data)
        elif data.startswith("import_tpl_params:"):
            await self._handle_reasoning_params_callback(session, data)

    async def handle_import_text(self, message: IncomingMessage) -> None:
        """Handle free-form text entered during the import flow (params config)."""
        session = self._sessions.get(message.user_id)
        if not session:
            return
        if session.state == ImportState.CONFIGURING_REASONING_TEMPLATE_PARAMS:
            parsed = self._parse_kv_params(message.text)
            if parsed:
                session.reasoning_template_params = parsed
            await self._transition_to_awaiting_file(session)

    async def _handle_model_callback(self, session: ImportSession, data: str) -> None:
        model = data.split(":", 1)[1]
        allowed = self._get_allowed_models()
        if allowed and model not in allowed:
            await self._send(session.chat_id, "This model is not available. Please choose another.")
            return
        session.selected_model = model
        await self._show_reasoning_template_selection(session)

    async def _show_reasoning_template_selection(self, session: ImportSession) -> None:
        session.state = ImportState.CHOOSING_REASONING_TEMPLATE
        from mai_gram.response_templates.registry import list_template_names

        template_names = list_template_names()
        keyboard_rows = [
            [("Skip (keep native reasoning)", "import_reasoning:__none__")],
        ]
        for name in template_names:
            if name == "empty":
                continue
            keyboard_rows.append([(name, f"import_reasoning:{name}")])

        kb = self._messenger.build_inline_keyboard(keyboard_rows)
        await self._messenger.send_message(
            OutgoingMessage(
                text=(
                    f"Model: {session.selected_model}\n\n"
                    "Transform native reasoning into a template format?\n\n"
                    "If the imported conversation has reasoning_content "
                    "(e.g. from Gemma models), you can wrap it in a template "
                    "so it's preserved in conversation history.\n\n"
                    "Choose a template or skip:"
                ),
                chat_id=session.chat_id,
                keyboard=kb,
            )
        )

    async def _handle_reasoning_template_callback(
        self,
        session: ImportSession,
        data: str,
    ) -> None:
        template_name = data.split(":", 1)[1]
        if template_name == "__none__":
            session.reasoning_template_name = None
            await self._transition_to_awaiting_file(session)
            return

        session.reasoning_template_name = template_name
        from mai_gram.response_templates.registry import get_template

        tpl = get_template(template_name)
        if tpl.get_params():
            await self._show_reasoning_template_params(session, tpl)
        else:
            await self._transition_to_awaiting_file(session)

    async def _show_reasoning_template_params(
        self,
        session: ImportSession,
        tpl: ResponseTemplate,
    ) -> None:
        session.state = ImportState.CONFIGURING_REASONING_TEMPLATE_PARAMS
        params = tpl.get_params()
        lines = [f"Template: {tpl.description}\n\nConfigurable parameters:"]
        for p in params:
            hint = ""
            if p.suggestions:
                hint = f"\n  options: {', '.join(p.suggestions)}"
            elif p.param_type == "int" and p.min_value is not None and p.max_value is not None:
                hint = f"\n  range: {p.min_value}-{p.max_value}"
            lines.append(f"  {p.key} = {p.default}  ({p.label}){hint}")

        lines.append("\nTo customize, type key=value pairs, one per line:")
        example_lines = "\n".join(f"{p.key}={p.default}" for p in params)
        lines.append(example_lines)

        keyboard_rows = [[("Use defaults", "import_tpl_params:__defaults__")]]
        await self._messenger.send_message(
            OutgoingMessage(
                text="\n".join(lines),
                chat_id=session.chat_id,
                keyboard=self._messenger.build_inline_keyboard(keyboard_rows),
            )
        )

    async def _handle_reasoning_params_callback(
        self,
        session: ImportSession,
        data: str,
    ) -> None:
        value = data.split(":", 1)[1]
        if value == "__defaults__":
            session.reasoning_template_params = None
        await self._transition_to_awaiting_file(session)

    async def _transition_to_awaiting_file(self, session: ImportSession) -> None:
        session.state = ImportState.AWAITING_FILE
        template_info = ""
        if session.reasoning_template_name:
            template_info = f"Reasoning template: {session.reasoning_template_name}\n"
            if session.reasoning_template_params:
                params_str = ", ".join(
                    f"{k}={v}" for k, v in session.reasoning_template_params.items()
                )
                template_info += f"Template params: {params_str}\n"
        await self._messenger.send_message(
            OutgoingMessage(
                text=(
                    f"Model: {session.selected_model}\n"
                    f"{template_info}\n"
                    "Now upload your JSON file.\n\n"
                    "Supported formats:\n"
                    '1. Array of messages: [{"role": "user", "content": "..."}, ...]\n'
                    "2. AI Proxy v2 request JSON\n\n"
                    "The system prompt from the file will be preserved."
                ),
                chat_id=session.chat_id,
            )
        )

    @staticmethod
    def _parse_kv_params(text: str) -> dict[str, str]:
        """Parse 'key=value' lines from user text input."""
        result: dict[str, str] = {}
        for line in text.strip().splitlines():
            line = line.strip()
            if "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip()
            if key:
                result[key] = value
        return result

    async def handle_document(self, message: IncomingMessage) -> None:
        """Handle an uploaded JSON file for the active import session."""
        import_session = self.get_import_session(message.user_id)
        if not import_session or import_session.state != ImportState.AWAITING_FILE:
            await self._send(
                message.chat_id,
                "No import in progress. Use /import to start importing a conversation.",
            )
            return

        document = await validate_import_document(message, self._messenger)
        if document is None:
            return

        parsed_document = await download_and_parse(
            message,
            document,
            self._messenger,
            self.clear_import_session,
        )
        if parsed_document is None:
            return

        chat_id = self._resolve_chat_id(message)
        reasoning_template = self._resolve_reasoning_template(
            import_session.reasoning_template_name,
            import_session.reasoning_template_params,
        )
        saved_chat = await save_imported_chat(
            message=message,
            chat_id=chat_id,
            llm_model=import_session.selected_model,
            default_timezone=self._settings.default_timezone,
            parsed_document=parsed_document,
            reasoning_template=reasoning_template,
            reasoning_template_name=import_session.reasoning_template_name,
            template_params_json=self._serialize_template_params(
                import_session.reasoning_template_params,
            ),
            messenger=self._messenger,
            clear_session=self.clear_import_session,
            self_managed_context=await enabled_by_default(self._bot_config),
        )
        if saved_chat is None:
            return

        self.clear_import_session(message.user_id)
        await self._handle_import_result(message, import_session, saved_chat)

    async def _handle_import_result(
        self,
        message: IncomingMessage,
        import_session: ImportSession,
        saved_chat: ImportedChatResult,
    ) -> None:
        if saved_chat.imported_count == 0:
            await self._send(
                message.chat_id,
                "❌ No messages could be imported (all entries were skipped).\n\n"
                "The chat was created but has no history. "
                "Send a message to start chatting.",
            )
            return

        await self._send(
            message.chat_id,
            f"✅ Saved {saved_chat.imported_count} messages to database.\n"
            f"Model: {import_session.selected_model}\n"
            f"System prompt: {saved_chat.system_prompt[:100]}"
            f"{'...' if len(saved_chat.system_prompt) > 100 else ''}\n\n"
            "Starting message replay...",
        )
        await self._start_replay_task(message.chat_id, saved_chat.chat_id)

    def _resolve_reasoning_template(
        self,
        template_name: str | None,
        template_params: dict[str, str] | None = None,
    ) -> ResponseTemplate | None:
        if not template_name:
            return None
        from mai_gram.response_templates.registry import get_template

        return get_template(template_name, params=template_params)

    @staticmethod
    def _serialize_template_params(params: dict[str, str] | None) -> str | None:
        if not params:
            return None
        import json as _json

        return _json.dumps(params, ensure_ascii=False)

    async def _start_replay_task(self, tg_chat_id: str, chat_id: str) -> None:
        async with get_session() as db:
            from sqlalchemy import asc

            result = await db.execute(
                select(Message).where(Message.chat_id == chat_id).order_by(asc(Message.id))
            )
            all_messages = list(result.scalars().all())
            chat = await self._get_chat(db, chat_id)
        can_cut = chat is None or not chat.self_managed_context

        from mai_gram.core.replay import replay_imported_messages

        async def _replay_task() -> None:
            try:
                await replay_imported_messages(
                    self._messenger, tg_chat_id, all_messages, can_cut=can_cut
                )
            except (RuntimeError, OSError, asyncio.TimeoutError):
                logger.exception("Replay task failed for chat %s", chat_id)
                await self._send(
                    tg_chat_id,
                    "⚠️ Replay was interrupted. "
                    "Your messages are saved in the database. "
                    "Send a message to continue chatting.",
                )
            finally:
                self._replay_tasks.pop(tg_chat_id, None)

        task = asyncio.create_task(_replay_task())
        self._replay_tasks[tg_chat_id] = task

    async def _send(self, chat_id: str, text: str) -> None:
        await self._messenger.send_message(OutgoingMessage(text=text, chat_id=chat_id))

    @staticmethod
    async def _get_chat(session: AsyncSession, chat_id: str) -> Chat | None:
        result = await session.execute(select(Chat).where(Chat.id == chat_id))
        return result.scalar_one_or_none()

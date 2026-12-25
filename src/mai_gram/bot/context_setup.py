"""Offer a self-managed context while a chat is being created."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from mai_gram.context.sandbox import sandbox_problem
from mai_gram.messenger.base import OutgoingMessage

if TYPE_CHECKING:
    from mai_gram.bot.setup_workflow import SetupSession
    from mai_gram.config import BotConfig
    from mai_gram.messenger.base import Messenger

logger = logging.getLogger(__name__)

_QUESTION = (
    "Who manages the model's context?\n\n"
    "Bot: the model always gets the recent history.\n"
    "Model: the model keeps the history in its own file and can shorten, reorganize or delete "
    "parts of it with a sandboxed shell. Works best with strong models. "
    "Your full chat history stays searchable either way."
)
UNAVAILABLE_NOTICE = "Context: managed by the bot (self-managed context is unavailable here)\n"


async def available_mode(bot_config: BotConfig | None) -> str:
    """Return the bot's mode, or ``unavailable`` when it needs a sandbox that is missing."""
    mode = getattr(bot_config, "self_managed_context", "off")
    if mode not in ("ask", "on"):
        return "off"
    problem = await sandbox_problem()
    if problem is None:
        return str(mode)
    logger.warning("Self-managed context is configured but unavailable: %s", problem)
    return "unavailable"


async def enabled_by_default(bot_config: BotConfig | None) -> bool:
    """Whether chats created without the setup questions get a self-managed context."""
    return await available_mode(bot_config) == "on"


async def ask_if_needed(
    messenger: Messenger, session: SetupSession, bot_config: BotConfig | None
) -> bool:
    """Settle the choice for *session*; return ``True`` if the user has to answer first."""
    if session.context_mode is not None:
        return False
    session.context_mode = await available_mode(bot_config)
    if session.context_mode != "ask":
        return False

    from mai_gram.bot.setup_workflow import SetupState

    session.state = SetupState.CHOOSING_CONTEXT
    buttons = [[("Bot [default]", "context:off")], [("Model", "context:on")]]
    await messenger.send_message(
        OutgoingMessage(
            text=_QUESTION,
            chat_id=session.chat_id,
            keyboard=messenger.build_inline_keyboard(buttons),
        )
    )
    return True

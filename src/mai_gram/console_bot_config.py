"""Pick the bots.toml entry a console session runs with."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from mai_gram.config import BotConfig

if TYPE_CHECKING:
    from mai_gram.config import Settings


def resolve_cli_bot_config(
    settings: Settings, user_id: str, *, self_managed_context: bool = False
) -> BotConfig | None:
    """Return the matching bot config with the context mode the command line asks for.

    One command cannot wait for a button, so the ``--self-managed-context`` flag answers
    the question that ``self_managed_context = "ask"`` puts to Telegram users.
    """
    bot_config = _matching_bot_config(settings, user_id)
    if self_managed_context:
        return replace(bot_config or BotConfig(token=""), self_managed_context="on")
    if bot_config is not None and bot_config.self_managed_context == "ask":
        return replace(bot_config, self_managed_context="off")
    return bot_config


def _matching_bot_config(settings: Settings, user_id: str) -> BotConfig | None:
    """Find the bots.toml config whose allowed_users contains *user_id*.

    Returns ``None`` when no per-bot config matches, preserving the historical
    "no restrictions" CLI behavior. When matched, the config is what enables the
    custom-model capability (via ``custom_model_allowed_users``) for the session.
    """
    get_fn = getattr(settings, "get_bot_configs", None)
    if get_fn is None:
        return None
    try:
        configs: list[BotConfig] = list(get_fn())
    except TypeError:
        return None
    for bot_config in configs:
        users = getattr(bot_config, "allowed_users", None) or []
        if str(user_id) in {str(uid) for uid in users}:
            return bot_config
    return None

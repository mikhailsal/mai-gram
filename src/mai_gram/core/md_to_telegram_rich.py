"""Prepare assistant Markdown for Telegram's ephemeral rich previews."""

from __future__ import annotations

import re

_CODE_FENCE = re.compile(r"( {0,3})(`{3,}|~{3,})([^\r\n]*)$")
_RICH_MARKUP = re.compile(r"<(?:/?[A-Za-z]|[!?])|!\[")


def prepare_draft_markdown(markdown: str) -> str | None:
    """Close a top-level code fence in text suitable for a rich draft."""
    # Telegram can parse HTML and load media from rich Markdown. Check the text
    # regardless of fence context, since the server determines those boundaries.
    if _RICH_MARKUP.search(markdown):
        return None
    fence = ""
    normalized = markdown.replace("\r\n", "\n").replace("\r", "\n")
    for line in normalized.split("\n"):
        marker = _CODE_FENCE.fullmatch(line)
        if marker is None:
            continue
        indent, run, tail = marker.groups()
        if indent:
            # Indented fences can belong to a list. Leave their layout to Telegram.
            return normalized
        if not fence and (run[0] == "~" or "`" not in tail):
            fence = run
        elif fence and run.startswith(fence) and not tail.strip():
            fence = ""
    return f"{normalized}\n{fence}" if fence else normalized

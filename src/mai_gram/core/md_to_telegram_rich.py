"""Prepare assistant Markdown for Telegram rich delivery."""

from __future__ import annotations

import re

_CODE_FENCE = re.compile(r"( {0,3})(`{3,}|~{3,})([^\r\n]*)$")
_RICH_MARKUP = re.compile(r"<(?:/?[A-Za-z]|[!?])|!\[")


def prepare_draft_markdown(markdown: str, *, close_indented_fences: bool = False) -> str | None:
    """Validate rich Markdown and close any unfinished supported fence."""
    # Telegram can parse HTML and load media from rich Markdown. Check the text
    # regardless of fence context, since the server determines those boundaries.
    if _RICH_MARKUP.search(markdown):
        return None
    fence = ""
    opening_indent = ""
    normalized = markdown.replace("\r\n", "\n").replace("\r", "\n")
    for line in normalized.split("\n"):
        marker = _CODE_FENCE.fullmatch(line)
        if marker is None:
            continue
        indent, run, tail = marker.groups()
        if indent and not close_indented_fences:
            # Indented fences can belong to a list. Leave their layout to Telegram.
            return normalized
        if not fence and (run[0] == "~" or "`" not in tail):
            fence = run
            opening_indent = indent
        elif fence and run.startswith(fence) and not tail.strip():
            fence = ""
    return f"{normalized}\n{opening_indent}{fence}" if fence else normalized

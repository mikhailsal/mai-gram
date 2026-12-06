"""Prepare assistant Markdown for Telegram's ephemeral rich previews."""

from __future__ import annotations

import re

_CODE_FENCE = re.compile(r"( {0,3})(`{3,}|~{3,})([^\r\n]*)$")
_INLINE_CODE = re.compile(r"(?<![\\`])(`+)(?!`).*?(?<!`)\1(?!`)")


def _escape_rich_markup(text: str) -> str:
    return text.replace("<", "&lt;").replace("![", "&#33;[")


def _escape_non_code(line: str) -> str:
    parts = []
    cursor = 0
    for match in _INLINE_CODE.finditer(line):
        parts.append(_escape_rich_markup(line[cursor : match.start()]))
        parts.append(match.group())
        cursor = match.end()
    parts.append(_escape_rich_markup(line[cursor:]))
    return "".join(parts)


def prepare_draft_markdown(markdown: str) -> str:
    """Close an active code fence and render raw HTML and media syntax as text."""
    fence = ""
    fence_indent = ""
    lines: list[str] = []
    for line in markdown.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if fence and fence_indent and line.strip() and not line.startswith(fence_indent):
            fence = ""
        marker = _CODE_FENCE.fullmatch(line)
        if marker is not None:
            indent, run, tail = marker.groups()
            if not fence and (run[0] == "~" or "`" not in tail):
                fence = run
                fence_indent = indent
                lines.append(line)
                continue
            if fence and run.startswith(fence) and not tail.strip():
                fence = ""
                lines.append(line)
                continue
        lines.append(line if fence else _escape_non_code(line))
    if fence:
        lines.append(fence_indent + fence)
    return "\n".join(lines)

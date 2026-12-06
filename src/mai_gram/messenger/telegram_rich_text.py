"""Convert Telegram's structured inbound content into readable conversation text."""

from __future__ import annotations

import re
from collections.abc import Mapping
from html import escape
from textwrap import indent
from typing import TYPE_CHECKING

from telegram import TelegramObject
from telegram.ext.filters import MessageFilter

if TYPE_CHECKING:
    from telegram import Message, TextQuote


class RichMessageFilter(MessageFilter):
    """Match rich messages even when Telegram supplies no text or caption."""

    def filter(self, message: Message) -> bool:
        return get_rich_message(message) is not None


def render_rich_message(message: Message) -> str | None:
    """Render supported blocks in order, returning None for ordinary messages."""
    rich_message = get_rich_message(message)
    if rich_message is None:
        return None
    return _render_blocks(_fields(rich_message).get("blocks"))


def extract_selected_quote(message: Message) -> str:
    """Read the rich selection or its plain-text representation."""
    quote: TextQuote | None = getattr(message, "quote", None)
    if quote is None:
        return ""
    rich_texts = getattr(quote, "rich_texts", None) or quote.api_kwargs.get("rich_texts")
    # The outer array separates quoted blocks or cells. Nested arrays join inline runs.
    rich_text = "\n".join(_inline_text(part) for part in _items(rich_texts))
    return rich_text if rich_text.strip() else quote.text


def get_rich_message(message: object) -> object:
    """Read rich content from both typed and older Telegram SDKs."""
    # PTB keeps Bot API fields it does not yet model in api_kwargs.
    return getattr(message, "rich_message", None) or _fields(
        getattr(message, "api_kwargs", None)
    ).get("rich_message")


def _fields(value: object) -> Mapping[str, object]:
    if isinstance(value, TelegramObject):
        return value.to_dict()
    return value if isinstance(value, Mapping) else {}


def _items(value: object) -> list[object] | tuple[object, ...]:
    return value if isinstance(value, (list, tuple)) else ()


def _inline_text(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return "".join(_inline_text(part) for part in value)
    fields = _fields(value)
    if not fields:
        return ""
    return _inline_text(
        fields.get("text") or fields.get("alternative_text") or fields.get("expression")
    )


def _render_blocks(value: object) -> str:
    return "\n\n".join(filter(None, (_render_block(_fields(item)) for item in _items(value))))


def _render_block(block: Mapping[str, object]) -> str:
    match block.get("type"):
        case "paragraph":
            return _inline_text(block.get("text")).strip()
        case "heading":
            title = _inline_text(block.get("text")).strip()
            size = block.get("size")
            level = size if isinstance(size, int) and 1 <= size <= 6 else 1
            return f"{'#' * level} {title}" if title else ""
        case "pre":
            return _render_code(block)
        case "list":
            return _render_list(block.get("items"))
        case "table":
            return _render_table(block)
        case _:
            return ""


def _render_code(block: Mapping[str, object]) -> str:
    code = _inline_text(block.get("text"))
    if not code.strip():
        return ""
    language = block.get("language")
    info = language if isinstance(language, str) and re.fullmatch(r"[\w.+#-]+", language) else ""
    fence_length = max((len(run) + 1 for run in re.findall(r"`+", code)), default=3)
    fence = "`" * max(3, fence_length)
    return f"{fence}{info}\n{code}\n{fence}"


def _render_list(value: object) -> str:
    entries: list[str] = []
    for item in _items(value):
        fields = _fields(item)
        content = _render_blocks(fields.get("blocks"))
        has_checkbox = fields.get("has_checkbox") is True
        if not content and not has_checkbox:
            continue
        label = fields.get("label")
        marker = label.strip() if isinstance(label, str) and label.strip() else "-"
        if has_checkbox:
            marker += " [x]" if fields.get("is_checked") is True else " [ ]"
        if content:
            first, newline, rest = content.partition("\n")
            content = f" {first}{newline}{indent(rest, ' ' * (len(marker) + 1))}"
        entries.append(f"{marker}{content}")
    return "\n".join(entries)


def _render_table(block: Mapping[str, object]) -> str:
    cell_rows = [
        [_fields(item) for item in row]
        for row in _items(block.get("cells"))
        if isinstance(row, (list, tuple))
    ]
    # HTML span attributes preserve cell placement in merged tables.
    with_spans = any(_span_attributes(cell) for row in cell_rows for cell in row)
    rows: list[str] = []
    spanned_until: dict[int, int] = {}
    has_text = False
    for row_index, row in enumerate(cell_rows):
        cells = [_inline_text(cell.get("text")) for cell in row]
        has_text = has_text or any(cell.strip() for cell in cells)
        if with_spans:
            rows.append(_html_row(row, cells, row_index, spanned_until))
        elif cells:
            rows.append("| " + " | ".join(_table_cell(cell) for cell in cells) + " |")
    caption = _inline_text(block.get("caption")).strip()
    if not has_text:
        return caption
    table = "\n".join(rows)
    if with_spans:
        table = f"<table>\n{table}\n</table>"
    return "\n".join(filter(None, (caption, table)))


def _html_row(
    row: list[Mapping[str, object]],
    texts: list[str],
    row_index: int,
    spanned_until: dict[int, int],
) -> str:
    cells: list[str] = []
    column = 0
    for cell, text in zip(row, texts, strict=True):
        width = _cell_span(cell, "colspan")
        if "text" in cell:
            while spanned_until.get(column, 0) > row_index:
                column += 1
            cells.append(_html_cell(cell, text))
            height = _cell_span(cell, "rowspan")
            if height > 1:
                for offset in range(column, column + width):
                    spanned_until[offset] = row_index + height
        else:
            # Telegram keeps invisible positions in each row. HTML already reserves
            # the columns covered by a preceding rowspan.
            cells.extend(
                "<td></td>"
                for offset in range(column, column + width)
                if spanned_until.get(offset, 0) <= row_index
            )
        column += width
    return f"<tr>{''.join(cells)}</tr>"


def _span_attributes(cell: Mapping[str, object]) -> str:
    return "".join(
        f' {key}="{value}"'
        for key in ("rowspan", "colspan")
        if (value := _cell_span(cell, key)) > 1
    )


def _cell_span(cell: Mapping[str, object], key: str) -> int:
    value = cell.get(key)
    return value if isinstance(value, int) and value > 1 else 1


def _html_cell(cell: Mapping[str, object], text: str) -> str:
    tag = "th" if cell.get("is_header") else "td"
    content = "<br>".join(escape(text, quote=False).strip().splitlines())
    return f"<{tag}{_span_attributes(cell)}>{content}</{tag}>"


def _table_cell(text: str) -> str:
    # Keep line breaks and literal pipes inside the cell rather than splitting rows or columns.
    return " <br> ".join(text.strip().replace("\\", "\\\\").replace("|", "\\|").splitlines())

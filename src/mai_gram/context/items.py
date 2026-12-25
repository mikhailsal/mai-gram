"""Transcript items: messages in the provider's own Chat Completions format."""

from __future__ import annotations

import base64
import json
from typing import TYPE_CHECKING, Any

from mai_gram.llm.openrouter_support import serialize_message
from mai_gram.llm.provider import ChatMessage, MessageRole

if TYPE_CHECKING:
    from collections.abc import Callable

    from mai_gram.context.files import Item

HARNESS_PREFIX = "[harness]"
NO_RESULT = (
    f"{HARNESS_PREFIX} this tool call has no result: the agent process stopped before it returned"
)
# An image is hundreds of KB of base64 but about 1500 tokens, or 6000 characters of text.
_IMAGE_WEIGHT = 6000
_IMAGE_SIGNATURES = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
)


def item_from_message(message: ChatMessage) -> Item:
    return serialize_message(message)


def message_from_item(item: Item) -> ChatMessage:
    """Wrap an item so that the provider sends it exactly as the transcript has it."""
    try:
        role = MessageRole(item.get("role"))
    except ValueError:
        role = MessageRole.USER
    call_id = item.get("tool_call_id")
    return ChatMessage(
        role=role,
        content=item_text(item),
        tool_call_id=call_id if isinstance(call_id, str) else None,
        raw=item,
    )


def harness_item(text: str) -> Item:
    return {"role": "user", "content": text}


def item_text(item: Item) -> str:
    content = item.get("content")
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts = [part.get("text") for part in content if isinstance(part, dict)]
    return "\n".join(part for part in parts if isinstance(part, str))


def is_image_part(part: Any) -> bool:
    return isinstance(part, dict) and part.get("type") == "image_url"


def is_image_message(item: Item) -> bool:
    """Whether the item is a user message that shows images, with or without a label."""
    content = item.get("content")
    if item.get("role") != "user" or not isinstance(content, list):
        return False
    return any(map(is_image_part, content)) and all(
        is_image_part(part) or (isinstance(part, dict) and part.get("type") == "text")
        for part in content
    )


def weight(items: list[Item]) -> int:
    """Size of the items in characters, with every image counted at a flat rate."""
    images = 0

    def strip(value: Any) -> Any:
        nonlocal images
        if is_image_part(value):
            images += 1
            return None
        if isinstance(value, dict):
            return {key: strip(item) for key, item in value.items()}
        if isinstance(value, list):
            return [strip(item) for item in value]
        return value

    text = len(json.dumps(strip(items), ensure_ascii=False))
    return text + images * _IMAGE_WEIGHT


def without_images(items: list[Item], reason: str) -> list[Item]:
    """Replace every image with its path and the reason why it is not shown."""

    def replace(part: Any) -> Any:
        if not is_image_part(part):
            return part
        image = part.get("image_url")
        reference = image.get("url") if isinstance(image, dict) else image
        path = reference if isinstance(reference, str) and len(reference) < 300 else "(inline)"
        # The prefix must not come first: it would hide that a person sent this message.
        return _text_part(f"Image {path} {HARNESS_PREFIX} removed, the API refused it: {reason}")

    return [
        {**item, "content": [replace(part) for part in item["content"]]}
        if isinstance(item.get("content"), list)
        else item
        for item in items
    ]


def _tool_call_ids(item: Item) -> list[str]:
    calls = item.get("tool_calls")
    if not isinstance(calls, list):
        return []
    return [str(call["id"]) for call in calls if isinstance(call, dict) and "id" in call]


def repair_tool_pairs(items: list[Item]) -> list[Item]:
    """Answer tool calls that never returned and drop results whose call is gone."""
    repaired: list[Item] = []
    pending: list[str] = []

    def close_pending() -> None:
        repaired.extend(
            {"role": "tool", "tool_call_id": call_id, "content": NO_RESULT} for call_id in pending
        )
        pending.clear()

    for item in items:
        if item.get("role") == "tool":
            call_id = str(item.get("tool_call_id"))
            if call_id in pending:
                pending.remove(call_id)
                repaired.append(item)
            continue
        close_pending()
        repaired.append(item)
        pending.extend(_tool_call_ids(item))
    close_pending()
    return repaired


def question_index(items: list[Item], question: str) -> int:
    """Index of the message the model is answering; what precedes it may be dropped.

    An image the model added is a user message too, so the text of the question decides. If
    the model removed or rewrote the question, the newest other user message stands in.
    """
    written = [
        (index, item_text(item)) for index, item in enumerate(items) if item.get("role") == "user"
    ]
    written = [(index, text) for index, text in written if not text.startswith(HARNESS_PREFIX)]
    asked = [index for index, text in written if question and text.startswith(question)]
    if asked:
        return asked[-1]
    return written[-1][0] if written else max(len(items) - 1, 0)


def outgoing_items(items: list[Item], load_image: Callable[[str], bytes]) -> list[Item]:
    """Prepare items for a request: load images from disk, skip empty assistant messages."""
    outgoing: list[Item] = []
    for item in items:
        content = item.get("content")
        if item.get("role") == "assistant" and not content:
            if not item.get("tool_calls"):
                continue
            outgoing.append({**item, "content": ""})
        elif isinstance(content, list):
            parts = [_outgoing_part(part, load_image) for part in content]
            outgoing.append({**item, "content": parts})
        else:
            outgoing.append(item)
    return outgoing


def _outgoing_part(part: Any, load_image: Callable[[str], bytes]) -> Any:
    if isinstance(part, dict) and part.get("type") == "text":
        return part
    if not is_image_part(part):
        kind = part.get("type") if isinstance(part, dict) else type(part).__name__
        return _text_part(f"{HARNESS_PREFIX} part not sent: unsupported type {kind!r}")
    image = part.get("image_url")
    reference = image.get("url") if isinstance(image, dict) else image
    if isinstance(reference, str) and reference.startswith("data:image/"):
        return part
    try:
        url = _data_uri(reference, load_image)
    except (OSError, ValueError) as exc:
        reason = exc.strerror if isinstance(exc, OSError) and exc.strerror else exc
        return _text_part(f"{HARNESS_PREFIX} image not sent: {reason}")
    extra = image if isinstance(image, dict) else {}
    return {**part, "image_url": {**extra, "url": url}}


def _data_uri(reference: Any, load_image: Callable[[str], bytes]) -> str:
    # A remote URL would let edited text send chat content to any host through the provider.
    if not isinstance(reference, str) or "://" in reference.removeprefix("file://"):
        raise ValueError("only a local file path works here")
    data = load_image(reference)
    mime = next((mime for magic, mime in _IMAGE_SIGNATURES if data.startswith(magic)), None)
    if mime is None and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        mime = "image/webp"
    if mime is None:
        raise ValueError("not a PNG, JPEG, GIF or WebP file")
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def _text_part(text: str) -> Item:
    return {"type": "text", "text": text}

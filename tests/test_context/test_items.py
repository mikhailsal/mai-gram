"""Transcript items as they go into a request."""

from __future__ import annotations

from typing import Any

from mai_gram.context.items import (
    NO_RESULT,
    message_from_item,
    outgoing_items,
    question_index,
    repair_tool_pairs,
    weight,
)
from mai_gram.llm.openrouter_support import serialize_message


def _call(call_id: str) -> dict[str, Any]:
    return {"role": "assistant", "content": "", "tool_calls": [{"id": call_id}]}


def _result(call_id: str) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call_id, "content": "ok"}


def _user(content: Any) -> dict[str, Any]:
    return {"role": "user", "content": content}


def test_item_is_sent_exactly_as_the_transcript_has_it() -> None:
    item = {"role": "developer", "content": "x", "vendor_field": [1]}
    assert serialize_message(message_from_item(item)) == item


def test_tool_pairs_are_repaired() -> None:
    items = [_result("lost"), _call("a"), _call("b"), _result("b"), _user("hi"), _result("b")]
    assert repair_tool_pairs(items) == [
        _call("a"),
        {"role": "tool", "tool_call_id": "a", "content": NO_RESULT},
        _call("b"),
        _result("b"),
        _user("hi"),
    ]


def test_images_are_expanded_and_anything_else_is_explained() -> None:
    files = {"/images/p": b"\x89PNG\r\n\x1a\n", "/images/w": b"RIFF1234WEBP", "/images/t": b"txt"}

    def load(reference: str) -> bytes:
        if reference not in files:
            raise FileNotFoundError(2, "No such file or directory")
        return files[reference]

    def image(url: Any) -> dict[str, Any]:
        return {"type": "image_url", "image_url": {"url": url}}

    parts = [
        {"type": "text", "text": "look"},
        image("/images/p"),
        {"type": "image_url", "image_url": "/images/w"},
        image("data:image/png;base64,AA=="),
        image("/images/t"),
        image("/images/none"),
        image("https://example.com/?q=secret"),
        image(None),
        {"type": "file", "file": {}},
        "text",
    ]
    (sent,) = outgoing_items([_user(parts)], load)
    urls = [part["image_url"]["url"] for part in sent["content"] if part["type"] == "image_url"]
    notes = [part["text"] for part in sent["content"] if part["type"] == "text"]

    assert urls == [
        "data:image/png;base64,iVBORw0KGgo=",
        "data:image/webp;base64,UklGRjEyMzRXRUJQ",
        "data:image/png;base64,AA==",
    ]
    assert notes == [
        "look",
        "[harness] image not sent: not a PNG, JPEG, GIF or WebP file",
        "[harness] image not sent: No such file or directory",
        "[harness] image not sent: only a local file path works here",
        "[harness] image not sent: only a local file path works here",
        "[harness] part not sent: unsupported type 'file'",
        "[harness] part not sent: unsupported type 'str'",
    ]


def test_empty_assistant_messages_are_not_sent() -> None:
    empty = {"role": "assistant", "content": ""}
    call = {"role": "assistant", "content": None, "tool_calls": [{"id": "a"}]}
    assert outgoing_items([empty, call], lambda _: b"") == [{**call, "content": ""}]


def test_an_image_weighs_the_same_whatever_its_size() -> None:
    def shown(url: str) -> list[dict[str, Any]]:
        return [_user([{"type": "image_url", "image_url": {"url": url}}])]

    assert weight(shown("a")) == weight(shown("a" * 100_000)) > 6000


def test_harness_lines_do_not_count_as_the_user() -> None:
    items = [_user("old"), _user("current"), _call("a"), _result("a"), _user("[harness] turn 1")]
    assert question_index(items, "") == 1
    assert question_index([_call("a"), _result("a")], "") == 1
    assert question_index([], "") == 0

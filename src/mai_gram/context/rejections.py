"""Why the API refused a request: the context is too long, or something in it is wrong."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from mai_gram.llm.provider import (
    LLMContextLengthError,
    LLMModelNotFoundError,
    LLMProviderError,
)

if TYPE_CHECKING:
    from mai_gram.llm.provider import LLMError

# "Too long" alone is not enough: the API says it about a single field as well.
_OVERFLOW = re.compile(
    r"context.(?:length|window|size)|maximum context|too many (?:\w+ )?tokens|token limit"
    r"|(?:prompt|input|request|conversation) (?:is )?too (?:long|large)"
    r"|\btokens?\b.{0,60}\bexceed|\bexceed.{0,60}\btokens?\b"
)
# The provider class puts this before every 400 that mentions the word "context".
_CONTEXT_PREFIX = "context length exceeded: "


def names_overflow(error: LLMError) -> bool:
    """Whether the API said clearly that the context is too long."""
    text = str(error).lower().removeprefix(_CONTEXT_PREFIX)
    if isinstance(error, LLMContextLengthError):
        return bool(_OVERFLOW.search(text))
    if not isinstance(error, LLMProviderError):
        return False
    # Without a status, the error came inside the stream.
    return error.status_code == 413 or (
        error.status_code in (400, None) and bool(_OVERFLOW.search(text))
    )


def is_overflow(error: LLMError) -> bool:
    return isinstance(error, LLMContextLengthError) or names_overflow(error)


def rejects_items(error: LLMError) -> bool:
    """Whether the API refused the request because of what the messages contain."""
    text = str(error).lower()
    if isinstance(error, LLMModelNotFoundError):
        # OpenRouter's answer when the model does not take images.
        return "image" in text
    if not isinstance(error, LLMProviderError):
        return False
    if error.status_code in (400, 413, 415, 422):
        return True
    # A gateway can accept the request and reject its content inside the stream.
    markers = ("tool_call", "tool call", "tool_use", "tool_result", "image")
    return error.status_code is None and any(marker in text for marker in markers)

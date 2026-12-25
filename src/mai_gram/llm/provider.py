"""Abstract LLM provider interface.

Defines the contract that all LLM backends (OpenRouter, local models, etc.)
must implement.  Also houses shared data classes for messages, responses,
and token-usage accounting.
"""

from __future__ import annotations

import enum
from abc import ABC, abstractmethod
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

# ---------------------------------------------------------------------------
# Message primitives
# ---------------------------------------------------------------------------


class MessageRole(str, enum.Enum):
    """Roles that a chat message can have."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """Tool/function definition exposed to the model."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A single tool call emitted by the model."""

    id: str
    name: str
    arguments: str


@dataclass(frozen=True, slots=True)
class ChatMessage:
    """A single message in a conversation.

    When ``image_urls`` is provided alongside text content, the message
    is serialized as a multimodal content array for vision-capable models.
    Each URL may be an ``https://`` link or a ``data:image/...;base64,...``
    data-URI.

    ``raw`` holds the message in the provider's own format. When it is set, it is
    sent as it is, and the other fields only describe it.
    """

    role: MessageRole
    content: str
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None
    reasoning: str | None = None
    image_urls: list[str] | None = None
    raw: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Token usage & response
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Token accounting for a single LLM call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0


@dataclass(slots=True)
class LLMResponse:
    """Complete (non-streaming) response from an LLM."""

    content: str
    model: str
    usage: TokenUsage = field(default_factory=TokenUsage)
    finish_reason: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning: str | None = None


@dataclass(frozen=True, slots=True)
class StreamChunk:
    """A single token/chunk emitted during streaming."""

    content: str
    finish_reason: str | None = None
    reasoning: str | None = None
    tool_calls_delta: list[dict[str, Any]] | None = None
    turn_complete: bool = False
    usage: TokenUsage | None = None
    cost: float | None = None
    is_byok: bool = False


# ---------------------------------------------------------------------------
# Provider errors
# ---------------------------------------------------------------------------


class LLMError(Exception):
    """Base exception for all LLM provider errors."""


class LLMAuthenticationError(LLMError):
    """Raised when the API key is invalid or missing."""


class LLMRateLimitError(LLMError):
    """Raised when the provider returns a rate-limit response."""

    def __init__(self, message: str = "Rate limit exceeded", retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class LLMModelNotFoundError(LLMError):
    """Raised when the requested model identifier is unknown."""


class LLMContextLengthError(LLMError):
    """Raised when the prompt exceeds the model's context window."""


class LLMProviderError(LLMError):
    """Raised for generic / unexpected provider-side errors."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


# ---------------------------------------------------------------------------
# Abstract provider
# ---------------------------------------------------------------------------


@asynccontextmanager
async def closing_stream(
    stream: AsyncIterator[StreamChunk],
) -> AsyncIterator[AsyncIterator[StreamChunk]]:
    """Close a stream that is suspended at a yield when its consumer exits early."""
    close: Callable[[], Awaitable[None]] | None = getattr(stream, "aclose", None)
    try:
        yield stream
    finally:
        if close is not None:
            await close()


class LLMProvider(ABC):
    """Abstract interface that every LLM backend must implement.

    Subclasses only need to override the three abstract methods below.
    """

    @abstractmethod
    async def generate(
        self,
        messages: list[ChatMessage],
        *,
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        tools: list[ToolDefinition] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Send a chat-completion request and return the full response.

        Parameters
        ----------
        messages:
            The conversation history (system + user + assistant turns).
        model:
            Override the default model for this call.
        temperature:
            Sampling temperature (0.0 = deterministic, 2.0 = very random).
        max_tokens:
            Maximum number of tokens to generate.  ``None`` lets the
            provider decide.
        tools:
            Optional list of tool definitions the model may call.
            When provided, the model can emit ``tool_calls`` in the
            response instead of (or alongside) text content.
        tool_choice:
            Controls how the model selects tools.  Common values:
            ``"auto"`` (model decides), ``"none"`` (no tools),
            ``"required"`` (must call a tool), or a dict specifying
            a particular function
            (``{"type": "function", "function": {"name": "..."}}``)
        extra_params:
            Optional dict of additional parameters to merge into the
            request body (e.g. provider, reasoning, or any other
            provider-specific options).
        """

    @abstractmethod
    async def generate_stream(
        self,
        messages: list[ChatMessage],
        *,
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        tools: list[ToolDefinition] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """Stream a chat-completion response token-by-token.

        Yields ``StreamChunk`` objects.  The final chunk will carry a
        non-``None`` ``finish_reason``.

        Parameters
        ----------
        messages:
            The conversation history (system + user + assistant turns).
        model:
            Override the default model for this call.
        temperature:
            Sampling temperature (0.0 = deterministic, 2.0 = very random).
        max_tokens:
            Maximum number of tokens to generate.  ``None`` lets the
            provider decide.
        tools:
            Optional list of tool definitions the model may call.
        tool_choice:
            Controls how the model selects tools (``"auto"``,
            ``"none"``, ``"required"``, or a function-specific dict).
        """
        # The yield below is only so that type-checkers see this as an
        # async generator; subclasses will provide the real implementation.
        yield  # type: ignore[misc]  # pragma: no cover

    @abstractmethod
    async def count_tokens(self, messages: list[ChatMessage], *, model: str | None = None) -> int:
        """Return an *approximate* token count for the given messages.

        This is used by the memory/prompt builder to stay within the
        context window.  Exact counts are model-specific; a reasonable
        heuristic (e.g. ``len(text) // 4``) is acceptable.
        """

    @abstractmethod
    async def close(self) -> None:
        """Release any resources held by the provider (HTTP clients, etc.)."""

"""The agent loop for chats whose model manages its own context."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mai_gram.llm.provider import ChatMessage, LLMError, StreamChunk, closing_stream
from mai_gram.mcp_servers.bridge_support import (
    ToolLoopConfig,
    UsageAccumulator,
    build_tool_definitions,
    create_stream_iteration_state,
    process_stream_tool_turn,
    stream_iteration,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from mai_gram.context.session import ContextSession
    from mai_gram.llm.provider import LLMProvider, ToolDefinition
    from mai_gram.mcp_servers.bridge_support import _StreamIterationState
    from mai_gram.mcp_servers.manager import MCPManager


async def run_with_context_session(
    llm: LLMProvider,
    manager: MCPManager,
    session: ContextSession,
    *,
    model: str | None = None,
    max_iterations: int = 5,
    extra_params: dict[str, Any] | None = None,
    on_tool_result: Callable[..., Awaitable[None] | None] | None = None,
    on_assistant_tool_call: Callable[..., Awaitable[None] | None] | None = None,
) -> AsyncIterator[StreamChunk]:
    """Stream LLM -> tools -> LLM turns, taking up transcript edits after each of them."""
    tools = build_tool_definitions(await manager.list_all_tools())
    config = ToolLoopConfig(model, 0.7, None, None, extra_params)
    usage_totals = UsageAccumulator()

    for iteration in range(max_iterations + 1):
        last = iteration == max_iterations
        state = create_stream_iteration_state()
        async with closing_stream(
            _stream_request(llm, session, [] if last else tools, config, state)
        ) as stream:
            async for chunk in stream:
                yield chunk
        usage_totals.add(state.usage, state.cost, state.is_byok)
        session.accept(state.usage, state.cost)
        if last:
            yield usage_totals.final_chunk("max_tool_iterations")
            return

        turn: list[ChatMessage] = []
        should_continue, final_or_marker = await process_stream_tool_turn(
            turn,
            state,
            manager,
            usage_totals,
            on_tool_result=on_tool_result,
            on_intermediate_content=None,
            on_assistant_tool_call=on_assistant_tool_call,
        )
        if should_continue:
            session.complete_tool_turn(turn)
        yield final_or_marker
        if not should_continue:
            return


async def _stream_request(
    llm: LLMProvider,
    session: ContextSession,
    tools: list[ToolDefinition],
    config: ToolLoopConfig,
    state: _StreamIterationState,
) -> AsyncIterator[StreamChunk]:
    """Send the transcript, repeating the request when the session can fix a rejection."""
    while True:
        try:
            async with closing_stream(
                stream_iteration(llm, session.request_messages(), tools, config, state)
            ) as stream:
                async for chunk in stream:
                    yield chunk
            return
        except LLMError as exc:
            if _has_started(state) or not session.recover(exc):
                raise
        finally:
            # Even if an outage or the user cuts the answer short, the API took the transcript.
            if _has_started(state):
                session.accept_items()


def _has_started(state: _StreamIterationState) -> bool:
    return bool(state.content_parts or state.reasoning_parts or state.tool_call_deltas)

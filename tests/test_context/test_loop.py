"""The agent loop of a self-managed context."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from mai_gram.context.files import ContextPaths, dump_items, parse_items
from mai_gram.context.loop import run_with_context_session
from mai_gram.context.session import ContextSession, HistoryRow
from mai_gram.llm.provider import LLMProviderError, StreamChunk, TokenUsage
from mai_gram.mcp_servers.manager import MCPManager
from mai_gram.mcp_servers.messages_server import MCPToolSpec

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from pathlib import Path

    from mai_gram.llm.provider import ChatMessage


class _Tool:
    def __init__(self, action: Callable[[], None]) -> None:
        self._action = action

    async def list_tools(self) -> list[MCPToolSpec]:
        return [MCPToolSpec(name="bash", description="", input_schema={"type": "object"})]

    async def call_tool(self, _name: str, _arguments: dict[str, Any]) -> str:
        self._action()
        return "ok"


class _Provider:
    def __init__(self, *turns: list[StreamChunk | Exception]) -> None:
        self.turns = list(turns)
        self.requests: list[list[str]] = []
        self.tools: list[bool] = []

    async def generate_stream(
        self, messages: list[ChatMessage], *, tools: Any = None, **_: Any
    ) -> AsyncIterator[StreamChunk]:
        self.requests.append([message.content for message in messages])
        self.tools.append(bool(tools))
        for chunk in self.turns.pop(0):
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk


def _call(call_id: str = "c1") -> list[StreamChunk | Exception]:
    delta = {"index": 0, "id": call_id, "function": {"name": "bash", "arguments": "{}"}}
    return [
        StreamChunk(content="", tool_calls_delta=[delta]),
        StreamChunk(content="", finish_reason="tool_calls", usage=TokenUsage(10, 1, 11), cost=0.1),
    ]


def _say(text: str) -> list[StreamChunk | Exception]:
    return [StreamChunk(content=text, finish_reason="stop", usage=TokenUsage(20, 2, 22), cost=0.2)]


@pytest.fixture
def session(tmp_path: Path) -> ContextSession:
    result = ContextSession(ContextPaths(tmp_path / "test-chat"), system_prompt="system")
    result.begin([HistoryRow("u1", {"role": "user", "content": "question"})])
    return result


async def _run(
    provider: _Provider, session: ContextSession, action: Callable[[], None], **options: Any
) -> str:
    manager = MCPManager()
    manager.register_server("context", _Tool(action))
    stream = run_with_context_session(provider, manager, session, **options)  # type: ignore[arg-type]
    return "".join([chunk.content async for chunk in stream])


async def test_next_request_carries_the_edited_transcript(session: ContextSession) -> None:
    def edit() -> None:
        session.paths.transcript.write_bytes(dump_items([{"role": "user", "content": "short"}]))

    provider = _Provider(_call(), _say("answer"))
    assert await _run(provider, session, edit) == "answer"

    first, second = provider.requests
    assert first == ["system", "question"]
    assert second[:4] == ["system", "short", "", "ok"]
    assert session.state.turn == 2
    assert session.state.cost_usd == pytest.approx(0.3)


async def test_rejected_edit_is_undone_and_the_request_repeated(session: ContextSession) -> None:
    def edit() -> None:
        session.paths.transcript.write_bytes(dump_items([{"role": "tool", "content": "orphan"}]))

    rejection = LLMProviderError("unexpected role", status_code=400)
    provider = _Provider(_call(), [rejection], _say("answer"))
    assert await _run(provider, session, edit) == "answer"
    assert provider.requests[2][:2] == ["system", "question"]
    assert "unexpected role" in provider.requests[2][-1]


async def test_failure_after_visible_text_is_not_repeated(session: ContextSession) -> None:
    error = LLMProviderError("bad", status_code=400)
    provider = _Provider([StreamChunk(content="part"), error])
    with pytest.raises(LLMProviderError):
        await _run(provider, session, lambda: None)
    assert len(provider.requests) == 1


async def test_last_request_has_no_tools(session: ContextSession) -> None:
    provider = _Provider(_call("a"), _call("b"), _say("enough"))
    assert await _run(provider, session, lambda: None, max_iterations=2) == "enough"
    assert provider.tools == [True, True, False]
    saved = parse_items(session.paths.read_transcript())
    assert [item["role"] for item in saved].count("tool") == 2


@pytest.mark.parametrize("stopped", [False, True])
async def test_edit_counts_as_accepted_once_the_answer_starts(
    session: ContextSession, stopped: bool
) -> None:
    def edit() -> None:
        session.paths.transcript.write_bytes(dump_items([{"role": "user", "content": "short"}]))

    manager = MCPManager()
    manager.register_server("context", _Tool(edit))
    outage = LLMProviderError("connection lost")
    provider = _Provider(_call(), [StreamChunk(content="part"), outage])
    stream = run_with_context_session(provider, manager, session)  # type: ignore[arg-type]
    if stopped:
        while (await anext(stream)).content != "part":
            pass
        await stream.aclose()  # type: ignore[attr-defined]
    else:
        with pytest.raises(LLMProviderError):
            [chunk async for chunk in stream]

    following = ContextSession(session.paths, system_prompt="system")
    following.begin([HistoryRow("u1", {"role": "user", "content": "question"})])
    assert following.items[0]["content"] == "short"
    following.recover(LLMProviderError("bad", status_code=400))
    assert following.items[0]["content"] == "short"

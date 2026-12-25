"""Random conversations: no order of edits, failures and buttons may damage a chat.

The model edits its transcript, well or badly. The API refuses broken items, some photos and
long prompts. Requests fail, answers break off, the user presses Stop, Retry or Regenerate,
and the process dies in the middle of a write. What must hold is checked in ``_Chat.check``.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import random
from typing import TYPE_CHECKING, Any, ClassVar

import pytest

from mai_gram.context.files import ContextPaths, dump_items, parse_items
from mai_gram.context.items import is_answer, item_from_message, question_text
from mai_gram.context.loop import run_with_context_session
from mai_gram.context.session import ContextSession, HistoryRow
from mai_gram.llm.provider import (
    ChatMessage,
    LLMProviderError,
    MessageRole,
    StreamChunk,
    TokenUsage,
)
from mai_gram.mcp_servers.manager import MCPManager
from mai_gram.mcp_servers.messages_server import MCPToolSpec

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mai_gram.context.files import Item

_REFUSED = b"\xff\xd8\xff refused "
_LIMIT = 6000


class _KilledError(BaseException):
    """The process died: nothing after this point is written."""


class _OutageError(LLMProviderError):
    pass


class _Paths(ContextPaths):
    """Files that stop accepting writes when the process is killed."""

    writes_left: ClassVar[float]

    def write(self, target: Path, data: bytes) -> None:
        if _Paths.writes_left <= 0:
            raise _KilledError
        _Paths.writes_left -= 1
        super().write(target, data)


class _Chat:
    """A chat, its stored history, the API it talks to and the model's ``bash`` tool."""

    def __init__(self, root: Path, seed: int) -> None:
        self.rng = random.Random(seed)  # noqa: S311
        self.paths = _Paths(root)
        self.limit = self.rng.choice([_LIMIT, 10**9])
        self.calm = False
        self.stored: list[HistoryRow] = []
        self.rows = self.stored
        self.done: tuple[str, ...] = ()
        self.names = 0
        # The rows each edit replaced, and the edit and photos accepted at each row.
        self.edits: dict[int, tuple[str, ...]] = {0: ()}
        self.accepted: dict[str, tuple[int, set[str]]] = {}
        self.unconfirmed: dict[str, tuple[int, set[str]]] = {}
        self.session: ContextSession

    def chance(self, share: float) -> bool:
        return not self.calm and self.rng.random() < share

    def name(self, kind: str) -> str:
        self.names += 1
        return f"{kind}{self.names}"

    def add_row(self, item: Item) -> str:
        ref = self.name("ref")
        if item["role"] != "user" and self.done[-1] in self.unconfirmed:
            # This row goes on from the context of the request, whatever that point sees later.
            self.unconfirmed[ref] = self.unconfirmed[self.done[-1]]
        self.rows.append(HistoryRow(ref, item))
        return ref

    # -- The API ----------------------------------------------------------

    async def generate_stream(
        self, messages: list[ChatMessage], *, tools: Any = None, **_: Any
    ) -> AsyncIterator[StreamChunk]:
        self.accepted |= self.unconfirmed
        self.done = tuple(row.ref for row in self.rows)
        items = [message.raw for message in messages if message.raw is not None]
        self.refuse(items)
        if self.chance(0.12):
            raise _OutageError("Server error (500): outage", status_code=500)
        self.check(items)
        calls_tool = bool(tools) and self.rng.random() < 0.5 and not self.calm
        if calls_tool:
            function = {"name": "bash", "arguments": "{}"}
            delta = {"index": 0, "id": self.name("call"), "function": function}
            yield StreamChunk(content="", tool_calls_delta=[delta])
        else:
            yield StreamChunk(content=self.name("a"))
        if self.chance(0.08):
            raise _OutageError("connection lost")
        reason = "tool_calls" if calls_tool else "stop"
        yield StreamChunk(content="", finish_reason=reason, usage=TokenUsage(9, 1, 10))

    def refuse(self, items: list[Item]) -> None:
        if any(question_text(item) == "BAD" for item in items):
            if self.rng.random() < 0.3:
                raise LLMProviderError("unexpected tool_use_id in the stream")
            raise LLMProviderError("Request failed (400): bad item", status_code=400)
        if any(image.startswith(_REFUSED) for image in _images(items)):
            raise LLMProviderError("Request failed (400): bad image", status_code=400)
        if len(json.dumps([{**item, "content": question_text(item)} for item in items])) > (
            self.limit
        ):
            raise LLMProviderError("prompt is too long: 9 tokens > 5 maximum", status_code=400)

    def check(self, items: list[Item]) -> None:
        """Check a request the API takes against the stored history and earlier requests."""
        texts = [question_text(item) or "" for item in items]
        written = [
            (index, question_text(row.item) or "")
            for index, row in enumerate(self.rows)
            if row.item["role"] == "user" or is_answer(row.item)
        ]
        question = [text for index, text in written if self.rows[index].item["role"] == "user"][-1]
        assert question in texts
        assert all(texts.count(text) <= 1 for _, text in written)
        assert not any("no longer stored" in text for text in texts)

        edit = max((int(text[1:]) for text in texts if text.startswith("S")), default=0)
        photos = {image.decode("latin-1") for image in _images(items)}
        self.unconfirmed = {self.done[-1]: (edit, photos)}
        if any("oldest items were removed" in text for text in texts):
            return
        # The edit was made in this line of the conversation, and nothing written since is lost.
        replaced = self.edits[edit]
        assert self.done[: len(replaced)] == replaced
        assert all(text in texts for index, text in written if index >= len(replaced))
        # What the API has taken is never undone.
        known = [self.accepted[ref] for ref in self.done if ref in self.accepted]
        if known:
            last_edit, last_photos = known[-1]
            assert edit >= last_edit
            assert edit > last_edit or photos >= last_photos

    # -- The tool ---------------------------------------------------------

    async def list_tools(self) -> list[MCPToolSpec]:
        return [MCPToolSpec(name="bash", description="", input_schema={"type": "object"})]

    async def call_tool(self, _name: str, _arguments: dict[str, Any]) -> str:
        with contextlib.suppress(FileNotFoundError):
            self.edit(self.paths.transcript)
        if self.chance(0.08):
            raise asyncio.CancelledError
        if self.chance(0.05):
            _Paths.writes_left = 0
            raise _KilledError
        return "done"

    def edit(self, file: Path) -> None:
        items = parse_items(file.read_bytes())
        kind = self.rng.choices(
            ["keep", "shorten", "append bad", "replace bad", "image", "break", "delete"],
            [30, 35, 10, 10, 10, 3, 2],
        )[0]
        if kind == "shorten":
            number = len(self.edits)
            self.edits[number] = self.done
            question = [row.item for row in self.rows if row.item["role"] == "user"][-1]
            kept = [item for item in items if question_text(item) == question_text(question)]
            items = [{"role": "user", "content": f"S{number}"}, *kept]
        elif kind == "append bad":
            items.append({"role": "user", "content": "BAD"})
        elif kind == "replace bad":
            items = [{"role": "user", "content": "BAD"}]
        elif kind == "image":
            items.append({"role": "user", "content": [self.photo()]})
        elif kind == "break":
            file.write_text("{")
            return
        elif kind == "delete":
            file.unlink()
            return
        file.write_bytes(dump_items(items))

    def photo(self) -> Item:
        kind = _REFUSED if self.chance(0.4) else b"\xff\xd8\xff "
        reference = ContextPaths(self.paths.root).add_image(kind + self.name("photo").encode())
        return {"type": "image_url", "image_url": {"url": reference}}

    # -- The user ---------------------------------------------------------

    async def act(self) -> None:
        answers = [index for index, row in enumerate(self.stored) if is_answer(row.item)]
        waiting = bool(self.stored) and not is_answer(self.stored[-1].item)
        if waiting and self.chance(0.5):
            await self.respond(list(self.stored), keep_failed=self.rng.random() < 0.7)
        elif answers and self.chance(0.35):
            await self.respond(list(self.stored[: self.rng.choice(answers)]), keep_failed=False)
        else:
            await self.send()

    async def send(self) -> None:
        self.paths.prepare()
        text = self.name("q")
        self.rows = self.stored
        ref = self.add_row({"role": "user", "content": text})
        content = [{"type": "text", "text": text}, self.photo()] if self.chance(0.3) else text
        await self.respond(self.stored, HistoryRow(ref, {"role": "user", "content": content}))

    async def respond(
        self, rows: list[HistoryRow], sent: HistoryRow | None = None, *, keep_failed: bool = True
    ) -> None:
        """Answer the last of *rows*. A list other than the stored history replaces it."""
        self.rows = rows
        _Paths.writes_left = self.rng.randrange(12) if self.chance(0.12) else float("inf")
        try:
            answered = await self.generate([*rows[:-1], sent or rows[-1]])
        except _KilledError:
            self.unconfirmed = {}
            return
        self.accepted |= self.unconfirmed
        self.unconfirmed = {}
        if answered or keep_failed:
            self.stored = self.rows

    async def generate(self, history: list[HistoryRow]) -> bool:
        self.session = session = ContextSession(self.paths, system_prompt="system")
        session.begin(history)
        manager = MCPManager()
        manager.register_server("context", self)
        parts: list[str] = []
        stream = run_with_context_session(
            self,  # type: ignore[arg-type]
            manager,
            session,
            max_iterations=3,
            on_assistant_tool_call=self.store_call,
            on_tool_result=self.store_result,
        )
        try:
            async for chunk in stream:
                parts.append(chunk.content)
                if chunk.content and self.chance(0.08):
                    await stream.aclose()  # type: ignore[attr-defined]
                    raise asyncio.CancelledError
        except _OutageError:
            return False
        except asyncio.CancelledError:
            while self.rows[-1].item.get("tool_calls"):
                self.rows.pop()
            session.interrupted()
            if text := "".join(parts):
                self.add_row({"role": "assistant", "content": text})
            return bool(text)
        text = "".join(parts)
        session.finish(text, None, self.add_row({"role": "assistant", "content": text}))
        return True

    def store_call(self, *, content: str, tool_calls: list[Any]) -> None:
        message = ChatMessage(role=MessageRole.ASSISTANT, content=content, tool_calls=tool_calls)
        self.session.note_persisted(self.add_row(item_from_message(message)))

    def store_result(self, *, tool_call_id: str, content: str, **_: Any) -> None:
        message = ChatMessage(role=MessageRole.TOOL, content=content, tool_call_id=tool_call_id)
        self.session.note_persisted(self.add_row(item_from_message(message)))


def _images(items: list[Item]) -> list[bytes]:
    contents = [item["content"] for item in items if isinstance(item.get("content"), list)]
    urls = [part["image_url"]["url"] for parts in contents for part in parts if "image_url" in part]
    return [base64.b64decode(url.partition(",")[2]) for url in urls]


@pytest.mark.parametrize("seed", range(100))
async def test_no_order_of_events_damages_a_chat(tmp_path: Path, seed: int) -> None:
    chat = _Chat(tmp_path / "test-chat", seed)
    for _ in range(12):
        await chat.act()
    chat.calm = True
    await chat.send()
    assert is_answer(chat.stored[-1].item)

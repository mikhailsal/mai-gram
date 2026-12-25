"""Open a chat's self-managed context from its stored history."""

from __future__ import annotations

import base64
import binascii
from typing import TYPE_CHECKING

from mai_gram.context.bash_server import BashMCPServer
from mai_gram.context.files import TRANSCRIPT_PATH, ContextPaths
from mai_gram.context.items import item_from_message
from mai_gram.context.session import ContextSession, HistoryRow

if TYPE_CHECKING:
    from mai_gram.core.prompt_builder import PromptBuilder
    from mai_gram.db.models import Chat
    from mai_gram.mcp_servers.manager import MCPManager

# FreeHand's prompt, without the parts about being a coding agent.
CONTEXT_PROMPT = f"""

You run inside a minimal framework: one loop that sends this conversation to you, executes the \
tools you call, and appends their results. How you use your context is yours to manage.

Your editable context is stored in {TRANSCRIPT_PATH}. The framework writes it after every turn. \
You can edit it to remove, shorten or reorganize anything; if the file changes, your version is \
what gets sent next. Good context management should reduce overhead and remove irrelevant \
information from the context so you can stay more focused and do better work. To view an image, \
add it as an image_url part to {TRANSCRIPT_PATH}; you will see it on the next turn.

After each turn the framework appends one line with the turn number, the current context size, \
tokens and cost so far, and elapsed time. Messages that start with [harness] come from the \
framework, not from the user. A reply without a tool call goes to the user and ends your turn."""


async def open_context_session(
    prompt_builder: PromptBuilder,
    mcp_manager: MCPManager,
    chat: Chat,
    *,
    data_dir: str,
    window: int,
    image_urls: list[str] | None = None,
    read_only: bool = False,
) -> ContextSession:
    """Load the chat's transcript, add the messages it lacks and give the model ``bash``."""
    system_prompt, prefill = prompt_builder.build_frame(chat)
    paths = ContextPaths.for_chat(data_dir, chat.id)
    session = ContextSession(
        paths, system_prompt=system_prompt + CONTEXT_PROMPT, prefill=prefill, window=window
    )
    messages = await prompt_builder.load_messages(chat.id)
    rows = [
        HistoryRow(
            message.history_ref,
            item_from_message(prompt_builder.to_chat_message(message, chat.timezone)),
        )
        for message in messages
    ]
    if read_only:
        session.preview(rows)
    else:
        if image_urls and rows:
            _attach_images(paths, rows[-1], image_urls)
        session.begin(rows)
    mcp_manager.register_server("context", BashMCPServer(session), always_enabled=True)
    return session


def _attach_images(paths: ContextPaths, row: HistoryRow, image_urls: list[str]) -> None:
    """Store the user's images as files, so base64 never enters the editable transcript."""
    paths.prepare()
    parts: list[dict[str, object]] = [{"type": "text", "text": row.item["content"]}]
    for url in image_urls:
        _, _, encoded = url.partition(";base64,")
        try:
            data = base64.b64decode(encoded, validate=True)
        except binascii.Error:
            data = b""
        reference = paths.add_image(data)
        parts.append({"type": "image_url", "image_url": {"url": reference}})
    row.item["content"] = parts

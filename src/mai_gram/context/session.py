"""One chat's self-managed context: load the model's edits, append, save, roll back."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import asdict, dataclass, field, fields
from typing import TYPE_CHECKING

from mai_gram.context.files import digest, dump_items, parse_items
from mai_gram.context.items import (
    HARNESS_PREFIX,
    harness_item,
    is_image_message,
    item_from_message,
    item_text,
    message_from_item,
    outgoing_items,
    question_index,
    repair_tool_pairs,
    weight,
    without_images,
)
from mai_gram.llm.provider import (
    ChatMessage,
    LLMContextLengthError,
    LLMError,
    LLMModelNotFoundError,
    LLMProviderError,
    MessageRole,
)

if TYPE_CHECKING:
    from mai_gram.context.files import ContextPaths, Item
    from mai_gram.llm.provider import TokenUsage

logger = logging.getLogger(__name__)

_KEPT_CHECKPOINTS = 50
_CHARS_PER_TOKEN = 4
# Without a known window, an overflow drops this share of the context per attempt.
_OVERFLOW_KEEP = 0.75


@dataclass(frozen=True, slots=True)
class HistoryRow:
    """A stored chat message: its stable reference and its transcript item."""

    ref: str
    item: Item


@dataclass(slots=True)
class ContextState:
    """What the bot remembers about the transcript between turns."""

    tail_ref: str | None = None
    sha: str = ""
    edited_pending: bool = False
    turn: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    context_tokens: int = 0
    context_weight: int = 0
    spare_checkpoint: str | None = None
    started_at: float = field(default_factory=time.time)
    notes: list[str] = field(default_factory=list)


class ContextSession:
    """Run one assistant turn on a transcript the model may edit.

    The database keeps the full chat history. ``tail_ref`` names the last stored message the
    transcript covers, so newer rows can be appended to it. A checkpoint per answer
    lets a regenerated answer start from the context its input had.
    """

    def __init__(
        self,
        paths: ContextPaths,
        *,
        system_prompt: str,
        prefill: str | None = None,
        window: int = 0,
    ) -> None:
        self.paths = paths
        self.items: list[Item] = []
        self.state = self._read_state()
        self._system_prompt = system_prompt
        self._prefill = prefill
        self._window = window
        self._last_good: list[Item] = []
        self._persisted_ref: str | None = None
        self._outputs = 0
        self._unsaved = False
        self._question = ""

    # -- Between turns ----------------------------------------------------

    def begin(self, rows: list[HistoryRow]) -> None:
        """Bring the transcript up to the last stored message and save it."""
        self.paths.prepare()
        if self.state.spare_checkpoint not in {_checkpoint_name(row.ref) for row in rows}:
            # An answer is being regenerated. If that fails, the chat goes on from the old one.
            self.state.spare_checkpoint = None
        self.preview(rows)
        self._trim_to_window()
        self._save()

    def preview(self, rows: list[HistoryRow]) -> None:
        """Assemble the same transcript as :meth:`begin` without writing anything."""
        start = self._resolve(rows)
        new = repair_tool_pairs([row.item for row in rows[start:]])
        users = len(new)
        while users and new[users - 1].get("role") == "user":
            users -= 1
        added = [*new[:users], *self._take_notes(), *new[users:]]
        self.items = [*self.items, *added]
        self._last_good = [*self._last_good, *added]
        self.state.tail_ref = rows[-1].ref if rows else None
        questions = [row.item for row in rows if row.item.get("role") == "user"]
        self._question = item_text(questions[-1]) if questions else ""

    def _resolve(self, rows: list[HistoryRow]) -> int:
        """Load the newest transcript that covers *rows*; return the first row it lacks."""
        for index in range(len(rows) - 1, -1, -1):
            ref = rows[index].ref
            checkpoint = self._read_checkpoint(ref)
            if checkpoint is None:
                continue
            self.items = checkpoint
            if ref == self.state.tail_ref:
                accepted = self._read_items("last_good.json")
                self._last_good = accepted if accepted is not None else checkpoint
                self._adopt_edit([])
            else:
                self._last_good = checkpoint
                self.state.edited_pending = False
            return index + 1
        self.state.edited_pending = False
        if rows and self.state.tail_ref is not None:
            self.state.notes.append(
                f"{HARNESS_PREFIX} the context of this message is no longer stored, so the "
                "transcript was rebuilt from the full chat history."
            )
        return 0

    # -- During a turn ----------------------------------------------------

    def request_messages(self) -> list[ChatMessage]:
        """Return what the next request sends: the framework's frame around the items."""
        messages = [ChatMessage(role=MessageRole.SYSTEM, content=self._system_prompt)]
        messages += map(message_from_item, outgoing_items(self.items, self.paths.read_image))
        if self._prefill:
            messages.append(ChatMessage(role=MessageRole.ASSISTANT, content=self._prefill))
        return messages

    def accept(self, usage: TokenUsage | None, cost: float | None) -> None:
        """Record a completed response: the API took the transcript as it is."""
        state = self.state
        unsaved = self._unsaved or state.edited_pending
        self._last_good = list(self.items)
        state.turn += 1
        state.edited_pending = False
        self._outputs = 0
        if unsaved:
            self._save()
        if usage is None:
            return
        state.input_tokens += usage.prompt_tokens
        state.cached_tokens += usage.cached_tokens
        state.output_tokens += usage.completion_tokens
        state.cost_usd += cost or 0.0
        state.context_tokens = usage.prompt_tokens
        state.context_weight = weight(self.items)

    def note_persisted(self, ref: str) -> None:
        """Remember the last stored row of the tool turn in progress."""
        self._persisted_ref = ref

    def next_output_name(self) -> str:
        self._outputs += 1
        return f"t{self.state.turn}_c{self._outputs}.txt"

    def complete_tool_turn(self, messages: list[ChatMessage]) -> None:
        """Take up the model's edit, then append this turn's call, results and status."""
        self._adopt_edit([item_from_message(message) for message in messages])
        self.state.tail_ref = self._persisted_ref or self.state.tail_ref
        self._close_turn()

    def finish(self, content: str, reasoning: str | None, ref: str) -> None:
        """Append the answer the user received."""
        answer = ChatMessage(role=MessageRole.ASSISTANT, content=content, reasoning=reasoning)
        self.items.append(item_from_message(answer))
        self.state.tail_ref = ref
        self._close_turn(answered=True)

    def interrupted(self) -> None:
        """Tell the model on the next turn that the user stopped this one."""
        self.state.notes.append(f"{HARNESS_PREFIX} the user interrupted your previous turn.")
        self.state.spare_checkpoint = None  # the partial answer was made from it
        self._write_state()

    def recover(self, error: LLMError) -> bool:
        """Undo a rejected edit or make room; return whether the request may be repeated.

        What is removed here is saved only once the API has accepted the rest.
        """
        overflow = _is_overflow(error)
        rejected = _rejects_items(error)
        # Undoing an edit that made the transcript smaller would not make room.
        grew = weight(self.items) > weight(self._last_good)
        if self.state.edited_pending and (rejected or (overflow and grew)):
            self.items = list(self._last_good)
            self.state.edited_pending = False
            self.state.notes.append(
                f"{HARNESS_PREFIX} the API rejected your edited transcript; the last accepted "
                f"transcript was restored. Error: {str(error)[:1500]}"
            )
            self.items += self._take_notes()
            self._save()
            logger.info("Rolled back a rejected transcript edit in %s", self.paths.root.name)
            return True
        if rejected:
            text_only = without_images(self.items, str(error)[:300])
            if text_only != self.items:
                self.items = text_only
                self._unsaved = True
                return True
        if overflow and self._drop_oldest(int(weight(self.items) * _OVERFLOW_KEEP)):
            self._unsaved = True
            return True
        return False

    # -- Internals --------------------------------------------------------

    def _adopt_edit(self, tail: list[Item]) -> None:
        """Load the file if the model changed it and append *tail*, which it has not seen."""
        before = self.items
        self.items = [*before, *tail]
        try:
            raw = self.paths.read_transcript()
            if digest(raw) == self.state.sha:
                return
            edited = parse_items(raw)
        except FileNotFoundError:
            return
        except (OSError, ValueError) as exc:
            self.state.notes.append(
                f"{HARNESS_PREFIX} transcript.json was edited but could not be loaded ({exc}); "
                "the previous transcript is used."
            )
            return
        if not self.state.edited_pending:
            # A rollback undoes the edit, not the calls that have already run.
            self._last_good = list(self.items)
        extra = edited[len(before) :]
        views_images = bool(extra) and all(map(is_image_message, extra))
        if tail and views_images and edited[: len(before)] == before:
            # Added images follow the call that added them, so the cached prefix survives.
            self.items += extra
            kept = ""
        else:
            self.items = [*edited, *tail]
            kept = (
                f"; the {len(tail)} items of the current turn were appended after them"
                if tail
                else ""
            )
        self.state.edited_pending = True
        self.state.notes.append(
            f"{HARNESS_PREFIX} loaded your edited transcript.json "
            f"({len(before)} -> {len(edited)} items{kept})."
        )

    def _take_notes(self) -> list[Item]:
        notes = [harness_item(note) for note in self.state.notes]
        self.state.notes = []
        return notes

    def _close_turn(self, *, answered: bool = False) -> None:
        self.items += self._take_notes()
        self.items.append(harness_item(self._status_line()))
        self._trim_to_window()
        self._save(answered=answered)

    def _status_line(self) -> str:
        state = self.state
        window = f" / {self._window:,}" if self._window else ""
        elapsed = (time.time() - state.started_at) / 60
        return (
            f"{HARNESS_PREFIX} turn {state.turn} | context {state.context_tokens:,}{window} tokens"
            f" | total in {state.input_tokens:,} (cached {state.cached_tokens:,})"
            f" out {state.output_tokens:,} | ${state.cost_usd:.2f} | {elapsed:.1f} min elapsed"
        )

    def _trim_to_window(self) -> None:
        """Last resort when the context outgrows the configured window."""
        excess = self._estimated_tokens() - self._window
        if self._window and excess > 0:
            self._drop_oldest(int(weight(self.items) - excess * _CHARS_PER_TOKEN))

    def _estimated_tokens(self) -> float:
        """Tokens of the next request: the last measured one plus what changed since."""
        state = self.state
        if state.context_tokens and state.context_weight:
            # The measured request includes the system prompt and the tools.
            grown = weight(self.items) - state.context_weight
            return state.context_tokens + grown / _CHARS_PER_TOKEN
        return (len(self._system_prompt) + weight(self.items)) / _CHARS_PER_TOKEN

    def _drop_oldest(self, target: int) -> bool:
        """Drop the oldest items down to *target* weight, never the current user message."""
        protected = question_index(self.items, self._question)
        size = weight(self.items)
        count = 0
        while count < protected and size > target:
            size -= weight([self.items[count]])
            count += 1
        while count < protected and self.items[count].get("role") == "tool":
            count += 1
        note = f"{HARNESS_PREFIX} the context outgrew the model's window; the {count} oldest items"
        kept = [harness_item(f"{note} were removed."), *self.items[count:]]
        # Replacing only an earlier note frees nothing, and the caller would retry forever.
        if weight(kept) >= weight(self.items):
            return False
        self.items = kept
        logger.info("Dropped %d oldest transcript items in %s", count, self.paths.root.name)
        return True

    # -- Records ----------------------------------------------------------

    def _save(self, *, answered: bool = False) -> None:
        raw = dump_items(self.items)
        self.paths.prepare()
        self.paths.write(self.paths.transcript, raw)
        self.state.sha = digest(raw)
        if self.state.tail_ref is not None:
            name = _checkpoint_name(self.state.tail_ref)
            is_new = not (self.paths.checkpoints / name).exists()
            self.paths.write(self.paths.checkpoints / name, raw)
            self._prune_checkpoints(name, is_new=is_new, answered=answered)
        self._unsaved = False
        if not self.state.edited_pending:
            self._last_good = list(self.items)
        self.paths.write(self.paths.state / "last_good.json", dump_items(self._last_good))
        self._write_state()

    def _write_state(self) -> None:
        raw = json.dumps(asdict(self.state), ensure_ascii=False).encode("utf-8")
        self.paths.write(self.paths.state / "state.json", raw)

    def _read_state(self) -> ContextState:
        try:
            data = json.loads((self.paths.state / "state.json").read_bytes())
            known = {item.name for item in fields(ContextState)}
            return ContextState(**{key: value for key, value in data.items() if key in known})
        except FileNotFoundError:
            return ContextState()
        except (OSError, ValueError, AttributeError, TypeError):
            logger.warning("Ignoring an unreadable context state in %s", self.paths.root.name)
            return ContextState()

    def _read_items(self, name: str) -> list[Item] | None:
        try:
            return parse_items((self.paths.state / name).read_bytes())
        except (OSError, ValueError):
            return None

    def _read_checkpoint(self, ref: str) -> list[Item] | None:
        return self._read_items(f"checkpoints/{_checkpoint_name(ref)}")

    def _prune_checkpoints(self, name: str, *, is_new: bool, answered: bool) -> None:
        """Keep the newest checkpoint and the one each answer was made from."""
        previous = self.state.spare_checkpoint
        if previous != name:
            # One that already existed is being regenerated from: the old answer needs it.
            self.state.spare_checkpoint = name if is_new else None
            if previous is not None and not answered:
                (self.paths.checkpoints / previous).unlink(missing_ok=True)
        saved = sorted(self.paths.checkpoints.iterdir(), key=lambda path: path.stat().st_mtime_ns)
        for path in saved[:-_KEPT_CHECKPOINTS]:
            path.unlink(missing_ok=True)


def _checkpoint_name(ref: str) -> str:
    return hashlib.sha256(ref.encode()).hexdigest()[:32] + ".json"


def _is_overflow(error: LLMError) -> bool:
    if isinstance(error, LLMContextLengthError):
        return True
    if not isinstance(error, LLMProviderError):
        return False
    text = str(error).lower()
    too_long = any(marker in text for marker in ("too long", "too many tokens", "token limit"))
    return error.status_code == 413 or (error.status_code == 400 and too_long)


def _rejects_items(error: LLMError) -> bool:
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

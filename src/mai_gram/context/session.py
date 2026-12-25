"""One chat's self-managed context: load the model's edits, append, save, roll back."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mai_gram.context.files import digest, parse_items
from mai_gram.context.items import (
    HARNESS_PREFIX,
    harness_item,
    image_keys,
    is_answer,
    is_image_message,
    item_from_message,
    message_from_item,
    outgoing_items,
    question_index,
    question_text,
    repair_tool_pairs,
    weight,
    without_images,
)
from mai_gram.context.records import ContextRecord, ContextRecords, record_name
from mai_gram.context.rejections import is_overflow, names_overflow, rejects_items
from mai_gram.llm.provider import ChatMessage, MessageRole

if TYPE_CHECKING:
    from mai_gram.context.files import ContextPaths, Item
    from mai_gram.context.records import ContextState
    from mai_gram.llm.provider import LLMError, TokenUsage

logger = logging.getLogger(__name__)

_CHARS_PER_TOKEN = 4
# Without a known window, an overflow drops this share of the context per attempt.
_OVERFLOW_KEEP = 0.75
_KNOWN_IMAGES = 500


@dataclass(frozen=True, slots=True)
class HistoryRow:
    """A stored chat message: its stable reference and its transcript item."""

    ref: str
    item: Item


class ContextSession:
    """Run one assistant turn on a transcript the model may edit.

    The database keeps the full chat history. ``tail_ref`` names the last stored message the
    transcript covers, so newer rows can be appended to it. A record per answer lets a
    regenerated answer start from the context its input had. While an edit by the model waits
    for the API to accept it, ``_fallback`` holds the transcript without that edit.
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
        self._records = ContextRecords(paths)
        self._system_prompt = system_prompt
        self._prefill = prefill
        self._window = window
        self._fallback: list[Item] | None = None
        self._persisted_ref: str | None = None
        self._outputs = 0
        self._unsaved = False
        self._question: str | None = None

    @property
    def state(self) -> ContextState:
        return self._records.state

    # -- Between turns ----------------------------------------------------

    def begin(self, rows: list[HistoryRow]) -> None:
        """Bring the transcript up to the last stored message and save it."""
        self.paths.prepare()
        if rows and self.state.spare_record not in {record_name(row.ref) for row in rows}:
            # An answer is being regenerated. If that fails, the chat goes on from the old one.
            self.state.spare_record = None
        self.preview(rows)
        self._trim_to_window()
        self._save(starting=True)

    def preview(self, rows: list[HistoryRow]) -> None:
        """Assemble the same transcript as :meth:`begin` without writing anything."""
        start = self._resolve(rows)
        new = repair_tool_pairs([row.item for row in rows[start:]])
        users = len(new)
        while users and new[users - 1].get("role") == "user":
            users -= 1
        added = [*new[:users], *self._take_notes(), *new[users:]]
        self.items = [*self.items, *added]
        if self._fallback is not None:
            self._fallback = [*self._fallback, *added]
        self.state.tail_ref = rows[-1].ref if rows else None
        questions = [row.item for row in rows if row.item.get("role") == "user"]
        self._question = question_text(questions[-1]) if questions else None

    def _resolve(self, rows: list[HistoryRow]) -> int:
        """Load the newest transcript that covers *rows*; return the first row it lacks."""
        for index in range(len(rows) - 1, -1, -1):
            ref = rows[index].ref
            record = self._records.load(ref)
            if record is None:
                continue
            self.items, self._fallback = record.items, record.fallback
            if ref == self.state.tail_ref and self.state.sha:
                self._adopt_edit([])
            return index + 1
        # Before the first answer there was no other context than the history itself.
        if self.state.tail_ref is not None and any(is_answer(row.item) for row in rows):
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

    def accept_items(self) -> None:
        """The API took the transcript as it is, so nothing in it will be undone any more."""
        known = self.state.accepted_images
        images = image_keys(self.items).difference(known)
        self.state.accepted_images = [*known, *sorted(images)][-_KNOWN_IMAGES:]
        if self._unsaved or self._fallback is not None:
            self._fallback = None
            self._save()
        elif images:
            self._records.write_state()

    def accept(self, usage: TokenUsage | None, cost: float | None) -> None:
        """Record a completed response."""
        self.accept_items()
        state = self.state
        state.turn += 1
        self._outputs = 0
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
        self.state.spare_record = None  # the partial answer was made from it
        self._records.write_state()

    def recover(self, error: LLMError) -> bool:
        """Undo a rejected edit or make room; return whether the request may be repeated.

        What is removed here is saved only once the API has accepted the rest.
        """
        overflow = is_overflow(error)
        if not overflow and not rejects_items(error):
            return False
        if self._fallback is not None:
            # Undoing an edit that made the transcript smaller would not make room.
            grew = weight(self.items) > weight(self._fallback)
            if grew or not names_overflow(error):
                self._roll_back(error)
                return True
        if overflow and self._drop_oldest(int(weight(self.items) * _OVERFLOW_KEEP)):
            self._unsaved = True
            return True
        if self._fallback is not None:
            self._roll_back(error)
            return True
        return self._repair(str(error)[:300])

    # -- Internals --------------------------------------------------------

    def _roll_back(self, error: LLMError) -> None:
        self.items, self._fallback = [*(self._fallback or [])], None
        self.state.notes.append(
            f"{HARNESS_PREFIX} the API rejected your edited transcript; the last accepted "
            f"transcript was restored. Error: {str(error)[:1500]}"
        )
        self.items += self._take_notes()
        self._trim_to_window()
        self._save()
        logger.info("Rolled back a rejected transcript edit in %s", self.paths.root.name)

    def _repair(self, reason: str) -> bool:
        """Change what the API may refuse in a transcript without an edit to undo."""
        accepted = frozenset(self.state.accepted_images)
        for candidate in (
            repair_tool_pairs(self.items),
            # The images it has taken before go only if the new ones were not the reason.
            without_images(self.items, reason, keep=accepted),
            without_images(self.items, reason),
        ):
            if candidate != self.items:
                self.items = candidate
                self._unsaved = True
                return True
        return False

    def _adopt_edit(self, tail: list[Item]) -> None:
        """Load the file if the model changed it and append *tail*, which it has not seen."""
        before = self.items
        self.items = [*before, *tail]
        if self._fallback is not None:
            self._fallback = [*self._fallback, *tail]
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
        if edited == before:
            return
        if self._fallback is None:
            # A rollback undoes the edit, not the calls that have already run.
            self._fallback = list(self.items)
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

    def _save(self, *, starting: bool = False, answered: bool = False) -> None:
        record = ContextRecord(self.items, self._fallback)
        self._records.save(record, starting=starting, answered=answered)
        self._unsaved = False

"""The bot's own records of a self-managed context: one per stored message, plus counters."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import asdict, dataclass, field, fields
from typing import TYPE_CHECKING

from mai_gram.context.files import digest, dump_items, parse_items

if TYPE_CHECKING:
    from pathlib import Path

    from mai_gram.context.files import ContextPaths, Item

logger = logging.getLogger(__name__)

_KEPT_RECORDS = 50


@dataclass(slots=True)
class ContextRecord:
    """The context after one stored message.

    ``fallback`` is set while the model's edit in ``items`` waits for the API to accept it. It
    is the context without that edit. Both live in one file, so whichever message the chat
    goes on from, an unverified edit is never mistaken for an accepted one.
    """

    items: list[Item]
    fallback: list[Item] | None = None


@dataclass(slots=True)
class ContextState:
    """What the bot remembers about the transcript between turns."""

    tail_ref: str | None = None
    sha: str = ""
    turn: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    context_tokens: int = 0
    context_weight: int = 0
    spare_record: str | None = None
    accepted_images: list[str] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    notes: list[str] = field(default_factory=list)


class ContextRecords:
    """Read and write the records of one chat."""

    def __init__(self, paths: ContextPaths) -> None:
        self._paths = paths
        self._start: str | None = None
        self.state = self._read_state()

    def load(self, ref: str) -> ContextRecord | None:
        """Return the context after the message *ref*, unless it is no longer stored."""
        try:
            raw = self._path(ref).read_bytes()
            fallback = json.loads(raw).get("fallback")
            if fallback is not None:
                fallback = parse_items(dump_items(fallback))
            return ContextRecord(parse_items(raw), fallback)
        except (OSError, ValueError, AttributeError):
            return None

    def save(
        self, record: ContextRecord, *, starting: bool = False, answered: bool = False
    ) -> None:
        """Write the record of ``state.tail_ref``, the editable file and the state.

        The process may die in between. Without a digest in the state, the file is not read:
        it may belong to another message, and that would look like an edit by the model.
        """
        self._paths.prepare()
        if self.state.tail_ref is not None:
            path = self._path(self.state.tail_ref)
            content: dict[str, object] = {"items": record.items}
            if record.fallback is not None:
                content["fallback"] = record.fallback
            self._paths.write(path, _dump(content))
            self._prune(path.name, starting=starting, answered=answered)
        self.state.sha = ""
        self.write_state()
        raw = dump_items(record.items)
        self._paths.write(self._paths.transcript, raw)
        self.state.sha = digest(raw)
        self.write_state()

    def write_state(self) -> None:
        self._paths.write(self._paths.state / "state.json", _dump(asdict(self.state)))

    def _path(self, ref: str) -> Path:
        return self._paths.checkpoints / record_name(ref)

    def _read_state(self) -> ContextState:
        try:
            data = json.loads((self._paths.state / "state.json").read_bytes())
            known = {item.name for item in fields(ContextState)}
            return ContextState(**{key: value for key, value in data.items() if key in known})
        except FileNotFoundError:
            return ContextState()
        except (OSError, ValueError, AttributeError, TypeError):
            logger.warning("Ignoring an unreadable context state in %s", self._paths.root.name)
            return ContextState()

    def _prune(self, name: str, *, starting: bool, answered: bool) -> None:
        """Drop the previous record of this turn, unless an answer was made from it.

        The record a turn starts from always stays: the turn may leave no message behind.
        """
        if starting:
            self._start = name
        previous = self.state.spare_record
        self.state.spare_record = None if name == self._start else name
        if previous is not None and previous != name and not answered:
            (self._paths.checkpoints / previous).unlink(missing_ok=True)
        saved = sorted(self._paths.checkpoints.iterdir(), key=lambda path: path.stat().st_mtime_ns)
        for path in saved[:-_KEPT_RECORDS]:
            path.unlink(missing_ok=True)


def record_name(ref: str) -> str:
    return hashlib.sha256(ref.encode()).hexdigest()[:32] + ".json"


def _dump(content: dict[str, object]) -> bytes:
    return json.dumps(content, ensure_ascii=False, allow_nan=False).encode("utf-8")

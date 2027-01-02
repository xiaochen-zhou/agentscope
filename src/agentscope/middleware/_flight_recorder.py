# -*- coding: utf-8 -*-
"""Bounded model diagnostics and optional per-reply failure dumps."""

import asyncio
import json
from collections import deque
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import aclosing, suppress
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING
from uuid import uuid4

from ._base import MiddlewareBase
from .._logging import logger
from ..event import (
    CustomEvent,
    EventBase,
    ReplyEndEvent,
    ReplyStartEvent,
    RequireExternalExecutionEvent,
    RequireUserConfirmEvent,
    ToolResultEndEvent,
)
from ..model import ChatResponse, FinishedReason
from ..replay import Entry, Tape
from ..replay._store import _write_atomic

if TYPE_CHECKING:
    from ..agent import Agent

_PAUSE_EVENTS = (RequireUserConfirmEvent, RequireExternalExecutionEvent)


class _Buffer:
    """Keep whole UTF-8 JSON lines, counting their trailing newlines."""

    def __init__(self, capacity: int, budget: int) -> None:
        self.lines: deque[bytes] = deque()
        self.capacity = capacity
        self.budget = budget
        self.size = 0
        self.seen = 0

    def append(self, line: bytes | None) -> None:
        """Evict the oldest lines until the new one fits both limits."""
        self.seen += 1
        if line is None or len(line) > self.budget:
            return
        while (
            len(self.lines) >= self.capacity
            or self.size + len(line) > self.budget
        ):
            self.size -= len(self.lines.popleft())
        self.lines.append(line)
        self.size += len(line)


def _encode(record: dict, limit: int) -> bytes | None:
    """Stop traversing a large message history once it exceeds the limit."""
    encoder = json.JSONEncoder(
        ensure_ascii=False,
        allow_nan=False,
        default=lambda obj: obj.model_dump(mode="json"),
    )
    data = bytearray()
    try:
        for part in encoder.iterencode(record):
            if len(data) + len(part) >= limit:
                return None
            data.extend(part.encode())
            if len(data) >= limit:
                return None
        return bytes(data) + b"\n"
    except Exception:
        return None


def _entry(row: dict) -> Entry:
    """Project a retained, already redacted diagnostic onto the tape format."""
    response = row.get("response")
    if isinstance(response, dict) and "stop_reason" not in response:
        # Go reads stop_reason. Keep the Python field for native consumers.
        reason = response.get("finished_reason")
        if reason == FinishedReason.COMPLETED:
            has_call = any(
                isinstance(block, dict) and block.get("type") == "tool_call"
                for block in response.get("content", [])
            )
            response["stop_reason"] = "tool_calls" if has_call else "stop"
        elif reason in (FinishedReason.LENGTH, FinishedReason.CONTENT_FILTER):
            response["stop_reason"] = reason
    return Entry(
        index=row["index"],
        agent_name=row["agent_name"],
        model_name=row["model_name"],
        reply_id=row.get("reply_id"),
        timestamp=row["started_at"],
        duration_ms=int(row["duration_ms"]),
        messages=row.get("messages"),
        tools=row.get("tools"),
        response=response,
        usage=row.get("usage"),
        error=row.get("error_type"),
    )


class FlightRecorderMiddleware(MiddlewareBase):
    """Keep a bounded history of calls for the latest reply invocation.

    Configure ``dump_dir`` to save JSONL diagnostics on failed replies.
    Each invocation has separate buffers for model calls and the last 50
    events. Resuming after human confirmation or external execution starts
    a fresh history. Only model records can opt into content capture. Use a
    separate instance per reader for private histories.

    Example::

        recorder = FlightRecorderMiddleware(dump_dir="./failures")
        agent = Agent(..., middlewares=[recorder])
        await agent.reply(message)
        print(recorder.last_records)
    """

    def __init__(
        self,
        *,
        dump_dir: str | Path | None = None,
        max_entries: int = 100,
        max_bytes: int = 1048576,
        max_record_bytes: int = 65536,
        capture_content: bool = False,
        redactor: Callable[[str], str] | None = None,
        dump_on_tool_error: bool = False,
    ) -> None:
        """Configure retention limits and optional disk output.

        Args:
            dump_dir: Output directory. By default no files are written.
            max_entries: Maximum model records per reply.
            max_bytes: Byte budget for each of the two buffers.
            max_record_bytes: Maximum size of a buffered JSON line.
            capture_content: Include messages, tool schemas and the final
                model response. This can include sensitive information.
            redactor: Transform each JSON object string before retention.
                Invalid output drops the record.
            dump_on_tool_error: Also save a completed reply if a tool failed.
        """
        for name, value in (
            ("max_entries", max_entries),
            ("max_bytes", max_bytes),
            ("max_record_bytes", max_record_bytes),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self._directory = Path(dump_dir) if dump_dir is not None else None
        self._capacity = max_entries
        self._budget = max_bytes
        self._limit = min(max_bytes, max_record_bytes)
        self._capture = capture_content
        self._redactor = redactor
        self._tool_errors = dump_on_tool_error
        self._current: ContextVar[tuple[int, _Buffer] | None] = ContextVar(
            "flight_recorder",
            default=None,
        )
        self._last: tuple[tuple[bytes, ...], int] = ((), 0)

    @property
    def last_records(self) -> list[dict]:
        """Copy model calls from this instance's latest finished invocation.

        Resuming after a human-in-the-loop pause starts a new invocation.
        """
        return [json.loads(line) for line in self._last[0]]

    @property
    def tape(self) -> Tape:
        """Return a detached tape for the latest finished invocation.

        Only retained, redacted model calls are exported. An entry may have
        no payload when content capture is off or a size limit was reached.
        Evicted or invalid records leave gaps in the original call indices.
        """
        lines, count = self._last
        entries: list[Entry] = []
        truncated = 0
        for line in lines:
            row = json.loads(line)
            # A redactor can remove fields and very small budgets may leave
            # only a truncation marker. Never reconstruct discarded content.
            try:
                entry = _entry(row)
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            if entries and entry.index <= entries[-1].index:
                continue
            entries.append(entry)
            truncated += bool(row.get("truncated"))
        return Tape(
            metadata={
                "capture_content": str(self._capture).lower(),
                "omitted_entries": str(count - len(entries)),
                "truncated_entries": str(truncated),
            },
            entries=entries,
        )

    def _line(
        self,
        record: dict,
        fallback: dict | None = None,
    ) -> bytes | None:
        """Redact before buffering. Never fall back to unredacted input."""
        meta = record["type"] == "flight_meta"
        limit = 65536 if meta else self._limit
        line = _encode(record, limit)
        if line is None and fallback is not None:
            line = _encode({**fallback, "truncated": True}, limit)
        if line is None and not meta:
            marker = {"type": record["type"], "truncated": True}
            if "event_type" in record:
                marker["event_type"] = record["event_type"]
            line = _encode(marker, limit)
        if line is None or self._redactor is None:
            return line
        try:
            result = self._redactor(line.decode().rstrip("\n"))
            if not isinstance(result, str) or len(result) >= limit:
                return None
            obj = json.loads(result)
            if isinstance(obj, dict) and obj.get("type") == record["type"]:
                return _encode(obj, limit)
        except Exception:
            pass
        return None

    async def on_reply(
        self,
        agent: "Agent",
        input_kwargs: dict,
        next_handler: Callable[..., AsyncGenerator],
    ) -> AsyncGenerator:
        """Observe one invocation without leaking context across yields."""
        records = _Buffer(self._capacity, self._budget)
        events = _Buffer(50, self._budget)
        reply_id = None
        reason = None
        failed_call = None
        finished = False
        awaiting_end = False
        try:
            async with aclosing(next_handler()) as stream:
                while True:
                    token = self._current.set((id(agent), records))
                    try:
                        item = await anext(stream)
                    except StopAsyncIteration:
                        finished = True
                        if awaiting_end and reason is None:
                            reason = "missing_end"
                        break
                    finally:
                        self._current.reset(token)

                    if isinstance(item, EventBase):
                        if not reply_id:
                            reply_id = getattr(item, "reply_id", None)
                        if isinstance(item, ReplyStartEvent):
                            awaiting_end = True
                        elif isinstance(item, _PAUSE_EVENTS):
                            awaiting_end = False
                        elif isinstance(item, CustomEvent):
                            if "error" in item.name and reason is None:
                                reason = "custom_error"
                        elif isinstance(item, ToolResultEndEvent):
                            if item.state == "error" and failed_call is None:
                                failed_call = item.tool_call_id
                        elif isinstance(item, ReplyEndEvent):
                            awaiting_end = False
                            finished = True
                            if item.finished_reason == "error":
                                reason = "reply_error"
                            elif (
                                reason is None
                                and self._tool_errors
                                and failed_call is not None
                                and item.finished_reason == "completed"
                            ):
                                reason = "tool_error"
                        if self._directory is not None:
                            self._event(events, item)
                    yield item
        except Exception:
            finished = True
            reason = "exception"
            raise
        finally:
            if finished:
                self._last = (tuple(records.lines), records.seen)
                if reason:
                    await self._dump(
                        records,
                        events,
                        reason,
                        reply_id,
                        failed_call,
                    )

    async def _dump(
        self,
        records: _Buffer,
        events: _Buffer,
        reason: str,
        reply_id: str | None,
        failed_call: str | None,
    ) -> None:
        """Omit oversized IDs before redaction and never mask an error."""
        if self._directory is None:
            return
        try:
            summary = {
                "type": "flight_meta",
                "reason": reason,
                "dumped_at": datetime.now(timezone.utc).isoformat(),
                "model_call_count": len(records.lines),
                "event_count": len(events.lines),
            }
            meta = self._line(
                {
                    **summary,
                    "reply_id": reply_id,
                    "first_failed_tool_call_id": failed_call,
                },
                fallback=summary,
            )
            if meta:
                await asyncio.to_thread(
                    _write_atomic,
                    self._directory / f"flight-{uuid4().hex}.jsonl",
                    (meta, *records.lines, *events.lines),
                )
        except Exception as exc:
            logger.warning(
                "Flight recorder dump failed (%s).",
                type(exc).__name__,
            )

    def _event(self, events: _Buffer, item: EventBase) -> None:
        """Keep identifiers and outcomes only, even in content mode."""
        event = {"type": "event", "event_type": item.type}
        for key in (
            "id",
            "created_at",
            "reply_id",
            "tool_call_id",
            "block_id",
            "state",
            "finished_reason",
        ):
            if (value := getattr(item, key, None)) is not None:
                event[key] = value
        if line := self._line(event):
            events.append(line)

    async def on_model_call(
        self,
        agent: "Agent",
        input_kwargs: dict,
        next_handler: Callable[
            ...,
            Awaitable[ChatResponse | AsyncGenerator[ChatResponse, None]],
        ],
    ) -> ChatResponse | AsyncGenerator[ChatResponse, None]:
        """Record a single attempt, including streaming failures."""
        current = self._current.get()
        if current is None or current[0] != id(agent):
            return await next_handler()
        records = current[1]
        messages = input_kwargs.get("messages") or []
        tools = input_kwargs.get("tools") or []
        request = None
        if self._capture:
            request = _encode(
                {"messages": messages, "tools": tools},
                self._limit,
            )
        summary = {
            "type": "model_call",
            "agent_name": agent.name,
            "reply_id": agent.state.reply_id,
            "model_name": getattr(
                input_kwargs.get("current_model"),
                "model",
                None,
            ),
            "started_at": datetime.now(timezone.utc).isoformat(),
            "message_count": len(messages),
            "tool_count": len(tools),
        }
        started = monotonic()

        def finish(
            response: ChatResponse | None = None,
            error: Exception | None = None,
        ) -> None:
            with suppress(Exception):
                summary["index"] = records.seen
                summary["duration_ms"] = round(
                    (monotonic() - started) * 1000,
                    3,
                )
                if error is not None:
                    summary["error_type"] = type(error).__name__
                if response is not None:
                    summary["finished_reason"] = response.finished_reason
                    if response.usage is not None:
                        summary["usage"] = {
                            key: getattr(response.usage, key)
                            for key in (
                                "input_tokens",
                                "output_tokens",
                                "time",
                                "cache_input_tokens",
                                "cache_creation_input_tokens",
                            )
                        }
                if request is not None:
                    record = {**summary, **json.loads(request)}
                    if response is not None:
                        record["response"] = response
                    line = self._line(record, fallback=summary)
                else:
                    if self._capture:
                        summary["truncated"] = True
                    line = self._line(summary)
                records.append(line)

        try:
            result = await next_handler()
        except Exception as exc:
            finish(error=exc)
            raise
        if isinstance(result, ChatResponse):
            finish(result)
            return result

        async def observe() -> AsyncGenerator[ChatResponse, None]:
            final = None
            try:
                async with aclosing(result):
                    async for chunk in result:
                        if chunk.is_last:
                            final = chunk
                        yield chunk
            except Exception as exc:
                finish(error=exc)
                raise
            finish(final)

        return observe()

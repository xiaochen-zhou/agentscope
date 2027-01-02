# -*- coding: utf-8 -*-
"""Integration tests for recording a reply without changing its outcome."""
import asyncio
import json
from contextlib import aclosing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, AsyncGenerator
from unittest import IsolatedAsyncioTestCase

from utils import MockModel
from agentscope.agent import Agent
from agentscope.event import (
    AgentEvent,
    CustomEvent,
    ReplyEndEvent,
    ReplyStartEvent,
    RequireExternalExecutionEvent,
    RequireUserConfirmEvent,
    ToolResultEndEvent,
)
from agentscope.message import (
    TextBlock,
    ToolCallBlock,
    ToolResultState,
    UserMsg,
)
from agentscope.middleware import FlightRecorderMiddleware
from agentscope.model import ChatResponse, ChatUsage, FinishedReason
from agentscope.permission import PermissionBehavior, PermissionDecision
from agentscope.replay import FileStore
from agentscope.tool import FunctionTool, ToolChunk, Toolkit
from agentscope.types import ReplyFinishedReason


def _answer(text: str = "private-answer") -> ChatResponse:
    """Include usage and provider metadata in the final chunk."""
    return ChatResponse(
        content=[TextBlock(id="text", text=text)],
        is_last=True,
        usage=ChatUsage(
            input_tokens=7,
            output_tokens=2,
            time=0.1,
            metadata={"note": "private-usage"},
        ),
    )


def _delta(text: str) -> ChatResponse:
    """A single streaming delta."""
    return ChatResponse(
        content=[TextBlock(id="text", text=text)],
        is_last=False,
    )


def _call(index: int = 0) -> ChatResponse:
    """Ask for a tool with a sensitive argument."""
    return ChatResponse(
        content=[
            ToolCallBlock(
                id=f"call-{index}",
                name="lookup",
                input='{"key":"private-argument"}',
            ),
        ],
        is_last=True,
        usage=ChatUsage(input_tokens=1, output_tokens=index, time=0.1),
    )


async def _lookup(key: str) -> ToolChunk:
    """Report a recoverable failure for the requested key."""
    return ToolChunk(
        content=[TextBlock(text=f"private-result {key}")],
        state=ToolResultState.ERROR,
    )


def _agent(recorder: FlightRecorderMiddleware, responses: list) -> Agent:
    """Use the real reply loop with a scripted model and a local tool."""
    model = MockModel(max_retries=0, context_size=50000)
    model.set_responses(responses)
    tool = FunctionTool(
        _lookup,
        name="lookup",
        description="private-schema",
        permission=PermissionDecision(PermissionBehavior.ALLOW, "allowed"),
    )
    return Agent(
        name="test",
        system_prompt="private-system",
        model=model,
        toolkit=Toolkit(tools=[tool]),
        middlewares=[recorder],
    )


class FlightRecorderTest(IsolatedAsyncioTestCase):
    """Exercise the public middleware and the reply loop."""

    def setUp(self) -> None:
        """Give each test an empty dump directory."""
        # pylint: disable-next=consider-using-with
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def _dump(self) -> list[dict]:
        """Require exactly one readable JSONL file for a failed reply."""
        (path,) = self.root.glob("flight-*.jsonl")
        rows = [json.loads(s) for s in path.read_text("utf-8").splitlines()]
        self.assertEqual(rows[0]["type"], "flight_meta")
        return rows

    async def test_streaming_success(self) -> None:
        """One call spans all deltas, and its public snapshot is detached."""
        recorder = FlightRecorderMiddleware(dump_dir=self.root)
        agent = _agent(recorder, [[_delta("private-answer"), _answer()]])
        msg = await agent.reply(UserMsg("user", "private-prompt"))
        self.assertEqual(msg.get_text_content(), "private-answer")
        self.assertEqual(list(self.root.iterdir()), [])
        (call,) = recorder.last_records
        self.assertEqual(call["model_name"], "mock-model")
        self.assertEqual(call["usage"]["input_tokens"], 7)
        self.assertNotIn("private-", json.dumps(call))
        call["usage"]["input_tokens"] = -1
        self.assertEqual(recorder.last_records[0]["usage"]["input_tokens"], 7)
        tape = recorder.tape
        self.assertNotIn("private-", tape.to_json())
        self.assertEqual(tape.metadata["capture_content"], "false")
        (entry,) = tape.entries
        self.assertEqual(entry.agent_name, "test")
        self.assertEqual(entry.reply_id, msg.id)
        self.assertEqual(entry.index, 0)
        self.assertIsNone(entry.messages)
        self.assertIsNone(entry.response)
        self.assertIsInstance(entry.duration_ms, int)
        self.assertEqual(entry.usage["time"], 0.1)
        entry.usage["input_tokens"] = 123
        self.assertEqual(recorder.tape.entries[0].usage["input_tokens"], 7)

    async def test_model_exception(self) -> None:
        """The same exception reaches the caller, its message stays private."""
        recorder = FlightRecorderMiddleware(dump_dir=self.root)
        error = RuntimeError("private-exception")
        agent = _agent(recorder, [error])
        with self.assertRaises(RuntimeError) as caught:
            await agent.reply(UserMsg("user", "private-prompt"))
        self.assertIs(caught.exception, error)
        rows = self._dump()
        self.assertEqual(rows[0]["reason"], "exception")
        self.assertNotIn("private-", json.dumps(rows))
        (call,) = recorder.last_records
        self.assertEqual(call["error_type"], "RuntimeError")
        self.assertEqual(recorder.tape.entries[0].error, "RuntimeError")
        self.assertNotIn("private-", recorder.tape.to_json())
        calls = [r for r in rows if r["type"] == "model_call"]
        self.assertEqual(calls, recorder.last_records)

    async def test_dump_failure_preserves_model_exception(self) -> None:
        """A file occupying the dump path must not mask a model failure."""
        occupied = self.root / "occupied"
        occupied.touch()
        recorder = FlightRecorderMiddleware(dump_dir=occupied)
        error = RuntimeError("private-exception")
        with self.assertRaises(RuntimeError) as caught:
            await _agent(recorder, [error]).reply(UserMsg("user", "hello"))
        self.assertIs(caught.exception, error)
        self.assertEqual(occupied.read_bytes(), b"")

    async def test_early_close_and_cancel_do_not_dump(self) -> None:
        """Abandoning an unfinished reply is not a failed reply."""
        recorder = FlightRecorderMiddleware(
            dump_dir=self.root,
            dump_on_tool_error=True,
        )
        agent = _agent(recorder, [_call(), _answer()])
        async with aclosing(
            agent.reply_stream(UserMsg("user", "go")),
        ) as stream:
            async for event in stream:
                if event.type == "TOOL_RESULT_END":
                    break
            else:
                self.fail("The tool never finished")
        self.assertEqual(list(self.root.iterdir()), [])
        chunks = [_delta("partial"), asyncio.CancelledError()]
        agent = _agent(recorder, [chunks])
        msg = await agent.reply(UserMsg("user", "go"))
        self.assertEqual(msg.finished_reason, ReplyFinishedReason.INTERRUPTED)
        self.assertEqual(list(self.root.iterdir()), [])

    async def test_stream_failure_keeps_last_fifty_events(self) -> None:
        """A late exception must retain the end of the stream."""
        recorder = FlightRecorderMiddleware(dump_dir=self.root)
        error = RuntimeError("private-exception")
        chunks = [_delta(f"private-{i}") for i in range(60)]
        agent = _agent(recorder, [[*chunks, error]])
        with self.assertRaises(RuntimeError) as caught:
            await agent.reply(UserMsg("user", "private-prompt"))
        self.assertIs(caught.exception, error)
        rows = self._dump()
        self.assertNotIn("private-", json.dumps(rows))
        events = [r["event_type"] for r in rows if r["type"] == "event"]
        self.assertEqual(len(events), 50)
        self.assertEqual(events[0], "TEXT_BLOCK_DELTA")
        self.assertEqual(events[-1], "REPLY_END")
        (call,) = recorder.last_records
        self.assertEqual(call["error_type"], "RuntimeError")

    async def test_recovered_tool_failure_is_opt_in(self) -> None:
        """A failed tool and completed reply are distinct outcomes."""
        for enabled in (False, True):
            recorder = FlightRecorderMiddleware(
                dump_dir=self.root,
                dump_on_tool_error=enabled,
            )
            agent = _agent(recorder, [_call(), _answer()])
            msg = await agent.reply(UserMsg("user", "private-prompt"))
            self.assertEqual(
                msg.finished_reason,
                ReplyFinishedReason.COMPLETED,
            )
            self.assertEqual(len(recorder.last_records), 2)
            self.assertNotIn("private-", json.dumps(recorder.last_records))
            if not enabled:
                self.assertEqual(list(self.root.iterdir()), [])
        rows = self._dump()
        self.assertEqual(rows[0]["reason"], "tool_error")
        self.assertEqual(rows[0]["first_failed_tool_call_id"], "call-0")
        self.assertNotIn("private-", json.dumps(rows))
        self.assertIn("TOOL_RESULT_END", [r.get("event_type") for r in rows])

    async def _observe(
        self,
        *events: AgentEvent,
        dump_on_tool_error: bool = False,
    ) -> None:
        """Drive a synthetic reply and verify event forwarding."""
        recorder = FlightRecorderMiddleware(
            dump_dir=self.root,
            dump_on_tool_error=dump_on_tool_error,
        )
        start = ReplyStartEvent(session_id="s", reply_id="r", name="test")

        async def stream() -> AsyncGenerator[AgentEvent, None]:
            yield start
            for event in events:
                yield event

        reply = recorder.on_reply(_agent(recorder, []), {}, stream)
        self.assertEqual([e async for e in reply], [start, *events])

    async def test_custom_error_with_completed_reply(self) -> None:
        """A TTS failure is recorded without saving the custom payload."""
        await self._observe(
            CustomEvent(name="tts_error", value={"stage": "private-stage"}),
            ReplyEndEvent(session_id="s", reply_id="r"),
        )
        rows = self._dump()
        self.assertEqual(rows[0]["reason"], "custom_error")
        self.assertNotIn("private-stage", json.dumps(rows))

    async def test_missing_end(self) -> None:
        """A started reply ending without a final event is incomplete."""
        await self._observe()
        self.assertEqual(self._dump()[0]["reason"], "missing_end")

    async def test_parked_replies_do_not_dump(self) -> None:
        """Waiting for a user or an external tool is a normal pause."""
        call = ToolCallBlock(id="call", name="lookup", input="{}")
        for prompt in (RequireUserConfirmEvent, RequireExternalExecutionEvent):
            await self._observe(prompt(reply_id="r", tool_calls=[call]))
            self.assertEqual(list(self.root.iterdir()), [])

    async def test_oversized_tool_id_keeps_failure_reason(self) -> None:
        """An oversized identifier must not suppress the entire dump."""
        await self._observe(
            ToolResultEndEvent(
                reply_id="r",
                tool_call_id="x" * 65536,
                state=ToolResultState.ERROR,
            ),
            ReplyEndEvent(session_id="s", reply_id="r"),
            dump_on_tool_error=True,
        )
        meta = self._dump()[0]
        self.assertEqual(meta["reason"], "tool_error")
        self.assertTrue(meta["truncated"])

    async def test_redacted_content(self) -> None:
        """Redact input, tool schemas and output in memory and on disk."""
        recorder = FlightRecorderMiddleware(
            dump_dir=self.root,
            dump_on_tool_error=True,
            capture_content=True,
            redactor=lambda value: value.replace("private-", "masked-"),
        )
        agent = _agent(recorder, [_call(), _answer()])
        msg = await agent.reply(UserMsg("user", "private-prompt"))
        self.assertEqual(msg.get_text_content(), "private-answer")
        first, last = recorder.last_records
        self.assertIn("masked-prompt", json.dumps(first["messages"]))
        self.assertIn("masked-schema", json.dumps(first["tools"]))
        self.assertIn("masked-argument", json.dumps(first["response"]))
        self.assertIn("masked-answer", json.dumps(last["response"]))
        store = FileStore(self.root)
        store.save("example", recorder.tape)
        tape = store.load("example")
        self.assertEqual(tape, recorder.tape)
        self.assertEqual(tape.metadata["capture_content"], "true")
        self.assertEqual(tape.entries[0].messages, first["messages"])
        self.assertEqual(tape.entries[0].tools, first["tools"])
        self.assertEqual(tape.entries[0].response["stop_reason"], "tool_calls")
        self.assertEqual(
            tape.entries[1].response,
            {**last["response"], "stop_reason": "stop"},
        )
        self.assertNotIn("private-", tape.to_json())
        rows = self._dump()
        self.assertNotIn("private-", json.dumps(rows))
        events = [r for r in rows if r["type"] == "event"]
        self.assertNotIn("masked-", json.dumps(events))
        self.assertEqual(
            [r for r in rows if r["type"] == "model_call"],
            recorder.last_records,
        )

    async def test_tape_stop_reason(self) -> None:
        """Preserve incomplete generation when consumed by Go."""
        for reason in (FinishedReason.LENGTH, FinishedReason.CONTENT_FILTER):
            with self.subTest(reason=reason):
                recorder = FlightRecorderMiddleware(capture_content=True)
                answer = _answer()
                answer.finished_reason = reason
                await _agent(recorder, [answer]).reply(UserMsg("user", "hi"))
                (entry,) = recorder.tape.entries
                self.assertEqual(entry.response["finished_reason"], reason)
                self.assertEqual(entry.response["stop_reason"], reason)
                self.assertNotIn(
                    "stop_reason",
                    recorder.last_records[0]["response"],
                )

    async def test_tape_invalid_redacted_usage(self) -> None:
        """A masked token count must not make the whole tape unreadable."""

        def redact(line: str) -> str:
            row = json.loads(line)
            if row.get("index") == 0:
                row["usage"]["input_tokens"] = "masked"
            return json.dumps(row)

        recorder = FlightRecorderMiddleware(redactor=redact)
        await _agent(recorder, [_call(), _answer()]).reply(UserMsg("u", "hi"))
        tape = recorder.tape
        self.assertEqual([entry.index for entry in tape.entries], [1])
        self.assertEqual(tape.metadata["omitted_entries"], "1")

    async def test_broken_redactor(self) -> None:
        """A redactor failure cannot expose content or replace model errors."""

        def fail(value: str) -> str:
            raise ValueError(value)

        recorder = FlightRecorderMiddleware(
            dump_dir=self.root,
            capture_content=True,
            redactor=fail,
        )
        error = RuntimeError("private-exception")
        agent = _agent(recorder, [error])
        with self.assertRaises(RuntimeError) as caught:
            await agent.reply(UserMsg("user", "private-prompt"))
        self.assertIs(caught.exception, error)
        self.assertNotIn("private-", json.dumps(recorder.last_records))
        for path in self.root.iterdir():
            self.assertNotIn("private-", path.read_text("utf-8"))

    async def test_invalid_redacted_json_drops_the_record(self) -> None:
        """Malformed model records cannot fall back to raw captured text."""
        recorder = FlightRecorderMiddleware(
            dump_dir=self.root,
            capture_content=True,
            redactor=lambda line: line[:-1] if "private-" in line else line,
        )
        agent = _agent(recorder, [RuntimeError("private-exception")])
        with self.assertRaises(RuntimeError):
            await agent.reply(UserMsg("user", "private-prompt"))
        self.assertEqual(recorder.last_records, [])
        self.assertEqual(recorder.tape.entries, [])
        self.assertEqual(recorder.tape.metadata["omitted_entries"], "1")
        rows = self._dump()
        self.assertEqual(rows[0]["model_call_count"], 0)
        self.assertNotIn("private-", json.dumps(rows))

    def test_positive_limits(self) -> None:
        """Check positive limits for every buffer setting."""
        for key in ("max_entries", "max_bytes", "max_record_bytes"):
            for limit in (0, -1, True, 1.5):
                with self.subTest(key=key, limit=limit), self.assertRaises(
                    ValueError,
                ):
                    FlightRecorderMiddleware(**{key: limit})

    async def test_call_count_and_record_limit(self) -> None:
        """Keep the newest calls and summarize an oversized UTF-8 reply."""
        recorder = FlightRecorderMiddleware(
            max_entries=2,
            max_record_bytes=5000,
            capture_content=True,
        )
        agent = _agent(recorder, [_call(), _call(1), _answer("峰" * 2000)])
        await agent.reply(UserMsg("user", "hello"))
        previous, last = recorder.last_records
        self.assertEqual(previous["usage"]["output_tokens"], 1)
        self.assertEqual(last["usage"]["output_tokens"], 2)
        self.assertTrue(last["truncated"])
        self.assertNotIn("response", last)
        tape = recorder.tape
        self.assertEqual([e.index for e in tape.entries], [1, 2])
        self.assertEqual(tape.metadata["omitted_entries"], "1")
        self.assertGreaterEqual(int(tape.metadata["truncated_entries"]), 1)
        self.assertIsNone(tape.entries[-1].response)

    async def test_separate_byte_limits(self) -> None:
        """Measure actual JSONL bytes in each buffer including line breaks."""
        recorder = FlightRecorderMiddleware(
            dump_dir=self.root,
            dump_on_tool_error=True,
            max_bytes=700,
        )
        agent = _agent(recorder, [_call(), _call(1), _call(2), _answer()])
        await agent.reply(UserMsg("user", "hello"))
        (path,) = self.root.glob("flight-*.jsonl")
        lines = path.read_bytes().splitlines(keepends=True)
        for kind in ("model_call", "event"):
            kept = [line for line in lines if json.loads(line)["type"] == kind]
            self.assertTrue(kept)
            self.assertLessEqual(sum(map(len, kept)), 700)
            self.assertEqual(json.loads(lines[0])[f"{kind}_count"], len(kept))
        self.assertLess(len(recorder.last_records), 4)

    async def test_concurrent_replies(self) -> None:
        """Two agents sharing a recorder must keep separate reply histories."""
        recorder = FlightRecorderMiddleware(
            dump_dir=self.root,
            capture_content=True,
        )
        barrier = asyncio.Barrier(2)

        class FailingModel(MockModel):
            """Hold both model calls open at the same time."""

            async def _call_api(
                self,
                *args: Any,
                **kwargs: Any,
            ) -> ChatResponse:
                await barrier.wait()
                raise RuntimeError("failure")

        async def run(label: str) -> None:
            agent = Agent(
                name=label,
                system_prompt="test",
                model=FailingModel(model=label, max_retries=0),
                middlewares=[recorder],
            )
            with self.assertRaisesRegex(RuntimeError, "failure"):
                await agent.reply(UserMsg("user", label))

        async with asyncio.timeout(5):
            await asyncio.gather(run("alpha"), run("bravo"))
        files = list(self.root.glob("flight-*.jsonl"))
        self.assertEqual(len(files), 2)
        names = set()
        for path in files:
            rows = [json.loads(s) for s in path.read_bytes().splitlines()]
            (call,) = [r for r in rows if r["type"] == "model_call"]
            names.add(call["model_name"])
            self.assertIn(call["model_name"], json.dumps(call["messages"]))
            ids = {r["reply_id"] for r in rows}
            self.assertEqual(ids, {rows[0]["reply_id"]})
        self.assertEqual(names, {"alpha", "bravo"})
        self.assertEqual(len(recorder.last_records), 1)

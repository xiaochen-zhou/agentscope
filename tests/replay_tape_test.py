# -*- coding: utf-8 -*-
"""Contract tests for portable model recordings."""
import json
from unittest import TestCase

from agentscope.replay import Entry, Tape


def _call(index: int) -> dict:
    """A model call shaped like AgentScope Go's replay.Entry."""
    return {
        "index": index,
        "agent_name": "订单助手",
        "model_name": "mock",
        "messages": [{"role": "user", "content": [{"text": "订单"}]}],
        "response": {
            "content": [{"type": "text", "text": "部分内容"}],
            "is_last": False,
            "stop_reason": "length",
        },
        "timestamp": "2026-05-01T12:34:56.123456789+08:00",
        "duration_ms": 12,
    }


class ReplayTapeTest(TestCase):
    """Preserve portable payloads and reject ambiguous recordings."""

    def test_go_tape_round_trip(self) -> None:
        """Preserve nanoseconds, provider fields, errors and sparse indices."""
        first = {
            **_call(2),
            "reply_id": "r",
            "usage": {
                "input_tokens": 3,
                "total_input_tokens": 5,
                "time": 0.125,
                "metadata": {"provider": "test"},
            },
            "tools": [{"type": "function", "function": {"name": "orders"}}],
            "error": "interrupted",
        }
        last = {
            **_call(5),
            "messages": None,
            "response": None,
            "error": "timeout",
        }
        original = {
            "version": "1.0",
            "metadata": {"fixture": "synthetic"},
            "entries": [first, last],
        }
        tape = Tape.from_json(json.dumps(original).encode())
        self.assertIsInstance(tape.entries[0], Entry)
        self.assertEqual(json.loads(tape.to_json()), original)
        self.assertEqual(Tape.from_json(tape.to_json()), tape)

    def test_empty_tapes(self) -> None:
        """A nil entries slice and an empty one both represent no calls."""
        tape = Tape.from_json('{"version":"1.0","entries":null}')
        self.assertEqual(tape, Tape())
        tape.metadata["name"] = "local"
        tape.entries.append(Entry(**_call(0)))
        self.assertEqual(
            json.loads(Tape().to_json()),
            {
                "version": "1.0",
                "entries": [],
            },
        )

    def test_invalid_envelopes(self) -> None:
        """Do not treat a flight log or another version as an empty tape."""
        for data in (
            "{}",
            '{"type":"flight_meta"}',
            '{"version":"2.0","entries":[]}',
            '{"version":"1.0","entries":[],"metadata":{"attempt":1}}',
        ):
            with self.subTest(data=data), self.assertRaises(ValueError):
                Tape.from_json(data)

    def test_invalid_model_calls(self) -> None:
        """Reject invalid times and non-portable numbers."""
        invalid_fields: tuple[dict, ...] = (
            {"timestamp": "2026-02-30T10:00:00Z"},
            {"timestamp": "2026-01-01T10:00:00"},
            {"duration_ms": 0.5},
            {"duration_ms": -1},
            {"duration_ms": 2**63},
            {"index": True},
            {"index": -1},
            {"usage": {"input_tokens": "masked"}},
            {"usage": {"cache_input_tokens": True}},
            {"usage": {"time": "0.1"}},
            {"response": {"usage": {"output_tokens": 2**63}}},
            {"response": {"usage": "masked"}},
            {"response": {"logprobs": [float("nan")]}},
        )
        for invalid in invalid_fields:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                Entry(**{**_call(0), **invalid})

    def test_validate_order_on_load_and_save(self) -> None:
        """Appends cannot silently reorder the recording at export."""
        for other in (0, 1):
            calls = [Entry(**_call(i)) for i in (1, other)]
            with self.subTest(other=other):
                with self.assertRaises(ValueError):
                    Tape(entries=calls)
                tape = Tape()
                tape.entries.extend(calls)
                with self.assertRaises(ValueError):
                    tape.to_json()

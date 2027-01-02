# -*- coding: utf-8 -*-
"""Versioned recordings of model requests and responses."""
import json
from datetime import datetime
from itertools import pairwise
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

_CONFIG = ConfigDict(
    extra="forbid",
    strict=True,
    allow_inf_nan=False,
    revalidate_instances="always",
)
_NonNegativeInt64 = Annotated[int, Field(ge=0, le=2**63 - 1)]
_Object = dict[str, JsonValue]
_TOKEN_COUNTS = {
    "input_tokens",
    "output_tokens",
    "cache_input_tokens",
    "cache_creation_input_tokens",
    "total_input_tokens",
}
_RFC3339 = (
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(\.[0-9]{1,9})?(Z|[+-]([01][0-9]|2[0-3]):[0-5][0-9])$"
)


class Entry(BaseModel):
    """One model call in a tape.

    Payloads remain JSON objects so provider extensions and partial responses
    accompanying an error survive a round trip. The timestamp is an RFC 3339
    string to preserve the original UTC offset and nanosecond precision.
    """

    model_config = _CONFIG

    index: _NonNegativeInt64
    agent_name: str
    model_name: str
    reply_id: str | None = Field(None, exclude_if=lambda v: v is None)
    messages: list[_Object] | None = None
    tools: list[_Object] | None = Field(None, exclude_if=lambda v: v is None)
    response: _Object | None = None
    usage: _Object | None = Field(None, exclude_if=lambda v: v is None)
    error: str | None = Field(None, exclude_if=lambda v: v is None)
    timestamp: str = Field(pattern=_RFC3339)
    duration_ms: _NonNegativeInt64

    @field_validator("timestamp")
    @classmethod
    def _valid_time(cls, value: str) -> str:
        """Check calendar dates and clock ranges without rounding the input."""
        datetime.fromisoformat(value)
        return value

    @model_validator(mode="after")
    def _valid_usage(self) -> Self:
        """Go decodes both usage objects into ChatUsage. Keep extensions."""
        for usage in (self.usage, (self.response or {}).get("usage")):
            if usage is None:
                continue
            if not isinstance(usage, dict):
                raise ValueError("Expected a usage object")
            for key in _TOKEN_COUNTS.intersection(usage):
                value = usage[key]
                if type(value) is not int or not 0 <= value < 2**63:
                    raise ValueError(f"Invalid token count for {key}")
            if "time" in usage and type(usage["time"]) not in (int, float):
                raise ValueError("Expected a numeric usage time")
        return self


class Tape(BaseModel):
    """An ordered recording of model calls in the Go replay 1.0 format.

    Indexes can start above zero or have gaps after records are discarded.
    """

    model_config = _CONFIG

    version: Literal["1.0"] = "1.0"
    metadata: dict[str, str] = Field(
        default_factory=dict,
        exclude_if=lambda v: not v,
    )
    entries: list[Entry] = Field(default_factory=list)

    @field_validator("entries")
    @classmethod
    def _in_order(cls, entries: list[Entry]) -> list[Entry]:
        """Keep the recorded order without renumbering calls."""
        if any(a.index >= b.index for a, b in pairwise(entries)):
            raise ValueError("Entry indexes must be strictly increasing")
        return entries

    @classmethod
    def from_json(cls, data: str | bytes) -> Self:
        """Load an explicit tape envelope and normalize Go's nil slice."""
        # Python-mode validation applies allow_inf_nan to nested JsonValue.
        obj = json.loads(data)
        if (
            not isinstance(obj, dict)
            or not {"version", "entries"} <= obj.keys()
        ):
            raise ValueError("A tape requires version and entries")
        if obj["entries"] is None:
            obj["entries"] = []
        return cls.model_validate(obj)

    def to_json(self) -> str:
        """Revalidate mutable entries and payloads before serialization."""
        return self.model_validate(self).model_dump_json()

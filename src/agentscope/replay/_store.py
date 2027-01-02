# -*- coding: utf-8 -*-
"""Optional local storage for named replay tapes."""
import os
from collections.abc import Iterable
from contextlib import ExitStack
from pathlib import Path
from stat import S_ISREG
from tempfile import NamedTemporaryFile
from typing import Protocol

from ._tape import Tape


class Store(Protocol):
    """Synchronous storage for replay tapes, addressed by name."""

    def save(self, name: str, tape: Tape) -> None:
        """Save a tape, replacing any previous tape with this name."""

    def load(self, name: str) -> Tape:
        """Read and validate a previously saved tape."""

    def list(self) -> list[str]:
        """Return the available tape names."""


def _write_atomic(path: Path, lines: Iterable[bytes]) -> None:
    """Close a private temporary file before publishing it in one rename."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with ExitStack() as cleanup:
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            cleanup.callback(temporary.unlink, missing_ok=True)
            stream.writelines(lines)
        temporary.replace(path)


def _valid_name(name: str) -> bool:
    """Accept one filename component on either POSIX or Windows."""
    return (
        isinstance(name, str)
        and bool(name.strip())
        and name not in (".", "..")
        and not any(char in name for char in "/\\:\0")
    )


def _open_tape(path: str, flags: int) -> int:
    """Also reject links swapped in after the path check where supported."""
    return os.open(path, flags | getattr(os, "O_NOFOLLOW", 0))


class FileStore:
    """Store each tape as a private Unicode-named JSON file.

    The directory is created on initialization. Names omit the .json extension.
    Subdirectories, symbolic links and special files are excluded.
    """

    def __init__(self, directory: str | Path) -> None:
        """Create the directory if it does not exist."""
        self._directory = Path(directory).resolve()
        self._directory.mkdir(mode=0o700, parents=True, exist_ok=True)

    def _checked_directory(self) -> Path:
        """Reject a directory redirected since the store was opened."""
        if self._directory.resolve() != self._directory:
            raise ValueError("Tape directory has changed")
        return self._directory

    def _path(self, name: str) -> Path:
        """Accept only a new or regular file directly inside the store."""
        if not _valid_name(name):
            raise ValueError("Expected a nonempty tape name without a path")
        path = self._checked_directory() / f"{name}.json"
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            return path
        if not S_ISREG(mode):
            raise ValueError("Expected a regular tape file")
        return path

    def save(self, name: str, tape: Tape) -> None:
        """Atomically replace a tape after successful serialization."""
        _write_atomic(self._path(name), (tape.to_json().encode("utf-8"),))

    def load(self, name: str) -> Tape:
        """Read a tape, propagating missing file and validation errors."""
        with open(self._path(name), "rb", opener=_open_tape) as stream:
            return Tape.from_json(stream.read())

    def list(self) -> list[str]:
        """List regular JSON files by sorted tape name without parsing them."""
        with os.scandir(self._checked_directory()) as entries:
            return sorted(
                entry.name[:-5]
                for entry in entries
                if entry.name.endswith(".json")
                and _valid_name(entry.name[:-5])
                and entry.is_file(follow_symlinks=False)
            )

# -*- coding: utf-8 -*-
"""Tests for storing replay tapes in a local directory."""
import os
from pathlib import Path
from stat import S_IMODE
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from agentscope.replay import FileStore, Store, Tape


class FileStoreTest(TestCase):
    """Exercise the store on a real filesystem."""

    def setUp(self) -> None:
        """Give each store a new directory to create."""
        # pylint: disable-next=consider-using-with
        root = self.enterContext(TemporaryDirectory())
        self.directory = Path(root) / "nested" / "tapes"
        self.store: Store = FileStore(self.directory)

    def test_round_trip_and_replace(self) -> None:
        """A second store sees the complete tape and later replacements."""
        name = "订单 01.v2"
        original = Tape(metadata={"run": "初次"})
        self.store.save(name, original)
        path = self.directory / f"{name}.json"
        self.assertEqual(Tape.from_json(path.read_bytes()), original)
        other = FileStore(str(self.directory))
        self.assertEqual(other.load(name), original)
        other.save(name, Tape())
        self.assertEqual(self.store.load(name), Tape())
        self.assertEqual(self.store.list(), [name])
        if os.name == "posix":
            self.assertEqual(S_IMODE(path.stat().st_mode), 0o600)

    def test_list_only_regular_tapes(self) -> None:
        """Ignore unrelated files, directories and invalid names."""
        self.assertEqual(self.store.list(), [])
        for name in ("z", "a.b", "a"):
            self.store.save(name, Tape())
        (self.directory / "folder.json").mkdir()
        (self.directory / "events.jsonl").touch()
        (self.directory / ".json").touch()
        if hasattr(os, "mkfifo"):
            os.mkfifo(self.directory / "pipe.json")
        self.assertEqual(self.store.list(), ["a", "a.b", "z"])

    def test_load_errors(self) -> None:
        """Distinguish missing files from invalid recordings."""
        with self.assertRaises(FileNotFoundError):
            self.store.load("unknown")
        path = self.directory / "broken.json"
        for data in ("{", "{}", '{"version":"9.0","entries":[]}'):
            path.write_text(data, encoding="utf-8")
            with self.subTest(data=data), self.assertRaises(ValueError):
                self.store.load("broken")

    def test_invalid_names(self) -> None:
        """Both operations require one nonempty name, never a path."""
        for name in (
            "",
            " ",
            ".",
            "..",
            "./child",
            "child/",
            "folder/run",
            "../outside",
            r"..\outside",
            r"C:\outside",
            "C:outside",
            str(self.directory.parent / "outside"),
            "nul\0byte",
        ):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    self.store.save(name, Tape())
                with self.assertRaises(ValueError):
                    self.store.load(name)
        self.assertEqual(list(self.directory.iterdir()), [])

    @skipUnless(os.name == "posix", "Requires symbolic links")
    def test_links_are_not_tapes(self) -> None:
        """Never read or overwrite a target outside the directory."""
        target = self.directory.parent / "original.json"
        data = Tape(metadata={"run": "outside"}).to_json()
        target.write_text(data, encoding="utf-8")
        link = self.directory / "link.json"
        link.symlink_to(target)
        self.assertEqual(self.store.list(), [])
        with self.assertRaises(ValueError):
            self.store.load("link")
        with self.assertRaises(ValueError):
            self.store.save("link", Tape())
        self.assertEqual(target.read_text(encoding="utf-8"), data)
        self.assertTrue(link.is_symlink())

    @skipUnless(os.name == "posix", "Requires symbolic links")
    def test_redirected_directory(self) -> None:
        """Replacing the store directory with a link cannot redirect saves."""
        outside = self.directory.parent / "other"
        outside.mkdir()
        self.directory.rmdir()
        self.directory.symlink_to(outside, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.store.save("demo", Tape())
        with self.assertRaises(ValueError):
            self.store.load("demo")
        with self.assertRaises(ValueError):
            self.store.list()
        self.assertEqual(list(outside.iterdir()), [])

    def test_failed_replace_preserves_previous_tape(self) -> None:
        """A failed commit leaves only the previous recording."""
        original = Tape(metadata={"run": "original"})
        self.store.save("demo", original)
        with patch.object(Path, "replace", side_effect=OSError("failed")):
            with self.assertRaisesRegex(OSError, "failed"):
                self.store.save("demo", Tape())
        self.assertEqual(self.store.load("demo"), original)
        self.assertEqual(
            list(self.directory.iterdir()),
            [self.directory / "demo.json"],
        )

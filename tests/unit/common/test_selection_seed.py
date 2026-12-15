# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

import os
import stat
import tempfile
from pathlib import Path

import pytest
from hypothesis import given, settings, strategies as st

from dnn_benchmarking.common.work_dir import seed_files, seed_selection_state


_names = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-", min_size=1, max_size=12
)
_records = st.dictionaries(_names, st.binary(max_size=128), min_size=1, max_size=8)


@settings(max_examples=35, deadline=None)
@given(_records)
def test_seed_copies_are_writable_and_digest_is_order_independent(records):
    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        first, second, output = root / "first", root / "second", root / "output"
        first.mkdir()
        second.mkdir()
        output.mkdir()
        for name, content in records.items():
            path = first / f"{name}.udb"
            path.write_bytes(content)
            path.chmod(0o444)
        for name, content in reversed(list(records.items())):
            (second / f"{name}.udb").write_bytes(content)
        (first / "ignored").write_bytes(b"ignore")
        (output / "stale.udb").write_bytes(b"stale")
        before = {
            path.name: (path.read_bytes(), path.stat().st_mode)
            for path in first.iterdir()
        }
        digest = seed_selection_state(first, output)
        assert set(p.name for p in output.iterdir()) == {
            f"{name}.udb" for name in records
        }
        for name, content in records.items():
            copied = output / f"{name}.udb"
            assert copied.read_bytes() == content
            assert copied.stat().st_mode & stat.S_IWUSR
            assert not os.path.samefile(first / copied.name, copied)
        assert before == {
            path.name: (path.read_bytes(), path.stat().st_mode)
            for path in first.iterdir()
        }
        assert seed_selection_state(second, output) == digest
        name = next(iter(records))
        (second / f"{name}.udb").write_bytes(records[name] + b"x")
        assert seed_selection_state(second, output) != digest
        (second / f"{name}.udb").write_bytes(records[name])
        (second / f"{name}.udb").rename(second / f"{name}.udb.txt")
        assert seed_selection_state(second, output) != digest


@settings(max_examples=35, deadline=None)
@given(
    _names, st.sampled_from([".ufdb.txt", ".udb.txt", ".udb", ".txt", ".udb.bak", ""])
)
def test_filename_matching(name, suffix):
    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        (root / "baseline.udb").write_bytes(b"baseline")
        path = root / (name + suffix)
        path.write_bytes(b"data")
        matched = {item.name for item in seed_files(root)}
        assert (path.name in matched) == (suffix in {".ufdb.txt", ".udb.txt", ".udb"})


@pytest.mark.parametrize("kind", ["directory", "symlink", "fifo"])
def test_non_regular_matching_entries_are_rejected(tmp_path, kind):
    entry = tmp_path / "bad.udb"
    if kind == "directory":
        entry.mkdir()
    elif kind == "symlink":
        entry.symlink_to(tmp_path / "missing")
    elif hasattr(os, "mkfifo"):
        os.mkfifo(entry)
    else:
        pytest.skip("FIFO is not supported")
    with pytest.raises(ValueError, match="not a regular file"):
        seed_files(tmp_path)

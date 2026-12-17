# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Unit tests for tools/ai/skills/dnn-benchmarking-review/leak_sweep.py."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest

_SKILL_DIR = (
    Path(__file__).resolve().parents[2]
    / "tools"
    / "ai"
    / "skills"
    / "dnn-benchmarking-review"
)


@pytest.fixture(scope="module")
def sweep():
    spec = importlib.util.spec_from_file_location(
        "leak_sweep", _SKILL_DIR / "leak_sweep.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write(path: Path, data: bytes | str) -> Path:
    if isinstance(data, str):
        data = data.encode("utf-8")
    path.write_bytes(data)
    return path


def _run(sweep, capsys, *argv) -> tuple[int, list[str], str]:
    code = sweep.main([str(a) for a in argv])
    cap = capsys.readouterr()
    return code, cap.out.splitlines(), cap.err


def _pattern_line(regex_prefix: str) -> int:
    """1-based line in leak-patterns.txt of the pattern starting with regex_prefix."""
    lines = (_SKILL_DIR / "leak-patterns.txt").read_text(encoding="utf-8").splitlines()
    return next(i for i, s in enumerate(lines, 1) if s.startswith(regex_prefix))


def test_clean_file_exits_zero(sweep, capsys, tmp_path):
    f = _write(tmp_path / "clean.txt", "hello world\n")
    code, out, _ = _run(sweep, capsys, f)
    assert code == 0
    assert out == []


def test_hit_exits_one(sweep, capsys, tmp_path):
    f = _write(tmp_path / "hit.txt", "ssh MYHOST.corp now\n")
    code, out, _ = _run(sweep, capsys, f)
    assert code == 1
    assert out == [f"{f}:1: MYHOST.corp"]


def test_missing_file_exits_two(sweep, capsys, tmp_path):
    missing = tmp_path / "absent.txt"
    code, out, err = _run(sweep, capsys, missing)
    assert code == 2
    assert out == []
    assert err.startswith("leak_sweep: ")
    assert "absent.txt" in err


def test_malformed_utf8_exits_two_naming_file(sweep, capsys, tmp_path):
    f = _write(tmp_path / "bad.txt", b"abc \xff\n")
    code, out, err = _run(sweep, capsys, f)
    assert code == 2
    assert out == []
    assert err.startswith("leak_sweep: ")
    assert "bad.txt" in err


def test_utf16_bom_with_odd_trailing_byte_exits_two_naming_file(
    sweep, capsys, tmp_path
):
    f = _write(
        tmp_path / "odd16.txt",
        b"\xff\xfe" + "host.corp\n".encode("utf-16-le") + b"x",
    )
    code, out, err = _run(sweep, capsys, f)
    assert code == 2
    assert out == []
    assert err.startswith("leak_sweep: ")
    assert "odd16.txt" in err


def test_valid_utf16_bom_file_is_scanned(sweep, capsys, tmp_path):
    f = _write(tmp_path / "ok16.txt", "host.corp\n".encode("utf-16"))
    assert f.read_bytes()[:2] == b"\xff\xfe"
    code, out, _ = _run(sweep, capsys, f)
    assert code == 1
    assert out == [f"{f}:1: host.corp"]


def test_credential_hit_is_redacted(sweep, capsys, tmp_path):
    token = "ghp_" + "aB3dE5gH7jK9mN1pQ3sT5vW7yZ0123"[:30]
    assert len(token) == 34
    f = _write(tmp_path / "cred.txt", f"value {token}\n")
    code, out, _ = _run(sweep, capsys, f)
    line = _pattern_line("(ghp|gho")
    assert code == 1
    assert out == [f"{f}:1: ghp_... (leak-patterns.txt:{line})"]
    assert token not in "\n".join(out)


def test_credential_overlap_reports_only_redacted_hit(sweep, capsys, tmp_path):
    f = _write(tmp_path / "url.txt", "see https://user:pass@host.example/x\n")
    code, out, _ = _run(sweep, capsys, f)
    line = _pattern_line("(?i)(?<![A-Za-z0-9+.-])[a-z][a-z0-9+.-]*://")
    assert code == 1
    assert out == [f"{f}:1: http... (leak-patterns.txt:{line})"]


def test_terms_match_on_boundaries(sweep, capsys, tmp_path):
    terms = _write(tmp_path / "terms.txt", "foo\n")
    f = _write(tmp_path / "t.txt", "foo_job.py\nx-foo.\nfoobar\n")
    code, out, _ = _run(sweep, capsys, "--terms", terms, f)
    assert code == 1
    assert out == [f"{f}:1: foo", f"{f}:2: foo"]


def test_indented_comment_in_terms_is_not_a_term(sweep, capsys, tmp_path):
    terms = _write(tmp_path / "terms.txt", "  # comment\nfoo\n")
    f = _write(tmp_path / "t.txt", "# comment\n")
    code, out, err = _run(sweep, capsys, "--terms", terms, f)
    assert code == 0
    assert out == []
    assert "terms: 1 loaded" in err


def test_output_mode_allow_lists_pattern_hits_only(sweep, capsys, tmp_path):
    allow = [
        re.compile(s.strip())
        for s in (_SKILL_DIR / "leak-allow.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if s.strip() and not s.lstrip().startswith("#")
    ]
    assert any(a.fullmatch("DB-12") for a in allow)
    f = _write(tmp_path / "id.txt", "see DB-12\n")

    code, out, _ = _run(sweep, capsys, f)
    assert code == 1
    assert out == [f"{f}:1: DB-12"]

    code, out, _ = _run(sweep, capsys, "--output", f)
    assert code == 0
    assert out == []

    terms = _write(tmp_path / "terms.txt", "DB-12\n")
    code, out, _ = _run(sweep, capsys, "--output", "--terms", terms, f)
    assert code == 1
    assert out == [f"{f}:1: DB-12"]


def test_output_mode_never_allows_credentials(sweep, capsys, tmp_path):
    token = "ghp_" + "a" * 30
    f = _write(tmp_path / "cred.txt", f"{token}\n")
    code, out, _ = _run(sweep, capsys, "--output", f)
    assert code == 1
    assert len(out) == 1
    assert out[0].startswith(f"{f}:1: ghp_... (leak-patterns.txt:")


@pytest.mark.parametrize("host", ["MYHOST.CORP", "Node01.local"])
def test_uppercase_and_mixed_case_hostnames_hit_whole(sweep, capsys, tmp_path, host):
    f = _write(tmp_path / "h.txt", f"ssh {host} now\n")
    code, out, _ = _run(sweep, capsys, f)
    assert code == 1
    assert out == [f"{f}:1: {host}"]

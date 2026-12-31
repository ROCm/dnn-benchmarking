#!/usr/bin/env python3
"""Sweep text that a dnn-benchmarking review publishes for private details.

Usage: leak_sweep.py [--output] [--terms FILE] FILE [FILE ...]

Reads leak-patterns.txt (regexes) beside this script. Without --output every match is a hit: use
that for a PR's diff and text. --output also reads leak-allow.txt (tokens that are not hits), for
review output and PR-body drafts this skill writes; it suppresses only non-credential matches of
leak-patterns.txt, never a credential hit or a --terms hit. --terms names a file of private words
(case-insensitive, one per line; a line starting with `#` after leading blanks is a comment) kept
outside the repository. A term matches where no letter or
digit touches it on either side, so `_`, `-` and `.` are boundaries: `term_job.py` hits, `terms`
does not. Prints one `<file>:<line>: <token>` per hit; a credential hit prints its first 4
characters, `...` and the pattern's line in leak-patterns.txt. Every file is UTF-8 or UTF-16 (with
a BOM) text, decoded strictly. Exit 0: clean. Exit 1: hits. Exit 2: usage, I/O or encoding error.
"""

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# In leak-patterns.txt the patterns above this comment line are credential patterns.
CREDENTIALS_END = "#@credentials-end"


def _read(path: Path) -> str:
    """Strictly decode a UTF-8 or BOM-marked UTF-16 file; any decoded NUL is an error.

    A UTF-32 file (BOM or not) decodes to NUL-bearing text, so it is an error, never a clean sweep.
    """
    data = Path(path).read_bytes()
    try:
        if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
            text = data.decode("utf-16")
        else:
            text = data.decode("utf-8-sig")
        if "\0" in text:
            raise UnicodeError("not UTF-8 or UTF-16 text")
        return text
    except UnicodeError as e:
        raise UnicodeError(f"{path}: {e}") from e


def _lines(path: Path) -> list[str]:
    text = _read(path)
    return [
        s for raw in text.splitlines() if (s := raw.strip()) and not s.startswith("#")
    ]


# Pattern kinds: a credential pattern, a leak-patterns.txt pattern, a --terms word.
CREDENTIAL, LEAK, TERM = "credential", "leak", "term"


def _patterns(path: Path) -> list[tuple[re.Pattern, int, str]]:
    """(regex, line number in the file, kind) for each pattern."""
    out = []
    kind = CREDENTIAL
    for n, raw in enumerate(_read(path).splitlines(), 1):
        s = raw.strip()
        if s == CREDENTIALS_END:
            kind = LEAK
        elif s and not s.startswith("#"):
            out.append((re.compile(s), n, kind))
    return out


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="leak_sweep.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument(
        "--terms", type=Path, metavar="FILE", help="file of private words"
    )
    parser.add_argument(
        "--output",
        action="store_true",
        help="apply leak-allow.txt (review output only)",
    )
    parser.add_argument("files", nargs="+", metavar="FILE", help="text files to sweep")
    ns = parser.parse_args(argv)  # a usage error prints to stderr and exits 2
    terms_file, args = ns.terms, ns.files
    try:
        patterns = _patterns(HERE / "leak-patterns.txt")
        allow = (
            [re.compile(p) for p in _lines(HERE / "leak-allow.txt")]
            if ns.output
            else []
        )
        terms = _lines(terms_file) if terms_file else []
    except (OSError, UnicodeError, re.error) as e:
        print(f"leak_sweep: {e}", file=sys.stderr)
        return 2
    patterns += [
        (re.compile(rf"(?i)(?<![A-Za-z0-9]){re.escape(t)}(?![A-Za-z0-9])"), 0, TERM)
        for t in terms
    ]
    hits = 0
    for path in args:
        try:
            text = _read(Path(path))
        except (OSError, UnicodeError) as e:
            print(f"leak_sweep: {e}", file=sys.stderr)
            return 2
        for n, line in enumerate(text.splitlines(), 1):
            # token -> -(pattern line) for a credential hit (redacted on output), 1 for a --terms
            # hit, else 0 for a leak-patterns.txt hit
            tokens: dict[str, int] = {}
            plain: list[tuple[str, int, int, str]] = []
            secret_spans: list[tuple[int, int]] = []
            for p, pat_line, kind in patterns:
                for m in p.finditer(line):
                    tok = m.group(0).strip()
                    if kind == CREDENTIAL:
                        tokens[tok] = -pat_line
                        secret_spans.append(m.span())
                    else:
                        plain.append((tok, *m.span(), kind))
            for tok, start, end, kind in plain:
                # A match that overlaps a credential match is reported by the redacted hit only.
                if any(start < e and s < end for s, e in secret_spans):
                    continue
                if kind == TERM:
                    if tokens.get(tok, 0) >= 0:
                        tokens[tok] = 1
                else:
                    tokens.setdefault(tok, 0)
            for tok, v in tokens.items():
                # Only a leak-patterns.txt hit can be allowed. Trailing sentence punctuation is not
                # part of an allowed token ("AGENTS.md:167,").
                if not tok or (
                    v == 0 and any(a.fullmatch(tok.rstrip(".,;:")) for a in allow)
                ):
                    continue
                if v < 0:
                    print(f"{path}:{n}: {tok[:4]}... (leak-patterns.txt:{-v})")
                else:
                    print(f"{path}:{n}: {tok}")
                hits += 1
    mode = "output (allow-list on)" if ns.output else "diff (no allow-list)"
    terms_note = f"{len(terms)} loaded" if terms else "none"
    print(
        f"sweep: {len(args)} file(s), {hits} hit(s), mode: {mode}, terms: {terms_note}",
        file=sys.stderr,
    )
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

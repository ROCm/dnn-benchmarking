#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Audit graph corpora for canonical duplicates and MIOpen DB key collisions.

Accepts local JSON files, local directories (recursive), and ``s3://`` graph
store prefixes (synced via :func:`dnn_benchmarking.graph.store.sync`).

Exit codes:
  0: No canonical duplicates and no standalone MIOpen DB collisions.
  1: One or more duplicates or collisions were found.
  2: Invalid CLI arguments or unreadable input.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, List, Mapping, Optional, Sequence, Tuple

from dnn_benchmarking.common.exceptions import GraphLoadError
from dnn_benchmarking.graph import store
from dnn_benchmarking.graph.integrity import audit_graphs


def _load_json_object(path: Path) -> Mapping[str, Any]:
    parsed = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"{path}: expected a JSON object, got {type(parsed).__name__}")
    return parsed


def _load_sources(
    inputs: Sequence[str], *, cache_dir: Optional[Path]
) -> List[Tuple[str, Mapping[str, Any]]]:
    entries: List[Tuple[str, Mapping[str, Any]]] = []
    temp_cache: Optional[tempfile.TemporaryDirectory[str]] = None
    try:
        for item in inputs:
            if store.is_store_url(item):
                if cache_dir is None:
                    if temp_cache is None:
                        temp_cache = tempfile.TemporaryDirectory(
                            prefix="dnn-bench-store-audit-"
                        )
                    root = Path(temp_cache.name)
                else:
                    root = cache_dir
                synced = store.sync(item, root)
                if synced.rejected:
                    sample = ", ".join(synced.rejected[:5])
                    raise ValueError(
                        f"store {item} has {len(synced.rejected)} rejected object(s) "
                        f"(hash mismatch or invalid JSON): {sample}"
                    )
                if not synced.paths and not synced.tombstoned:
                    raise ValueError(f"no graph JSON objects found in store: {item}")
                for path in sorted(synced.paths):
                    entries.append((path.name, _load_json_object(path)))
                continue

            path = Path(item)
            if path.is_dir():
                files = sorted(path.rglob("*.json"))
            elif path.is_file():
                files = [path]
            else:
                raise ValueError(f"path does not exist: {item}")

            if not files:
                raise ValueError(f"no graph JSON files found under: {item}")

            for file_path in files:
                label = (
                    str(file_path.relative_to(path))
                    if path.is_dir()
                    else str(file_path)
                )
                entries.append((label, _load_json_object(file_path)))
    finally:
        if temp_cache is not None:
            temp_cache.cleanup()
    return entries


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check hipDNN graphs for duplicates and MIOpen DB key collisions."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Graph JSON files, directories, or s3://BUCKET/PREFIX/ store URLs.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Local cache directory for s3:// graph store syncs (default: temp dir).",
    )
    parser.add_argument(
        "--strict-fusion-overlap",
        action="store_true",
        help="Also fail when a standalone conv shares a MIOpen key with a fused graph.",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=20,
        help="Maximum collision groups printed per category (default: 20).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Write the full machine-readable audit report to PATH.",
    )
    parser.add_argument(
        "--markdown-summary",
        type=Path,
        default=None,
        help="Append a Markdown summary table (e.g. $GITHUB_STEP_SUMMARY) to PATH.",
    )
    args = parser.parse_args(argv)

    try:
        entries = _load_sources(args.inputs, cache_dir=args.cache_dir)
    except (OSError, ValueError, json.JSONDecodeError, GraphLoadError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    report = audit_graphs(entries)
    print(
        report.format_report(
            max_examples=args.max_examples,
            strict_fusion_overlap=args.strict_fusion_overlap,
        )
    )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
    if args.markdown_summary is not None:
        args.markdown_summary.parent.mkdir(parents=True, exist_ok=True)
        with args.markdown_summary.open("a", encoding="utf-8") as fh:
            fh.write(
                report.format_markdown_summary(
                    max_examples=args.max_examples,
                    strict_fusion_overlap=args.strict_fusion_overlap,
                )
            )

    return (
        1 if report.has_errors(strict_fusion_overlap=args.strict_fusion_overlap) else 0
    )


if __name__ == "__main__":
    sys.exit(main())

# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""``dnn-benchmark compare A.json B.json``: compare two result files.

Convention: ``speedup = A_median / B_median`` is "B speedup vs A"; above 1
means B is faster. A pair is ``within noise`` when its relative change is
at most ``max(threshold, 2 * sqrt(iqr_A**2 + iqr_B**2))`` (IQR / median per
side, robust to a few outlier samples); a regression is B
slower than that. Failed/error rows never enter the geomean.

Exit codes: 0 no regression (stderr warns when no timings were compared),
1 regression beyond threshold (or coverage loss under ``--strict-coverage``),
2 usage error, unreadable or incompatible input (run.config ``cache_mode``,
``timing_block``, or ``input_recipe`` differs, unless ``--allow-mismatch``).
"""

import argparse
import csv
import json
import math
import sys
import textwrap
from dataclasses import asdict, dataclass
from statistics import geometric_mean
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ..cli.parser import _at_least
from ..execution.pytorch_dispatch import (
    MATH_BACKWARD_NOTE,
    MATH_FORWARD_NOTE,
    MANUAL_FORWARD_NOTE,
    is_fused_sdpa,
)
from .reporter import _clip, _fmt_time, _render_table, _width
from .suite_results import SuiteResult

CONVENTION = "speedup = A_median / B_median (B speedup vs A; >1 means B is faster)"
_USABLE = ("passed", "unchecked", "reference")
# Config keys that change what is timed; a difference blocks the comparison.
_GATED = ("cache_mode", "timing_block", "input_recipe")


@dataclass
class Pair:
    """One compared (graph[, engine]) pair; ms/rel_iqr are None when unusable.

    ``rel_iqr`` is IQR / median, the same robust spread statistics.py uses.
    """

    graph: str
    engine_a: Optional[str]
    engine_b: Optional[str]
    a_ms: Optional[float]
    b_ms: Optional[float]
    a_rel_iqr: Optional[float]
    b_rel_iqr: Optional[float]
    speedup: Optional[float]
    label: str
    in_geomean: bool


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dnn-benchmark compare",
        description=f"Compare two result JSON files. {CONVENTION}.",
    )
    p.add_argument("a", metavar="A.json")
    p.add_argument("b", metavar="B.json")
    p.add_argument(
        "--by",
        choices=("best", "default", "ref", "engine"),
        default="best",
        help="best: fastest usable engine; default: first-ranked hipDNN vs cuDNN; "
        "ref: PyTorch reference rows; engine: same engine in both files (default: best)",
    )
    p.add_argument(
        "--mode",
        choices=("ootb", "tuned"),
        default="ootb",
        help="which plan to compare (default: ootb)",
    )
    p.add_argument(
        "--hipdnn-vs-pytorch",
        action="store_true",
        help="compare the PyTorch OOTB baseline in A with hipDNN in B; "
        "--by engine pairs every hipDNN row with that baseline; --by ref is invalid",
    )
    p.add_argument("--metric", choices=("kernel", "host"), default="kernel")
    p.add_argument(
        "--threshold",
        type=_at_least(float, 0),
        default=5.0,
        metavar="PCT",
        help="regression threshold in percent (default: 5)",
    )
    p.add_argument(
        "--allow-mismatch",
        action="store_true",
        help="compare even when timing mode, cache_mode, timing_block, "
        "input_recipe or validation state differs",
    )
    p.add_argument(
        "--strict-coverage",
        action="store_true",
        help="exit 1 if validation failures, incompatible modes, or missing "
        "rows drop comparison coverage",
    )
    fmt = p.add_mutually_exclusive_group()
    fmt.add_argument("--csv", action="store_true", help="CSV on stdout")
    fmt.add_argument("--json", action="store_true", help="JSON on stdout")
    return p


def _engine_label(row: Dict[str, Any]) -> str:
    e = row["engine"]
    return e["name"] or e["id"] or row["runtime"]


def _pytorch_baseline(
    row: Dict[str, Any], config_backend: Optional[str]
) -> Tuple[str, bool]:
    dispatch = (row["ootb"] or {}).get("dispatch") or {}
    backend = dispatch.get("sdpa_backend")
    library = dispatch.get("fa_library")
    label = _engine_label(row)
    if backend:
        label += f"[{backend}{f'/{library}' if library else ''}]"
    warnings = row.get("warnings") or ()
    not_fused = (
        config_backend == "math"
        or (bool(backend) and not is_fused_sdpa(backend))
        or MATH_BACKWARD_NOTE in warnings
        or MANUAL_FORWARD_NOTE in warnings
        or any(warning.startswith(MATH_FORWARD_NOTE) for warning in warnings)
    )
    return label, not_fused


def _timing_meta(
    row: Dict[str, Any],
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Return ``(mode, timer, launch_mode)`` from a row's ``ootb.timing``."""
    timing = (row.get("ootb") or {}).get("timing") or {}
    if not isinstance(timing, dict):
        return None, None, None
    return timing.get("mode"), timing.get("timer"), timing.get("launch_mode")


def _stat(row: Dict[str, Any], metric: str) -> Tuple[Optional[float], Optional[float]]:
    s = (row["ootb"] or {}).get(metric)
    if row["verdict"] in ("error", "skipped") or not s:
        return None, None
    # The writer stores NaN/inf as null; a null median leaves the pair unusable.
    median, p25, p75 = s["median_ms"], s["p25_ms"], s["p75_ms"]
    if median is None or not math.isfinite(median):
        return None, None
    if median <= 0:
        return median, None
    if p25 is None or p75 is None or not math.isfinite(p25) or not math.isfinite(p75):
        return median, None
    return median, (p75 - p25) / median


class _MixedBestTiming(ValueError):
    """No best kernel time can be picked from unlike event spans."""


def _pick(
    graph: Dict[str, Any],
    by: str,
    metric: str,
    *,
    tuned: bool = False,
    allow_mismatch: bool = False,
) -> Optional[Dict[str, Any]]:
    """Row to compare for ``best``/``ref``: fastest usable positive-median row.

    When validation ran on this graph (any engine row has verdict ``passed``
    or ``failed``), ``unchecked`` engine rows are excluded so they cannot beat
    or replace validated rows. Nonpositive medians never preempt a usable
    sibling. When no passing row exists but a failed row does, the failed row
    is returned so the pair reports validation failure rather than a missing row.
    """
    role = "reference" if by == "ref" else "engine"
    role_rows = [r for r in graph["results"] if r["role"] == role]
    if role == "engine" and any(
        r["verdict"] in ("passed", "failed") for r in role_rows
    ):
        allowed = ("passed",)
    else:
        allowed = _USABLE

    eligible = [r for r in role_rows if r["verdict"] in allowed]
    positive = [
        r for r in eligible if (ms := _stat(r, metric)[0]) is not None and ms > 0
    ]
    if positive:
        if by == "best" and metric == "kernel" and not allow_mismatch:
            modes, launches = set(), set()
            for row in positive:
                mode, _, launch = _timing_meta(row)
                if mode is not None:
                    modes.add(mode)
                if launch is not None:
                    launches.add(launch)
            if len(modes) > 1 or len(launches) > 1:
                raise _MixedBestTiming
        return min(positive, key=lambda r: _stat(r, metric)[0])

    nonpositive = [r for r in eligible if _stat(r, metric)[0] is not None]
    if nonpositive:
        return nonpositive[0]

    failed = [r for r in role_rows if r["verdict"] == "failed"]
    if failed:
        timed_failed = [
            r for r in failed if (ms := _stat(r, metric)[0]) is not None and ms > 0
        ]
        return (
            min(timed_failed, key=lambda r: _stat(r, metric)[0])
            if timed_failed
            else failed[0]
        )
    if tuned:
        return next((r for r in role_rows if r["verdict"] == "error"), None)
    return None


def _pick_or_mixed(
    graph: Dict[str, Any],
    by: str,
    metric: str,
    *,
    tuned: bool = False,
    allow_mismatch: bool = False,
) -> Tuple[Optional[Dict[str, Any]], bool]:
    try:
        return (
            _pick(graph, by, metric, tuned=tuned, allow_mismatch=allow_mismatch),
            False,
        )
    except _MixedBestTiming:
        return None, True


def _default(graph: dict, config: dict) -> Optional[dict]:
    """Keep the heuristic first choice distinct from a measured best engine."""
    use_hipdnn = (
        config.get("engine_filter") is None
        and not config.get("excluded_engines")
        and not config.get("autotune")
    )
    runtimes = ("hipdnn", "cudnn") if use_hipdnn else ("cudnn",)
    return next(
        (
            row
            for row in graph["results"]
            if row["role"] == "engine" and row["runtime"] in runtimes
        ),
        None,
    )


def _tuned_rows(graph: Dict[str, Any]) -> Dict[str, Any]:
    """Use only measured tuned data and the tuned output's own verdict."""
    rows = []
    for row in graph["results"]:
        plan = row.get("oracle")
        verdict = row["verdict"]
        if plan is None:
            verdict = (
                "error" if verdict == "error" or row.get("oracle_error") else "skipped"
            )
        elif verdict not in ("skipped", "error", "reference"):
            match = (plan.get("correctness") or {}).get("match")
            verdict = (
                "passed"
                if match is True
                else "failed" if match is False else "unchecked"
            )
        rows.append({**row, "ootb": plan, "verdict": verdict})
    return {**graph, "results": rows}


def _keyed(rows: List[Dict[str, Any]]) -> Dict[Tuple[Any, ...], Dict[str, Any]]:
    """Key rows by engine identity plus occurrence index, so duplicated
    engines (``-e X,X --plugin-path a,b``) pair in order of appearance."""
    seen: Dict[Tuple[Any, ...], int] = {}
    out = {}
    for r in rows:
        k = (r["role"], r["runtime"], r["engine"]["id"], r["engine"]["name"])
        seen[k] = seen.get(k, -1) + 1
        out[k + (seen[k],)] = r
    return out


def _runtime_rows(graph: Dict[str, Any], runtime: str) -> Dict[str, Any]:
    return {
        **graph,
        "results": [
            r
            for r in graph["results"]
            if r["role"] == "engine" and r["runtime"] == runtime
        ],
    }


def _same_engine_pairs(
    ga: Dict[str, Any], gb: Dict[str, Any]
) -> Iterable[Tuple[Optional[dict], Optional[dict]]]:
    rows_a, rows_b = (
        _keyed([r for r in graph["results"] if r["role"] == "engine"])
        for graph in (ga, gb)
    )
    for key, ra in rows_a.items():
        yield ra, rows_b.pop(key, None)
    for rb in rows_b.values():
        yield None, rb


def _pair(
    graph: str,
    ra: Optional[Dict[str, Any]],
    rb: Optional[Dict[str, Any]],
    metric: str,
    threshold: float,
    kind: str = "engine",
    *,
    allow_mismatch: bool = False,
    hipdnn_vs_pytorch: bool = False,
    config_backend: Optional[str] = None,
) -> Pair:
    a_ms, a_iqr = _stat(ra, metric) if ra else (None, None)
    b_ms, b_iqr = _stat(rb, metric) if rb else (None, None)
    pair = Pair(
        graph=graph,
        engine_a=_engine_label(ra) if ra else None,
        engine_b=_engine_label(rb) if rb else None,
        a_ms=a_ms,
        b_ms=b_ms,
        a_rel_iqr=a_iqr,
        b_rel_iqr=b_iqr,
        speedup=None,
        label="",
        in_geomean=False,
    )
    baseline_not_fused = False
    if hipdnn_vs_pytorch and ra is not None:
        pair.engine_a, baseline_not_fused = _pytorch_baseline(ra, config_backend)
    if ra is None and rb is None:
        pair.label = f"no {kind} row in either"
    for side, row, ms in (("A", ra, a_ms), ("B", rb, b_ms)):
        if row is None:
            pair.label = pair.label or f"no {side} row"
        elif ms is None or ms <= 0:
            why = (
                row["verdict"]
                if row["verdict"] in ("error", "skipped", "failed")
                else "no time"
            )
            pair.label = pair.label or f"{side} {why}"
    if pair.label:
        return pair
    failed = [s for s, r in (("A", ra), ("B", rb)) if r["verdict"] == "failed"]
    if failed:
        pair.speedup = a_ms / b_ms
        pair.label = f"{'+'.join(failed)} failed"
        return pair
    if baseline_not_fused:
        pair.speedup = a_ms / b_ms
        pair.label = "A not fused"
        return pair
    if metric == "kernel" and not allow_mismatch:
        mode_a, _, launch_a = _timing_meta(ra)
        mode_b, _, launch_b = _timing_meta(rb)
        if mode_a is not None and mode_b is not None and mode_a != mode_b:
            pair.label = f"mixed timing ({mode_a} vs {mode_b})"
            return pair
        if launch_a is not None and launch_b is not None and launch_a != launch_b:
            pair.label = f"mixed launch ({launch_a} vs {launch_b})"
            return pair
    verdicts = (ra["verdict"], rb["verdict"])
    expected_baseline = hipdnn_vs_pytorch and verdicts == ("unchecked", "passed")
    if not (allow_mismatch or expected_baseline) and set(verdicts) == {
        "passed",
        "unchecked",
    }:
        pair.speedup = a_ms / b_ms
        pair.label = f"mixed validation (A {ra['verdict']}, B {rb['verdict']})"
        return pair
    pair.speedup = a_ms / b_ms
    if a_iqr is None or b_iqr is None:
        pair.label = "unknown spread"
        return pair
    pair.in_geomean = True
    # hypot: the two runs' spreads are independent. 2x: heuristic margin so a
    # median shift inside the combined IQR (ordinary run-to-run drift) is noise.
    band = max(threshold / 100.0, 2.0 * math.hypot(a_iqr, b_iqr))
    change = b_ms / a_ms - 1.0  # positive = B slower
    # 1e-12 avoids false regressions when exact decimal ratios (e.g. 2.1/2.0-1)
    # round slightly above the threshold in binary floating point.
    if abs(change) <= band + 1e-12:
        pair.label = "within noise"
    else:
        pair.label = "REGRESSION" if change > 0 else "faster"
    return pair


def _join_key(a: Dict[str, Any], b: Dict[str, Any]) -> str:
    """``graph_id`` when both files use one schema; else ``graph_name``.

    Schema 2 hashes the whole graph JSON and schema 3 only its geometry, so
    their ids never match."""
    return "graph_id" if a["schema_version"] == b["schema_version"] else "graph_name"


def _match_graphs(a: Dict[str, Any], b: Dict[str, Any], key: str) -> Tuple[
    List[Tuple[Dict[str, Any], Dict[str, Any]]],
    List[str],
    List[str],
    List[Dict[str, Any]],
]:
    """Join on ``key``. A graph with a null graph_id failed to load and has no
    rows, so it never joins. Duplicate graph_ids pair in order of appearance,
    like ``_keyed`` rows: they have the same geometry. A graph_name that occurs
    more than once in either file can name different graphs, so a name join
    leaves it unmatched and returns it in the ambiguous list."""
    counts: Dict[str, List[int]] = {}
    for side, doc in enumerate((a, b)):
        for g in doc["graphs"]:
            if g["graph_id"]:
                counts.setdefault(g[key], [0, 0])[side] += 1
    skip = set()
    ambiguous = []
    if key == "graph_name":
        skip = {k for k, (na, nb) in counts.items() if na > 1 or nb > 1}
        ambiguous = [
            {"graph_name": k, "count_a": na, "count_b": nb}
            for k, (na, nb) in counts.items()
            if k in skip
        ]
    by_key: Dict[str, List[Dict[str, Any]]] = {}
    for g in b["graphs"]:
        if g["graph_id"] and g[key] not in skip:
            by_key.setdefault(g[key], []).append(g)
    matched, only_a = [], []
    for ga in a["graphs"]:
        if ga["graph_id"] and ga[key] in skip:
            continue
        queue = by_key.get(ga[key]) if ga["graph_id"] else None
        if not queue:
            only_a.append(ga["graph_name"])
            continue
        matched.append((ga, queue.pop(0)))
    used = {id(gb) for _, gb in matched}
    only_b = [
        g["graph_name"]
        for g in b["graphs"]
        if id(g) not in used and not (g["graph_id"] and g[key] in skip)
    ]
    return matched, only_a, only_b, ambiguous


def compare(
    a: Dict[str, Any],
    b: Dict[str, Any],
    *,
    by: str = "best",
    metric: str = "kernel",
    threshold: float = 5.0,
    allow_mismatch: bool = False,
    mode: str = "ootb",
    hipdnn_vs_pytorch: bool = False,
) -> Dict[str, Any]:
    """Compare two loaded v2 or v3 documents; returns the JSON-shaped report."""
    if hipdnn_vs_pytorch and by == "ref":
        raise ValueError("--hipdnn-vs-pytorch cannot be used with --by ref")
    matched, only_a, only_b, ambiguous = _match_graphs(a, b, _join_key(a, b))
    if hipdnn_vs_pytorch:
        for side, runtime, other in (
            (0, "pytorch", "hipdnn"),
            (1, "hipdnn", "pytorch"),
        ):
            runtimes = {
                row["runtime"]
                for graphs in matched
                for row in graphs[side]["results"]
                if row["role"] == "engine"
            }
            if runtime not in runtimes and other in runtimes:
                raise ValueError(
                    "--hipdnn-vs-pytorch expects a PyTorch baseline in A and "
                    "a hipDNN candidate in B: compare pytorch.json hipdnn.json"
                )
    config_backend = (
        a["run"]["config"].get("pytorch_sdpa_backend") if hipdnn_vs_pytorch else None
    )
    pairs: List[Pair] = []
    timer_mismatches = 0
    for ga, gb in matched:
        name = ga["graph_name"]
        if hipdnn_vs_pytorch:
            ga, gb = _runtime_rows(ga, "pytorch"), _runtime_rows(gb, "hipdnn")
        if mode == "tuned":
            if not hipdnn_vs_pytorch:
                ga = _tuned_rows(ga)
            gb = _tuned_rows(gb)

        kind = "ref" if by == "ref" else "engine"
        row_pairs: Iterable[Tuple[Optional[dict], Optional[dict]]]
        mixed_a = False
        mixed_b = False
        if hipdnn_vs_pytorch:
            ra, mixed_a = _pick_or_mixed(
                ga, "best", metric, allow_mismatch=allow_mismatch
            )
            if not mixed_a and ra is None:
                ra = next(iter(ga["results"]), None)
            if by == "default":
                rows_b = [_default(gb, b["run"]["config"])]
            elif by == "best":
                rb, mixed_b = _pick_or_mixed(
                    gb,
                    by,
                    metric,
                    tuned=mode == "tuned",
                    allow_mismatch=allow_mismatch,
                )
                rows_b = [rb]
            else:
                rows_b = gb["results"] or [None]
            row_pairs = ((ra, rb) for rb in rows_b)
        elif by == "engine":
            row_pairs = _same_engine_pairs(ga, gb)
        elif by == "default":
            row_pairs = [
                (_default(ga, a["run"]["config"]), _default(gb, b["run"]["config"]))
            ]
        else:
            ra, mixed_a = _pick_or_mixed(
                ga,
                by,
                metric,
                tuned=mode == "tuned",
                allow_mismatch=allow_mismatch,
            )
            rb, mixed_b = _pick_or_mixed(
                gb,
                by,
                metric,
                tuned=mode == "tuned",
                allow_mismatch=allow_mismatch,
            )
            row_pairs = [(ra, rb)]
        for ra, rb in row_pairs:
            if mixed_a or mixed_b:
                failed = [
                    s
                    for s, r in (("A", ra), ("B", rb))
                    if r is not None and r["verdict"] == "failed"
                ]
                if failed:
                    pair = _pair(
                        name,
                        ra if "A" in failed else None,
                        rb if "B" in failed else None,
                        metric,
                        threshold,
                        kind,
                        allow_mismatch=allow_mismatch,
                        hipdnn_vs_pytorch=hipdnn_vs_pytorch,
                        config_backend=config_backend,
                    )
                    pair.label = f"{'+'.join(failed)} failed"
                else:
                    pair = _pair(name, None, None, metric, threshold)
                    pair.label = "mixed timing or launch modes within a run"
                pairs.append(pair)
                continue
            if ra is not None and rb is not None and metric == "kernel":
                _, ta, _ = _timing_meta(ra)
                _, tb, _ = _timing_meta(rb)
                if ta is not None and tb is not None and ta != tb:
                    timer_mismatches += 1
            pairs.append(
                _pair(
                    name,
                    ra,
                    rb,
                    metric,
                    threshold,
                    kind,
                    allow_mismatch=allow_mismatch,
                    hipdnn_vs_pytorch=hipdnn_vs_pytorch,
                    config_backend=config_backend,
                )
            )
    ratios = [p.speedup for p in pairs if p.in_geomean]
    validation_failures = sum(p.label.endswith(" failed") for p in pairs)
    mixed_timing = sum(
        p.label.startswith(("mixed timing", "mixed launch")) for p in pairs
    )
    mixed_validation = sum(p.label.startswith("mixed validation") for p in pairs)
    unknown_spread = sum(p.label == "unknown spread" for p in pairs)
    return {
        "convention": CONVENTION,
        "by": by,
        "mode": mode,
        "hipdnn_vs_pytorch": hipdnn_vs_pytorch,
        "metric": metric,
        "threshold_pct": threshold,
        "pairs": [asdict(p) for p in pairs],
        "only_in_a": only_a,
        "only_in_b": only_b,
        "ambiguous": ambiguous,
        "geomean_speedup": geometric_mean(ratios) if ratios else None,
        "regressions": sum(p.label == "REGRESSION" for p in pairs),
        "validation_failures": validation_failures,
        "mixed_timing": mixed_timing,
        "mixed_validation": mixed_validation,
        "unknown_spread": unknown_spread,
        "timer_mismatches": timer_mismatches,
    }


def _config_value(cfg: Dict[str, Any], key: str) -> Any:
    """Read a config key; missing ``input_recipe`` defaults to ``'legacy'``
    for result files written before versioned input recipes existed."""
    if key == "input_recipe":
        val = cfg.get(key)
        return "legacy" if val is None else val
    return cfg.get(key)


def _config_warnings(a: Dict[str, Any], b: Dict[str, Any]) -> List[str]:
    ca, cb = a["run"]["config"], b["run"]["config"]
    return [
        f"run.config.{k} differs: A={_config_value(ca, k)!r} B={_config_value(cb, k)!r}"
        for k in sorted(set(ca) | set(cb))
        if _config_value(ca, k) != _config_value(cb, k)
    ]


def _time(v: Optional[float]) -> str:
    return "-" if v is None else _fmt_time(v)


def _describe(label: str, path: str, doc: Dict[str, Any]) -> str:
    env, cfg = doc["environment"], doc["run"]["config"]
    return (
        f"{label}: {path}  {env.get('gpu_model') or '?'} {env.get('gpu_arch') or '?'}"
        f"  runtime={','.join(cfg.get('runtimes') or [str(cfg.get('runtime'))])}"
        f" cache={cfg.get('cache_mode')}"
    )


def _print_table(
    report: Dict[str, Any], a: Tuple[str, Dict], b: Tuple[str, Dict]
) -> None:
    out, width = sys.stdout, _width()
    print(_clip(_describe("A", *a), width), file=out)
    print(_clip(_describe("B", *b), width), file=out)
    heading = f"{CONVENTION}; {report['mode']} {report['metric']} median; threshold {report['threshold_pct']:g}%"
    if report["hipdnn_vs_pytorch"]:
        heading += "; A uses PyTorch OOTB"
    for line in textwrap.wrap(heading, width):
        print(line, file=out)
    pairs = report["pairs"]
    # (header, right-aligned, cells)
    columns = [
        ("graph", False, [p["graph"] for p in pairs]),
        ("A engine", False, [p["engine_a"] or "-" for p in pairs]),
        ("A time", True, [_time(p["a_ms"]) for p in pairs]),
        ("B engine", False, [p["engine_b"] or "-" for p in pairs]),
        ("B time", True, [_time(p["b_ms"]) for p in pairs]),
        (
            "speedup",
            True,
            ["-" if p["speedup"] is None else f"{p['speedup']:.2f}x" for p in pairs],
        ),
        ("note", False, [p["label"] for p in pairs]),
    ]
    widths = [max(len(h), *map(len, cells), 0) for h, _, cells in columns]
    # Graph and engine names share the squeeze; narrowest first so a short
    # column hands its unused share to the others.
    flex = sorted((0, 1, 3), key=lambda i: widths[i])
    avail = (
        width
        - 2 * (len(columns) - 1)
        - sum(w for i, w in enumerate(widths) if i not in flex)
    )
    for n, i in enumerate(flex):
        widths[i] = min(widths[i], max(8, avail // (len(flex) - n)))
        avail -= widths[i]

    for line in _render_table(columns, widths, width):
        print(line, file=out)
    for side, names in (("A", report["only_in_a"]), ("B", report["only_in_b"])):
        for name in names:
            print(_clip(f"graph only in {side}: {name}", width), file=out)
    for amb in report["ambiguous"]:
        line = (
            f"ambiguous graph name: {amb['graph_name']} "
            f"(A: {amb['count_a']}, B: {amb['count_b']})"
        )
        print(_clip(line, width), file=out)
    geo = report["geomean_speedup"]
    n = sum(p["in_geomean"] for p in pairs)
    extras = []
    if report.get("validation_failures"):
        extras.append(f"{report['validation_failures']} validation failure(s)")
    if report.get("mixed_timing"):
        extras.append(f"{report['mixed_timing']} mixed-timing")
    if report.get("mixed_validation"):
        extras.append(f"{report['mixed_validation']} mixed-validation")
    if report.get("unknown_spread"):
        extras.append(f"{report['unknown_spread']} unknown-spread")
    extra_str = ("; " + ", ".join(extras)) if extras else ""
    footer = (
        f"{len(pairs)} pairs, {n} in geomean; geomean B speedup vs A: "
        f"{'-' if geo is None else f'{geo:.3f}x'}; "
        f"{report['regressions']} regression(s){extra_str}; "
        f"graphs only in A: {len(report['only_in_a'])}, "
        f"graphs only in B: {len(report['only_in_b'])}"
    )
    for line in textwrap.wrap(footer, width):
        print(line, file=out)


def _check_shape(path: str, doc: Dict[str, Any]) -> None:
    """Raise ValueError naming the file, the place and the key compare needs."""

    def need(obj: Any, keys: Tuple[str, ...], where: str) -> None:
        if not isinstance(obj, dict):
            raise ValueError(f"{path}: malformed result file: {where} is not an object")
        for key in keys:
            if key not in obj:
                raise ValueError(
                    f"{path}: malformed result file: {where} has no key {key!r}"
                )

    need(doc, ("run", "environment", "graphs"), "the document")
    need(doc["run"], ("config",), "run")
    need(doc["environment"], (), "environment")
    need(doc["run"]["config"], (), "run.config")
    if not isinstance(doc["graphs"], list):
        raise ValueError(f"{path}: malformed result file: graphs is not a list")
    for i, graph in enumerate(doc["graphs"]):
        need(graph, ("graph_id", "graph_name", "results"), f"graphs[{i}]")
        if not isinstance(graph["results"], list):
            raise ValueError(
                f"{path}: malformed result file: graph {graph['graph_name']!r} "
                "results is not a list"
            )
        for j, row in enumerate(graph["results"]):
            where = f"graph {graph['graph_name']!r} results[{j}]"
            need(row, ("role", "runtime", "engine", "verdict", "ootb"), where)
            need(row["engine"], ("id", "name"), f"{where}.engine")
            if row["ootb"] is None:
                continue
            need(row["ootb"], (), f"{where}.ootb")
            for metric in ("kernel", "host"):
                if row["ootb"].get(metric):
                    stats = row["ootb"][metric]
                    need(
                        stats,
                        ("median_ms", "p25_ms", "p75_ms"),
                        f"{where}.ootb.{metric}",
                    )


def _load(path: str) -> Dict[str, Any]:
    try:
        doc = SuiteResult.load(path)
    except (KeyError, TypeError) as e:
        raise ValueError(
            f"{path}: malformed result file: {type(e).__name__} {e}"
        ) from None
    _check_shape(path, doc)
    return doc


def main(argv: List[str]) -> int:
    """Entry point for ``dnn-benchmark compare``; returns the exit code."""
    try:
        args = _parser().parse_args(argv)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 2
    try:
        a, b = _load(args.a), _load(args.b)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    for w in _config_warnings(a, b):
        print(f"warning: {w}", file=sys.stderr)
    if _join_key(a, b) == "graph_name":
        print(
            "warning: schema 2 and 3 ids differ; joined by graph name",
            file=sys.stderr,
        )
    ca, cb = a["run"]["config"], b["run"]["config"]
    gated = [k for k in _GATED if _config_value(ca, k) != _config_value(cb, k)]
    if gated and not args.allow_mismatch:
        print(
            f"error: run.config differs in {', '.join(gated)}; timings are not "
            "comparable (pass --allow-mismatch to compare anyway)",
            file=sys.stderr,
        )
        return 2
    try:
        report = compare(
            a,
            b,
            by=args.by,
            metric=args.metric,
            threshold=args.threshold,
            allow_mismatch=args.allow_mismatch,
            mode=args.mode,
            hipdnn_vs_pytorch=args.hipdnn_vs_pytorch,
        )
        if report["mixed_timing"]:
            print(
                f"warning: {report['mixed_timing']} pair(s) excluded from geomean "
                "due to mixed timing or launch mode (pass --allow-mismatch to pool)",
                file=sys.stderr,
            )
        if report["mixed_validation"]:
            print(
                f"warning: {report['mixed_validation']} pair(s) excluded from geomean "
                "due to mixed validation state (passed vs unchecked; pass "
                "--allow-mismatch to pool)",
                file=sys.stderr,
            )
        if report["validation_failures"]:
            print(
                f"warning: {report['validation_failures']} pair(s) excluded due to "
                "validation failure",
                file=sys.stderr,
            )
        if report["unknown_spread"]:
            print(
                f"warning: {report['unknown_spread']} pair(s) excluded due to "
                "missing quartile spread",
                file=sys.stderr,
            )
        if report["timer_mismatches"]:
            print(
                f"warning: {report['timer_mismatches']} pair(s) used different "
                "event timers (e.g. hip vs torch)",
                file=sys.stderr,
            )
        if all(not p["in_geomean"] for p in report["pairs"]):
            print("warning: no timings were compared", file=sys.stderr)
        if report["ambiguous"]:
            print(
                f"warning: {len(report['ambiguous'])} graph names appear more than "
                "once; mixed-schema results cannot be paired by name, so they are "
                "not compared",
                file=sys.stderr,
            )
        if args.json:
            json.dump(report, sys.stdout, indent=2, allow_nan=False)
            print()
        elif args.csv:
            writer = csv.DictWriter(
                sys.stdout, fieldnames=list(Pair.__dataclass_fields__)
            )
            writer.writeheader()
            writer.writerows(report["pairs"])
        else:
            _print_table(report, (args.a, a), (args.b, b))
    except (KeyError, TypeError, ValueError) as e:  # malformed input, not a regression
        print(f"error: {e}", file=sys.stderr)
        return 2
    coverage_lost = bool(
        report["only_in_a"]
        or report["only_in_b"]
        or any(not p["in_geomean"] for p in report["pairs"])
    )
    if report["regressions"] or (args.strict_coverage and coverage_lost):
        return 1
    return 0

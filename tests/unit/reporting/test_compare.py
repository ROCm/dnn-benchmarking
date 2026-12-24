# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Tests for ``dnn-benchmark compare`` on small synthetic result files."""

import csv
import io
import json

import pytest
from hypothesis import assume, given, strategies as st

from dnn_benchmarking.execution.pytorch_dispatch import (
    MATH_BACKWARD_NOTE,
    MATH_FORWARD_NOTE,
    MANUAL_FORWARD_NOTE,
)
from dnn_benchmarking.reporting.compare import compare, main
from dnn_benchmarking.reporting.statistics import BenchmarkStats
from dnn_benchmarking.reporting.suite_results import (
    CorrectnessResult,
    GraphResult,
    OracleResult,
    PlanResult,
    ProviderEngineResult,
    RunInfo,
    SuiteResult,
)


def _stats(median: float, cv: float = 0.0) -> BenchmarkStats:
    # Two-point samples: exact median, IQR / median = 2 * cv.
    d = median * cv
    return BenchmarkStats.from_timings([median - d, median + d] * 10)


def _row(name, median, *, cv=0.0, match=True, status="success", role="engine",
         timings=None, plugin_path=None, host=None, validated=True,
         runtime="hipdnn"):  # fmt: skip
    stats = BenchmarkStats.from_timings(timings) if timings else _stats(median, cv)
    return ProviderEngineResult(
        runtime,
        1,
        status,
        role=role,
        plugin_path=plugin_path,
        engine_name=name,
        ootb=PlanResult(
            gpu_kernel_stats=stats if status == "success" else None,
            host_stats=_stats(host) if host else None,
            correctness=CorrectnessResult(match, 1e-3, 1e-5) if validated else None,
        ),
    )


def _write(tmp_path, fname, graphs, schema_version=None, **config):
    suite = SuiteResult(
        run=RunInfo(
            "t", [], {"cache_mode": "warm", "iters": 100, **config}, complete=True
        ),
        environment={"gpu_model": "MI210", "gpu_arch": "gfx90a"},
        graphs=[
            GraphResult(name, f"{name}.json", rows, engine_ids=[1], graph_id=gid)
            for name, gid, rows in graphs
        ],
    )
    path = tmp_path / fname
    suite.write(path)
    if schema_version is not None:
        doc = json.loads(path.read_text())
        path.write_text(json.dumps({**doc, "schema_version": schema_version}))
    return str(path)


def _json(capsys, argv):
    code = main(argv + ["--json"])
    return code, json.loads(capsys.readouterr().out)


def test_best_engine_speedup_and_geomean(tmp_path, capsys):
    a = _write(tmp_path, "a.json", [("g1", "id1", [_row("E1", 2.0), _row("E2", 4.0)]),
                                    ("g2", "id2", [_row("E1", 1.0)])])  # fmt: skip
    b = _write(tmp_path, "b.json", [("g1", "id1", [_row("E1", 3.0), _row("E2", 1.0)]),
                                    ("g2", "id2", [_row("E1", 2.0)])])  # fmt: skip
    code, report = _json(capsys, [a, b])
    assert report["hipdnn_vs_pytorch"] is False
    assert code == 1  # g2 is a 2x regression
    g1, g2 = report["pairs"]
    # Best per side: A picks E1 (2.0), B picks E2 (1.0); B is 2x faster.
    assert (g1["engine_a"], g1["engine_b"], g1["speedup"]) == ("E1", "E2", 2.0)
    assert g1["label"] == "faster"
    assert g2["speedup"] == 0.5
    # Geometric mean of 2.0 and 0.5 (arithmetic would be 1.25).
    assert report["geomean_speedup"] == pytest.approx(1.0)


def test_regression_exits_1(tmp_path, capsys):
    a = _write(tmp_path, "a.json", [("g", "id", [_row("E", 1.0)])])
    b = _write(tmp_path, "b.json", [("g", "id", [_row("E", 1.5)])])
    code, report = _json(capsys, [a, b])
    assert code == 1
    assert report["pairs"][0]["label"] == "REGRESSION"
    assert report["regressions"] == 1


def test_unchecked_rows_are_compared(tmp_path, capsys):
    # A default run has no --validate, so every row's verdict is 'unchecked'.
    a = _write(tmp_path, "a.json", [("g", "id", [_row("E", 1.0, validated=False)])])
    b = _write(tmp_path, "b.json", [("g", "id", [_row("E", 1.2, validated=False)])])
    code, report = _json(capsys, [a, b])
    assert code == 1
    (pair,) = report["pairs"]
    assert (pair["label"], pair["in_geomean"]) == ("REGRESSION", True)


def test_changes_within_threshold_or_noise_are_not_regressions(tmp_path, capsys):
    a = _write(tmp_path, "a.json", [("small", "i1", [_row("E", 1.0)]),
                                    ("noisy", "i2", [_row("E", 1.0, cv=0.1)])])  # fmt: skip
    b = _write(tmp_path, "b.json", [("small", "i1", [_row("E", 1.03)]),
                                    ("noisy", "i2", [_row("E", 1.2, cv=0.1)])])  # fmt: skip
    code, report = _json(capsys, [a, b])
    assert code == 0
    assert [p["label"] for p in report["pairs"]] == ["within noise", "within noise"]
    # A 1% threshold makes the quiet 3% slowdown a regression; the noisy 20%
    # slowdown stays inside its 2 * combined relative-IQR band.
    code, report = _json(capsys, [a, b, "--threshold", "1"])
    assert code == 1
    assert [p["label"] for p in report["pairs"]] == ["REGRESSION", "within noise"]


def test_noise_band_is_twice_the_combined_relative_iqr(tmp_path, capsys):
    # Each side has relative IQR 0.2, so hypot = 0.283 and the band is 0.566.
    # A 40% slowdown lies between the two: noise at 2x, a regression at 1x.
    a = _write(tmp_path, "a.json", [("g", "id", [_row("E", 1.0, cv=0.1)])])
    b = _write(tmp_path, "b.json", [("g", "id", [_row("E", 1.4, cv=0.1)])])
    code, report = _json(capsys, [a, b])
    assert (code, report["pairs"][0]["label"]) == (0, "within noise")


def test_noise_band_uses_twice_the_hypot_not_a_wider_band(tmp_path, capsys):
    # Band 0.566 (2 * hypot(0.2, 0.2)); a 70% slowdown exceeds it but lies
    # inside 3 * hypot (0.849) and inside summed spreads 2 * (0.2 + 0.2) (0.8).
    a = _write(tmp_path, "a.json", [("g", "id", [_row("E", 1.0, cv=0.1)])])
    b = _write(tmp_path, "b.json", [("g", "id", [_row("E", 1.7, cv=0.1)])])
    code, report = _json(capsys, [a, b])
    assert (code, report["pairs"][0]["label"]) == (1, "REGRESSION")


def test_change_equal_to_threshold_is_within_noise(tmp_path, capsys):
    # 1.25 / 1.0 - 1 == 25 / 100 exactly in binary floating point.
    a = _write(tmp_path, "a.json", [("g", "id", [_row("E", 1.0)])])
    b = _write(tmp_path, "b.json", [("g", "id", [_row("E", 1.25)])])
    code, report = _json(capsys, [a, b, "--threshold", "25"])
    assert (code, report["pairs"][0]["label"]) == (0, "within noise")


def test_best_skips_faster_failed_row(tmp_path, capsys):
    a = _write(tmp_path, "a.json", [("g", "id", [_row("E1", 1.0)])])
    b = _write(tmp_path, "b.json",
               [("g", "id", [_row("E1", 1.0), _row("E2", 0.1, match=False)])])  # fmt: skip
    _, report = _json(capsys, [a, b])
    assert (report["pairs"][0]["engine_b"], report["pairs"][0]["label"]) == (
        "E1",
        "within noise",
    )


def test_metric_host_compares_host_medians(tmp_path, capsys):
    # Kernel and host times rank the B engines in opposite orders.
    a = _write(tmp_path, "a.json", [("g", "id", [_row("E1", 3.0, host=1.0)])])
    b = _write(tmp_path, "b.json", [("g", "id", [_row("E1", 3.0, host=2.0),
                                                 _row("E2", 1.0, host=4.0)])])  # fmt: skip
    code, report = _json(capsys, [a, b, "--metric", "host"])
    pair = report["pairs"][0]
    assert (code, pair["engine_b"], pair["speedup"]) == (1, "E1", 0.5)
    assert main([a, b]) == 0  # by kernel time, B's E2 is faster


def test_csv_output(tmp_path, capsys):
    a = _write(tmp_path, "a.json", [("g", "id", [_row("E", 2.0)])])
    b = _write(tmp_path, "b.json", [("g", "id", [_row("E", 1.0)])])
    assert main([a, b, "--csv"]) == 0
    rows = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    assert rows == [
        {
            "graph": "g",
            "engine_a": "E",
            "engine_b": "E",
            "a_ms": "2.0",
            "b_ms": "1.0",
            "a_rel_iqr": "0.0",
            "b_rel_iqr": "0.0",
            "speedup": "2.0",
            "label": "faster",
            "in_geomean": "True",
        }
    ]


def test_no_shared_graphs_prints_table_and_warns(tmp_path, capsys):
    a = _write(tmp_path, "a.json", [("ga", "aaa", [_row("E", 1.0)])])
    b = _write(tmp_path, "b.json", [("gb", "bbb", [_row("E", 1.0)])])
    assert main([a, b]) == 0
    out, err = capsys.readouterr()
    assert "graph only in A: ga" in out and "0 pairs" in out
    assert "no timings were compared" in err


def test_one_outlier_sample_does_not_hide_a_regression(tmp_path, capsys):
    a = _write(tmp_path, "a.json", [("g", "id", [_row("E", 1.0, timings=[1.0] * 100)])])
    b = _write(tmp_path, "b.json",
               [("g", "id", [_row("E", 1.5, timings=[1.5] * 99 + [30.0])])])  # fmt: skip
    code, report = _json(capsys, [a, b])
    assert code == 1
    assert report["pairs"][0]["label"] == "REGRESSION"


def test_by_engine_pairs_duplicated_engines_in_order(tmp_path, capsys):
    # -e E,E --plugin-path a,b gives two rows with the same engine identity.
    rows = [_row("E", 1.0, plugin_path="/a"), _row("E", 2.0, plugin_path="/b")]
    a = _write(tmp_path, "a.json", [("g", "id", rows)])
    b = _write(tmp_path, "b.json", [("g", "id", rows)])
    code, report = _json(capsys, [a, b, "--by", "engine"])
    assert code == 0
    assert [(p["a_ms"], p["b_ms"], p["label"]) for p in report["pairs"]] == [
        (1.0, 1.0, "within noise"),
        (2.0, 2.0, "within noise"),
    ]


def test_by_engine_lists_engines_only_in_b(tmp_path, capsys):
    a = _write(tmp_path, "a.json", [("g", "id", [_row("E1", 1.0)])])
    b = _write(tmp_path, "b.json", [("g", "id", [_row("E1", 1.0), _row("E2", 1.0)])])
    _, report = _json(capsys, [a, b, "--by", "engine"])
    assert [(p["engine_b"], p["label"]) for p in report["pairs"]] == [
        ("E1", "within noise"),
        ("E2", "no A row"),
    ]


def test_failed_rows_excluded_from_geomean(tmp_path, capsys):
    a = _write(tmp_path, "a.json", [("g", "id", [_row("E1", 1.0), _row("E2", 1.0),
                                                 _row("E3", 1.0)])])  # fmt: skip
    b = _write(tmp_path, "b.json", [("g", "id", [_row("E1", 0.5), _row("E2", 0.1, match=False),
                                                 _row("E3", 0, status="error")])])  # fmt: skip
    code, report = _json(capsys, [a, b, "--by", "engine"])
    e1, e2, e3 = report["pairs"]
    assert e1["in_geomean"] and e1["speedup"] == 2.0
    assert not e2["in_geomean"] and e2["label"] == "B failed"
    assert e3["speedup"] is None and e3["label"] == "B error"
    assert report["geomean_speedup"] == 2.0
    assert code == 0


def test_by_engine_ignores_reference_rows(tmp_path, capsys):
    ref_a, ref_b = _row("torch", 1.0, role="reference"), _row(
        "torch", 2.0, role="reference"
    )
    a = _write(tmp_path, "a.json", [("g", "id", [_row("E1", 1.0), ref_a])])
    b = _write(tmp_path, "b.json", [("g", "id", [_row("E1", 1.0), ref_b])])
    code, report = _json(capsys, [a, b, "--by", "engine"])
    assert [p["engine_b"] for p in report["pairs"]] == ["E1"]
    assert code == 0  # the slower reference is not a regression


def test_graphs_only_in_one_file_are_listed(tmp_path, capsys):
    a = _write(tmp_path, "a.json", [("shared", "s", [_row("E", 1.0)]),
                                    ("gone", "x", [_row("E", 1.0)])])  # fmt: skip
    b = _write(tmp_path, "b.json", [("shared", "s", [_row("E", 1.0)]),
                                    ("new", "y", [_row("E", 1.0)])])  # fmt: skip
    _, report = _json(capsys, [a, b])
    assert [p["graph"] for p in report["pairs"]] == ["shared"]
    assert (report["only_in_a"], report["only_in_b"]) == (["gone"], ["new"])


def test_join_on_graph_id(tmp_path, capsys):
    a = _write(tmp_path, "a.json", [("renamed_a", "same", [_row("E", 1.0)]),
                                    ("same_name", "id_a", [_row("E", 1.0)])])  # fmt: skip
    b = _write(tmp_path, "b.json", [("renamed_b", "same", [_row("E", 1.0)]),
                                    ("same_name", "id_b", [_row("E", 1.0)])])  # fmt: skip
    _, report = _json(capsys, [a, b])
    # Same content under a new name joins; same name with different content does not.
    assert [p["graph"] for p in report["pairs"]] == ["renamed_a"]
    assert report["only_in_a"] == ["same_name"]
    assert report["only_in_b"] == ["same_name"]


def test_duplicate_graph_ids_pair_in_order_of_appearance(tmp_path, capsys):
    a = _write(tmp_path, "a.json", [("a1", "d", [_row("E", 1.0)]),
                                    ("a2", "d", [_row("E", 2.0)])])  # fmt: skip
    b = _write(tmp_path, "b.json", [("b1", "d", [_row("E", 1.0)]),
                                    ("b2", "d", [_row("E", 2.0)]),
                                    ("b3", "d", [_row("E", 3.0)])])  # fmt: skip
    _, report = _json(capsys, [a, b])
    assert [(p["graph"], p["speedup"]) for p in report["pairs"]] == [
        ("a1", 1.0),
        ("a2", 1.0),
    ]
    assert (report["only_in_a"], report["only_in_b"]) == ([], ["b3"])


@pytest.mark.parametrize("version", [2, 3])
def test_same_schema_joins_on_graph_id_without_warning(tmp_path, capsys, version):
    a = _write(tmp_path, "a.json", [("x", "same", [_row("E", 1.0)])],
               schema_version=version)  # fmt: skip
    b = _write(tmp_path, "b.json", [("y", "same", [_row("E", 1.0)])],
               schema_version=version)  # fmt: skip
    main([a, b, "--json"])
    captured = capsys.readouterr()
    assert [p["graph"] for p in json.loads(captured.out)["pairs"]] == ["x"]
    assert "graph name" not in captured.err


@pytest.mark.parametrize("order", ["v2_v3", "v3_v2"])
def test_schema_2_and_3_join_on_graph_name_with_one_warning(tmp_path, capsys, order):
    v2 = _write(tmp_path, "v2.json", [("g", "0123456789ab", [_row("E", 2.0)]),
                                      ("old", "aaaaaaaaaaaa", [_row("E", 1.0)]),
                                      ("broken", None, [])],
                schema_version=2)  # fmt: skip
    v3 = _write(tmp_path, "v3.json", [("g", "f" * 64, [_row("E", 1.0)]),
                                      ("new", "aaaaaaaaaaaa", [_row("E", 1.0)]),
                                      ("broken", None, [])])  # fmt: skip
    a, b = (v2, v3) if order == "v2_v3" else (v3, v2)
    code, report = _json(capsys, [a, b])
    # The ids differ, so only the shared name joins; the shared id does not.
    # A graph that did not load (null id) never joins, as in an id join.
    assert [p["graph"] for p in report["pairs"]] == ["g"]
    only_v2, only_v3 = (["old", "broken"], ["new", "broken"])
    expected = (only_v2, only_v3) if order == "v2_v3" else (only_v3, only_v2)
    assert (report["only_in_a"], report["only_in_b"]) == expected
    assert code == (0 if order == "v2_v3" else 1)  # B 2x slower in v3_v2
    main([a, b])
    assert capsys.readouterr().err.count("joined by graph name") == 1


def test_mixed_schema_leaves_duplicate_names_unmatched(tmp_path, capsys):
    # Two different graphs share a name. Timings do not change, but the
    # schema 3 file lists them in reverse order.
    v2 = _write(tmp_path, "v2.json", [("dup", "a" * 12, [_row("E", 1.0)]),
                                      ("dup", "b" * 12, [_row("E", 2.0)])],
                schema_version=2)  # fmt: skip
    v3 = _write(tmp_path, "v3.json", [("dup", "b" * 64, [_row("E", 2.0)]),
                                      ("dup", "a" * 64, [_row("E", 1.0)])])  # fmt: skip
    code, report = _json(capsys, [v2, v3])
    assert code == 0
    assert report["pairs"] == [] and report["regressions"] == 0
    assert (report["only_in_a"], report["only_in_b"]) == ([], [])
    assert report["ambiguous"] == [{"graph_name": "dup", "count_a": 2, "count_b": 2}]
    assert main([v2, v3]) == 0
    assert capsys.readouterr().err.count("more than once") == 1


def test_mixed_schema_name_duplicated_on_one_side_is_unmatched(tmp_path, capsys):
    v2 = _write(tmp_path, "v2.json", [("dup", "a" * 12, [_row("E", 1.0)]),
                                      ("u", "c" * 12, [_row("E", 1.0)])],
                schema_version=2)  # fmt: skip
    v3 = _write(tmp_path, "v3.json", [("dup", "b" * 64, [_row("E", 9.0)]),
                                      ("dup", "a" * 64, [_row("E", 1.0)]),
                                      ("u", "c" * 64, [_row("E", 1.0)])])  # fmt: skip
    code, report = _json(capsys, [v2, v3])
    assert code == 0  # the 9x slower "dup" is not paired
    assert [p["graph"] for p in report["pairs"]] == ["u"]
    assert (report["only_in_a"], report["only_in_b"]) == ([], [])
    assert report["ambiguous"] == [{"graph_name": "dup", "count_a": 1, "count_b": 2}]


def test_config_mismatch_warns(tmp_path, capsys):
    a = _write(tmp_path, "a.json", [("g", "id", [_row("E", 1.0)])])
    b = _write(tmp_path, "b.json", [("g", "id", [_row("E", 1.0)])], iters=50)
    assert main([a, b]) == 0
    assert "iters" in capsys.readouterr().err


@pytest.mark.parametrize("key, value", [("cache_mode", "cold"), ("timing_block", 8)])
def test_timed_config_mismatch_is_an_error_unless_allowed(tmp_path, capsys, key, value):
    a = _write(tmp_path, "a.json", [("g", "id", [_row("E", 1.0)])], timing_block=1)
    b = _write(tmp_path, "b.json", [("g", "id", [_row("E", 1.0)])],
               **{"timing_block": 1, key: value})  # fmt: skip
    assert main([a, b]) == 2
    assert key in capsys.readouterr().err
    assert main([a, b, "--allow-mismatch"]) == 0


def test_unreadable_or_incompatible_input_exits_2(tmp_path, capsys):
    a = _write(tmp_path, "a.json", [("g", "id", [_row("E", 1.0)])])
    v1 = tmp_path / "v1.json"
    v1.write_text(json.dumps({"metadata": {}, "graphs": []}))
    assert main([a, str(tmp_path / "missing.json")]) == 2
    assert main([a, str(v1)]) == 2
    assert main([a]) == 2
    assert main([a, a, "--by", "nope"]) == 2
    assert main([a, a, "--threshold", "nan"]) == 2
    assert main([a, a, "--threshold", "-1"]) == 2


@pytest.mark.parametrize("by", ["best", "engine"])
def test_null_median_written_for_nan_timings_is_unusable(tmp_path, capsys, by):
    nan = float("nan")
    a = _write(tmp_path, "a.json", [("g", "id", [_row("E", 1.0)])])
    b = _write(tmp_path, "b.json", [("g", "id", [_row("E", 0, timings=[nan] * 3)])])
    b_row = SuiteResult.load(b)["graphs"][0]["results"][0]
    assert b_row["ootb"]["kernel"]["median_ms"] is None
    code, report = _json(capsys, [a, b, "--by", by])
    (pair,) = report["pairs"]
    assert code == 0 and pair["speedup"] is None
    assert pair["label"] == ("no B row" if by == "best" else "B no time")


@pytest.mark.parametrize("key", ["verdict", "ootb", "engine"])
def test_malformed_row_exits_2_not_regression(tmp_path, capsys, key):
    a = _write(tmp_path, "a.json", [("g", "id", [_row("E", 1.0)])])
    doc = json.loads(open(a).read())
    del doc["graphs"][0]["results"][0][key]
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(doc))
    assert main([a, str(bad)]) == 2
    err = capsys.readouterr().err
    # The message names the file, the graph and row, and the missing key.
    assert str(bad) in err and "'g'" in err and "results[0]" in err
    assert repr(key) in err


def test_malformed_stats_name_the_missing_key(tmp_path, capsys):
    a = _write(tmp_path, "a.json", [("g", "id", [_row("E", 1.0)])])
    doc = json.loads(open(a).read())
    del doc["graphs"][0]["results"][0]["ootb"]["kernel"]["p75_ms"]
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(doc))
    assert main([str(bad), a]) == 2
    err = capsys.readouterr().err
    assert str(bad) in err and "'g'" in err and "'p75_ms'" in err


@pytest.mark.parametrize("results", [None, 3, {"0": {}}])
def test_results_that_are_not_a_list_name_the_graph(tmp_path, capsys, results):
    a = _write(tmp_path, "a.json", [("g", "id", [_row("E", 1.0)])])
    doc = json.loads(open(a).read())
    doc["graphs"][0]["results"] = results
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(doc))
    assert main([a, str(bad)]) == 2
    err = capsys.readouterr().err
    assert str(bad) in err and "'g'" in err and "results" in err


def test_missing_ref_on_both_sides_is_one_label(tmp_path, capsys):
    a = _write(tmp_path, "a.json", [("g", "id", [_row("E", 1.0)])])
    b = _write(tmp_path, "b.json", [("g", "id", [_row("E", 1.0)])])
    _, report = _json(capsys, [a, b, "--by", "ref"])
    assert report["pairs"][0]["label"] == "no ref row in either"


def test_by_ref_compares_reference_rows(tmp_path, capsys):
    a = _write(tmp_path, "a.json", [("g", "id", [_row("E", 1.0), _row("R", 4.0, role="reference")])])  # fmt: skip
    b = _write(tmp_path, "b.json", [("g", "id", [_row("E", 1.0), _row("R", 2.0, role="reference")])])  # fmt: skip
    code, report = _json(capsys, [a, b, "--by", "ref"])
    (pair,) = report["pairs"]
    assert (code, pair["engine_b"], pair["speedup"], pair["label"]) == (
        0,
        "R",
        2.0,
        "faster",
    )


def test_zero_median_is_unusable_not_a_division_error(tmp_path, capsys):
    a = _write(tmp_path, "a.json", [("g", "id", [_row("E", 0.0)])])
    b = _write(tmp_path, "b.json", [("g", "id", [_row("E", 1.0)])])
    code, report = _json(capsys, [a, b])
    assert (code, report["pairs"][0]["label"]) == (0, "A no time")


@pytest.mark.parametrize("columns", [80, 100, 200])
def test_table_fits_terminal_width(tmp_path, capsys, monkeypatch, columns):
    monkeypatch.setenv("COLUMNS", str(columns))
    long = "conv_fwd_" + "x" * 150
    a = _write(
        tmp_path, "a.json", [(long, "id", [_row("ENGINE_" + "Y" * 60, 123.456)])]
    )
    b = _write(tmp_path, "b.json", [(long, "id", [_row("ENGINE_" + "Y" * 60, 0.001)])])
    assert main([a, b]) == 0
    out = capsys.readouterr().out
    assert max(len(line) for line in out.splitlines()) <= columns
    # Same units as the run table.
    assert "123.456 ms" in out and "1.00 µs" in out


def test_compare_ranked_tuned_and_reference_are_independent(tmp_path, capsys):
    from dnn_benchmarking.reporting.suite_results import OracleResult

    first, faster, amd_ref = (
        _row("first", 8),
        _row("best", 3),
        _row("pytorch", 5, role="reference"),
    )
    nv, nv_ref = _row("cudnn", 4), _row("pytorch", 2, role="reference")
    nv.runtime = "cudnn"
    amd_ref.runtime = nv_ref.runtime = "pytorch"
    for row, median in ((first, 6), (nv, 2), (amd_ref, 4), (nv_ref, 1)):
        row.oracle = OracleResult(
            tuning_available=True,
            gpu_kernel_stats=_stats(median),
            correctness=row.ootb.correctness,
        )
    a = _write(tmp_path, "a.json", [("g", "id", [first, faster, amd_ref])])
    b = _write(tmp_path, "b.json", [("g", "id", [nv, nv_ref])])
    for flags, winner, speedup in (
        (["--by", "default"], "first", 2),
        (["--by", "best"], "best", 0.75),
        (["--by", "default", "--mode", "tuned"], "first", 3),
        (["--by", "ref", "--mode", "tuned"], "pytorch", 4),
    ):
        _, report = _json(capsys, [a, b, *flags])
        (pair,) = report["pairs"]
        assert (pair["engine_a"], pair["speedup"]) == (winner, speedup)

    filtered = _write(
        tmp_path, "filtered.json", [("g", "id", [faster])], engine_filter=["0x1"]
    )
    code, report = _json(capsys, [filtered, b, "--by", "default", "--strict-coverage"])
    assert code == 1
    assert report["pairs"][0]["engine_a"] is None


def test_excluded_engine_is_not_the_heuristic_default(tmp_path, capsys):
    hipdnn = _row("rank-1", 1)
    cudnn = _row("cudnn", 1)
    cudnn.runtime = "cudnn"
    a = _write(tmp_path, "a.json", [("g", "id", [hipdnn])], excluded_engines=["0x1"])
    b = _write(tmp_path, "b.json", [("g", "id", [cudnn])])
    code, report = _json(capsys, [a, b, "--by", "default", "--strict-coverage"])
    assert code == 1
    assert report["pairs"][0]["engine_a"] is None


def test_missing_exclusions_match_null_exclusions(tmp_path, capsys):
    graphs = [("g", "id", [_row("E", 1)])]
    a = _write(tmp_path, "old.json", graphs)
    old = tmp_path / "old.json"
    doc = json.loads(old.read_text())
    del doc["run"]["config"]["excluded_engines"]
    old.write_text(json.dumps(doc))
    b = _write(tmp_path, "new.json", graphs, excluded_engines=None)
    assert main([a, b]) == 0
    assert "excluded_engines" not in capsys.readouterr().err


@pytest.mark.parametrize("by", ["best", "default", "engine", "ref"])
def test_tuned_compare_reports_oracle_errors(tmp_path, capsys, by):
    role = "reference" if by == "ref" else "engine"
    timeout = _row("same", 8, role=role)
    timeout.oracle_error = "tuned child timed out"
    other = _row("same", 8, role=role)
    a = _write(tmp_path, "a.json", [("g", "id", [timeout])])
    b = _write(tmp_path, "b.json", [("g", "id", [other])])
    _, report = _json(capsys, [a, b, "--by", by, "--mode", "tuned"])
    (pair,) = report["pairs"]
    assert pair["label"] == "A error"
    assert pair["speedup"] is None
    _, ootb = _json(capsys, [a, b, "--by", by])
    assert ootb["pairs"][0]["speedup"] == 1.0


@pytest.mark.parametrize(
    "by, mode, expected",
    [
        ("default", "ootb", [("rank-1", 8.0)]),
        ("best", "ootb", [("fast", 5.0)]),
        ("engine", "ootb", [("rank-1", 8.0), ("fast", 5.0), ("pytorch", 6.0)]),
        ("default", "tuned", [("rank-1", 3.0)]),
        ("best", "tuned", [("rank-1", 3.0)]),
        ("engine", "tuned", [("rank-1", 3.0), ("fast", 4.0), ("pytorch", 9.0)]),
    ],
)
def test_pair_hipdnn_with_separate_pytorch_baseline(
    tmp_path, capsys, by, mode, expected
):
    first, fast, same_name = _row("rank-1", 8), _row("fast", 5), _row("pytorch", 6)
    baseline = _row("pytorch", 2, runtime="pytorch")
    slower_baseline = _row("slower-pytorch", 10, runtime="pytorch")
    for row, median in ((first, 3), (fast, 4), (same_name, 9), (baseline, 1)):
        row.oracle = OracleResult(
            tuning_available=True,
            gpu_kernel_stats=_stats(median),
            correctness=row.ootb.correctness,
        )
    other_pytorch = _row("pytorch", 0.25, runtime="pytorch")
    reference = _row("reference", 0.125, runtime="pytorch", role="reference")
    a = _write(
        tmp_path,
        "a.json",
        [("g", "id", [reference, slower_baseline, baseline])],
        runtimes=["pytorch"],
        pytorch_sdpa_backend="flash",
        pytorch_rocm_fa_library="ck",
    )
    b = _write(
        tmp_path,
        "b.json",
        [("g", "id", [other_pytorch, first, fast, same_name])],
        runtimes=["hipdnn", "pytorch"],
        pytorch_rocm_fa_library="aotriton",
    )
    code, report = _json(
        capsys,
        [a, b, "--hipdnn-vs-pytorch", "--by", by, "--mode", mode, "--strict-coverage"],
    )
    assert code == 1
    assert report["hipdnn_vs_pytorch"] is True
    assert [
        (p["engine_a"], p["a_ms"], p["engine_b"], p["b_ms"], p["speedup"])
        for p in report["pairs"]
    ] == [("pytorch", 2.0, name, ms, 2.0 / ms) for name, ms in expected]


def test_cross_file_pairing_reports_missing_plans_and_baselines(tmp_path, capsys):
    baseline = _row("pytorch", 1, runtime="pytorch")
    tuned = _row("only-tuned", 3)
    tuned.oracle = OracleResult(
        tuning_available=True,
        gpu_kernel_stats=_stats(2),
        correctness=tuned.ootb.correctness,
    )
    a = _write(
        tmp_path,
        "a.json",
        [
            ("missing_baseline", "1", []),
            ("missing_oracle", "2", [baseline]),
        ],
    )
    b = _write(
        tmp_path,
        "b.json",
        [
            ("missing_baseline", "1", [tuned]),
            ("missing_oracle", "2", [_row("untuned", 3)]),
        ],
    )

    code, report = _json(
        capsys,
        [
            a,
            b,
            "--hipdnn-vs-pytorch",
            "--by",
            "engine",
            "--mode",
            "tuned",
            "--strict-coverage",
        ],
    )
    assert code == 1
    assert [(p["label"], p["engine_b"], p["speedup"]) for p in report["pairs"]] == [
        ("no A row", "only-tuned", None),
        ("B skipped", "untuned", None),
    ]
    assert main([a, b, "--hipdnn-vs-pytorch", "--by", "ref"]) == 2


@pytest.mark.parametrize("by", ["default", "best", "engine"])
@pytest.mark.parametrize(
    "candidate_ms, speedup, label, exit_code",
    [(1.0, 2.0, "faster", 0), (4.0, 0.5, "REGRESSION", 1)],
)
def test_cross_file_polarity(
    tmp_path, capsys, by, candidate_ms, speedup, label, exit_code
):
    a = _write(
        tmp_path,
        "pytorch.json",
        [("g", "id", [_row("pytorch", 2, runtime="pytorch", validated=False)])],
    )
    b = _write(tmp_path, "hipdnn.json", [("g", "id", [_row("hipdnn", candidate_ms)])])
    argv = [a, b, "--hipdnn-vs-pytorch", "--by", by]
    code, report = _json(capsys, argv)
    (pair,) = report["pairs"]
    assert (code, pair["speedup"], pair["label"]) == (exit_code, speedup, label)
    assert report["regressions"] == exit_code
    assert pair["in_geomean"]
    assert report["mixed_validation"] == 0
    assert main(argv) == exit_code
    assert f"{speedup:.2f}x  {label}" in capsys.readouterr().out


def test_cross_file_comparison_rejects_reversed_inputs(tmp_path, capsys):
    a = _write(tmp_path, "hipdnn.json", [("g", "id", [_row("hipdnn", 4)])])
    b = _write(
        tmp_path, "pytorch.json", [("g", "id", [_row("pytorch", 2, runtime="pytorch")])]
    )

    assert main([a, b, "--hipdnn-vs-pytorch"]) == 2
    assert "compare pytorch.json hipdnn.json" in capsys.readouterr().err


@pytest.mark.parametrize(
    "backend, lib, warning, engine_label, fused",
    [
        ("flash", "ck", None, "pytorch[flash/ck]", True),
        ("efficient", "ck", None, "pytorch[efficient/ck]", True),
        ("math,efficient", "ck", None, "pytorch[math,efficient/ck]", False),
        ("efficient", "ck", MATH_FORWARD_NOTE, "pytorch[efficient/ck]", False),
        (
            None,
            None,
            f"{MATH_FORWARD_NOTE} with a ROCm Flash Attention library preference",
            "pytorch",
            False,
        ),
        ("math", None, None, "pytorch[math]", False),
        ("cudnn", None, None, "pytorch[cudnn]", True),
        ("overrideable", None, None, "pytorch[overrideable]", True),
        ("flash", "ck", MANUAL_FORWARD_NOTE, "pytorch[flash/ck]", False),
        (None, None, MANUAL_FORWARD_NOTE, "pytorch", False),
        (None, None, MATH_BACKWARD_NOTE, "pytorch", False),
        (None, None, MATH_FORWARD_NOTE, "pytorch", False),
    ],
)
def test_cross_file_baseline_dispatch(
    tmp_path, capsys, backend, lib, warning, engine_label, fused
):
    baseline = _row("pytorch", 2, runtime="pytorch")
    if backend:
        baseline.ootb.dispatch = {"sdpa_backend": backend, "fa_library": lib}
    if warning:
        baseline.warnings = [warning]
    a = _write(tmp_path, "pytorch.json", [("g", "id", [baseline])])
    b = _write(tmp_path, "hipdnn.json", [("g", "id", [_row("hipdnn", 4)])])
    argv = [a, b, "--hipdnn-vs-pytorch", "--allow-mismatch"]
    code, report = _json(capsys, argv)
    (pair,) = report["pairs"]
    assert pair["engine_a"] == engine_label
    assert pair["in_geomean"] is fused
    assert pair["label"] == ("REGRESSION" if fused else "A not fused")
    assert report["geomean_speedup"] == (0.5 if fused else None)
    assert pair["speedup"] == 0.5
    assert code == int(fused)
    assert main(argv + ["--strict-coverage"]) == 1


def test_cross_file_strict_math_without_dispatch_is_not_pooled(tmp_path, capsys):
    baseline = _row("pytorch", 2, runtime="pytorch", validated=False)
    a = _write(
        tmp_path,
        "pytorch.json",
        [("g", "id", [baseline])],
        pytorch_sdpa_backend="math",
    )
    b = _write(tmp_path, "hipdnn.json", [("g", "id", [_row("hipdnn", 4)])])

    code, report = _json(capsys, [a, b, "--hipdnn-vs-pytorch"])
    (pair,) = report["pairs"]
    assert (pair["label"], pair["in_geomean"], pair["speedup"]) == (
        "A not fused",
        False,
        0.5,
    )
    assert (code, report["geomean_speedup"], report["regressions"]) == (0, None, 0)


@pytest.mark.parametrize("by", ["default", "best", "engine"])
@given(
    cases=st.lists(
        st.tuples(
            st.integers(2, 100),
            st.integers(1, 100),
            st.lists(st.integers(1, 100), max_size=5),
        ),
        min_size=1,
        max_size=5,
    )
)
def test_cross_file_tuned_pairing_properties(by, cases):
    assume(any(tuned_times for _, _, tuned_times in cases))
    a, b = (
        {"schema_version": 3, "run": {"config": {}}, "graphs": []} for _ in range(2)
    )
    for graph_id, (base_ms, ootb_ms, tuned_times) in enumerate(cases, start=1):
        name = str(graph_id)
        baseline = _row(f"pytorch-{name}", base_ms, runtime="pytorch")
        candidates = [
            _row(f"hipdnn-{name}-{i}", ootb_ms) for i in range(len(tuned_times))
        ]
        for row, ms in [(baseline, 1), *zip(candidates, tuned_times)]:
            row.oracle = OracleResult(
                tuning_available=True,
                gpu_kernel_stats=_stats(ms),
                correctness=row.ootb.correctness,
            )
        a_rows = [
            _row("wrong-runtime", 0.125),
            _row("wrong-role", 0.125, runtime="pytorch", role="reference"),
            baseline,
        ]
        distractors = [
            _row("wrong-runtime", 0.125, runtime="pytorch"),
            _row("wrong-role", 0.125, role="reference"),
        ]
        for row in distractors:
            row.oracle = baseline.oracle
        for doc, rows in ((a, a_rows), (b, distractors + candidates)):
            doc["graphs"].append(GraphResult(name, name, rows, graph_id=name).to_dict())

    report = compare(a, b, by=by, mode="tuned", hipdnn_vs_pytorch=True)
    for graph_id, (base_ms, _, tuned_times) in enumerate(cases, start=1):
        pairs = [p for p in report["pairs"] if p["graph"] == str(graph_id)]
        assert len(pairs) == (max(1, len(tuned_times)) if by == "engine" else 1)
        candidates = {f"hipdnn-{graph_id}-{i}": ms for i, ms in enumerate(tuned_times)}
        for pair in pairs:
            assert pair["engine_a"] == f"pytorch-{graph_id}"
            assert pair["a_ms"] == base_ms
            if not candidates:
                assert pair["engine_b"] is None
                continue
            b_ms = candidates[pair["engine_b"]]
            assert pair["b_ms"] == b_ms
            if 100 * (base_ms - b_ms) > 5 * base_ms:
                assert pair["label"] == "faster"
                assert pair["speedup"] > 1
            elif 100 * (b_ms - base_ms) > 5 * base_ms:
                assert pair["label"] == "REGRESSION"
                assert pair["speedup"] < 1

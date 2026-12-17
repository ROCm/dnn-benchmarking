# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from contextlib import ExitStack
import json
import math
import os
import subprocess
import sys

import pytest

from dnn_benchmarking.common.exceptions import ExecutionError
from dnn_benchmarking.execution.synthetic_driver import open_driver
from dnn_benchmarking.execution.synthetic_kernels import CATALOG, KERNEL_SOURCE


@pytest.mark.gpu
def test_synthetic_benchmark_catalog(tmp_path, capsys):
    required = os.environ.get("DNN_BENCH_REQUIRE_SYNTHETIC_GPU") == "1"
    if not required:
        with ExitStack() as resources:
            try:
                open_driver(resources)
            except ExecutionError as exc:
                pytest.skip(str(exc))
    path = tmp_path / "result.json"
    command = [
        sys.executable,
        "-m",
        "dnn_benchmarking",
        "--runtime",
        "synthetic",
        "--warmup",
        "2",
        "--iters",
        "10",
        "--benchmark-work-dir",
        str(tmp_path),
        "--output",
        str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    doc = json.loads(path.read_text())
    assert doc["schema_version"] == 3 and doc["run"]["complete"]
    assert doc["summary"]["unchecked"] == 10
    assert [g["graph_id"] for g in doc["graphs"]] == [s.graph_id for s in CATALOG]
    arch = doc["environment"]["gpu_arch"]
    if required:
        assert arch
    medians = {}
    for spec, graph in zip(CATALOG, doc["graphs"], strict=True):
        (row,) = graph["results"]
        assert row["status"] == "success"
        assert row["engine"]["version"] == spec.version(KERNEL_SOURCE)
        assert row["ootb"]["dispatch"]["kernels"] == [spec.kernel_name]
        timing = row["ootb"]["timing"]
        assert timing["samples"] == 10
        if required:
            assert timing["timer"] in {"hip", "cuda"}, timing
            assert timing["mode"] == "staged", timing
        median = row["ootb"]["kernel"]["median_ms"]
        medians[spec.op, spec.size] = median
        assert median is not None and math.isfinite(median) and median > 0
    with capsys.disabled():
        for (op, size), median in medians.items():
            print(f"synthetic {op:9s} {size:5s} {1000 * median:9.2f} us")
    if required and arch == "gfx950":
        for (op, size), median in medians.items():
            if size == "small":
                assert 0.001 <= median < 0.2, (op, size, median)
            else:
                assert 0.025 <= median < 20, (op, size, median)
                assert median > medians[op, "small"], (op, size, median)
    again = subprocess.run(
        [*command, "--synthetic-op", "matmul", "--synthetic-size", "small"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert again.returncode == 0, again.stdout + again.stderr
    (saved,) = json.loads(path.read_text())["graphs"]
    expected = next(
        graph
        for graph in doc["graphs"]
        if graph["graph_id"] == "synthetic:matmul:small"
    )
    assert (
        saved["results"][0]["engine"]["version"]
        == expected["results"][0]["engine"]["version"]
    )

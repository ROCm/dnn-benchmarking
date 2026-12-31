# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""End-to-end smoke of the dnn-benchmark CLI in a subprocess."""

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import List

import pytest

from dnn_benchmarking.common.rocm_runtime import profiler_child_env
from tests.conftest import expected_timer
from tests.integration.conftest import GRAPHS_DIR, PROJECT_ROOT


@pytest.mark.gpu
def test_cli_smoke(
    hipdnn, torch_gpu, plugin_path_cli_args: List[str], tmp_path: Path
) -> None:
    """One good graph with --validate plus one broken graph.

    Pins the user-facing contract: results on stdout, progress on stderr,
    per-graph isolation, exit code 1 for a graph error, and a v3 JSON file.
    """
    conv = GRAPHS_DIR / "sample_conv_fwd.json"
    broken = tmp_path / "broken.json"
    broken.write_text("{")
    output = tmp_path / "results.json"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "dnn_benchmarking",
            "--graph",
            str(conv),
            str(broken),
            "--warmup",
            "1",
            "--warmup-ms",
            "0",
            "--iters",
            "3",
            "--validate",
            "pytorch",
            "-o",
            str(output),
            *plugin_path_cli_args,
        ],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
        env=profiler_child_env(),
        timeout=600,
    )
    assert proc.returncode == 1, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"

    # Progress lines go to stderr only; the results table and summary to stdout.
    assert re.search(r"^\[1/2\] ", proc.stderr, re.MULTILINE)
    assert re.search(r"^\[2/2\] ", proc.stderr, re.MULTILINE)
    assert not re.search(r"^\[\d/2\] ", proc.stdout, re.MULTILINE)
    assert "sample_conv_fwd_16x16x16x16_k16_3x3" in proc.stdout
    assert re.search(r"^Summary: 2 graph\(s\)", proc.stdout, re.MULTILINE)

    data = json.loads(output.read_text())
    assert data["schema_version"] == 3
    assert data["run"]["complete"] is True
    config = data["run"]["config"]
    assert (config["validate"], config["iters"], config["seed"]) == ("pytorch", 3, 0)
    assert data["summary"]["graphs"] == 2
    assert data["summary"]["graph_errors"] == 1
    assert data["summary"]["failed"] == 0

    graphs = {g["graph_path"]: g for g in data["graphs"]}
    bad = graphs[str(broken)]
    assert (bad["status"], bad["results"]) == ("error", [])
    assert bad["error"]

    good = graphs[str(conv)]
    assert good["status"] == "ok"
    reference = [r for r in good["results"] if r["role"] == "reference"]
    engines = [r for r in good["results"] if r["role"] == "engine"]
    assert [(r["runtime"], r["verdict"]) for r in reference] == [
        ("pytorch", "reference")
    ]
    assert engines
    for row in engines:
        assert row["verdict"] == "passed", row
        assert re.fullmatch(r"0x[0-9A-F]{16}", row["engine"]["id"])
        ootb = row["ootb"]
        assert ootb["correctness"]["match"] is True
        assert ootb["timing"]["samples"] == 3
        assert ootb["timing"]["warmup_iters"] == 1


@pytest.mark.gpu
def test_cli_pytorch_runtime(torch_gpu, tmp_path: Path) -> None:
    """--runtime pytorch reaches the PyTorch runner: one timed pytorch row."""
    output = tmp_path / "results.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "dnn_benchmarking",
            "--runtime",
            "pytorch",
            "--oracle",
            "--benchmark-work-dir",
            str(tmp_path / "work"),
            "-g",
            str(GRAPHS_DIR / "sample_relu.json"),
            "--warmup",
            "1",
            "--iters",
            "3",
            "-o",
            str(output),
        ],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
        env=profiler_child_env(),
        timeout=600,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"

    [graph] = json.loads(output.read_text())["graphs"]
    [row] = graph["results"]
    assert (row["runtime"], row["role"], row["status"]) == (
        "pytorch",
        "engine",
        "success",
    ), row
    assert row["ootb"]["timing"]["samples"] == 3
    assert row["ootb"]["timing"]["timer"] == expected_timer()
    assert row["oracle"] is not None, row["oracle_error"]
    for plan in ("ootb", "oracle"):
        dispatch = row[plan]["dispatch"]
        assert dispatch and dispatch["kernels"], (plan, row["warnings"], proc.stderr)
        assert all("<unknown kernel>" not in name for name in dispatch["kernels"])


@pytest.mark.gpu
def test_cli_unknown_knob_exits_2_with_incomplete_results(
    hipdnn, plugin_path_cli_args: List[str], tmp_path: Path
) -> None:
    """Unknown --knob ID exits 2 through real hipDNN and marks run.complete false."""
    output = tmp_path / "results.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "dnn_benchmarking",
            "--graph",
            str(GRAPHS_DIR / "sample_conv_fwd.json"),
            "--engine",
            "MIOPEN_ENGINE",
            "--knob",
            "bogus.nonexistent=1",
            "--warmup",
            "1",
            "--iters",
            "2",
            "-o",
            str(output),
            *plugin_path_cli_args,
        ],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
        env=profiler_child_env(),
        timeout=600,
    )
    assert proc.returncode == 2, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "bogus.nonexistent" in proc.stderr, proc.stderr
    data = json.loads(output.read_text())
    assert data["run"]["complete"] is False


_KERNEL_TRACE_CLI = """
import ctypes
import json
import os
import runpy
import sys
from collections import Counter
from pathlib import Path

from dnn_benchmarking.execution import pytorch_dispatch

profile_launch = pytorch_dispatch.profile_launch
registration_keys = (
    "ROCPROFILER_REGISTER_FORCE_LOAD",
    "ROCPROFILER_REGISTER_LIBRARY",
    "ROCP_TOOL_LIBRARIES",
)
startup_env = {key: os.environ.get(key) for key in registration_keys}

def initialization_status():
    if sys.platform != "linux":
        return None
    try:
        sdk = ctypes.CDLL("librocprofiler-sdk.so.1", mode=os.RTLD_NOLOAD)
        status = ctypes.c_int()
        rc = sdk.rocprofiler_is_initialized(ctypes.byref(status))
        return {"result": rc, "status": status.value}
    except (AttributeError, OSError) as error:
        return str(error)

def profile_with_diagnostics(launch):
    status = initialization_status()
    events = profile_launch(launch)
    names = pytorch_dispatch.kernel_names(events)
    if any("<unknown kernel>" in name for name in names) or not any(
        not name.startswith("__amd_rocclr_") for name in names
    ):
        counts = Counter(event.get("cat", "<none>") for event in events)
        maps = Path("/proc/self/maps")
        libraries = set()
        if maps.exists():
            for line in maps.read_text().splitlines():
                path = line.split(maxsplit=5)[-1]
                if any(name in path for name in ("libamdhip64", "librocprofiler", "libhipdnn")):
                    libraries.add(path)
        print("Kernel trace diagnostics:", json.dumps({
            "startup_env": startup_env,
            "sdk_before_capture": status,
            "categories": dict(counts),
        }), file=sys.stderr, flush=True)
        for library in sorted(libraries):
            print("Kernel trace library:", library, file=sys.stderr, flush=True)
    return events

pytorch_dispatch.profile_launch = profile_with_diagnostics
runpy.run_module("dnn_benchmarking", run_name="__main__", alter_sys=True)
"""


@pytest.mark.gpu
@pytest.mark.parametrize(
    "sample",
    [
        "sample_conv_fwd.json",
        "sample_matmul.json",
        "sample_sdpa.json",
        "sample_batchnorm_inference.json",
    ],
)
def test_hipdnn_cli_records_gpu_kernels(
    hipdnn, torch_gpu, plugin_path_cli_args, tmp_path, sample
):
    output = tmp_path / "result.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _KERNEL_TRACE_CLI,
            "--graph",
            str(GRAPHS_DIR / sample),
            "--warmup",
            "1",
            "--iters",
            "3",
            "--benchmark-work-dir",
            str(tmp_path / "work"),
            "-o",
            str(output),
            *plugin_path_cli_args,
        ],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
        env={**profiler_child_env(), "KINETO_LOG_LEVEL": "0"},
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(output.read_text())
    (graph,) = data["graphs"]
    rows = [row for row in graph["results"] if row["status"] == "success"]
    if not rows and sample != "sample_conv_fwd.json":
        pytest.skip(f"No installed hipDNN engine supports {sample}")
    assert rows, graph
    for row in rows:
        assert row["ootb"]["timing"]["samples"] == 3
        dispatch = row["ootb"]["dispatch"]
        assert dispatch and dispatch["kernels"], (
            f"Engine {row['engine']['id']}: dispatch={dispatch!r}, "
            f"warnings={row['warnings']!r}\n{proc.stderr}"
        )
        assert dispatch["sdpa_backend"] is None and dispatch["fa_library"] is None
        assert len(dispatch["kernels"]) == len(set(dispatch["kernels"]))
        assert all("<unknown kernel>" not in name for name in dispatch["kernels"])
        assert any(not name.startswith("__amd_rocclr_") for name in dispatch["kernels"])


@pytest.mark.gpu
def test_cli_runs_loaded_miopen_engines_from_glob(
    hipdnn, plugin_path_cli_args: List[str], tmp_path: Path
) -> None:
    output = tmp_path / "results.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "dnn_benchmarking",
            "-g",
            str(GRAPHS_DIR / "sample_conv_fwd.json"),
            "-e",
            "MIOPEN*",
            "--warmup",
            "1",
            "--iters",
            "2",
            "--benchmark-work-dir",
            str(tmp_path / "work"),
            "-o",
            str(output),
            *plugin_path_cli_args,
        ],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
        env=profiler_child_env(),
        timeout=600,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    data = json.loads(output.read_text())
    rows = data["graphs"][0]["results"]
    assert all(row["engine"]["name"].startswith("MIOPEN") for row in rows)
    assert any(
        row["engine"]["name"] == "MIOPEN_ENGINE" and row["verdict"] == "unchecked"
        for row in rows
    )
    assert data["run"]["config"]["engine_filter"] == [
        row["engine"]["id"] for row in rows
    ]

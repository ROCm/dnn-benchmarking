# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""GPU integration tests for per-runtime/mode DB isolation and --warmup-ms."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from .conftest import GRAPHS_DIR

pytestmark = pytest.mark.gpu


def _run_cli(
    args: list[str], *, env_extra: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-m", "dnn_benchmarking", *args],
        env=env,
        text=True,
        capture_output=True,
        timeout=300,
    )


def test_coscheduled_hipdnn_and_pytorch_isolate_miopen_dbs_and_apply_warmup_ms(
    hipdnn, torch_gpu, tmp_path: Path
) -> None:
    """Running hipDNN + PyTorch together keeps separate OOTB MIOpen user DBs,
    validates via the isolated PyTorch worker, isolates MIOPEN_FIND_MODE=NORMAL
    under its own mode subdirectory, and satisfies --warmup-ms."""
    work = tmp_path / "work"
    graph = str(GRAPHS_DIR / "sample_conv_fwd.json")

    co_out = tmp_path / "co_ootb.json"
    p1 = _run_cli(
        [
            "-g",
            graph,
            "-r",
            "hipdnn,pytorch",
            "-e",
            "MIOPEN_ENGINE",
            "--iters",
            "10",
            "--warmup",
            "2",
            "--warmup-ms",
            "25",
            "--benchmark-work-dir",
            str(work),
            "-o",
            str(co_out),
        ]
    )
    assert p1.returncode == 0, p1.stderr
    co_doc = json.loads(co_out.read_text())
    assert co_doc["run"]["config"]["warmup_ms"] == 25.0
    assert co_doc["environment"]["selection_env"]["MIOPEN_USER_DB_PATH"] == str(
        work / "ootb" / "hipdnn" / "miopen-user-db"
    )
    for row in co_doc["graphs"][0]["results"]:
        assert row["status"] == "success"
        timing_info = row["ootb"]["timing"]
        assert timing_info["requested_warmup_ms"] == 25.0
        assert timing_info["warmup_time_ms"] >= 25.0
    assert (work / "ootb" / "hipdnn" / "miopen-user-db").is_dir()
    assert (work / "ootb" / "pytorch" / "miopen-user-db").is_dir()

    val_out = tmp_path / "val.json"
    p2 = _run_cli(
        [
            "-g",
            graph,
            "-r",
            "hipdnn",
            "-e",
            "MIOPEN_ENGINE",
            "--validate",
            "pytorch",
            "--iters",
            "10",
            "--warmup",
            "2",
            "--warmup-ms",
            "10",
            "--benchmark-work-dir",
            str(work),
            "-o",
            str(val_out),
        ]
    )
    assert p2.returncode == 0, p2.stderr
    val_doc = json.loads(val_out.read_text())
    engine_rows = [r for r in val_doc["graphs"][0]["results"] if r["role"] == "engine"]
    assert len(engine_rows) == 1
    assert engine_rows[0]["verdict"] == "passed"

    normal_out = tmp_path / "normal.json"
    p3 = _run_cli(
        [
            "-g",
            graph,
            "-r",
            "hipdnn",
            "-e",
            "MIOPEN_ENGINE",
            "--iters",
            "5",
            "--warmup",
            "2",
            "--warmup-ms",
            "10",
            "--benchmark-work-dir",
            str(work),
            "-o",
            str(normal_out),
        ],
        env_extra={"MIOPEN_FIND_MODE": "NORMAL"},
    )
    assert p3.returncode == 0, p3.stderr
    assert "MIOPEN_FIND_MODE=NORMAL" in p3.stderr
    normal_doc = json.loads(normal_out.read_text())
    sel = normal_doc["environment"]["selection_env"]
    assert sel["MIOPEN_FIND_MODE"] == "NORMAL"
    assert sel["MIOPEN_USER_DB_PATH"] == str(
        work / "ootb" / "hipdnn" / "find-normal" / "miopen-user-db"
    )
    assert (work / "ootb" / "hipdnn" / "find-normal" / "miopen-user-db").is_dir()

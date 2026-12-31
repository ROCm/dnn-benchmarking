# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""GPU integration test for ``--warmup-ms`` across runtimes."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from .conftest import GRAPHS_DIR

pytestmark = pytest.mark.gpu


def test_every_row_meets_the_warmup_budget(hipdnn, torch_gpu, tmp_path: Path) -> None:
    """The in-process hipDNN row and the PyTorch worker row warm up for at
    least ``--warmup-ms`` of device time."""
    out = tmp_path / "out.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "dnn_benchmarking",
            *("-g", str(GRAPHS_DIR / "sample_conv_fwd.json")),
            *("-r", "hipdnn,pytorch", "-e", "MIOPEN_ENGINE"),
            *("--iters", "10", "--warmup", "2", "--warmup-ms", "10"),
            *("--benchmark-work-dir", str(tmp_path / "work"), "-o", str(out)),
        ],
        text=True,
        capture_output=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    document = json.loads(out.read_text())
    assert document["run"]["config"]["warmup_ms"] == 10.0
    rows = document["graphs"][0]["results"]
    assert {row["runtime"] for row in rows} == {"hipdnn", "pytorch"}
    for row in rows:
        assert row["status"] == "success", row["message"]
        timing = row["ootb"]["timing"]
        assert timing["requested_warmup_ms"] == 10.0
        assert timing["warmup_time_ms"] >= 10.0

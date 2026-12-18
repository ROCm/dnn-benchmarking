# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import json
import os
import subprocess
import sys
from dataclasses import asdict

import pytest

from dnn_benchmarking.execution.gpu_ipc import IpcUnavailable, export_tensor
from tests.integration.conftest import GRAPHS_DIR

pytestmark = pytest.mark.gpu


_IMPORT_REFERENCE = """
import json, sys
import torch
from dnn_benchmarking.execution.gpu_ipc import IpcDescriptor, open_tensor
with open_tensor(IpcDescriptor(**json.loads(sys.argv[1]))) as view:
    expected = torch.arange(24, device='cuda', dtype=torch.bfloat16).reshape(4, 6)[1:, ::2].T
    assert torch.equal(view, expected)
    del view
"""


def test_ipc_reference_is_readable_from_two_processes(torch_gpu, monkeypatch):
    monkeypatch.delenv("DNN_BENCH_DISABLE_GPU_IPC", raising=False)
    torch = torch_gpu
    base = torch.arange(24, device="cuda", dtype=torch.bfloat16).reshape(4, 6)
    try:
        with export_tensor(base[1:, ::2].T) as (descriptor, view):
            for _ in range(2):
                subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        _IMPORT_REFERENCE,
                        json.dumps(asdict(descriptor)),
                    ],
                    check=True,
                    timeout=90,
                )
            del view
    except IpcUnavailable as exc:
        pytest.skip(str(exc))


_AUDIT_WRITES = """
import os, sys
log = os.environ['DNN_BENCH_TEST_NPY_WRITES']
with open(log, 'a') as stream:
    stream.write('ready\\n')

def trace(event, args):
    if event != 'open':
        return
    path, mode, flags = args
    if isinstance(path, str) and flags & (os.O_WRONLY | os.O_RDWR):
        name = os.path.basename(path)
        if name.endswith('.npy') and name.startswith(('ref_', 'output_')):
            with open(log, 'a') as stream:
                stream.write(name + '\\n')

sys.addaudithook(trace)
"""


@pytest.mark.parametrize("enabled", [True, False], ids=["ipc", "host"])
def test_hipdnn_validates_two_graphs_without_staging_gpu_tensors(
    tmp_path, hipdnn, plugin_path_cli_args, torch_gpu, enabled
):
    if enabled:
        props = torch_gpu.cuda.get_device_properties(0)
        if sys.platform != "linux" or not getattr(props, "gcnArchName", "").startswith(
            "gfx950"
        ):
            pytest.skip("Requires the verified Linux gfx950 IPC path")

    audit = tmp_path / "writes.log"
    (tmp_path / "sitecustomize.py").write_text(_AUDIT_WRITES)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path), env.get("PYTHONPATH", "")])
    env["DNN_BENCH_TEST_NPY_WRITES"] = str(audit)
    env["DNN_BENCH_DISABLE_GPU_IPC"] = "0" if enabled else "1"
    output = tmp_path / "results.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "dnn_benchmarking",
            "--graph",
            str(GRAPHS_DIR / "sample_conv_dgrad.json"),
            str(GRAPHS_DIR / "sample_conv_fwd.json"),
            "--runtime",
            "hipdnn",
            "--engine",
            "MIOPEN_ENGINE",
            "--validate",
            "pytorch",
            "--oracle",
            "--fresh-state",
            "--warmup",
            "1",
            "--iters",
            "3",
            "--oracle-timeout",
            "180",
            "--benchmark-work-dir",
            str(tmp_path / "work"),
            "--output",
            str(output),
            *plugin_path_cli_args,
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert proc.returncode == 0, proc.stderr[-8000:]
    graphs = json.loads(output.read_text())["graphs"]
    assert len(graphs) == 2
    for graph in graphs:
        (row,) = [row for row in graph["results"] if row["role"] == "engine"]
        assert row["oracle_error"] is None and row["verdict"] == "passed", row
        assert row["oracle"]["tuning_available"] is True
        for plan in (row["ootb"], row["oracle"]):
            assert plan["correctness"]["match"] is True, plan
            assert plan["correctness"]["n_total"] > 0

    events = audit.read_text().splitlines()
    assert "ready" in events
    writes = [event for event in events if event != "ready"]
    if enabled:
        assert writes == []
    else:
        assert len(writes) >= 4 and all(name.startswith("ref_") for name in writes)

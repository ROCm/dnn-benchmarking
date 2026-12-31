# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import json
import time

import pytest

from dnn_benchmarking.cli.main import main
from dnn_benchmarking.execution.cuda_stall_gate import CudaStallGate
from tests.conftest import skip_if_no_cuda_torch
from tests.integration.conftest import GRAPHS_DIR

pytestmark = [pytest.mark.gpu, pytest.mark.cuda]


def test_cuda_gate_blocks_work_and_device_watchdog_releases_it():
    skip_if_no_cuda_torch()
    import torch

    stream = torch.cuda.Stream()
    values = torch.zeros(4, device="cuda")
    # Prime the exact operations and event before starting the watchdog.
    # CUDA can JIT its first fill or initialize an event on a cold process.
    done = torch.cuda.Event()
    with torch.cuda.stream(stream):
        values.fill_(0)
        done.record(stream)
    torch.cuda.synchronize()
    gate = CudaStallGate(stream)
    try:
        with torch.cuda.stream(stream):
            gate.arm()
            values.fill_(2)
            done.record(stream)
            time.sleep(0.01)
            assert not done.query()
            gate.release()
            done.synchronize()
            assert not gate.complete()
            assert values.sum().item() == 8

            gate.arm()
            values.fill_(3)
            # The GPU must release itself even while the host waits for work
            # queued behind the gate. The watchdog marks this sample invalid.
            start = time.monotonic()
            stream.synchronize()
            assert time.monotonic() - start < 2.0
            assert gate.complete()
            assert values.sum().item() == 12
    finally:
        gate.close()


def test_cuda_watchdog_remeasures_unstalled(capsys):
    skip_if_no_cuda_torch()
    import torch

    from dnn_benchmarking.config import SuiteConfig
    from dnn_benchmarking.execution.suite_runner import _with_stall_fallback
    from dnn_benchmarking.execution.timing import STALL_RERUN_REASON, measure
    from dnn_benchmarking.reporting.reporter import Reporter

    stream = torch.cuda.Stream()
    attempts = []
    with torch.cuda.stream(stream):
        values = torch.zeros(4, device="cuda")

        def run(config):
            attempts.append(config.timing_policy.stall_gate)

            def enqueue():
                values.add_(1)
                if config.timing_policy.stall_gate:
                    time.sleep(0.35)

            return measure(
                enqueue,
                stream=stream.cuda_stream,
                torch_stream=stream,
                timer="torch",
                policy=config.timing_policy,
            )

        m = _with_stall_fallback(
            run, SuiteConfig(warmup_iters=2, benchmark_iters=1), Reporter()
        )
    assert attempts == [True, False]
    assert m.mode == "events"
    assert m.fallback_reason == STALL_RERUN_REASON
    assert "watchdog invalidated" in capsys.readouterr().err


def test_cuda_staging_excludes_host_gap():
    skip_if_no_cuda_torch()
    import torch

    from dnn_benchmarking.config import TimingPolicy
    from dnn_benchmarking.execution.timing import measure

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        values = torch.zeros(4, device="cuda")

        def enqueue():
            values.fill_(1)
            time.sleep(0.025)
            values.add_(1)

        def run(stall_gate):
            return measure(
                enqueue,
                stream=stream.cuda_stream,
                torch_stream=stream,
                timer="torch",
                policy=TimingPolicy(
                    warmup_iters=2, warmup_ms=0.0, iters=3, stall_gate=stall_gate
                ),
            )

        staged, events = run(True), run(False)
    assert staged.mode == "staged", staged.fallback_reason
    assert events.mode == "events"
    assert min(staged.host_ms) >= 20
    assert max(staged.kernel_ms) < min(events.kernel_ms) / 2
    assert values.sum().item() == 8


@pytest.mark.parametrize(
    "sample",
    ["sample_matmul_batched.json", "sample_conv_fwd.json", "sample_mha_sdpa.json"],
)
def test_cuda_cli_collects_both_plans_and_validates_outputs(tmp_path, sample):
    skip_if_no_cuda_torch()
    pytest.importorskip("cudnn")
    result = tmp_path / "result.json"
    code = main(
        [
            "--graph",
            str(GRAPHS_DIR / sample),
            "--runtime",
            "cudnn",
            "--validate",
            "pytorch",
            "--oracle",
            "--warmup",
            "2",
            "--iters",
            "5",
            "--output",
            str(result),
            "--benchmark-work-dir",
            str(tmp_path / "work"),
        ]
    )
    assert code == 0
    (graph,) = json.loads(result.read_text())["graphs"]
    ref, cudnn = graph["results"]
    assert (ref["runtime"], ref["role"], cudnn["runtime"], cudnn["role"]) == (
        "pytorch",
        "reference",
        "cudnn",
        "engine",
    )
    assert cudnn["verdict"] == "passed"
    assert cudnn["oracle"] is not None, cudnn["oracle_error"]
    assert cudnn["oracle"]["correctness"]["match"] is True, cudnn["oracle"]
    assert ref["oracle"] is not None, ref["oracle_error"]
    for key in ("ootb", "oracle"):
        dispatch = cudnn[key]["dispatch"]
        assert dispatch and dispatch["kernels"], (key, cudnn["warnings"])
        assert dispatch["sdpa_backend"] is None and dispatch["fa_library"] is None
        assert len(dispatch["kernels"]) == len(set(dispatch["kernels"]))
        ref_dispatch = ref[key]["dispatch"]
        assert ref_dispatch and ref_dispatch["kernels"], (key, ref["warnings"])
    assert cudnn["ootb"]["selection"]["source"] == "heuristic"
    assert cudnn["oracle"]["selection"]["source"] == "search"
    assert cudnn["oracle"]["selection"]["candidates_timed"] >= 1
    modes = {
        row[mode]["timing"]["mode"]
        for row in (ref, cudnn)
        for mode in ("ootb", "oracle")
    }
    assert modes == {"staged"} or modes == {"events"}
    if modes == {"events"}:
        assert all(
            row[mode]["timing"]["fallback_reason"]
            for row in (ref, cudnn)
            for mode in ("ootb", "oracle")
        )

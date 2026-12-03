# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Unit tests for runtime/MIOpen environment isolation and time-budgeted warmup."""

from __future__ import annotations

import argparse
import io
import os
import types
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from dnn_benchmarking.cli import suite_runner_cli
from dnn_benchmarking.cli.config_file import apply_config_file
from dnn_benchmarking.cli.main import _configure_work_dir
from dnn_benchmarking.cli.parser import create_parser
from dnn_benchmarking.common.work_dir import (
    miopen_selection_mode_tag,
    ootb_state,
    state_runtime_for,
    tuned_state,
)
from dnn_benchmarking.config.benchmark_config import (
    ReferenceProviderName,
    RuntimeName,
    SuiteConfig,
    TimingPolicy,
    ValidationConfig,
)
from dnn_benchmarking.execution import oracle, pytorch_worker, suite_runner, timing
from dnn_benchmarking.execution.timing import StallFallbackError, measure
from dnn_benchmarking.graph.tensor_info import TensorInfo
from dnn_benchmarking.reporting.reporter import Reporter
from dnn_benchmarking.reporting.statistics import BenchmarkStats, TimingInfo
from dnn_benchmarking.reporting.suite_results import (
    CorrectnessResult,
    GraphResult,
    OracleResult,
    PlanResult,
    ProviderEngineResult,
    SuiteResult,
)
from dnn_benchmarking.validation.reference_provider import ReferenceOutput


# --- Per-runtime and FindMode-keyed selection states ---


def test_runtime_states_are_disjoint_for_ootb_and_tuned(tmp_path: Path) -> None:
    hip_ootb = ootb_state(tmp_path, runtime="hipdnn")
    pt_ootb = ootb_state(tmp_path, runtime="pytorch")
    hip_tuned = tuned_state(tmp_path, runtime="hipdnn")
    pt_tuned = tuned_state(tmp_path, runtime="pytorch")

    dbs = {
        hip_ootb.miopen_user_db,
        pt_ootb.miopen_user_db,
        hip_tuned.miopen_user_db,
        pt_tuned.miopen_user_db,
    }
    assert len(dbs) == 4
    assert hip_ootb.miopen_user_db == tmp_path / "ootb" / "hipdnn" / "miopen-user-db"
    assert pt_ootb.miopen_user_db == tmp_path / "ootb" / "pytorch" / "miopen-user-db"
    assert hip_tuned.miopen_user_db == tmp_path / "tuned" / "hipdnn" / "miopen-user-db"
    assert pt_tuned.miopen_user_db == tmp_path / "tuned" / "pytorch" / "miopen-user-db"


def test_miopen_find_mode_and_enforce_isolate_state_paths(tmp_path: Path) -> None:
    assert miopen_selection_mode_tag({}) is None
    assert miopen_selection_mode_tag({"MIOPEN_FIND_MODE": "  "}) is None

    normal = miopen_selection_mode_tag({"MIOPEN_FIND_MODE": "NORMAL"})
    search = miopen_selection_mode_tag({"MIOPEN_FIND_ENFORCE": "SEARCH"})
    both = miopen_selection_mode_tag(
        {"MIOPEN_FIND_MODE": "NORMAL", "MIOPEN_FIND_ENFORCE": "SEARCH_DB_UPDATE"}
    )
    weird = miopen_selection_mode_tag({"MIOPEN_FIND_MODE": "1 / custom mode"})

    assert normal == "find-normal"
    assert search == "enforce-search"
    assert both == "find-normal__enforce-search_db_update"
    assert weird is not None and "/" not in weird and " " not in weird

    default_db = ootb_state(tmp_path).miopen_user_db
    normal_db = ootb_state(tmp_path, mode_tag=normal).miopen_user_db
    both_db = ootb_state(tmp_path, mode_tag=both).miopen_user_db
    assert len({default_db, normal_db, both_db}) == 3
    assert normal_db == tmp_path / "ootb" / "hipdnn" / "find-normal" / "miopen-user-db"


def test_configure_work_dir_routes_runtime_and_find_mode(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("MIOPEN_FIND_MODE", "NORMAL")
    monkeypatch.delenv("MIOPEN_FIND_ENFORCE", raising=False)

    pt_args = argparse.Namespace(
        benchmark_work_dir=tmp_path,
        autotune=False,
        fresh_state=False,
        runtime="pytorch",
    )
    _configure_work_dir(pt_args, tuned_child=False)
    assert (
        Path(os.environ["MIOPEN_USER_DB_PATH"])
        == tmp_path / "ootb" / "pytorch" / "find-normal" / "miopen-user-db"
    )

    mixed_args = argparse.Namespace(
        benchmark_work_dir=tmp_path,
        autotune=False,
        fresh_state=False,
        runtime="hipdnn,pytorch",
    )
    _configure_work_dir(mixed_args, tuned_child=False)
    assert (
        Path(os.environ["MIOPEN_USER_DB_PATH"])
        == tmp_path / "ootb" / "hipdnn" / "find-normal" / "miopen-user-db"
    )


def test_state_runtime_for_selection() -> None:
    assert state_runtime_for([RuntimeName.PYTORCH]) == "pytorch"
    assert state_runtime_for([RuntimeName.HIPDNN]) == "hipdnn"
    assert state_runtime_for([RuntimeName.HIPDNN, RuntimeName.PYTORCH]) == "hipdnn"
    assert state_runtime_for([RuntimeName.PYTORCH, RuntimeName.HIPDNN]) == "hipdnn"


def test_miopen_override_warns_and_is_recorded_in_ootb_selection_env(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("MIOPEN_FIND_MODE", "NORMAL")
    monkeypatch.setenv("MIOPEN_FIND_ENFORCE", "SEARCH")
    monkeypatch.setenv("DNN_BENCH_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setattr(suite_runner_cli, "collect_environment_info", lambda: {})
    monkeypatch.setattr(
        suite_runner_cli,
        "start_runtime",
        lambda c, r, s: lambda path, gj, ti: GraphResult(
            path.stem, str(path), [], graph_id="g"
        ),
    )

    graph = tmp_path / "g.json"
    graph.write_text(
        '{"name":"g","compute_data_type":"float","intermediate_data_type":"float",'
        '"io_data_type":"float","tensors":[{"uid":1,"name":"x","dims":[2],"strides":[1],'
        '"data_type":"float"}],"nodes":[{"type":"PointwiseAttributes","inputs":{"in_0_tensor_uid":1},'
        '"outputs":{"out_0_tensor_uid":1}}]}'
    )
    out = tmp_path / "out.json"
    args = create_parser(suppress_defaults=True).parse_args(
        ["-g", str(graph), "-o", str(out)]
    )
    apply_config_file(args)

    buf = io.StringIO()
    code = suite_runner_cli.run_suite_cli(args, [graph], Reporter(output=buf))
    assert code == 0
    text = buf.getvalue()
    assert "MIOPEN_FIND_MODE=NORMAL" in text
    assert "MIOPEN_FIND_ENFORCE=SEARCH" in text
    assert "find-normal__enforce-search" in text

    doc = SuiteResult.load(out)
    sel = doc["environment"]["selection_env"]
    assert sel["MIOPEN_FIND_MODE"] == "NORMAL"
    assert sel["MIOPEN_FIND_ENFORCE"] == "SEARCH"


def test_oracle_tuned_states_separate_hipdnn_and_pytorch_with_mode_tag(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("MIOPEN_FIND_MODE", "NORMAL")
    cfg = SuiteConfig(benchmark_work_dir=str(tmp_path))
    hip_state = oracle._tuned_state(cfg, runtime="hipdnn")
    pt_state = oracle._tuned_state(cfg, runtime="pytorch")
    assert hip_state.miopen_user_db != pt_state.miopen_user_db
    assert (
        hip_state.miopen_user_db
        == tmp_path / "tuned" / "hipdnn" / "find-normal" / "miopen-user-db"
    )
    assert (
        pt_state.miopen_user_db
        == tmp_path / "tuned" / "pytorch" / "find-normal" / "miopen-user-db"
    )


# --- Persistent isolated PyTorch worker ---


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({"runtime": RuntimeName.HIPDNN}, False),
        ({"runtime": RuntimeName.PYTORCH}, False),
        ({"runtime": "hipdnn,pytorch"}, True),
        ({"runtime": "pytorch,hipdnn"}, True),
        (
            {
                "runtime": RuntimeName.HIPDNN,
                "validation": ValidationConfig(provider=ReferenceProviderName.PYTORCH),
            },
            True,
        ),
        (
            {
                "runtime": RuntimeName.ROCKE,
                "validation": ValidationConfig(provider=ReferenceProviderName.PYTORCH),
            },
            False,
        ),
    ],
)
def test_needs_isolated_pytorch(kwargs: Dict[str, Any], expected: bool) -> None:
    assert pytorch_worker.needs_isolated_pytorch(SuiteConfig(**kwargs)) is expected


def test_worker_env_and_fresh_state_isolation(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("PYTORCH_MIOPEN_SUGGEST_NHWC", raising=False)
    cfg = SuiteConfig(benchmark_work_dir=str(tmp_path / "work"), fresh_state=False)
    state = pytorch_worker.worker_selection_state(cfg, tmp_path / "tmp")
    assert (
        state.miopen_user_db
        == tmp_path / "work" / "ootb" / "pytorch" / "miopen-user-db"
    )

    env = pytorch_worker.worker_env(cfg, state, "tok123")
    assert env["MIOPEN_USER_DB_PATH"] == str(state.miopen_user_db)
    assert env["PYTORCH_MIOPEN_SUGGEST_NHWC"] == "1"
    assert env["PYTORCH_TUNABLEOP_ENABLED"] == "0"
    assert env[pytorch_worker.WORKER_TOKEN_ENV] == "tok123"
    assert "PYTORCH_MIOPEN_SUGGEST_NHWC" not in os.environ

    fresh_cfg = SuiteConfig(benchmark_work_dir=str(tmp_path / "work"), fresh_state=True)
    fresh_state = pytorch_worker.worker_selection_state(fresh_cfg, tmp_path / "fresh")
    assert fresh_state.miopen_user_db.parent == tmp_path / "fresh" / "pytorch-state"


def test_row_and_config_serialization_round_trip(tmp_path: Path) -> None:
    stats = BenchmarkStats.from_timings([0.4, 0.5, 0.6])
    row = ProviderEngineResult(
        runtime="pytorch",
        engine_id=None,
        engine_name="pytorch",
        status="success",
        role="reference",
        engine_version="2.16",
        started_at="2026-01-01T00:00:00+00:00",
        elapsed_time_ms=123.4,
        warnings=["w1"],
        analytical_flops=1000,
        analytical_io_bytes=200,
        clocks_after={"sclk_mhz": 1700},
        ootb=PlanResult(
            timing=TimingInfo(
                mode="staged",
                timer="hip",
                warmup_iters=50,
                samples=3,
                first_call_ms=10.0,
                requested_warmup_iters=10,
                requested_warmup_ms=25.0,
                warmup_time_ms=25.2,
            ),
            gpu_kernel_stats=stats,
            host_stats=stats,
            dispatch={
                "sdpa_backend": "flash",
                "fa_library": "aotriton",
                "kernels": ["k"],
            },
        ),
        oracle=OracleResult(
            tuning_available=True,
            timing=TimingInfo(
                "staged",
                "hip",
                50,
                3,
                12.0,
                requested_warmup_ms=25.0,
                warmup_time_ms=25.1,
            ),
            gpu_kernel_stats=stats,
            host_stats=stats,
            correctness=CorrectnessResult(
                True, 1e-3, 1e-5, 0.0, 0.0, None, 0, 16, 1, "float64"
            ),
        ),
    )
    restored = pytorch_worker.deserialize_row(pytorch_worker.serialize_row(row))
    assert restored.runtime == row.runtime
    assert restored.role == row.role
    assert restored.ootb.timing == row.ootb.timing
    assert restored.ootb.gpu_kernel_stats == row.ootb.gpu_kernel_stats
    assert restored.ootb.dispatch == row.ootb.dispatch
    assert restored.oracle is not None
    assert restored.oracle.tuning_available is True
    assert restored.oracle.correctness == row.oracle.correctness

    cfg = SuiteConfig(
        warmup_iters=5,
        warmup_ms=30.0,
        benchmark_iters=15,
        benchmark_work_dir=str(tmp_path),
        validation=ValidationConfig(provider=ReferenceProviderName.PYTORCH, rtol=1e-2),
        stall_gate=False,
    )
    ref_cfg = pytorch_worker.deserialize_config(
        pytorch_worker.serialize_config(cfg, role="reference")
    )
    assert ref_cfg.warmup_ms == 30.0
    assert ref_cfg.timing_policy.warmup_ms == 30.0
    assert ref_cfg.timing_policy.stall_gate is False
    assert ref_cfg.validation.provider is ReferenceProviderName.PYTORCH
    assert ref_cfg.validation.rtol == 1e-2

    eng_cfg = pytorch_worker.deserialize_config(
        pytorch_worker.serialize_config(cfg, role="engine")
    )
    assert eng_cfg.runtime is RuntimeName.PYTORCH
    assert eng_cfg.validation.enabled is False


def test_file_backed_reference_output_keeps_hipdnn_on_hipmalloc(tmp_path: Path) -> None:
    arr = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    path = tmp_path / "ref_1.npy"
    np.save(path, arr)
    ref = ReferenceOutput(
        data=None, tensor_uid=1, device_data=None, precision="float64", data_path=path
    )
    assert suite_runner._hipdnn_buffer_device({1: ref}) is None
    np.testing.assert_array_equal(ref.host_data(), arr)


def test_run_graph_routes_reference_and_engine_to_worker_and_handles_stall_fallback(
    tmp_path: Path,
) -> None:
    graph_path = tmp_path / "g.json"
    graph_json = {
        "name": "g",
        "tensors": [
            {"uid": 1, "name": "x", "dims": [2], "strides": [1], "data_type": "FLOAT"},
            {"uid": 2, "name": "y", "dims": [2], "strides": [1], "data_type": "FLOAT"},
        ],
        "nodes": [
            {
                "type": "PointwiseAttributes",
                "inputs": {"in_0_tensor_uid": 1},
                "outputs": {"out_0_tensor_uid": 2},
            }
        ],
    }
    graph_path.write_text("{}")
    infos = [
        TensorInfo(
            uid=1,
            name="x",
            dims=[2],
            strides=[1],
            data_type="FLOAT",
            is_virtual=False,
            is_output=False,
        ),
        TensorInfo(
            uid=2,
            name="y",
            dims=[2],
            strides=[1],
            data_type="FLOAT",
            is_virtual=False,
            is_output=True,
        ),
    ]

    ref_dirs: List[Path] = []
    stall_gates: List[bool] = []

    class StubWorker:
        def run_reference(self, ctx, out_dir: Path):
            ref_dirs.append(out_dir)
            stall_gates.append(ctx.config.timing_policy.stall_gate)
            if len(stall_gates) == 1:
                raise StallFallbackError("watchdog invalidated")
            path = out_dir / "ref_2.npy"
            np.save(path, np.ones(2, dtype=np.float32))
            row = ProviderEngineResult(
                runtime="pytorch",
                engine_id=None,
                engine_name="pytorch",
                status="success",
                role="reference",
                ootb=PlanResult(
                    timing=TimingInfo("events", "hip", 2, 2, 1.0),
                    gpu_kernel_stats=BenchmarkStats.from_timings([0.5, 0.5]),
                ),
            )
            return row, {2: ReferenceOutput(None, 2, None, "native", path)}, None, None

        def run_engine_row(self, ctx):
            return ProviderEngineResult(
                runtime="pytorch",
                engine_id=None,
                engine_name="pytorch",
                status="success",
                role="engine",
                ootb=PlanResult(
                    timing=TimingInfo("events", "hip", 2, 2, 1.0),
                    gpu_kernel_stats=BenchmarkStats.from_timings([0.5, 0.5]),
                ),
            )

    worker = StubWorker()
    cfg = SuiteConfig(
        runtime=RuntimeName.HIPDNN,
        validation=ValidationConfig(provider=ReferenceProviderName.PYTORCH),
        metrics=suite_runner_cli.SuiteConfig().metrics,
    )
    gr = suite_runner.run_graph(
        graph_path,
        graph_json,
        infos,
        cfg,
        Reporter(output=io.StringIO()),
        [suite_runner.pytorch_worker_planner(worker)],
        pytorch_worker=worker,
    )
    assert stall_gates == [True, False]
    assert [r.role for r in gr.results] == ["reference", "engine"]
    # Both attempt temp dirs were cleaned up on exit.
    assert all(not d.exists() for d in ref_dirs)


def test_per_engine_handle_is_destroyed_when_not_shared(
    monkeypatch, tmp_path: Path
) -> None:
    destroyed: List[Any] = []

    class FakeHandle:
        pass

    fake_hipdnn = types.SimpleNamespace(
        Handle=FakeHandle,
        PluginLoadingMode=types.SimpleNamespace(ABSOLUTE="abs"),
        set_engine_plugin_paths=lambda paths, mode: None,
        destroy_handle=lambda h: destroyed.append(h),
    )
    monkeypatch.setitem(__import__("sys").modules, "hipdnn_frontend", fake_hipdnn)
    monkeypatch.setattr(suite_runner, "_engine_identity", lambda h, eid: ("E", "1"))
    monkeypatch.setattr(
        suite_runner,
        "run_single_provider_engine",
        lambda *a, **kw: ProviderEngineResult("hipdnn", 1, "success"),
    )

    ctx = suite_runner._GraphContext(
        graph_path=tmp_path / "g.json",
        graph_json={"nodes": []},
        graph_name="g",
        tensor_infos=[],
        config=SuiteConfig(),
        reporter=Reporter(output=io.StringIO()),
        input_data={},
    )
    (row,) = suite_runner._run_engine_selection(
        ctx, None, suite_runner.EnginePrimer(), 1, tmp_path
    )
    assert row.status == "success"
    assert len(destroyed) == 1


# --- Time-budgeted warmup (--warmup-ms) ---


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def perf_counter(self) -> float:
        return self.now

    def advance_ms(self, ms: float) -> None:
        self.now += ms / 1000.0


def _install_fake_hip(
    monkeypatch, *, kernel_ms: float, clock: _FakeClock | None = None
):
    log: List[str] = []

    class FakeEvent:
        def record(self, stream: int) -> None:
            log.append("record")

        def synchronize(self) -> None:
            log.append("event_sync")

        def elapsed_time(self, other) -> float:
            return kernel_ms

    class FakeGate:
        def arm(self, stream: int) -> None:
            log.append("arm")

        def release(self) -> None:
            log.append("release")

        def timed_out(self) -> bool:
            return False

    class FakeBuffer:
        def __init__(self, size: int) -> None:
            pass

        def zeros(self) -> None:
            log.append("flush")
            if clock is not None:
                clock.advance_ms(5.0)

    fake = types.SimpleNamespace(
        HipEvent=FakeEvent,
        HipStallGate=FakeGate,
        DeviceBuffer=FakeBuffer,
        hip_get_device_count=lambda: 1,
        hip_device_synchronize=lambda: log.append("device_sync"),
        hip_can_use_stream_wait_value=lambda: True,
    )
    monkeypatch.setattr(timing, "hipdnn", fake)
    monkeypatch.setattr(timing, "_flush_buffers", {})
    if clock is not None:
        monkeypatch.setattr(timing, "time", clock)
    return log


def test_warmup_ms_extends_short_kernels_and_records_provenance(monkeypatch) -> None:
    log = _install_fake_hip(monkeypatch, kernel_ms=0.5)
    calls = 0

    def enqueue() -> None:
        nonlocal calls
        calls += 1

    policy = TimingPolicy(warmup_iters=2, warmup_ms=10.0, iters=3)
    m = measure(enqueue, stream=7, policy=policy)

    # 1 priming + 20 timed-path warmups (20 * 0.5 ms = 10.0 ms) + 3 timed iters
    assert m.warmup_iters == 21
    assert m.requested_warmup_iters == 2
    assert m.requested_warmup_ms == 10.0
    assert m.warmup_time_ms == pytest.approx(10.0)
    assert len(m.kernel_ms) == 3
    assert calls == 21 + 3
    assert "arm" in log


def test_warmup_ms_still_honors_minimum_warmup_iters_on_long_kernels(
    monkeypatch,
) -> None:
    _install_fake_hip(monkeypatch, kernel_ms=15.0)
    policy = TimingPolicy(warmup_iters=5, warmup_ms=25.0, iters=2)
    m = measure(lambda: None, stream=7, policy=policy)

    # 1 priming + 4 timed-path warmups = 5 total warmups (60 ms >= 25 ms).
    assert m.warmup_iters == 5
    assert m.warmup_time_ms == pytest.approx(60.0)


def test_warmup_ms_respects_max_warmup_iters_cap(monkeypatch) -> None:
    _install_fake_hip(monkeypatch, kernel_ms=0.0)
    policy = TimingPolicy(warmup_iters=2, warmup_ms=25.0, max_warmup_iters=12, iters=2)
    m = measure(lambda: None, stream=7, policy=policy)

    assert m.warmup_iters == 12
    assert len(m.kernel_ms) == 2


def test_cold_mode_warmup_ms_uses_wall_time_guard(monkeypatch) -> None:
    clock = _FakeClock()
    _install_fake_hip(monkeypatch, kernel_ms=0.01, clock=clock)
    # Each cold flush advances wall clock by 5.0 ms, so 2 warmups hit 10 ms wall
    # time instead of spinning for 1000 iterations on a 10 us kernel.
    policy = TimingPolicy(warmup_iters=2, warmup_ms=10.0, iters=2, cache_mode="cold")
    m = measure(lambda: None, stream=7, policy=policy)

    assert m.warmup_iters == 3  # 1 priming + 2 cold warmups (10 ms wall)
    assert len(m.kernel_ms) == 2


def test_block_mode_runs_warmup_ms_pre_warmup(monkeypatch) -> None:
    _install_fake_hip(monkeypatch, kernel_ms=4.0)
    policy = TimingPolicy(warmup_iters=1, warmup_ms=10.0, iters=2, timing_block=4)
    m = measure(lambda: None, stream=7, policy=policy)

    # 3 pre-warmup blocks of 4 launches = 12 ms >= 10 ms.
    assert m.warmup_time_ms == pytest.approx(12.0)
    assert m.requested_warmup_ms == 10.0
    assert m.warmup_iters == 1 + 12 + 3  # priming + pre-warmup + 1 per 3 block samples
    assert len(m.kernel_ms) == 2


def test_warmup_ms_cli_default_and_oracle_forwarding(tmp_path: Path) -> None:
    assert SuiteConfig().warmup_ms == 25.0
    assert TimingPolicy().warmup_ms == 25.0

    args = create_parser(suppress_defaults=True).parse_args(["--warmup-ms", "40"])
    apply_config_file(args)
    cfg = SuiteConfig.from_namespace(args)
    assert cfg.warmup_ms == 40.0
    assert cfg.timing_policy.warmup_ms == 40.0

    argv = oracle._pytorch_tuned_argv(tmp_path / "g.json", cfg, tmp_path / "out.json")
    idx = argv.index("--warmup-ms")
    assert argv[idx + 1] == "40.0"

# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Tests for execution.oracle (tuned run next to the OOTB run)."""

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dnn_benchmarking.cli import cudnn_tuned_child, hipdnn_tuned_child
from dnn_benchmarking.cli.parser import create_parser
from dnn_benchmarking.common.exceptions import ExecutionError
from dnn_benchmarking.config.benchmark_config import (
    MetricsConfig,
    SuiteConfig,
    TimingPolicy,
    ValidationConfig,
)
from dnn_benchmarking.execution import oracle as oracle_mod
from dnn_benchmarking.execution import timing, tuned_validation
from dnn_benchmarking.execution.timing import (
    STALL_RERUN_REASON,
    Measurement,
    StallFallbackError,
)
from dnn_benchmarking.graph.loader import GraphLoader
from dnn_benchmarking.graph.tensor_info import TensorInfo
from dnn_benchmarking.reporting.statistics import BenchmarkStats, TimingInfo
from dnn_benchmarking.reporting.suite_results import (
    CorrectnessResult,
    PlanResult,
    ProviderEngineResult,
)
from dnn_benchmarking.validation import ReferenceOutput

OUT = TensorInfo(
    uid=1,
    name="y",
    dims=[2],
    strides=[1],
    data_type="float",
    is_virtual=False,
    is_output=True,
)
DUMP = TensorInfo(
    uid=2,
    name="rng_dump",
    dims=[2],
    strides=[1],
    data_type="float",
    is_virtual=False,
    is_output=True,
)
# A Philox dropout forward node whose rng_dump output is DUMP.
PHILOX_GRAPH = {
    "nodes": [
        {
            "type": "SdpaAttributes",
            "outputs": {"rng_dump_tensor_uid": DUMP.uid},
            "attributes": {"dropout_probability": 0.5},
        }
    ]
}


@pytest.fixture(autouse=True)
def tuned(tmp_path, monkeypatch):
    """The tuned state of the default work dir, so no test writes to ~/.cache."""
    monkeypatch.setenv("DNN_BENCH_WORKSPACE", str(tmp_path / "workspace"))
    return tmp_path / "workspace" / "work" / "tuned"


def _m(kernel_ms, host_ms=0.01):
    return Measurement(
        kernel_ms=list(kernel_ms),
        host_ms=[host_ms] * len(kernel_ms),
        mode="staged",
        timer="hip",
        cache_mode="warm",
        warmup_iters=1,
        first_call_ms=1.0,
    )


class _Fake:
    """Knobs and records of the fake hipDNN inside the tuned child."""

    def __init__(self):
        self.knob_ids = [oracle_mod.BENCHMARKING_KNOB, "miopen.find_mode"]
        self.kernel_ms = [0.5, 0.5, 0.5, 9.0]
        self.output = np.zeros(2, np.float32)
        self.outputs = {}  # uid -> output; the others are ``output``
        self.graph = {"nodes": []}
        self.tensor_infos = [OUT]
        self.controls = {}
        self.prepare_error = None
        self.benchmark_error = None
        self.calls = []  # (call, engine_id, knobs) in order
        self.policies = []
        self.plugin_paths = []
        self.seeds = []
        self.child_env = {}  # selection variables the child ran with
        self.launches = []  # (argv, timeout_s) of each child launch


@pytest.fixture
def fake(monkeypatch):
    """Runs the real tuned child in this process, with fake hipDNN."""
    f = _Fake()

    class Executor:
        def __init__(self, graph_json_str, policy):
            f.policies.append(policy)
            self.build_time_ms, self.workspace_size = 3.0, 4096

        def prime(self, handle, engine_id):
            f.calls.append(("prime", engine_id, None))

        def prepare(self, handle, engine_id=None, knobs=None):
            f.calls.append(("prepare", engine_id, knobs))
            if f.prepare_error is not None:
                raise f.prepare_error

        def engine_knob_ids(self, engine_id):
            return list(f.knob_ids)

        def benchmark(self, handle, variant_pack):
            f.calls.append(("benchmark", None, None))
            if f.benchmark_error is not None:
                raise f.benchmark_error
            return _m(f.kernel_ms, host_ms=0.2)

        def capture_dispatch(self, handle, variant_pack):
            return {"sdpa_backend": None, "fa_library": None, "kernels": ["tuned"]}

        def execute_once(self, handle, variant_pack):
            f.calls.append(("execute_once", None, None))

    class BufferManager:
        def __init__(self, tensor_infos, device=None):
            self.written = False

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def allocate_all(self):
            pass

        def load_input_data(self, data):
            pass

        def zero_outputs(self, nan_uids=()):
            f.calls.append(("zero_outputs", None, set(nan_uids) or None))

        def create_variant_pack(self):
            return {}

        def get_output_tensors(self):
            return [t for t in f.tensor_infos if t.is_output]

        def get_output_data(self, uid):
            return f.outputs.get(uid, f.output)

    class Loader:
        def load_json(self, path):
            return f.graph

        def validate(self, graph_json):
            pass

        def extract_tensor_info(self, graph_json):
            return list(f.tensor_infos)

    def load_input_spec(tensor_infos, seed, graph_json, recipe, path):
        f.seeds.append(seed)
        return SimpleNamespace(controls=f.controls)

    def run_capped(argv, timeout_s, env=None):
        """The child script, in this process, with the env the parent built."""
        assert argv[1:3] == ["-m", "dnn_benchmarking.cli.hipdnn_tuned_child"]
        f.launches.append((argv, timeout_s))
        names = [*oracle_mod.TUNED_CHILD_ENV, "HIPDNN_CACHE_DIR", "MIOPEN_USER_DB_PATH"]
        f.child_env = {name: env.get(name) for name in names}
        with monkeypatch.context() as m:
            for name in names:
                m.setenv(name, env[name])
            code = hipdnn_tuned_child.main(argv[3:])
        return SimpleNamespace(returncode=code, stdout="", stderr="")

    child = hipdnn_tuned_child
    monkeypatch.setattr(child, "Executor", Executor)
    monkeypatch.setattr(child, "BufferManager", BufferManager)
    monkeypatch.setattr(child, "GraphLoader", Loader)
    monkeypatch.setattr(child, "load_input_spec", load_input_spec)
    monkeypatch.setattr(child, "initialize_pip_rocm_runtime", lambda: None)
    monkeypatch.setattr(
        child, "set_plugin_path", lambda hipdnn, path: f.plugin_paths.append(path)
    )
    monkeypatch.setitem(
        sys.modules,
        "hipdnn_frontend",
        SimpleNamespace(Handle=SimpleNamespace, destroy_handle=lambda handle: None),
    )
    monkeypatch.setattr(oracle_mod, "run_capped", run_capped)
    return f


def _config(**kw):
    kw.setdefault("validation", ValidationConfig(provider="pytorch"))
    return SuiteConfig(oracle=True, **kw)


def _pytorch_config(**kw):
    return SuiteConfig(oracle=True, runtime="pytorch", **kw)


def _row(correctness=None):
    return ProviderEngineResult(
        runtime="hipdnn",
        engine_id=5,
        status="success",
        ootb=PlanResult(correctness=correctness),
    )


def _run(
    tmp_path, row=None, refs=None, validate_philox=None, config=None, plugin_path=None
):
    row = row or _row()
    oracle_mod.run_hipdnn_tuned(
        row=row,
        graph_path=tmp_path / "g.json",
        graph_name="g",
        engine_id=5,
        plugin_path=plugin_path,
        config=config or _config(),
        reference_outputs=refs,
        validate_philox=validate_philox,
    )
    return row


def _zero_reference():
    return {1: ReferenceOutput(data=np.zeros(2, np.float32), tensor_uid=1)}


# --- run_hipdnn_tuned -------------------------------------------------------


def test_tuned_run_is_a_benchmarking_build_of_the_row_engine_with_the_run_policy(
    fake, tmp_path
):
    """The child primes the engine, builds it with the knob, and times it with
    the parent's full timing policy (stall gate included) and seed."""
    config = _config(warmup_iters=3, benchmark_iters=5, min_time_ms=2.0, seed=11)
    config.timing_policy = TimingPolicy(
        warmup_iters=3, iters=5, min_time_ms=2.0, stall_gate=False
    )

    _run(tmp_path, config=config, plugin_path=tmp_path / "libmiopen_plugin.so")

    assert fake.calls[:3] == [
        ("prime", 5, None),
        ("prepare", 5, {"global.benchmarking": 1}),
        ("zero_outputs", None, None),
    ]
    assert fake.policies[-1] == config.timing_policy
    assert fake.seeds == [11]
    assert fake.plugin_paths == [tmp_path / "libmiopen_plugin.so"]


@pytest.mark.parametrize("outcome", ["success", "error"])
def test_tuned_dispatch_travels_with_its_timing(fake, tmp_path, monkeypatch, outcome):
    monkeypatch.setattr(hipdnn_tuned_child, "preload_torch", lambda: None)
    dispatch = {"sdpa_backend": None, "fa_library": None, "kernels": ["tuned-kernel"]}

    def capture(self, handle, variant_pack):
        assert fake.calls[-1][0] == "benchmark"
        if outcome == "error":
            raise RuntimeError("no profiler")
        return dispatch

    monkeypatch.setattr(hipdnn_tuned_child.Executor, "capture_dispatch", capture)
    row = _run(tmp_path)

    assert row.oracle_error is None
    assert row.oracle.gpu_kernel_stats.median_ms == 0.5
    assert row.oracle.dispatch == (dispatch if outcome == "success" else None)
    assert row.ootb.dispatch is None
    assert any(
        w.startswith("tuned run: dispatch not recorded") for w in row.warnings or []
    ) is (outcome == "error")


def test_tuned_hipdnn_child_keeps_its_own_selection_state(
    fake, tmp_path, monkeypatch, tuned
):
    """An inherited HIPDNN_FORCE_BENCHMARKING=0 would make the tuned run
    untuned; the tuned hipDNN cache and MIOpen database are the kept ones of
    the work dir, not this process's OOTB state."""
    monkeypatch.setenv("HIPDNN_FORCE_BENCHMARKING", "0")
    monkeypatch.setenv("HIPDNN_CACHE_DIR", str(tmp_path / "ootb-cache"))
    monkeypatch.setenv("MIOPEN_USER_DB_PATH", str(tmp_path / "ootb-db"))

    _run(tmp_path)

    assert fake.child_env == {
        "HIPDNN_FORCE_BENCHMARKING": "1",
        "HIPDNN_CACHE_DIR": str(tuned / "hipdnn" / "hipdnn-cache"),
        "MIOPEN_USER_DB_PATH": str(tuned / "hipdnn" / "miopen-user-db"),
    }
    assert os.environ["HIPDNN_CACHE_DIR"] == str(tmp_path / "ootb-cache")
    assert os.environ["MIOPEN_USER_DB_PATH"] == str(tmp_path / "ootb-db")


def test_the_tuned_state_follows_the_work_dir(fake, tmp_path):
    _run(tmp_path, config=_config(benchmark_work_dir=str(tmp_path / "w")))

    assert fake.child_env["HIPDNN_CACHE_DIR"] == str(
        tmp_path / "w" / "tuned" / "hipdnn" / "hipdnn-cache"
    )


def test_the_child_refuses_an_environment_the_parent_did_not_set(tmp_path, monkeypatch):
    """A child started without the tuned environment would time untuned
    kernels or use another state; it must fail, not run."""
    monkeypatch.setenv("HIPDNN_FORCE_BENCHMARKING", "0")
    monkeypatch.delenv("MIOPEN_USER_DB_PATH", raising=False)
    monkeypatch.setenv("HIPDNN_CACHE_DIR", str(tmp_path / "missing"))
    argv = ["--graph", "g.json", "--engine", "5", "--seed", "0"]
    argv += ["--timing-policy", "{}", "--out-dir", str(tmp_path)]

    assert hipdnn_tuned_child.main(argv) == 1

    failure = json.loads((tmp_path / oracle_mod.FAILURE_FILE).read_text())
    assert failure["kind"] == "error"
    names = ("HIPDNN_FORCE_BENCHMARKING", "HIPDNN_CACHE_DIR", "MIOPEN_USER_DB_PATH")
    for name in names:
        assert name in failure["message"]


@pytest.mark.parametrize("exposed", [True, False])
def test_tuning_available_follows_the_engine_knobs(fake, tmp_path, exposed):
    """hipDNN ignores a knob the engine does not expose; the tuned run then
    re-measures the OOTB configuration and must say so."""
    if not exposed:
        fake.knob_ids = ["miopen.find_mode"]

    assert _run(tmp_path).oracle.tuning_available is exposed


def test_tuned_run_reports_its_own_build_timing_and_throughput(fake, tmp_path):
    """TFLOP/s and GB/s use the row's analytical FLOPs/bytes over the TUNED
    kernel median (0.5 ms), not the mean or the OOTB median."""
    row = _row()
    row.analytical_flops = 10**9
    row.analytical_io_bytes = 10**6

    o = _run(tmp_path, row=row).oracle

    assert row.oracle_error is None
    assert o.cpu_build_time_ms == pytest.approx(3.0)
    assert o.timing.first_call_ms == pytest.approx(1.0)
    assert o.gpu_kernel_stats.median_ms == pytest.approx(0.5)
    assert o.host_stats.median_ms == pytest.approx(0.2)
    assert o.workspace_bytes == 4096
    assert o.derived_tflops_per_s == pytest.approx(2.0)
    assert o.derived_gbytes_per_s == pytest.approx(2.0)


def test_workspace_is_not_reported_with_metrics_off(fake, tmp_path):
    config = _config(metrics=MetricsConfig(basic=False))

    assert _run(tmp_path, config=config).oracle.workspace_bytes is None


def test_tuned_child_validates_zeroed_outputs_without_saving_them(fake, tmp_path):
    row = _run(tmp_path, refs=_zero_reference())

    assert fake.calls[2:] == [
        ("zero_outputs", None, None),
        ("benchmark", None, None),
        ("zero_outputs", None, None),
        ("execute_once", None, None),
    ]
    assert row.oracle.correctness.tolerance_match


def test_tuned_plan_remains_unchecked_without_a_reference(fake, tmp_path):
    unchecked = CorrectnessResult(
        tolerance_match=None,
        rtol=1e-5,
        atol=1e-6,
        error_message="The reference cannot replay the Philox dropout mask.",
    )
    row = _run(tmp_path, row=_row(unchecked))

    assert row.oracle.timing is not None
    assert row.oracle.correctness.tolerance_match is None
    assert row.oracle.correctness.error_message == unchecked.error_message


@pytest.mark.parametrize("runtime", ["hipdnn", "cudnn"])
def test_tuned_result_without_required_verdict_is_an_oracle_error(
    runtime, tmp_path, monkeypatch
):
    def run_capped(argv, timeout_s, **kwargs):
        root = Path(argv[argv.index("--out-dir") + 1])
        result = {
            "measurement": dataclasses.asdict(_m([0.5])),
            "build_ms": 3.0,
            "workspace_bytes": 4096,
            "tuning_available": True,
            "selection": {},
            "correctness": None,
        }
        (root / oracle_mod.RESULT_FILE).write_text(json.dumps(result))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(oracle_mod, "run_capped", run_capped)
    if runtime == "hipdnn":
        row = _run(tmp_path, refs=_zero_reference())
    else:
        row = ProviderEngineResult("cudnn", None, "success")
        oracle_mod.run_cudnn_tuned(
            row=row,
            graph_path=tmp_path / "g.json",
            config=_config(),
            reference_outputs=_zero_reference(),
            validate_philox=None,
            rotate_count=1,
        )

    assert row.oracle is None
    assert row.oracle_error.startswith("RuntimeError:")
    assert row.status == "success"


def _fail_reference_close(monkeypatch, reason):
    open_references = tuned_validation.open_references

    def fail_close():
        raise RuntimeError(reason)

    def open_with_failing_close(stack, *args, **kwargs):
        stack.callback(fail_close)
        return open_references(stack, *args, **kwargs)

    monkeypatch.setattr(tuned_validation, "open_references", open_with_failing_close)


def test_tuned_hipdnn_keeps_verdict_if_reference_close_fails(
    fake, tmp_path, monkeypatch, capsys
):
    _fail_reference_close(monkeypatch, "hipDNN reference close failure")

    row = _run(tmp_path, refs=_zero_reference())

    assert row.oracle_error is None
    assert row.oracle.correctness.passed
    assert "hipDNN reference close failure" in capsys.readouterr().err


@pytest.mark.parametrize(
    "final_matches", [True, False], ids=["close-error", "mismatch"]
)
def test_tuned_cudnn_child_returns_final_verdict_without_output_files(
    fake, tmp_path, monkeypatch, capsys, final_matches
):
    frontend = SimpleNamespace(create_handle=object, destroy_handle=lambda handle: None)
    buffer = None

    class Buffers(hipdnn_tuned_child.BufferManager):
        def __init__(self, infos, device):
            nonlocal buffer
            super().__init__(infos, device)
            self.output = np.empty(2, np.float32)
            buffer = self

        def get_tensors(self):
            return {OUT.uid: self.output}

        def zero_outputs(self, nan_uids=()):
            self.output.fill(0)

        def get_output_data(self, uid):
            return self.output

    class Executor:
        device = "cuda"
        build_time_ms = 3.0
        workspace_size = 4096
        selection = {"search_timing_mode": "staged", "candidates_timed": 2}
        buffer_manager = Buffers

        def __init__(self, graph, policy, frontend, handle, tensor_infos):
            self.execution_value = 1

        def tune(self, load_ring, *, rotated_bytes, validate, decline_oom):
            load_ring()
            assert validate()

        def benchmark(self, *, tensors_ring, rotated_bytes):
            buffer.output.fill(99)
            self.execution_value = 1 if final_matches else 2
            return _m([0.5])

        def execute_once(self):
            buffer.output += self.execution_value

        def capture_dispatch(self):
            return {"sdpa_backend": None, "fa_library": None, "kernels": ["tuned"]}

    def run_capped(argv, timeout_s):
        root = Path(argv[argv.index("--out-dir") + 1])
        code = cudnn_tuned_child.main(argv[3:])
        assert not list(root.glob("output_*.npy"))
        return SimpleNamespace(returncode=code, stdout="", stderr="")

    for name in ("GraphLoader", "load_input_spec"):
        monkeypatch.setattr(cudnn_tuned_child, name, getattr(hipdnn_tuned_child, name))
    monkeypatch.setattr(cudnn_tuned_child, "require_cuda_frontend", lambda: frontend)
    monkeypatch.setattr(cudnn_tuned_child, "CudnnExecutor", Executor)
    monkeypatch.setattr(oracle_mod, "run_capped", run_capped)
    if final_matches:
        _fail_reference_close(monkeypatch, "cuDNN reference close failure")

    row = ProviderEngineResult("cudnn", None, "success")
    oracle_mod.run_cudnn_tuned(
        row=row,
        graph_path=tmp_path / "g.json",
        config=_config(),
        reference_outputs={OUT.uid: ReferenceOutput(np.ones(2, np.float32), OUT.uid)},
        validate_philox=None,
        rotate_count=1,
    )

    assert row.oracle_error is None
    assert row.oracle.correctness.tolerance_match is final_matches
    assert row.oracle.correctness.n_mismatch == (0 if final_matches else 2)
    if final_matches:
        assert "cuDNN reference close failure" in capsys.readouterr().err


def test_no_references_means_no_tuned_validation(fake, tmp_path):
    row = _run(tmp_path)

    assert ("execute_once", None, None) not in fake.calls
    assert row.oracle.correctness is None


@pytest.mark.parametrize("sign", [-1, 1])
def test_tuned_validation_matches_infinities_in_sdpa_stats(fake, tmp_path, sign):
    dims = [1, 1, 2, 1]
    fake.graph = {
        "nodes": [
            {
                "type": "SdpaAttributes",
                "inputs": {
                    "q_tensor_uid": 1,
                    "k_tensor_uid": 2,
                    "v_tensor_uid": 3,
                    "seq_len_q_tensor_uid": 6,
                    "seq_len_kv_tensor_uid": 7,
                },
                "outputs": {"o_tensor_uid": 4, "stats_tensor_uid": 5},
            }
        ],
        "tensors": [
            {"uid": uid, "dims": dims, "strides": [2, 2, 1, 1], "data_type": "float"}
            for uid in range(1, 6)
        ]
        + [
            {"uid": uid, "dims": [1], "strides": [1], "data_type": "int32"}
            for uid in (6, 7)
        ],
    }
    fake.tensor_infos = GraphLoader().extract_tensor_info(fake.graph)
    fake.controls = {uid: np.array([1], np.int32) for uid in (6, 7)}
    out = np.zeros(dims, np.float32)
    stats = np.array([0, -np.inf], np.float32).reshape(dims)
    fake.outputs = {4: out, 5: np.array([0, sign * np.inf], np.float32).reshape(dims)}
    refs = {4: ReferenceOutput(out, 4), 5: ReferenceOutput(stats, 5)}

    row = _run(tmp_path, refs=refs)

    assert row.oracle.correctness.tolerance_match is (sign == -1)


def test_failing_tuned_plan_keeps_the_row_verdict(fake, tmp_path):
    passed = CorrectnessResult(tolerance_match=True, rtol=1e-5, atol=1e-6)
    fake.output = np.ones(2, np.float32)

    row = _run(tmp_path, row=_row(passed), refs=_zero_reference())

    assert row.oracle.correctness.explicitly_failed
    assert row.ootb.correctness is passed
    assert row.verdict == "passed"


@pytest.mark.parametrize("save", [True, False], ids=["saved", "not-saved"])
def test_the_child_fills_the_rng_dump_with_nan_before_saving_outputs(
    fake, tmp_path, save
):
    """An engine that does not write its rng_dump then leaves NaN, which the
    dump check rejects; the timed loop's buffers are zeroed as before."""
    fake.graph, fake.tensor_infos = PHILOX_GRAPH, [OUT, DUMP]
    passed = CorrectnessResult(tolerance_match=True, rtol=1e-5, atol=1e-6)

    _run(tmp_path, validate_philox=(lambda outputs: passed) if save else None)

    expected = [("zero_outputs", None, None), ("benchmark", None, None)]
    if save:
        expected += [("zero_outputs", None, {DUMP.uid}), ("execute_once", None, None)]
    assert fake.calls[2:] == expected


def test_the_validate_callable_receives_the_childs_saved_dump(fake, tmp_path):
    fake.graph, fake.tensor_infos = PHILOX_GRAPH, [OUT, DUMP]
    dump = np.array([1.0, 0.0], np.float32)
    fake.outputs = {DUMP.uid: dump}
    verdict = CorrectnessResult(tolerance_match=True, rtol=1e-5, atol=1e-6)
    seen = []

    def validate(outputs):
        seen.append(outputs.get_output_data(DUMP.uid))
        return verdict

    row = _run(tmp_path, validate_philox=validate)

    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], dump)
    assert row.oracle.correctness is verdict


def test_stall_in_the_child_propagates_for_a_whole_graph_remeasure(fake, tmp_path):
    fake.benchmark_error = StallFallbackError("watchdog released the stream")

    with pytest.raises(StallFallbackError, match="watchdog released the stream"):
        _run(tmp_path)


@pytest.mark.parametrize("where", ["prepare", "benchmark"])
def test_tuned_child_failure_is_an_oracle_error(fake, tmp_path, where):
    setattr(fake, f"{where}_error", ExecutionError("launch failed"))

    row = _run(tmp_path)

    assert row.oracle is None
    assert row.oracle_error == "RuntimeError: ExecutionError: launch failed"
    assert row.status == "success"


def test_tuned_child_timeout_is_an_oracle_error(monkeypatch, tmp_path):
    """A wedged search must not hang the suite: --oracle-timeout bounds it."""
    seen = []

    def run_capped(argv, timeout_s, env=None):
        seen.append(timeout_s)
        raise subprocess.TimeoutExpired(argv, timeout_s)

    monkeypatch.setattr(oracle_mod, "run_capped", run_capped)
    config = _config()
    config.oracle_timeout_s = 7

    row = _run(tmp_path, config=config)

    assert seen == [7]
    assert row.oracle is None and "timed out after 7 s" in row.oracle_error


# --- run_pytorch_tuned ------------------------------------------------------


def _child_row(
    status="success",
    message=None,
    kernel_ms=(0.25, 0.25, 0.3),
    mode="staged",
    fallback_reason=None,
    dispatch=None,
    warnings=(),
):
    timing_info = TimingInfo(
        mode=mode,
        timer="hip",
        warmup_iters=3,
        samples=len(kernel_ms),
        first_call_ms=40.0,
        fallback_reason=fallback_reason,
    )
    return {
        "status": status,
        "message": message,
        "warnings": list(warnings),
        "ootb": {
            "timing": timing_info.to_dict(),
            "kernel": BenchmarkStats.from_timings(kernel_ms).to_dict(),
            "host": BenchmarkStats.from_timings([0.5, 0.5, 0.5]).to_dict(),
            "dispatch": dispatch,
        },
    }


@pytest.fixture
def child(monkeypatch):
    """Fake ``run_capped``: records the child launch and writes its result."""
    launch = SimpleNamespace(
        argv=None,
        env=None,
        result={"graphs": [{"results": [_child_row()]}]},
        proc=SimpleNamespace(returncode=0, stdout="", stderr=""),
    )

    def run_capped(argv, timeout_s, env=None):
        launch.argv, launch.env = argv, env
        launch.flush_buffers = dict(timing._flush_buffers)
        if launch.result is not None:
            output = Path(argv[argv.index("--output") + 1])
            output.write_text(json.dumps(launch.result))
        return launch.proc

    monkeypatch.setattr(oracle_mod, "run_capped", run_capped)
    return launch


def _run_pytorch(tmp_path, config=None, node_type="ConvolutionFwdAttributes"):
    row = ProviderEngineResult(runtime="pytorch", engine_id=None, status="success")
    row.analytical_flops = 10**9
    oracle_mod.run_pytorch_tuned(
        row=row,
        graph_path=tmp_path / "g.json",
        graph_json={"nodes": [{"type": node_type}]},
        graph_name="g",
        config=config or _pytorch_config(),
    )
    return row


def test_pytorch_child_retains_raw_samples(child, tmp_path, monkeypatch):
    monkeypatch.setenv("DNN_BENCH_RAW_SAMPLES", "1")
    child.result["graphs"][0]["results"] = [_child_row(kernel_ms=[0.3, 0.1, 0.2])]
    row = _run_pytorch(
        tmp_path, _pytorch_config(raw_samples=True, iteration_budget_ms=2000)
    )
    # The child CLI resets the inherited variable from its own arguments.
    args = create_parser().parse_args(child.argv[3:])
    config = SuiteConfig.from_namespace(args)
    assert config.raw_samples
    assert config.timing_policy.iteration_budget_ms == 2000
    assert row.oracle.gpu_kernel_stats.samples_ms == [0.3, 0.1, 0.2]
    assert row.oracle.host_stats.samples_ms == [0.5, 0.5, 0.5]


@pytest.mark.parametrize("stall_gate", [True, False])
def test_pytorch_child_runs_one_untuned_oracle_off_row_with_the_run_timing(
    child, tmp_path, stall_gate
):
    """The child must time with the parent's settings, or the tuned and OOTB
    PyTorch numbers are not comparable. That includes the stall gate: after
    a stall-gate fallback the suite runner clears it, and both plans then
    time unstalled, so the speedup is not suppressed as mixed-timing."""
    config = _pytorch_config(
        warmup_iters=3,
        benchmark_iters=5,
        min_time_ms=2.0,
        timing_block=4,
        seed=11,
    )
    config.timing_policy = dataclasses.replace(
        config.timing_policy, stall_gate=stall_gate
    )

    _run_pytorch(tmp_path, config)

    args = create_parser().parse_args(child.argv[3:])
    child_config = SuiteConfig.from_namespace(args)
    # Launching plain ``dnn_benchmarking`` would time untuned PyTorch.
    assert child.argv[1:3] == ["-m", "dnn_benchmarking.cli.pytorch_tuned_child"]
    assert args.graph == [str(tmp_path / "g.json")]
    assert child_config.runtime == "pytorch"
    assert child_config.oracle is False
    assert child_config.timing_policy == config.timing_policy
    assert child_config.seed == 11


def test_pytorch_child_stall_propagates_for_a_whole_graph_remeasure(child, tmp_path):
    """The child remeasured its graph unstalled while the run still times
    staged: the suite runner must remeasure the whole graph unstalled, as
    for a stall in the hipDNN child, so both plans share one timing mode."""
    child.result = {
        "graphs": [
            {"results": [_child_row(mode="events", fallback_reason=STALL_RERUN_REASON)]}
        ]
    }

    with pytest.raises(StallFallbackError):
        _run_pytorch(tmp_path)


def test_unstalled_run_keeps_the_unstalled_pytorch_child_row(child, tmp_path):
    child.result = {
        "graphs": [
            {"results": [_child_row(mode="events", fallback_reason=STALL_RERUN_REASON)]}
        ]
    }
    config = _pytorch_config()
    config.timing_policy = dataclasses.replace(config.timing_policy, stall_gate=False)

    row = _run_pytorch(tmp_path, config)

    assert row.oracle_error is None
    assert row.oracle.timing.mode == "events"


def test_cold_flush_buffer_is_freed_before_the_pytorch_child_starts(
    child, monkeypatch, tmp_path
):
    """The child must get the device memory the OOTB row had, not 512 MiB
    less: the parent's cold-cache flush buffer is freed before launch."""
    monkeypatch.setattr(timing, "_flush_buffers", {"hip": object()})

    _run_pytorch(tmp_path, _pytorch_config(cache_mode="cold"))

    assert child.flush_buffers == {}


def test_cold_flush_buffer_is_freed_before_the_hipdnn_child_starts(
    fake, monkeypatch, tmp_path
):
    monkeypatch.setattr(timing, "_flush_buffers", {"hip": object()})
    run_child = oracle_mod.run_capped
    seen = []

    def recording(argv, timeout_s, env=None):
        seen.append(dict(timing._flush_buffers))
        return run_child(argv, timeout_s, env=env)

    monkeypatch.setattr(oracle_mod, "run_capped", recording)

    _run(tmp_path, config=_config(cache_mode="cold"))

    assert seen == [{}]


def test_pytorch_child_keeps_its_own_db_and_deletes_tunableop_results(
    child, tmp_path, tuned
):
    """PyTorch tuning must not start with hipDNN's solver records."""
    hipdnn_db = tuned / "hipdnn" / "miopen-user-db"
    hipdnn_db.mkdir(parents=True)
    (hipdnn_db / "gpu.ufdb.txt").write_text("hipDNN Find")
    _run_pytorch(tmp_path)

    output = Path(child.argv[child.argv.index("--output") + 1])
    work = Path(child.argv[child.argv.index("--benchmark-work-dir") + 1])
    assert work / "tuned" == tuned
    pytorch_db = Path(child.env["MIOPEN_USER_DB_PATH"])
    assert pytorch_db == tuned / "pytorch" / "miopen-user-db"
    assert list(pytorch_db.iterdir()) == []
    assert (hipdnn_db / "gpu.ufdb.txt").read_text() == "hipDNN Find"
    assert child.env["PYTORCH_TUNABLEOP_ENABLED"] == "1"
    assert not output.parent.exists()


def test_pytorch_tuned_row_comes_from_the_child_ootb_plan(child, tmp_path):
    row = _run_pytorch(tmp_path)

    o = row.oracle
    assert row.oracle_error is None
    assert o.tuning_available is True
    assert o.cpu_build_time_ms is None
    assert o.correctness is None
    assert o.timing.first_call_ms == pytest.approx(40.0)
    assert o.gpu_kernel_stats.median_ms == pytest.approx(0.25)
    assert o.host_stats.median_ms == pytest.approx(0.5)
    # 1e9 FLOPs over the child's 0.25 ms kernel median.
    assert o.derived_tflops_per_s == pytest.approx(4.0)


def test_pytorch_tuned_dispatch_and_its_warnings_come_from_the_child(child, tmp_path):
    """Tuning can pick other kernels, so the tuned plan records the child's
    dispatch, and a capture failure in the child is not lost with its stderr."""
    tuned = {"sdpa_backend": "efficient", "fa_library": None, "kernels": None}
    child.result = {
        "graphs": [
            {
                "results": [
                    _child_row(
                        dispatch=tuned,
                        warnings=[
                            "noisy: IQR 9% of median",
                            "dispatch not recorded: the profiler saw no GPU kernel",
                        ],
                    )
                ]
            }
        ]
    }

    row = _run_pytorch(tmp_path)

    assert row.oracle.dispatch == tuned
    assert row.warnings == [
        "tuned run: dispatch not recorded: the profiler saw no GPU kernel"
    ]


@pytest.mark.parametrize(
    ("node_type", "available"),
    [("MatmulAttributes", True), ("SdpaFwdAttributes", False)],
)
def test_pytorch_tuning_is_available_only_for_searched_ops(
    child, tmp_path, node_type, available
):
    """The child searches convs and GEMMs only; any other graph re-measures
    the OOTB kernels and must stay out of the geomean."""
    row = _run_pytorch(tmp_path, node_type=node_type)
    assert row.oracle.tuning_available is available


def test_pytorch_child_timeout_is_an_oracle_error(monkeypatch, tmp_path):
    """A wedged search must not hang the suite: --oracle-timeout bounds it."""
    seen = []

    def run_capped(argv, timeout_s, env=None):
        seen.append(timeout_s)
        raise subprocess.TimeoutExpired(argv, timeout_s)

    monkeypatch.setattr(oracle_mod, "run_capped", run_capped)
    config = _pytorch_config()
    config.oracle_timeout_s = 7

    row = _run_pytorch(tmp_path, config)

    assert seen == [7]
    assert row.oracle is None and row.status == "success"
    assert "timed out after 7 s" in row.oracle_error


def test_pytorch_child_without_output_reports_its_last_error_line(child, tmp_path):
    child.result = None
    child.proc = SimpleNamespace(
        returncode=1,
        stdout="loading graph\n",
        stderr="Traceback ...\nRuntimeError: HIP out of memory\n  \n",
    )

    row = _run_pytorch(tmp_path)

    assert row.oracle is None
    assert "exited 1" in row.oracle_error
    assert row.oracle_error.endswith("RuntimeError: HIP out of memory")
    assert row.status == "success"


def test_pytorch_child_row_error_carries_its_message(child, tmp_path):
    child.result = {
        "graphs": [{"results": [_child_row("error", "unsupported op: sdpa")]}]
    }

    row = _run_pytorch(tmp_path)

    assert row.oracle is None
    assert row.oracle_error == "RuntimeError: unsupported op: sdpa"

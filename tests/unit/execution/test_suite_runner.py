# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Tests for execution.suite_runner, asserted on the GraphResult it returns."""

import io
import os
import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from dnn_benchmarking.common.exceptions import ExecutionError, UnsupportedGraphError
from dnn_benchmarking.config.benchmark_config import (
    MetricsConfig,
    PyTorchSdpaBackendName,
    ReferencePrecision,
    SuiteConfig,
    ValidationConfig,
)
from dnn_benchmarking.execution import suite_runner
from dnn_benchmarking.execution.buffer_manager import generate_input_data
from dnn_benchmarking.execution.timing import Measurement, StallFallbackError
from dnn_benchmarking.graph.loader import GraphLoader
from dnn_benchmarking.graph.tensor_info import TensorInfo
from dnn_benchmarking.metrics._diagnostic import reset as reset_warnings
from dnn_benchmarking.reporting.reporter import Reporter
from dnn_benchmarking.reporting.statistics import BenchmarkStats, TimingInfo
from dnn_benchmarking.reporting.suite_results import OracleResult, graph_id_for
from tests.rocke_graphs import sdpa_graph

GRAPH = {"name": "g", "nodes": [], "tensors": []}
PATH = Path("g.json")
REF = np.arange(4, dtype=np.float32)
NATIVE, FLOAT64 = ReferencePrecision.NATIVE, ReferencePrecision.FLOAT64


def _tensor(uid, is_output):
    return TensorInfo(
        uid=uid,
        name=f"t{uid}",
        dims=[4],
        strides=[1],
        data_type="float",
        is_virtual=False,
        is_output=is_output,
    )


TENSORS = [_tensor(1, False), _tensor(2, True)]

# Philox dropout graph: q 1, k 2, v 3, o 4 (tests/rocke_graphs.py), rng_dump 5,
# seed 6, offset 7.
O_UID, DUMP_UID = 4, 5
O_SHAPE, DUMP_SHAPE = (1, 2, 4, 8), (1, 2, 4, 4)
P = 0.9


def _philox_graph(rng_dump=True, p=P):
    """An SDPA forward graph with Philox dropout; its tensors, outputs marked."""
    graph = sdpa_graph(b=1, hq=2, hkv=2, s=4, d=8, dropout_probability=p)
    node = graph["nodes"][0]
    for uid, name in ((6, "seed"), (7, "offset")):
        graph["tensors"].append(
            {
                "uid": uid,
                "name": name,
                "dims": [1, 1, 1, 1],
                "strides": [1, 1, 1, 1],
                "data_type": "int64",
                "virtual": False,
            }
        )
        node["inputs"][f"{name}_tensor_uid"] = uid
    if rng_dump:
        graph["tensors"].append(
            {
                "uid": DUMP_UID,
                "name": "rng_dump",
                "dims": list(DUMP_SHAPE),
                "strides": [32, 16, 4, 1],
                "data_type": "float",
                "virtual": False,
            }
        )
        node["outputs"]["rng_dump_tensor_uid"] = DUMP_UID
    return graph, GraphLoader().extract_tensor_info(graph)


def _dump(*ones):
    """A 0/1 dump with 1 at the given flat indices."""
    dump = np.zeros(DUMP_SHAPE, np.float32)
    dump.reshape(-1)[list(ones)] = 1.0
    return dump


def _philox_o(dump):
    """The fake reference's O for ``dump``: a different dump gives another O."""
    return np.repeat(dump, 2, axis=-1).astype(np.float32)


# Two valid dumps at p = 0.9 (n = 32: 3 of 32 kept is within the keep-rate bound).
DUMP_A, DUMP_B = _dump(0, 5, 9), _dump(1, 6, 30)


def _measurement(**kw):
    base = dict(
        kernel_ms=[1.0] * 10,
        host_ms=[0.01] * 10,
        mode="staged",
        timer="hip",
        cache_mode="warm",
        warmup_iters=2,
        first_call_ms=5.0,
    )
    return Measurement(**{**base, **kw})


def _stall_aware(f, key, policy):
    """Fail the stall gate for ``key`` while staging is allowed; once the
    runner disables it, time in events mode like ``timing.measure``."""
    if key in f.stall and policy.stall_gate:
        raise StallFallbackError("stall watchdog invalidated the measurement")
    if not policy.stall_gate:
        return _measurement(mode="events", fallback_reason="stall gate failed")
    return _measurement(**f.measurement)


class Fake:
    """Knobs shared by the fake executors, buffers and probes of one test."""

    def __init__(self):
        self.discovered = [1, 2]
        self.discover_error = None
        self.prepare_errors = {}
        self.bench_errors = {}
        self.measurement = {}
        self.engine_output = REF.copy()
        # (engine_id, uid) -> output of that engine; others get engine_output.
        self.engine_outputs = {}
        self.current_engine = None  # engine of the last execute_once
        # The engine never writes the rng_dump: the buffer keeps its fill.
        self.dump_unwritten = False
        self.tuned_outputs = {}  # uid -> output saved by the tuned child
        self.torch_error = None
        self.torch_execute_error = None
        self.clocks = []
        self.events = []
        self.torch_options = []
        self.torch_buffer_devices = []
        self.buffer_devices = []  # device of each hipDNN BufferManager
        self.torch_outputs_on_gpu = False
        self.torch_outputs_written = False
        self.policies = []
        # (call, handle, HIPDNN_DISABLE_CACHE) per plan build/run, in order;
        # ("tuned", engine_id, None) per tuned-child start.
        self.calls = []
        self.buffer_infos = []  # TensorInfo lists the buffer managers received
        self.tuned = []  # keyword arguments of each run_hipdnn_tuned call
        self.stall = set()  # engine ids (or 'pytorch') whose stall gate fails
        # What the PyTorch executor's capture_dispatch returns, or raises.
        self.torch_dispatch = {
            "sdpa_backend": None,
            "fa_library": None,
            "kernels": ["k"],
        }


@pytest.fixture
def fake(monkeypatch):
    reset_warnings()
    f = Fake()

    class Executor:
        def __init__(self, graph_json_str, policy):
            f.policies.append(policy)
            self.policy = policy
            self.tag = ""
            self.build_time_ms, self.workspace_size = 0.0, 0

        def _call(self, name, handle):
            f.calls.append(
                (self.tag + name, handle, os.environ.get("HIPDNN_DISABLE_CACHE"))
            )

        def discover_engines(self, handle):
            f.events.append("discover")
            if f.discover_error:
                raise f.discover_error
            return list(f.discovered)

        def prime(self, handle, engine_id):
            self._call("prime", handle)

        def prepare(self, handle, engine_id=None, knobs=None):
            self.tag = "tuned." if knobs else ""
            self._call("prepare", handle)
            self.engine_id = engine_id
            if engine_id in f.prepare_errors:
                raise f.prepare_errors[engine_id]
            # Distinct OOTB and tuned build times, so a row cannot report the
            # other plan's build.
            self.build_time_ms = 7.0 if knobs else 2.0
            self.workspace_size = 64

        def engine_knob_ids(self, engine_id):
            return ["global.benchmarking"]

        def benchmark(self, handle, variant_pack):
            self._call("benchmark", handle)
            f.events.append(("benchmark", self.engine_id, self.policy.stall_gate))
            if self.engine_id in f.bench_errors:
                raise f.bench_errors[self.engine_id]
            return _stall_aware(f, self.engine_id, self.policy)

        def capture_dispatch(self, handle, variant_pack):
            return {"sdpa_backend": None, "fa_library": None, "kernels": ["hipdnn"]}

        def execute_once(self, handle, variant_pack):
            self._call("execute_once", handle)
            f.events.append("execute_once")
            f.current_engine = self.engine_id

        def __del__(self):
            f.events.append("executor_freed")

    class BufferManager:
        def __init__(self, tensor_infos, device=None):
            self.nan_uids = set()
            f.buffer_devices.append(device)
            f.buffer_infos.append(tensor_infos)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.cleanup()
            return False

        def cleanup(self, *, keep_inputs=False):
            if not keep_inputs:
                f.events.append("buffers_freed")

        def allocate_all(self):
            pass

        def load_input_data(self, data):
            pass

        def zero_outputs(self, nan_uids=()):
            f.events.append(
                ("zero_outputs", tuple(sorted(nan_uids)))
                if nan_uids
                else "zero_outputs"
            )
            self.nan_uids = set(nan_uids)

        def create_variant_pack(self):
            return {}

        def get_output_tensor(self, uid):
            return None

        def get_output_data(self, uid):
            f.events.append("read_output")
            if f.dump_unwritten and uid == DUMP_UID:
                fill = np.nan if uid in self.nan_uids else 0.0
                return np.full(DUMP_SHAPE, fill, np.float32)
            return f.engine_outputs.get((f.current_engine, uid), f.engine_output)

    class Probe:
        def clocks(self):
            return f.clocks.pop(0) if f.clocks else None

    def run_hipdnn_tuned(**kw):
        f.calls.append(("tuned", kw["engine_id"], None))
        f.tuned.append(kw)
        validate = kw.get("validate_philox")
        saved = SimpleNamespace(
            get_output_tensor=lambda uid: None, get_output_data=f.tuned_outputs.get
        )
        correctness = validate(saved) if validate is not None else None
        if kw["reference_outputs"] is not None:
            correctness = suite_runner.check_correctness(
                saved,
                f.buffer_infos[-1],
                kw["reference_outputs"],
                kw["config"].validation.provider.value,
                kw["config"],
            )
        kw["row"].oracle = OracleResult(
            tuning_available=True,
            timing=TimingInfo.from_measurement(_measurement()),
            gpu_kernel_stats=BenchmarkStats.from_timings([0.5] * 10),
            correctness=correctness,
        )

    monkeypatch.setattr(suite_runner, "Executor", Executor)
    monkeypatch.setattr(suite_runner, "run_hipdnn_tuned", run_hipdnn_tuned)
    monkeypatch.setattr(suite_runner, "BufferManager", BufferManager)
    monkeypatch.setattr(suite_runner, "GpuSmiProbe", Probe)
    monkeypatch.setitem(
        sys.modules,
        "hipdnn_frontend",
        SimpleNamespace(
            engine_id_to_name=lambda eid: "",
        ),
    )
    return f


@pytest.fixture
def fake_torch(fake, monkeypatch):
    """PyTorch executor/buffers and a CPU reference provider."""
    pytest.importorskip("torch")
    from dnn_benchmarking.execution import pytorch_buffer_manager, pytorch_executor

    class TorchExecutor:
        def __init__(
            self,
            graph_json,
            policy,
            *,
            pytorch_sdpa_backend,
            pytorch_rocm_fa_library=None,
        ):
            fake.policies.append(policy)
            self.policy = policy
            fake.torch_options.append((pytorch_sdpa_backend, pytorch_rocm_fa_library))
            self.device = "cuda:3"  # not the buffer manager's cuda:0 default
            self.notes = []

        def prepare(self):
            if fake.torch_error:
                raise fake.torch_error

        def benchmark(self, tensors):
            fake.torch_outputs_written = True
            return _stall_aware(fake, "pytorch", self.policy)

        def capture_dispatch(self):
            if isinstance(fake.torch_dispatch, Exception):
                raise fake.torch_dispatch
            return dict(fake.torch_dispatch)

        def execute_once(self, tensors):
            if fake.torch_execute_error:
                raise fake.torch_execute_error
            fake.torch_outputs_written = True

    class TorchBuffers:
        def __init__(self, tensor_infos, device):
            fake.torch_buffer_devices.append(device)
            self._outputs = [t for t in tensor_infos if t.is_output]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            fake.events.append("torch_buffers_freed")
            return False

        allocate_all = load_input_data = lambda self, *a: None

        def zero_outputs(self):
            fake.torch_outputs_written = False

        def get_tensors(self):
            if fake.torch_outputs_on_gpu:
                import torch

                return {
                    t.uid: SimpleNamespace(is_cuda=True, detach=lambda: torch.zeros(4))
                    for t in self._outputs
                }
            return {t.uid: SimpleNamespace(is_cuda=False) for t in self._outputs}

        def get_output_tensors(self):
            return self._outputs

        def get_output_data(self, uid):
            # Zeros unless the graph ran since the last zero_outputs().
            return REF.copy() if fake.torch_outputs_written else np.zeros_like(REF)

    class CpuReference:
        """``estimated_bytes`` by precision: an int sets both."""

        estimated_bytes = 0
        float64 = False  # supports_float64
        float64_error = None  # raised by a float64 compute
        float64_output = REF.astype(np.float64)
        device_error = None  # raised by a Philox reference on a device

        def supports_float64(self, graph_json):
            return self.float64

        def estimate_host_bytes(self, graph_json, precision=NATIVE):
            if isinstance(self.estimated_bytes, dict):
                return self.estimated_bytes[precision]
            return self.estimated_bytes

        def compute_reference(
            self, graph_json, input_data, *, precision, device, philox_dumps=None
        ):
            if philox_dumps is not None:
                fake.events.append(
                    ("philox_reference", {u: d.copy() for u, d in philox_dumps.items()})
                )
                if device is not None and self.device_error is not None:
                    raise self.device_error
                (dump,) = philox_dumps.values()
                return {
                    O_UID: suite_runner.ReferenceOutput(
                        data=_philox_o(dump), tensor_uid=O_UID
                    )
                }
            if precision is NATIVE:
                fake.events.append("cpu_reference")
                return {2: suite_runner.ReferenceOutput(data=REF.copy(), tensor_uid=2)}
            fake.events.append(("float64_reference", device))
            if self.float64_error is not None:
                raise self.float64_error
            return {
                2: suite_runner.ReferenceOutput(
                    data=self.float64_output.copy(), tensor_uid=2, precision="float64"
                )
            }

    fake.cpu_reference = CpuReference()

    monkeypatch.setattr(pytorch_executor, "PyTorchCudaExecutor", TorchExecutor)
    monkeypatch.setattr(
        pytorch_buffer_manager, "PyTorchCudaBufferManager", TorchBuffers
    )
    monkeypatch.setattr(
        suite_runner,
        "_reference_provider",
        lambda config, graph_json: (fake.cpu_reference, None),
    )
    return fake


class _Handle:
    """hipdnn.Handle stand-in; the oracle builds a second one on this stream."""

    def __init__(self, names=None):
        self.names = names or {1: "ENG_A", 2: "ENG_B"}
        self.stream = None

    def get_engine_info(self, eid):
        return SimpleNamespace(engine_name=self.names.get(eid, ""), version="2.1")

    def get_stream(self):
        return self.stream

    def set_stream(self, stream):
        self.stream = stream


def _run(handle="default", graph=GRAPH, tensors=TENSORS, **config):
    out = io.StringIO()
    result = suite_runner.run_graph(
        PATH,
        graph,
        tensors,
        SuiteConfig(**config),
        Reporter(out),
        [suite_runner.hipdnn_planner(_Handle() if handle == "default" else handle)],
    )
    return result, out.getvalue()


def _validate(**config):
    return _run(validation=ValidationConfig(provider="pytorch"), **config)


@pytest.mark.parametrize(
    "capture", ["missing-torch", "no-gpu", "success", "unavailable", "inactive"]
)
def test_hipdnn_records_one_native_launch_without_changing_timings(
    fake, monkeypatch, capsys, capture
):
    from dnn_benchmarking.execution import executor, pytorch_dispatch

    native = suite_runner.Executor
    calls = []
    failures = iter([False, True])

    def import_torch(name):
        assert not any(
            isinstance(e, tuple) and e[0] == "benchmark" for e in fake.events
        )
        calls.append("import")
        if capture == "missing-torch":
            raise ImportError("No module named 'torch'")
        return SimpleNamespace(
            version=SimpleNamespace(hip="7.0"),
            cuda=SimpleNamespace(
                is_available=lambda: capture != "no-gpu",
                init=init_gpu,
            ),
        )

    def init_gpu():
        assert not any(
            isinstance(e, tuple) and e[0] == "benchmark" for e in fake.events
        )
        calls.append("init")

    def prime_profiler(torch):
        calls.append("prime")

    monkeypatch.setattr(pytorch_dispatch, "_prime_rocm_profiler", prime_profiler)

    preload = cache(pytorch_dispatch._preload_torch.__wrapped__)
    monkeypatch.setattr(pytorch_dispatch, "import_module", import_torch)
    monkeypatch.setattr(pytorch_dispatch, "_preload_torch", preload)

    def enqueue(self, handle, variant_pack):
        assert ("benchmark", self.engine_id, self.policy.stall_gate) in fake.events
        calls.append(self.engine_id)

    def profile(launch):
        calls.append("start")
        launch()
        calls.append("stop")
        if capture == "unavailable":
            if next(failures):
                raise RuntimeError("trace export failed")
            return [{"cat": "gpu_memset", "name": "fill"}]
        if capture == "inactive":
            return [{"name": "Process"}, {"cat": "Trace", "name": "PyTorch Profiler"}]
        return [{"cat": "kernel", "name": f"plan-{calls[-3]}"}]

    monkeypatch.setattr(native, "capture_dispatch", executor.Executor.capture_dispatch)
    monkeypatch.setattr(
        native, "_get_execution_stream", lambda self, handle: 0, raising=False
    )
    monkeypatch.setattr(native, "enqueue", enqueue, raising=False)
    monkeypatch.setattr(executor, "device_sync", lambda backend: calls.append("sync"))
    monkeypatch.setattr(pytorch_dispatch, "profile_launch", profile)

    result, _ = _run()

    rows = result.results
    assert [r.ootb.gpu_kernel_stats.median_ms for r in rows] == [1.0, 1.0]
    launches = ["sync", "start", 1, "sync", "stop", "sync", "start", 2, "sync", "stop"]
    warmup = (
        [] if capture in {"missing-torch", "no-gpu"} else ["prime", "init", *launches]
    )
    assert calls == ["import", *warmup]
    dispatch = [r.ootb.dispatch for r in rows]
    warnings = [
        w for r in rows for w in r.warnings or [] if "dispatch not recorded" in w
    ]
    if capture == "success":
        assert dispatch == [
            {"sdpa_backend": None, "fa_library": None, "kernels": ["plan-1"]},
            {"sdpa_backend": None, "fa_library": None, "kernels": ["plan-2"]},
        ]
    elif capture == "unavailable":
        assert dispatch == [
            {"sdpa_backend": None, "fa_library": None, "kernels": None},
            None,
        ]
        assert any("no GPU kernel" in w for w in warnings)
        assert any("trace export failed" in w for w in warnings)
    elif capture == "inactive":
        assert dispatch == [None, None]
        assert len(warnings) == 2
        assert all("profiler context may be inactive" in w for w in warnings)
    else:
        assert dispatch == [None, None]
        reason = "No module named 'torch'" if capture == "missing-torch" else "no GPU"
        assert all(reason in w for w in warnings)
    if capture == "success":
        assert not warnings
    else:
        assert len(warnings) == 2
        assert capsys.readouterr().err.count("dispatch not recorded") == 1


def test_fast_sdpa_backward_times_without_torch_or_kernel_capture(fake, monkeypatch):
    from dnn_benchmarking.execution import sdpa_backward_inputs

    def unexpected(*args):
        pytest.fail("Fast mode must not load PyTorch or capture kernel names")

    monkeypatch.setattr(suite_runner, "preload_torch", unexpected)
    monkeypatch.setattr(suite_runner, "_record_dispatch", unexpected)
    monkeypatch.setattr(sdpa_backward_inputs, "_torch", unexpected)
    path = Path(__file__).resolve().parents[3] / "graphs" / "sample_sdpa_backward.json"
    loader = GraphLoader()
    graph = loader.load_json(path)
    result, _ = _run(
        graph=graph,
        tensors=loader.extract_tensor_info(graph),
        fast=True,
        engine_filter=[1],
        plugin_paths=[Path("libmiopen_plugin.so")],
    )

    (row,) = result.results
    assert row.status == "success"
    assert row.to_dict()["ootb"]["dispatch"] is None
    assert not any("dispatch not recorded" in w for w in row.warnings or [])


@pytest.fixture
def reference(monkeypatch):
    """--validate with host reference outputs and no PyTorch row (no torch)."""

    def prepare(ctx):
        ctx.reference_outputs = {
            2: suite_runner.ReferenceOutput(data=REF.copy(), tensor_uid=2)
        }

    monkeypatch.setattr(suite_runner, "_prepare_references", prepare)


@pytest.mark.parametrize(
    "prime_once, primes", [(False, 2), (True, 1)], ids=["default", "fast"]
)
def test_engine_primes_once_per_run_only_with_prime_once(fake, prime_once, primes):
    """--fast primes an engine before its first graph only; the default primes
    before every graph. Every graph still builds its own plan."""
    planner = suite_runner.hipdnn_planner(_Handle(), prime_once=prime_once)
    for _ in range(2):
        graph = suite_runner.run_graph(
            PATH,
            GRAPH,
            TENSORS,
            SuiteConfig(engine_filter=[1]),
            Reporter(io.StringIO()),
            [planner],
        )
        assert [r.status for r in graph.results] == ["success"]
    calls = [call for call, _, _ in fake.calls]
    assert (calls.count("prime"), calls.count("prepare")) == (primes, 2)


def test_a_failed_prime_is_retried_on_the_next_graph(fake, monkeypatch):
    """Only a successful prime counts: a row that failed to prime leaves the
    engine cold, so the next graph primes it again."""
    planner = suite_runner.hipdnn_planner(_Handle(), prime_once=True)
    real_prime = suite_runner.Executor.prime
    failures = [RuntimeError("provider setup failed")]

    def prime(self, handle, engine_id):
        if failures:
            raise failures.pop()
        real_prime(self, handle, engine_id)

    monkeypatch.setattr(suite_runner.Executor, "prime", prime)
    statuses = []
    for _ in range(3):
        graph = suite_runner.run_graph(
            PATH,
            GRAPH,
            TENSORS,
            SuiteConfig(engine_filter=[1]),
            Reporter(io.StringIO()),
            [planner],
        )
        statuses += [r.status for r in graph.results]
    calls = [call for call, _, _ in fake.calls]
    assert statuses == ["error", "success", "success"]
    assert calls.count("prime") == 1  # graph 2 primed; graph 3 found it warm


def test_hipdnn_default_reports_executed_engine_after_stall_retry(fake, monkeypatch):
    fake.stall = {None}
    monkeypatch.setattr(
        suite_runner.Executor,
        "active_engine_id",
        property(lambda self: 1 if self.policy.stall_gate else 2),
        raising=False,
    )
    graph, _ = _run(hipdnn_default=True)
    assert "discover" not in fake.events
    assert [e for e in fake.events if isinstance(e, tuple)] == [
        ("benchmark", None, True),
        ("benchmark", None, False),
    ]
    (row,) = graph.results
    assert graph.engine_ids == [2]
    assert (row.engine_id, row.engine_name, row.engine_version) == (2, "ENG_B", "2.1")
    assert row.ootb.timing.mode == "events"


@pytest.mark.parametrize(
    "error,status",
    [
        (UnsupportedGraphError("unsupported"), "no_engines"),
        (RuntimeError("bad"), "error"),
    ],
)
def test_hipdnn_default_build_failure_has_no_invented_engine(fake, error, status):
    fake.prepare_errors[None] = error
    graph, _ = _run(hipdnn_default=True)
    assert graph.status == status
    assert graph.engine_ids == []
    (row,) = graph.results
    assert row.engine_id is None
    assert str(error) in (graph.message or graph.error)


def test_one_hipdnn_row_per_engine_named_from_engine_info(fake):
    graph, progress = _run()

    assert graph.graph_id == graph_id_for(GRAPH)
    assert graph.status == "ok" and graph.error is None
    assert [
        (r.runtime, r.engine_id, r.engine_name, r.engine_version, r.verdict)
        for r in graph.results
    ] == [
        ("hipdnn", 1, "ENG_A", "2.1", "unchecked"),
        ("hipdnn", 2, "ENG_B", "2.1", "unchecked"),
    ]
    assert "ENG_A" in progress and "ENG_B" in progress


@pytest.mark.parametrize(
    "info_name, handle_name, registry_name, expected",
    [
        ("ENG_A", "H", "REG", "ENG_A"),
        # Plugin-supplied engines: only the handle knows the name.
        ("", "hipkernel:Attn", "", "hipkernel:Attn"),
        ("", IndexError, "REG", "REG"),
        ("", "", "", "0x0000000000000001"),
    ],
)
def test_engine_name_falls_back_through_handle_registry_then_hex(
    fake, monkeypatch, info_name, handle_name, registry_name, expected
):
    monkeypatch.setitem(
        sys.modules,
        "hipdnn_frontend",
        SimpleNamespace(engine_id_to_name=lambda eid: registry_name),
    )
    fake.discovered = [1]
    handle = _Handle({1: info_name})

    def handle_lookup(eid):
        if handle_name is IndexError:
            raise IndexError(eid)
        return handle_name

    handle.engine_id_to_name = handle_lookup

    graph, progress = _run(handle=handle)

    assert graph.results[0].engine_name == expected
    assert "WARNING" not in progress


@pytest.mark.parametrize(
    "stage, error, status, message",
    [
        ("prepare", UnsupportedGraphError("no plan"), "skipped", "no plan"),
        ("prepare", ExecutionError("build"), "error", "ExecutionError: build"),
        ("bench", RuntimeError("hip"), "error", "RuntimeError: hip"),
    ],
)
def test_engine_failure_is_isolated_to_its_row(fake, stage, error, status, message):
    getattr(fake, f"{stage}_errors")[1] = error

    failed, ok = _run()[0].results

    assert (
        failed.status,
        failed.verdict,
        failed.error_message or failed.skip_reason,
    ) == (status, status, message)
    assert failed.engine_name == "ENG_A"
    assert failed.ootb.gpu_kernel_stats is None and failed.ootb.correctness is None
    assert ok.status == "success"


def test_row_timing_throughput_and_noise_from_the_measurement(fake, monkeypatch):
    monkeypatch.setattr(
        suite_runner, "compute_flops", lambda g, data=None: 2_000_000_000
    )
    fake.discovered = [1]
    # Median 1 ms, mean 1.4 ms: throughput must come from the median.
    # Every timing field off its default, so a row cannot claim a cache mode,
    # block size or cap its measurement did not use.
    fake.measurement = dict(
        kernel_ms=[1.0] * 9 + [5.0],
        capped=True,
        mode="events",
        timer="torch",
        cache_mode="cold",
        warmup_iters=7,
        timing_block=4,
        fallback_reason="no stream wait",
    )

    row = _run()[0].results[0]

    assert row.ootb.gpu_kernel_stats.median_ms == pytest.approx(1.0)
    assert row.ootb.host_stats.median_ms == pytest.approx(0.01)
    assert row.ootb.derived_tflops_per_s == pytest.approx(2.0)
    assert row.ootb.derived_gbytes_per_s == pytest.approx(32 / 1e-3 / 1e9)
    assert row.to_dict()["ootb"]["timing"] == {
        "mode": "events",
        "timer": "torch",
        "warmup_iters": 7,
        "samples": 10,  # the loop's sample count, beyond --iters when extended
        "first_call_ms": 5.0,
        "capped": True,
        "fallback_reason": "no stream wait",
        "launch_mode": "raw",
        "requested_warmup_iters": None,
        "flush_method": None,
        "flush_bytes": None,
        "rotated_buffers": 1,
        "timed_work_notes": None,
    }
    assert row.ootb.workspace_bytes == 64
    assert row.ootb.cpu_build_time_ms == 2.0
    warnings = " | ".join(row.warnings)
    for expected in (
        "outlier: max 5.0x median",
        "capped at max_iters",
        "events timing: no stream wait",
    ):
        assert expected in warnings


def test_every_executor_gets_the_run_policy(fake):
    config = dict(warmup_iters=3, benchmark_iters=5, cache_mode="cold")

    _run(oracle=True, **config)

    # Discovery, then per engine the prime and the OOTB plan; the tuned run
    # gets the same config in its child.
    policy = SuiteConfig(**config).timing_policy
    assert fake.policies == [policy] * 5
    assert [kw["config"].timing_policy for kw in fake.tuned] == [policy] * 2


def test_tuned_child_starts_after_the_ootb_row_is_timed_and_validated(fake, reference):
    """Per engine: one untimed prime, the timed OOTB build, its timed loop and
    validation, then the tuned child with the graph's references, so the tuned
    run never shares this process or its selection state."""
    handle = _Handle()

    graph, _ = _validate(handle=handle, oracle=True, engine_filter=[1, 2])

    assert [(name, arg) for name, arg, _ in fake.calls] == [
        ("prime", handle),
        ("prepare", handle),
        ("benchmark", handle),
        ("execute_once", handle),
        ("tuned", 1),
        ("prime", handle),
        ("prepare", handle),
        ("benchmark", handle),
        ("execute_once", handle),
        ("tuned", 2),
    ]
    for kw in fake.tuned:
        assert kw["reference_outputs"] is not None
        assert kw["graph_path"] == PATH
    assert [r.verdict for r in graph.results if r.role == "engine"] == ["passed"] * 2


def test_no_metrics_skips_probes_and_throughput(fake, monkeypatch):
    monkeypatch.setattr(
        suite_runner, "compute_flops", lambda g, data=None: 2_000_000_000
    )
    fake.discovered = [1]
    fake.clocks = [{"sclk_mhz": 1700}]

    row = _run(metrics=MetricsConfig(basic=False))[0].results[0]

    assert row.ootb.gpu_kernel_stats is not None
    assert row.clocks_after is None and row.ootb.derived_tflops_per_s is None


CLOCK = {"sclk_mhz": 1700.0, "throttle_status": 0}


@pytest.mark.parametrize(
    "after, throttled",
    [
        (CLOCK, False),
        ({**CLOCK, "sclk_mhz": 1400.0}, False),  # DPM drop, not throttling
        ({**CLOCK, "throttle_status": 4}, True),
        (None, False),
    ],
)
def test_clocks_after_the_timed_loop_flag_throttling(fake, after, throttled):
    fake.discovered = [1]
    fake.clocks = [after]

    row = _run()[0].results[0]

    assert row.clocks_after == after
    assert ("throttled" in row.warnings) is throttled


def test_unsupported_graph_has_no_engines_and_keeps_the_reason(fake):
    fake.discover_error = UnsupportedGraphError("nothing applies")

    graph, _ = _run()

    assert graph.status == "no_engines"
    assert graph.results == [] and graph.error is None
    assert graph.message == "nothing applies"
    assert graph.input_fingerprint is None


def test_no_engines_still_records_the_timed_reference(fake_torch):
    fake_torch.discovered = []

    graph, _ = _validate()

    assert graph.status == "no_engines"
    (reference,) = graph.results
    assert (reference.role, reference.status) == ("reference", "success")
    assert reference.ootb.gpu_kernel_stats.median_ms > 0


def test_all_engine_plans_skipped_still_record_the_timed_reference(fake_torch):
    fake_torch.prepare_errors = {
        engine_id: UnsupportedGraphError("plan unsupported")
        for engine_id in fake_torch.discovered
    }

    graph, _ = _validate()

    reference, *engines = graph.results
    assert (reference.role, reference.status) == ("reference", "success")
    assert reference.ootb.gpu_kernel_stats.median_ms > 0
    assert [(row.engine_id, row.status) for row in engines] == [
        (1, "skipped"),
        (2, "skipped"),
    ]


@pytest.mark.parametrize(
    "failure, status",
    [
        ("RuntimeError", "error"),
        ("MemoryError", "error"),
        ("OutOfMemoryError", "error"),
        ("UnsupportedGraphError", "skipped"),
    ],
)
def test_later_input_fill_error_preserves_timed_rows(
    fake_torch, monkeypatch, failure, status
):
    from torch.cuda import OutOfMemoryError

    exception = {
        "RuntimeError": RuntimeError,
        "MemoryError": MemoryError,
        "OutOfMemoryError": OutOfMemoryError,
        "UnsupportedGraphError": UnsupportedGraphError,
    }[failure]

    def write(info, storage):
        if fake_torch.current_engine == 1:
            raise exception("cannot write input")

    def load_input_data(self, spec):
        spec.fill_storage(TENSORS, None, write, None)

    monkeypatch.setattr(suite_runner.BufferManager, "load_input_data", load_input_data)

    graph, _ = _validate()

    assert graph.status == "ok"
    reference, first, second = graph.results
    assert (reference.role, reference.status) == ("reference", "success")
    assert reference.ootb.gpu_kernel_stats.median_ms > 0
    assert (first.engine_id, first.verdict) == (1, "passed")
    assert first.ootb.gpu_kernel_stats.median_ms > 0
    assert (second.engine_id, second.status) == (2, status)
    if status == "error":
        reported_type = "InputGenerationError" if failure == "RuntimeError" else failure
        assert second.error_message.startswith(f"{reported_type}:")


def _varlen_graph(sources=("q", "kv")):
    batches, heads, seq, head_dim = 3, 1, 8, 4

    def tensor(uid, name, dims, dtype="float"):
        return {
            "uid": uid,
            "name": name,
            "dims": dims,
            "strides": [int(np.prod(dims[i + 1 :])) for i in range(len(dims))],
            "data_type": dtype,
            "virtual": False,
        }

    dims = [batches, heads, seq, head_dim]
    inputs = {"q_tensor_uid": 1, "k_tensor_uid": 2, "v_tensor_uid": 3}
    inputs.update(
        {
            f"seq_len_{s}_tensor_uid": uid
            for s, uid in (("q", 7), ("kv", 8))
            if s in sources
        }
    )
    return {
        "name": "varlen",
        "tensors": [
            tensor(1, "q", dims),
            tensor(2, "k", dims),
            tensor(3, "v", dims),
            tensor(4, "o", dims),
            tensor(5, "stats", [batches, heads, seq, 1]),
            tensor(7, "seq_len_q", [batches], "int32"),
            tensor(8, "seq_len_kv", [batches], "int32"),
        ],
        "nodes": [
            {
                "name": "sdpa",
                "type": "SdpaAttributes",
                "inputs": inputs,
                "outputs": {"o_tensor_uid": 4, "stats_tensor_uid": 5},
                "attributes": {"attn_scale_value": 0.5},
            }
        ],
    }


def _run_varlen(graph_json, **config):
    from dnn_benchmarking.graph.loader import GraphLoader

    out = io.StringIO()
    graph = suite_runner.run_graph(
        PATH,
        graph_json,
        GraphLoader().extract_tensor_info(graph_json),
        SuiteConfig(**config),
        Reporter(out),
        [suite_runner.hipdnn_planner(_Handle())],
    )
    return graph, out.getvalue()


def test_varlen_graph_gives_the_buffer_manager_resolved_layouts(fake):
    fake.discovered = [1]

    _run_varlen(_varlen_graph())

    (infos,) = fake.buffer_infos
    operands = {i.name: i for i in infos}
    for name in ("q", "k", "v", "o", "stats"):
        assert operands[name].varlen is not None, name
        assert len(operands[name].varlen.lengths) == 3


def test_varlen_graph_reports_the_per_batch_flops_not_the_dense_count(fake):
    from dnn_benchmarking.execution.buffer_manager import generate_input_data
    from dnn_benchmarking.graph.loader import GraphLoader
    from dnn_benchmarking.metrics import compute_flops

    fake.discovered = [1]
    graph_json = _varlen_graph()
    config = SuiteConfig()
    infos = GraphLoader().extract_tensor_info(graph_json)
    data = generate_input_data(infos, config.seed, graph_json)
    expected = compute_flops(graph_json, data)
    dense = compute_flops(graph_json)
    assert expected != dense

    (row,) = _run_varlen(graph_json)[0].results

    assert row.analytical_flops == expected


def test_varlen_sdpa_stats_with_matching_infinities_pass_validation(fake, monkeypatch):
    """Dead rows hold -inf in the engine and the reference; the resolved tensor
    infos must reach the check so the stats output compares with matching
    infinities."""
    fake.discovered = [1]
    shape = (3, 1, 8)
    stats = np.full((*shape, 1), -np.inf, np.float32)
    out = np.zeros((*shape, 4), np.float32)
    outputs = {4: out, 5: stats}

    def prepare(ctx):
        ctx.reference_outputs = {
            uid: suite_runner.ReferenceOutput(data=data.copy(), tensor_uid=uid)
            for uid, data in outputs.items()
        }

    monkeypatch.setattr(suite_runner, "_prepare_references", prepare)
    monkeypatch.setattr(
        suite_runner.BufferManager,
        "get_output_data",
        lambda self, uid: outputs[uid].copy(),
    )

    graph, _ = _run_varlen(
        _varlen_graph(), validation=ValidationConfig(provider="pytorch")
    )

    (infos,) = fake.buffer_infos
    assert sum(next(i for i in infos if i.name == "stats").varlen.lengths) > 0
    (row,) = graph.results
    assert row.verdict == "passed"


def test_graph_the_varlen_resolver_refuses_has_no_engines_and_names_the_tensor(fake):
    graph, _ = _run_varlen(_varlen_graph(sources=("q",)))

    assert graph.status == "no_engines"
    assert graph.results == [] and graph.error is None
    assert "seq_len" in graph.message and "'q'" in graph.message


@pytest.mark.parametrize(
    "patch, error",
    [
        ("discover", "Engine discovery failed: ExecutionError: driver"),
        ("inputs", "Input data generation failed: ValueError: bad dims"),
    ],
)
def test_graph_level_failure_sets_error_without_rows(fake, monkeypatch, patch, error):
    if patch == "discover":
        fake.discover_error = ExecutionError("driver")
    else:

        def fail(*args, **kwargs):
            raise ValueError("bad dims")

        monkeypatch.setattr(suite_runner, "make_input_spec", fail)

    graph, _ = _run()

    assert graph.status == "error" and graph.error == error
    assert graph.results == []


@pytest.mark.parametrize(
    "engine_output, verdict",
    [(REF.copy(), "passed"), (REF + 1.0, "failed")],
)
def test_engines_are_validated_against_the_timed_reference(
    fake_torch, engine_output, verdict
):
    fake_torch.discovered = [1]
    fake_torch.engine_output = engine_output

    reference, engine = _validate()[0].results

    assert (reference.role, reference.verdict) == ("reference", "reference")
    assert engine.verdict == verdict
    assert engine.ootb.correctness.n_total == 4


def test_missing_reference_fails_validation_with_the_reason(fake, monkeypatch):
    reason = "Reference provider 'pytorch' does not support this graph"
    monkeypatch.setattr(
        suite_runner, "_reference_provider", lambda c, g: (None, reason)
    )
    fake.discovered = [1]

    (engine,) = _validate()[0].results

    assert engine.verdict == "failed"
    assert engine.ootb.correctness.error_message == reason


@pytest.mark.parametrize(
    "sdpa_backend, reference_status, reference_reason, engine_verdict, engine_reason",
    [
        # CPU reference serves as fallback, and the row names the failed step
        (
            "default",
            "skipped",
            "Timing skipped (ExecutionError: PyTorch GPU not available).",
            "passed",
            None,
        ),
        # strict selection never falls back, and says why
        (
            "math",
            "error",
            "Timing failed (ExecutionError: PyTorch GPU not available).",
            "failed",
            "Timing failed (ExecutionError: PyTorch GPU not available).",
        ),
    ],
)
def test_failed_timed_reference(
    fake_torch,
    sdpa_backend,
    reference_status,
    reference_reason,
    engine_verdict,
    engine_reason,
):
    fake_torch.discovered = [1]
    fake_torch.torch_error = ExecutionError("PyTorch GPU not available")

    reference, engine = _validate(pytorch_sdpa_backend=sdpa_backend)[0].results

    assert reference.role == "reference"
    assert reference.status == reference_status
    assert (reference.error_message or reference.skip_reason).startswith(
        reference_reason
    )
    assert engine.verdict == engine_verdict
    assert engine.ootb.correctness.error_message == engine_reason


def test_a_skipped_timed_reference_says_engines_are_still_graded(fake_torch):
    """The skipped row must not read as "nothing was validated"."""
    fake_torch.discovered = [1]
    fake_torch.torch_error = ExecutionError("PyTorch GPU not available")

    reference, engine = _validate()[0].results

    assert engine.verdict == "passed"
    assert "still validated" in reference.skip_reason
    assert "CPU" in reference.skip_reason


def test_a_failed_reference_pass_keeps_its_timings_and_names_the_right_step(
    fake_torch,
):
    """Timing can finish and only the MATH output pass fail, out of memory on
    a large graph for instance. Saying "Timing skipped" there is wrong, and the
    numbers the timed loop measured are still real."""
    fake_torch.discovered = [1]
    fake_torch.torch_execute_error = RuntimeError("HIP out of memory")

    reference, engine = _validate()[0].results

    assert reference.status == "skipped"
    # On a GPU host _failure_message appends the row-start memory to any
    # out-of-memory reason, so the step prefix is all this can pin.
    assert reference.skip_reason.startswith(
        "Reference output pass failed (RuntimeError: HIP out of memory"
    )
    assert "Timing skipped" not in reference.skip_reason
    assert "still validated" in reference.skip_reason
    assert reference.ootb.gpu_kernel_stats is not None
    # The timed loop ran, so the row's own failure did not cost the grading.
    assert engine.verdict == "passed"


@pytest.mark.parametrize("stage", ["prepare", "outputs", "float64"])
def test_reference_device_fault_aborts_graph_before_engine_launch(fake_torch, stage):
    fault = RuntimeError("CUDA error: illegal memory access")
    if stage == "prepare":
        fake_torch.torch_error = fault
    elif stage == "outputs":
        fake_torch.torch_execute_error = fault
    else:
        fake_torch.cpu_reference.float64 = True
        fake_torch.cpu_reference.float64_error = fault

    graph, _ = _validate(oracle=True)

    assert graph.status == "error"
    assert "PyTorch reference" in graph.error
    assert str(fault) in graph.error
    (reference,) = graph.results
    assert (reference.role, reference.status) == ("reference", "error")
    assert str(fault) in reference.error_message
    assert reference.oracle is None
    assert "cpu_reference" not in fake_torch.events
    assert ("float64_reference", None) not in fake_torch.events
    assert not any(event[0] == "benchmark" for event in fake_torch.calls)


def test_reference_outputs_come_from_math_sdpa_and_timing_does_not(
    fake_torch, monkeypatch
):
    """Timing and the dispatch record follow default dispatch; the graded
    outputs use MATH."""
    import torch

    from dnn_benchmarking.execution import pytorch_executor, pytorch_ops

    def math_only_at_sdpa():
        seen = []

        def recording_sdpa(*args, **kwargs):
            seen.append(
                torch.backends.cuda.math_sdp_enabled()
                and not torch.backends.cuda.flash_sdp_enabled()
            )
            return torch.empty(0)

        q = torch.rand(1, 1, 2, 4)
        with patch.object(
            torch.nn.functional, "scaled_dot_product_attention", recording_sdpa
        ):
            pytorch_ops.execute_selected_sdpa(
                q, q, q, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None
            )
        return seen[0]

    calls = {}
    executor_cls = pytorch_executor.PyTorchCudaExecutor
    timed_loop, output_pass = executor_cls.benchmark, executor_cls.execute_once
    capture = executor_cls.capture_dispatch

    def benchmark(self, tensors):
        calls["benchmark"] = math_only_at_sdpa()
        return timed_loop(self, tensors)

    def capture_dispatch(self):
        calls["capture_dispatch"] = math_only_at_sdpa()
        return capture(self)

    def execute_once(self, tensors):
        calls["execute_once"] = math_only_at_sdpa()
        return output_pass(self, tensors)

    monkeypatch.setattr(executor_cls, "benchmark", benchmark)
    monkeypatch.setattr(executor_cls, "execute_once", execute_once)
    monkeypatch.setattr(executor_cls, "capture_dispatch", capture_dispatch)

    result, _ = _validate()
    assert result.results[0].ootb.dispatch == fake_torch.torch_dispatch

    assert calls == {
        "benchmark": False,
        "capture_dispatch": False,
        "execute_once": True,
    }


def test_cpu_reference_failure_fails_validation_and_keeps_engine_rows(
    fake_torch, monkeypatch
):
    class FailingReference:
        def supports_float64(self, graph_json):
            return False

        def estimate_host_bytes(self, graph_json, precision=NATIVE):
            return 0

        def compute_reference(self, graph_json, input_data, **kwargs):
            raise RuntimeError("cpu reference exploded")

    monkeypatch.setattr(
        suite_runner, "_reference_provider", lambda c, g: (FailingReference(), None)
    )
    fake_torch.torch_error = ExecutionError("PyTorch GPU not available")

    graph, _ = _validate()

    assert graph.error is None
    reference, *engines = graph.results
    assert reference.status == "skipped"
    assert [
        (e.engine_id, e.verdict, e.ootb.correctness.error_message) for e in engines
    ] == [
        (1, "failed", "cpu reference exploded"),
        (2, "failed", "cpu reference exploded"),
    ]


def test_cpu_reference_too_large_for_host_memory_leaves_rows_unchecked(
    fake_torch, monkeypatch
):
    """A CPU reference that would exhaust host memory is not run, and its
    absence is not a validation failure."""
    import psutil

    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: SimpleNamespace(available=10 << 30)
    )
    fake_torch.torch_error = ExecutionError("PyTorch GPU not available")
    fake_torch.cpu_reference.estimated_bytes = 9 << 30  # over 80% of 10 GiB

    graph, _ = _validate()

    _, *engines = graph.results
    assert "cpu_reference" not in fake_torch.events
    assert [e.verdict for e in engines] == ["unchecked", "unchecked"]
    assert all("host memory" in e.ootb.correctness.error_message for e in engines)


def test_cpu_reference_that_fits_in_host_memory_runs(fake_torch, monkeypatch):
    import psutil

    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: SimpleNamespace(available=10 << 30)
    )
    fake_torch.torch_error = ExecutionError("PyTorch GPU not available")
    fake_torch.cpu_reference.estimated_bytes = 7 << 30

    graph, _ = _validate()

    _, *engines = graph.results
    assert "cpu_reference" in fake_torch.events
    assert [e.verdict for e in engines] == ["passed", "passed"]


@pytest.mark.parametrize("unknown", ["estimate", "available_memory"])
def test_cpu_reference_runs_when_host_memory_cannot_be_judged(
    fake_torch, monkeypatch, unknown
):
    """Without an estimate or a memory reading the reference runs as before."""
    import psutil

    def virtual_memory():
        if unknown == "available_memory":
            raise RuntimeError("no /proc/meminfo")
        return SimpleNamespace(available=10 << 30)

    monkeypatch.setattr(psutil, "virtual_memory", virtual_memory)
    fake_torch.torch_error = ExecutionError("PyTorch GPU not available")
    fake_torch.cpu_reference.estimated_bytes = (
        None if unknown == "estimate" else 9 << 30
    )

    graph, _ = _validate()

    _, *engines = graph.results
    assert "cpu_reference" in fake_torch.events
    assert [e.verdict for e in engines] == ["passed", "passed"]


@pytest.mark.parametrize(
    "supported, precision, verdict, used",
    [
        (True, "float64", "passed", "float64"),
        (True, "native", "failed", "native"),
        (False, "float64", "failed", "native"),
    ],
)
def test_engines_compare_against_the_float64_reference_of_a_supported_graph(
    fake_torch, supported, precision, verdict, used
):
    """The engine output equals the float64 reference and is 1.0 off the
    native one, so the verdict shows which reference the engine met."""
    fake_torch.discovered = [1]
    fake_torch.cpu_reference.float64 = supported
    fake_torch.cpu_reference.float64_output = (REF + 1.0).astype(np.float64)
    fake_torch.engine_output = REF + 1.0

    graph, _ = _run(
        validation=ValidationConfig(provider="pytorch", precision=precision)
    )

    reference, engine = graph.results
    assert engine.verdict == verdict
    assert engine.ootb.correctness.reference_precision == used
    float64_calls = [e for e in fake_torch.events if e[0] == "float64_reference"]
    # After the timed GPU row, the float64 reference runs on the GPU.
    assert float64_calls == (
        [("float64_reference", "cuda")] if used == "float64" else []
    )
    assert not reference.warnings


def test_failed_float64_reference_keeps_the_native_reference_with_a_note(fake_torch):
    fake_torch.discovered = [1]
    fake_torch.cpu_reference.float64 = True
    fake_torch.cpu_reference.float64_error = RuntimeError("HIP out of memory")

    graph, _ = _validate()

    reference, engine = graph.results
    assert (engine.verdict, engine.ootb.correctness.reference_precision) == (
        "passed",
        "native",
    )
    (note,) = reference.warnings
    assert "HIP out of memory" in note


@pytest.mark.parametrize("float64_fits", [True, False])
def test_cpu_reference_is_float64_when_it_fits_in_host_memory(
    fake_torch, monkeypatch, float64_fits
):
    import psutil

    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: SimpleNamespace(available=10 << 30)
    )
    fake_torch.torch_error = ExecutionError("PyTorch GPU not available")
    fake_torch.cpu_reference.float64 = True
    fake_torch.cpu_reference.estimated_bytes = {
        NATIVE: 1 << 30,
        FLOAT64: (7 if float64_fits else 9) << 30,  # 80% of 10 GiB is the limit
    }

    graph, _ = _validate()

    reference, *engines = graph.results
    assert [e.verdict for e in engines] == ["passed", "passed"]
    used = {e.ootb.correctness.reference_precision for e in engines}
    if float64_fits:
        assert fake_torch.events.count(("float64_reference", None)) == 1
        assert "cpu_reference" not in fake_torch.events
        assert used == {"float64"}
    else:
        assert ("float64_reference", None) not in fake_torch.events
        assert "cpu_reference" in fake_torch.events
        assert used == {"native"}
        assert any("host memory" in note for note in reference.warnings)


def test_native_gpu_reference_is_freed_before_the_float64_cache_release(
    fake_torch, monkeypatch
):
    """The cache release after the float64 pass must see the native outputs
    already freed; otherwise their memory stays cached during the engine rows."""
    import weakref

    fake_torch.discovered = [1]
    fake_torch.cpu_reference.float64 = True
    native = []
    run_row = suite_runner._run_pytorch_row

    def tracked_row(ctx, role):
        row, outputs = run_row(ctx, role)
        native.extend(weakref.ref(o) for o in (outputs or {}).values())
        return row, outputs

    alive_at_release = []
    monkeypatch.setattr(suite_runner, "_run_pytorch_row", tracked_row)
    monkeypatch.setattr(
        suite_runner,
        "_release_torch_cache",
        lambda: alive_at_release.append(sum(r() is not None for r in native)),
    )

    graph, _ = _validate()

    assert native
    assert graph.results[1].ootb.correctness.reference_precision == "float64"
    # The last release (after the float64 pass) runs with no native output left.
    assert alive_at_release[-1] == 0


def test_failed_cpu_float64_reference_falls_back_to_the_native_cpu_reference(
    fake_torch, monkeypatch
):
    import psutil

    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: SimpleNamespace(available=10 << 30)
    )
    fake_torch.torch_error = ExecutionError("PyTorch GPU not available")
    fake_torch.cpu_reference.float64 = True
    fake_torch.cpu_reference.float64_error = MemoryError("host allocation failed")
    fake_torch.cpu_reference.estimated_bytes = 1 << 30

    graph, _ = _validate()

    reference, *engines = graph.results
    assert ("float64_reference", None) in fake_torch.events
    assert "cpu_reference" in fake_torch.events
    assert [e.verdict for e in engines] == ["passed", "passed"]
    assert {e.ootb.correctness.reference_precision for e in engines} == {"native"}
    assert any("host allocation failed" in note for note in reference.warnings)


@pytest.mark.parametrize("profiled", [False, True])
def test_profiled_runs_keep_float64_reference_on_device_and_free_before_profiling(
    fake_torch, monkeypatch, profiled
):
    """O-8: profiling keeps the float64 reference on device during OOTB timing
    (matching unprofiled runs), then releases device references and clears the
    torch cache before launching profiling children."""
    import torch

    from dnn_benchmarking.metrics import profiling_orchestrator

    events = []
    orig_release = suite_runner._release_torch_cache

    def track_release():
        events.append("release_torch_cache")
        orig_release()

    def track_profile(**kw):
        events.append("profile")
        return {}

    monkeypatch.setattr(suite_runner, "_release_torch_cache", track_release)
    monkeypatch.setattr(profiling_orchestrator, "run_profiling_passes", track_profile)
    fake_torch.discovered = [1]
    reference = fake_torch.cpu_reference
    reference.float64 = True

    def device_float64(graph_json, input_data, *, precision, device):
        if precision is NATIVE:
            return {2: suite_runner.ReferenceOutput(data=REF.copy(), tensor_uid=2)}
        return {
            2: suite_runner.ReferenceOutput(
                data=None,
                tensor_uid=2,
                device_data=torch.from_numpy(REF.astype(np.float64)),
                precision="float64",
            )
        }

    monkeypatch.setattr(reference, "compute_reference", device_float64)
    seen = []
    check = suite_runner.check_correctness

    def recording_check(bm, infos, refs, *args):
        seen.extend(refs.values())
        return check(bm, infos, refs, *args)

    monkeypatch.setattr(suite_runner, "check_correctness", recording_check)
    metrics = MetricsConfig(perf=True) if profiled else MetricsConfig()

    graph, _ = _validate(metrics=metrics)

    assert graph.results[1].verdict == "passed"
    (ref,) = {id(r): r for r in seen}.values()
    assert ref.precision == "float64"
    assert ref.device_data is not None and ref.data is None
    if profiled:
        assert "release_torch_cache" in events and "profile" in events
        assert events.index("release_torch_cache") < events.index("profile")


def test_owned_compacts_a_view_and_keeps_an_owning_tensor():
    torch = pytest.importorskip("torch")
    base = torch.arange(12, dtype=torch.float32)
    view = base[4:8]

    kept = suite_runner._owned(view)

    assert torch.equal(kept, torch.tensor([4.0, 5.0, 6.0, 7.0]))
    assert kept.untyped_storage().nbytes() == 4 * kept.element_size()
    assert suite_runner._owned(base) is base


@pytest.mark.parametrize("keep_device", [True, False])
def test_pytorch_reference_outputs_keep_a_gpu_output_on_the_device(keep_device):
    torch = pytest.importorskip("torch")
    values = torch.arange(4, dtype=torch.float32)
    host_reads = []

    class GpuTensor:
        """A CUDA output on a CPU-only torch: detach() gives its values."""

        is_cuda = True

        def detach(self):
            return values

    class Buffers:
        def get_tensors(self):
            return {2: GpuTensor()}

        def get_output_tensors(self):
            return [_tensor(2, is_output=True)]

        def get_output_data(self, uid):
            host_reads.append(uid)
            return REF.copy()

    (output,) = suite_runner._pytorch_reference_outputs_from_buffer(
        Buffers(), keep_device=keep_device
    ).values()

    if keep_device:
        assert output.data is None
        assert torch.equal(output.device_data, values)
        assert host_reads == []
    else:
        assert output.device_data is None
        np.testing.assert_array_equal(output.data, REF)
        assert host_reads == [2]
    np.testing.assert_array_equal(output.host_data(), REF)


def test_hipdnn_buffers_use_torch_storage_only_with_a_device_reference():
    host = suite_runner.ReferenceOutput(data=REF, tensor_uid=2)
    device = suite_runner.ReferenceOutput(data=REF, tensor_uid=3, device_data=REF)

    assert suite_runner._hipdnn_buffer_device(None) is None
    assert suite_runner._hipdnn_buffer_device({2: host}) is None
    assert suite_runner._hipdnn_buffer_device({2: host, 3: device}) == "cuda"


def test_per_engine_handle_failure_is_an_error_row(fake, monkeypatch):
    def no_handle():
        raise RuntimeError("plugin load failed")

    monkeypatch.setitem(
        sys.modules,
        "hipdnn_frontend",
        SimpleNamespace(
            PluginLoadingMode=SimpleNamespace(ABSOLUTE="abs"),
            set_engine_plugin_paths=lambda paths, mode: None,
            Handle=no_handle,
        ),
    )

    graph, _ = _run(
        handle=None, engine_filter=[1, 1], plugin_paths=[Path("/a"), Path("/b")]
    )

    assert [(r.status, r.plugin_path, r.error_message) for r in graph.results] == [
        ("error", str(Path("/a")), "RuntimeError: plugin load failed"),
        ("error", str(Path("/b")), "RuntimeError: plugin load failed"),
    ]


def test_per_engine_handle_loads_only_that_rows_plugin(fake, monkeypatch):
    """-e 1,1 --plugin-path /a,/b: each row gets a fresh handle created after
    its own plugin path is set, so an A/B row is not silently the default set."""
    calls = []

    def make_handle():
        calls.append("Handle")
        return _Handle({1: f"ENG_{len(calls)}"})

    monkeypatch.setitem(
        sys.modules,
        "hipdnn_frontend",
        SimpleNamespace(
            PluginLoadingMode=SimpleNamespace(ABSOLUTE="abs"),
            set_engine_plugin_paths=lambda paths, mode: calls.append((paths, mode)),
            Handle=make_handle,
            destroy_handle=lambda handle: None,
        ),
    )
    a, b = Path("/a"), Path("/b")

    graph, _ = _run(handle=None, engine_filter=[1, 1], plugin_paths=[a, b])

    assert calls == [([str(a)], "abs"), "Handle", ([str(b)], "abs"), "Handle"]
    assert [(r.status, r.plugin_path, r.engine_name) for r in graph.results] == [
        ("success", str(a), "ENG_2"),
        ("success", str(b), "ENG_4"),
    ]


def test_default_run_skips_oracle_and_profiling(fake, monkeypatch):
    """Without --oracle or a profiling flag, no engine gets a tuned run
    and no profiler child is spawned."""
    from dnn_benchmarking.metrics import profiling_orchestrator

    called = []
    monkeypatch.setattr(
        profiling_orchestrator,
        "run_profiling_passes",
        lambda **kw: called.append("profile"),
    )

    graph, _ = _run()

    assert (called, fake.tuned) == ([], [])
    assert [(r.status, r.oracle, r.extra_metrics) for r in graph.results] == [
        ("success", None, None)
    ] * 2


def test_pytorch_run_options_reach_the_timed_executor(fake_torch):
    fake_torch.discovered = [1]
    config = dict(warmup_iters=3, benchmark_iters=5, cache_mode="cold")

    _validate(
        pytorch_sdpa_backend="flash", pytorch_rocm_fa_library="aotriton", **config
    )

    assert fake_torch.torch_options == [(PyTorchSdpaBackendName.FLASH, "aotriton")]
    # Discovery, the PyTorch reference row, then the engine's prime and plan.
    assert fake_torch.policies == [SuiteConfig(**config).timing_policy] * 4


def test_reference_warnings_go_on_the_reference_row_only(fake_torch, monkeypatch):
    from dnn_benchmarking.execution import pytorch_ops

    monkeypatch.setattr(
        pytorch_ops, "get_reference_warnings", lambda graph_json: ["manual op"]
    )
    fake_torch.discovered = [1]

    reference, engine = _validate()[0].results

    assert "manual op" in reference.warnings
    assert "manual op" not in (engine.warnings or [])


@pytest.mark.parametrize("profiling", [False, True])
def test_profiled_run_keeps_same_parent_buffer_backend_during_ootb(
    fake_torch, monkeypatch, profiling
):
    """O-8: profiling flags must not alter the parent hipDNN buffer backend
    before OOTB timing; device references are freed after OOTB rows finish."""
    from dnn_benchmarking.metrics import profiling_orchestrator

    monkeypatch.setattr(profiling_orchestrator, "run_profiling_passes", lambda **kw: {})
    fake_torch.discovered = [1]
    fake_torch.torch_outputs_on_gpu = True

    _validate(metrics=MetricsConfig(perf=profiling))

    assert fake_torch.buffer_devices == ["cuda"]


def test_profiling_runs_after_teardown_with_the_rows_payload(fake, monkeypatch):
    """The child gets the row's engine, plugin, seed (same inputs), warmup and
    metric flags, and runs only after the row's buffers and workspace are
    released (holding them would roughly double peak VRAM)."""
    from dnn_benchmarking.metrics import profiling_orchestrator

    calls = []

    def run_profiling_passes(**kw):
        fake.events.append("profile")
        from dnn_benchmarking.execution.buffer_manager import load_input_spec

        spec = load_input_spec(
            [], kw["seed"], {}, "centered", kw.pop("input_spec_path")
        )
        assert spec.seed == 7
        calls.append(kw)
        return {"perf": {"cycles": kw["engine_name"]}}

    monkeypatch.setattr(
        profiling_orchestrator, "run_profiling_passes", run_profiling_passes
    )
    metrics = MetricsConfig(perf=True, pmc_set="basic", profiling_timeout_s=42.0)

    graph, progress = _run(
        seed=7,
        warmup_iters=3,
        metrics=metrics,
        engine_filter=[2],
        plugin_paths=[Path("/a")],
    )

    assert graph.results[0].extra_metrics == {"perf": {"cycles": "ENG_B"}}
    assert "profiling ENG_B" in progress
    assert calls == [
        dict(
            graph_path=PATH,
            engine_id=2,
            engine_name="ENG_B",
            seed=7,
            warmup_iters=3,
            metrics_config=metrics,
            plugin_path=Path("/a"),
        )
    ]
    assert fake.events[-3:] == ["buffers_freed", "executor_freed", "profile"]


def test_validation_reads_outputs_zeroed_after_the_timed_loop(fake, reference):
    """Outputs left by the timed loop must not satisfy the reference check."""
    _validate(engine_filter=[1])

    start = fake.events.index("zero_outputs")
    assert fake.events[start : start + 5] == [
        "zero_outputs",
        ("benchmark", 1, True),
        "zero_outputs",
        "execute_once",
        "read_output",
    ]


def test_explicit_engines_run_in_caller_order_without_discovery(fake):
    fake.discovered = [1, 2]

    graph, _ = _run(engine_filter=[2, 9, 1])

    assert graph.engine_ids == [2, 9, 1]
    assert [r.engine_id for r in graph.results] == [2, 9, 1]
    assert "discover" not in fake.events


def test_all_discovered_engines_excluded_skips_inputs(fake, monkeypatch):
    def unexpected_inputs(*args, **kwargs):
        raise AssertionError("excluded engines must not generate inputs")

    monkeypatch.setattr(suite_runner, "_graph_context", unexpected_inputs)
    fake.discovered = [1, 2]
    graph, _ = _run(excluded_engines=[1, 2])
    assert graph.status == "no_engines"
    assert graph.engine_ids == [] and graph.results == []
    assert "excluded" in graph.message


def test_partial_exclusion_skips_build_tuning_and_profiling(fake, monkeypatch):
    from dnn_benchmarking.metrics import profiling_orchestrator

    fake.discovered = [1, 2]
    fake.stall = {2}
    primed, prepared, profiled = [], [], []
    executor = suite_runner.Executor
    prime, prepare = executor.prime, executor.prepare

    def record_prime(self, handle, engine_id):
        primed.append(engine_id)
        return prime(self, handle, engine_id)

    def record_prepare(self, handle, engine_id=None, knobs=None):
        prepared.append(engine_id)
        return prepare(self, handle, engine_id, knobs)

    def profile(**kwargs):
        profiled.append(kwargs["engine_id"])
        return {}

    monkeypatch.setattr(executor, "prime", record_prime)
    monkeypatch.setattr(executor, "prepare", record_prepare)
    monkeypatch.setattr(profiling_orchestrator, "run_profiling_passes", profile)
    graph, _ = _run(excluded_engines=[2], oracle=True, metrics=MetricsConfig(perf=True))

    assert graph.engine_ids == [1]
    assert [row.engine_id for row in graph.results] == [1]
    assert primed == prepared == profiled == [1]
    assert [
        event[1]
        for event in fake.events
        if isinstance(event, tuple) and event[0] == "benchmark"
    ] == [1]
    assert [call["engine_id"] for call in fake.tuned] == [1]
    assert graph.results[0].ootb.timing.mode == "staged"


@pytest.mark.parametrize(
    "engine_name, fast, autotune, force",
    [
        ("MIOPEN_ENGINE", False, False, "0"),
        ("MIOPEN_ENGINE", True, False, "0"),
        ("MIOPEN_ENGINE_DETERMINISTIC", False, False, "0"),
        ("MIOPEN_ENGINE_DETERMINISTIC", True, False, "0"),
        ("MIOPEN_ENGINE", True, True, "0"),
        ("MIOPEN_ENGINE", False, False, "1"),
    ],
)
def test_miopen_reuse_modes_keep_parent_find_db(
    fake, tmp_path, monkeypatch, engine_name, fast, autotune, force
):
    from dnn_benchmarking.cli.parser import parse_engine_id

    engine = parse_engine_id(engine_name)
    db = tmp_path / "gpu.ufdb.txt"
    db.write_text("saved find")
    monkeypatch.setenv("MIOPEN_USER_DB_PATH", str(tmp_path))
    monkeypatch.setenv("HIPDNN_FORCE_BENCHMARKING", force)
    build = suite_runner.Executor.prepare
    seen = []

    def prepare(self, *args, **kwargs):
        seen.append((Path(os.environ["MIOPEN_USER_DB_PATH"]) / db.name).read_text())
        return build(self, *args, **kwargs)

    monkeypatch.setattr(suite_runner.Executor, "prepare", prepare)
    plugin = tmp_path / "plugin.so"
    plugin.touch()
    graph, _ = _run(
        handle=_Handle({engine: engine_name}),
        engine_filter=[engine],
        fast=fast,
        autotune=autotune,
        plugin_paths=[plugin],
    )
    assert [r.status for r in graph.results] == ["success"]
    assert seen == ["saved find"]


def test_stall_failure_remeasures_every_engine_of_the_graph_unstalled(fake):
    """One engine's watchdog release must not leave a graph with staged and
    events rows side by side: every row is remeasured without stalling."""
    fake.stall = {2}

    graph, progress = _run()

    benchmarks = [e for e in fake.events if isinstance(e, tuple)]
    assert benchmarks == [
        ("benchmark", 1, True),
        ("benchmark", 2, True),
        ("benchmark", 1, False),
        ("benchmark", 2, False),
    ]
    assert [r.engine_id for r in graph.results] == [1, 2]
    assert [r.status for r in graph.results] == ["success", "success"]
    assert {r.ootb.timing.mode for r in graph.results} == {"events"}
    assert all("stall gate failed" in " ".join(r.warnings) for r in graph.results)
    assert "remeasuring every row of this graph without stalling" in progress


def test_stall_rerun_releases_the_first_attempt():
    """The rerun must not keep the failed attempt's inputs, references and
    buffers alive: on large graphs that doubles host and device memory."""
    import gc
    import weakref

    class Inputs:
        pass

    first_attempt = []
    alive_during_rerun = []

    def run(config):
        if not first_attempt:
            inputs = Inputs()  # a local of the failing frame, like ctx
            first_attempt.append(weakref.ref(inputs))
            raise StallFallbackError("stall watchdog invalidated the measurement")
        gc.collect()
        alive_during_rerun.append(first_attempt[0]() is not None)
        return "rerun"

    result = suite_runner._with_stall_fallback(
        run, SuiteConfig(), Reporter(io.StringIO())
    )

    assert result == "rerun"
    assert alive_during_rerun == [False]


def test_pytorch_buffers_share_the_executor_device(fake_torch):
    """Buffers on another device than the executor would make every
    PyTorch row fail or silently copy across GPUs."""
    _validate()

    assert fake_torch.torch_buffer_devices == ["cuda:3"]


def test_stall_rerun_measures_ootb_again_for_an_engine_that_already_tuned(fake):
    """Tuned runs happen in children on the tuned state, so engine 1's tuned
    run before engine 2 stalled cannot reach the rerun's OOTB build."""
    fake.stall = {2}

    graph, _ = _run(oracle=True)

    assert [(r.status, r.ootb.timing.mode) for r in graph.results] == [
        ("success", "events")
    ] * 2


def test_stall_failure_on_the_reference_reruns_the_graph(fake_torch):
    fake_torch.stall = {"pytorch"}

    graph, _ = _validate()

    assert [r.role for r in graph.results] == ["reference", "engine", "engine"]
    assert {r.ootb.timing.mode for r in graph.results} == {"events"}
    assert [r.verdict for r in graph.results[1:]] == ["passed", "passed"]


def test_profiling_failure_keeps_the_timed_row(fake, monkeypatch):
    from dnn_benchmarking.metrics import profiling_orchestrator

    def fail(**kw):
        raise FileNotFoundError("/proc/nope")

    monkeypatch.setattr(profiling_orchestrator, "run_profiling_passes", fail)

    graph, progress = _run(metrics=MetricsConfig(perf=True))

    assert [(r.status, r.engine_name) for r in graph.results] == [
        ("success", "ENG_A"),
        ("success", "ENG_B"),
    ]
    for row in graph.results:
        assert row.ootb.gpu_kernel_stats is not None and row.extra_metrics is None
        assert "profiling failed: FileNotFoundError: /proc/nope" in row.warnings
    # Every profiling progress line is completed.
    assert progress.count("profiling ENG_A ... done") == 1
    assert progress.count("profiling ENG_B ... done") == 1


@pytest.mark.parametrize(
    "provider, reason",
    [
        (None, "not registered"),
        (SimpleNamespace(is_available=lambda: False), "not available"),
        (
            SimpleNamespace(is_available=lambda: True, supports_graph=lambda g: False),
            "does not support this graph",
        ),
        (
            SimpleNamespace(is_available=lambda: True, supports_graph=lambda g: True),
            None,
        ),
    ],
)
def test_reference_provider_is_usable_or_says_why_not(monkeypatch, provider, reason):
    def get_provider(name):
        assert name == "pytorch"
        if provider is None:
            raise ValueError(name)
        return provider

    monkeypatch.setattr(
        suite_runner.ReferenceProviderRegistry, "get_provider", get_provider
    )
    config = SuiteConfig(validation=ValidationConfig(provider="pytorch"))

    got = suite_runner._reference_provider(config, GRAPH)

    expected = (
        (provider, None)
        if reason is None
        else (None, f"Reference provider 'pytorch' {reason}")
    )
    assert got == expected


class TestPytorchRuntime:
    def _run(self, graph_json=GRAPH, **config):
        return suite_runner.run_graph(
            PATH,
            graph_json,
            TENSORS,
            SuiteConfig(runtime="pytorch", **config),
            Reporter(io.StringIO()),
            [suite_runner.pytorch_plan],
        )

    def test_single_timed_pytorch_row(self, fake_torch):
        graph = self._run()

        (row,) = graph.results
        assert graph.graph_id == graph_id_for(GRAPH) and graph.status == "ok"
        assert (
            row.runtime,
            row.engine_id,
            row.engine_name,
            row.role,
            row.verdict,
        ) == ("pytorch", None, "pytorch", "engine", "unchecked")
        assert row.ootb.gpu_kernel_stats.median_ms == pytest.approx(1.0)
        assert row.ootb.timing.mode == "staged"
        assert row.ootb.cpu_build_time_ms is None  # PyTorch has no plan build

    @pytest.mark.parametrize(
        "oracle, events",
        [
            (False, ["torch_buffers_freed"]),
            # The child's allocations must not stack on the row's buffers.
            (True, ["torch_buffers_freed", "pytorch_tuned"]),
        ],
    )
    def test_oracle_tunes_once_after_the_buffers_are_released(
        self, fake_torch, monkeypatch, oracle, events
    ):
        rows = []

        def run_pytorch_tuned(
            *, row, graph_path, graph_json, graph_name, config, input_spec_path
        ):
            assert input_spec_path.is_file()
            fake_torch.events.append("pytorch_tuned")
            rows.append((row, graph_path))

        monkeypatch.setattr(suite_runner, "run_pytorch_tuned", run_pytorch_tuned)

        (row,) = self._run(oracle=oracle).results

        assert fake_torch.events == events
        assert rows == [(row, PATH)] * (len(events) - 1)

    def test_stall_failure_remeasures_the_row_unstalled(self, fake_torch):
        fake_torch.stall = {"pytorch"}

        (row,) = self._run().results

        assert row.status == "success"
        assert row.ootb.timing.mode == "events"
        assert [p.stall_gate for p in fake_torch.policies] == [True, False]

    def test_executor_failure_is_an_error_row(self, fake_torch):
        fake_torch.torch_error = ExecutionError("PyTorch GPU not available")

        (row,) = self._run().results

        assert row.status == "error"
        assert row.error_message == "ExecutionError: PyTorch GPU not available"

    def test_engine_row_gets_no_reference_warnings(self, fake_torch, monkeypatch):
        from dnn_benchmarking.execution import pytorch_ops

        monkeypatch.setattr(
            pytorch_ops, "get_reference_warnings", lambda graph_json: ["manual op"]
        )

        (row,) = self._run().results

        assert row.role == "engine"
        assert "manual op" not in (row.warnings or [])

    @pytest.mark.parametrize(
        "sdpa_backend, status", [("default", "skipped"), ("math", "error")]
    )
    def test_unsupported_operations(self, fake_torch, sdpa_backend, status):
        graph_json = {**GRAPH, "nodes": [{"type": "NotARealOp"}]}

        (row,) = self._run(graph_json, pytorch_sdpa_backend=sdpa_backend).results

        assert row.status == status
        assert "NotARealOp" in (row.error_message or row.skip_reason)

    @pytest.mark.parametrize(
        "outcome, expected, warning",
        [
            (
                RuntimeError("Kineto not available"),
                None,
                "dispatch not recorded: RuntimeError: Kineto not available",
            ),
            (
                {"sdpa_backend": "math", "fa_library": None, "kernels": []},
                {"sdpa_backend": "math", "fa_library": None, "kernels": None},
                "dispatch not recorded: the profiler saw no GPU kernel",
            ),
        ],
    )
    def test_a_failed_capture_is_a_warning_and_never_fails_the_row(
        self, fake_torch, outcome, expected, warning
    ):
        """An empty trace is a failed capture, not a graph without kernels:
        a null list says "unknown", an empty one would say "none ran"."""
        fake_torch.torch_dispatch = outcome

        (row,) = self._run().results

        assert row.status == "success"
        assert row.ootb.gpu_kernel_stats is not None
        assert row.ootb.dispatch == expected
        assert warning in row.warnings


def _run_with(other, **config):
    """hipDNN plus a second runtime whose planner returns ``other``."""
    graph = suite_runner.run_graph(
        PATH,
        GRAPH,
        TENSORS,
        SuiteConfig(**config),
        Reporter(io.StringIO()),
        [suite_runner.hipdnn_planner(_Handle()), lambda *args: other],
    )
    return graph


def test_a_runtime_that_does_not_apply_leaves_the_graph_unchanged(fake):
    fake.discovered = [1]
    alone, _ = _run()

    graph = _run_with(suite_runner.RuntimePlan("rocke", message="not an SDPA graph"))

    assert (graph.status, graph.message, graph.error) == ("ok", None, None)
    assert [(r.runtime, r.engine_id) for r in graph.results] == [
        (r.runtime, r.engine_id) for r in alone.results
    ]


def test_runtimes_share_one_reference_and_append_in_order(fake_torch):
    fake_torch.discovered = [1]
    seen = []

    def rows(ctx):
        seen.append(ctx.reference_outputs is not None)
        return [suite_runner.ProviderEngineResult("rocke", "rocke:k", "success")]

    graph = _run_with(
        suite_runner.RuntimePlan("rocke", [0], rows=rows, needs_inputs=True),
        validation=ValidationConfig(provider="pytorch"),
    )

    assert [(r.runtime, r.role) for r in graph.results] == [
        ("pytorch", "reference"),
        ("hipdnn", "engine"),
        ("rocke", "engine"),
    ]
    assert seen == [True]  # the second runtime checks against the same reference


def test_no_runtime_applies_joins_the_labelled_reasons(fake):
    fake.discover_error = UnsupportedGraphError("no hipDNN engine")

    graph = _run_with(suite_runner.RuntimePlan("rocke", message="not an SDPA graph"))

    assert graph.status == "no_engines"
    assert graph.message == "hipdnn: no hipDNN engine; rocke: not an SDPA graph"


def test_a_selection_error_keeps_the_other_runtime_rows(fake):
    fake.discovered = [1]

    graph = _run_with(suite_runner.RuntimePlan("rocke", error="catalog broke"))

    assert (graph.status, graph.error) == ("error", "rocke: catalog broke")
    assert [r.runtime for r in graph.results] == ["hipdnn"]


@pytest.fixture
def fake_rocke(fake_torch, monkeypatch):
    """rocKE kernel selection and executor; rows validate against the
    reference of ``fake_torch``. A kernel in ``wrong`` writes no output."""
    from dnn_benchmarking.execution import rocke_executor

    fake = fake_torch
    fake.variants = [SimpleNamespace(name="rocke:a"), SimpleNamespace(name="rocke:b")]
    fake.auto = SimpleNamespace(name="rocke:auto:k")
    fake.wrong = set()

    def auto_kernel(problem, arch, num_cus):
        if isinstance(fake.auto, Exception):
            raise fake.auto
        return fake.auto

    class RockeExecutor:
        def __init__(self, kernel, problem, policy, loaded=None):
            self.kernel, self.policy = kernel, policy
            self.device = "cuda:0"
            self.build_time_ms = 1.5

        def prepare(self, tensors):
            pass

        def benchmark(self):
            return _stall_aware(fake, self.kernel.name, self.policy)

        def execute_once(self):
            fake.torch_outputs_written = self.kernel.name not in fake.wrong

    monkeypatch.setattr(suite_runner, "sdpa_problem", lambda graph, infos: "problem")
    monkeypatch.setattr(
        suite_runner, "catalog_kernels", lambda catalog, problem: list(fake.variants)
    )
    monkeypatch.setattr(suite_runner, "auto_kernel", auto_kernel)
    monkeypatch.setattr(rocke_executor, "RockeExecutor", RockeExecutor)
    return fake


def _run_rocke(**config):
    session = suite_runner.RockeSession(
        catalog=(), arch="gfx950", num_cus=256, version="1.0"
    )
    return suite_runner.run_graph(
        PATH,
        GRAPH,
        TENSORS,
        SuiteConfig(validation=ValidationConfig(provider="pytorch"), **config),
        Reporter(io.StringIO()),
        [suite_runner.rocke_planner(session)],
    )


def test_rocke_rows_are_the_variants_then_the_auto_kernel(fake_rocke):
    fake_rocke.wrong = {"rocke:b"}

    graph = _run_rocke()

    assert [(r.runtime, r.engine_name, r.role, r.verdict) for r in graph.results] == [
        ("pytorch", "pytorch", "reference", "reference"),
        ("rocke", "rocke:a", "engine", "passed"),
        ("rocke", "rocke:b", "engine", "failed"),
        ("rocke", "rocke:auto:k", "engine", "passed"),
    ]
    assert graph.results[1].engine_id == "rocke:a"
    assert graph.results[1].ootb.cpu_build_time_ms == 1.5


def test_rocke_without_a_variant_runs_the_auto_kernel_alone(fake_rocke):
    fake_rocke.variants = []

    graph = _run_rocke()

    assert [r.engine_name for r in graph.results if r.role == "engine"] == [
        "rocke:auto:k"
    ]


def test_rocke_without_any_kernel_names_both_reasons(fake_rocke):
    fake_rocke.variants = []
    fake_rocke.auto = UnsupportedGraphError("rocKE auto dispatch: causal-only")

    graph = _run_rocke()

    assert graph.status == "no_engines"
    (reference,) = graph.results
    assert (reference.role, reference.status) == ("reference", "success")
    assert graph.message == (
        "no hipDNN-shipped rocKE variant matches; rocKE auto dispatch: causal-only"
    )


def test_rocke_selection_failure_is_a_graph_error(fake_rocke, monkeypatch):
    def broken(catalog, problem):
        raise TypeError("unexpected keyword argument 'knob'")

    monkeypatch.setattr(suite_runner, "catalog_kernels", broken)

    graph = _run_rocke()

    assert graph.status == "error"
    assert graph.error == (
        "rocKE kernel selection failed: TypeError: unexpected keyword argument 'knob'"
    )


@pytest.mark.parametrize(
    "host_bytes, reference_error, verdict",
    [
        pytest.param(9 << 30, None, "unchecked", id="reference-too-large"),
        pytest.param(0, "cpu reference exploded", "failed", id="reference-failed"),
    ],
)
def test_rocke_rows_without_a_reference(
    fake_rocke, monkeypatch, host_bytes, reference_error, verdict
):
    """A reference skipped for host memory leaves the rows unchecked, as for
    hipDNN rows; any other missing reference fails them."""
    import psutil

    class Reference:
        def supports_float64(self, graph_json):
            return False

        def estimate_host_bytes(self, graph_json, precision=NATIVE):
            return host_bytes

        def compute_reference(self, graph_json, input_data, **kwargs):
            raise RuntimeError(reference_error)

    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: SimpleNamespace(available=10 << 30)
    )
    monkeypatch.setattr(
        suite_runner, "_reference_provider", lambda c, g: (Reference(), None)
    )
    fake_rocke.torch_error = ExecutionError("PyTorch GPU not available")

    graph = _run_rocke()

    engines = [r for r in graph.results if r.role == "engine"]
    assert [e.verdict for e in engines] == [verdict] * 3
    assert all(e.status == "success" for e in engines)


# --- Philox dropout ----------------------------------------------------------


def _exit_code(graph):
    from dnn_benchmarking.cli import suite_runner_cli

    return suite_runner_cli._exit_code(SimpleNamespace(graphs=[graph]), True)


def test_philox_backward_dropout_leaves_successful_plan_unchecked(fake_torch):
    graph_json, _ = _philox_graph(rng_dump=False)
    node = graph_json["nodes"][0]
    node["type"] = "SdpaBackwardAttributes"
    node["inputs"].update(o_tensor_uid=4, do_tensor_uid=8, stats_tensor_uid=9)
    node["outputs"] = {"dq_tensor_uid": 10, "dk_tensor_uid": 11, "dv_tensor_uid": 12}
    q, k, v, o, *_ = graph_json["tensors"]
    graph_json["tensors"].extend(
        [
            {**o, "uid": 8, "name": "do"},
            {
                **o,
                "uid": 9,
                "name": "stats",
                "dims": [1, 2, 4, 1],
                "strides": [8, 4, 1, 1],
                "data_type": "float",
            },
            {**q, "uid": 10, "name": "dq"},
            {**k, "uid": 11, "name": "dk"},
            {**v, "uid": 12, "name": "dv"},
        ]
    )
    tensors = GraphLoader().extract_tensor_info(graph_json)
    graph, _ = _validate(graph=graph_json, tensors=tensors)

    engines = [row for row in graph.results if row.role == "engine"]
    assert len(engines) == 2
    assert [(row.status, row.verdict, row.error_message) for row in engines] == [
        ("success", "unchecked", None),
        ("success", "unchecked", None),
    ]
    assert all(row.ootb.correctness.error_message for row in engines)
    assert _exit_code(graph) == 0


def test_forward_varlen_alibi_keeps_engine_unchecked(fake_torch, monkeypatch):
    from dnn_benchmarking.common import torch_support

    fake_torch.discovered = [1]
    monkeypatch.setattr(torch_support, "gpu_available", lambda: False)
    graph_json = sdpa_graph(b=2, hq=2, hkv=2, s=4, d=8, alibi_mask=True)
    node = graph_json["nodes"][0]
    node["inputs"].update(seq_len_q_tensor_uid=8, seq_len_kv_tensor_uid=9)
    graph_json["tensors"].extend(
        {
            "uid": uid,
            "dims": [2, 1, 1, 1],
            "strides": [1, 1, 1, 1],
            "data_type": "int32",
        }
        for uid in (8, 9)
    )
    infos = GraphLoader().extract_tensor_info(graph_json)

    graph, _ = _validate(graph=graph_json, tensors=infos)

    (engine,) = graph.results
    assert (engine.role, engine.status, engine.verdict) == (
        "engine",
        "success",
        "unchecked",
    )
    assert engine.ootb.gpu_kernel_stats is not None
    assert "ALiBi" in engine.ootb.correctness.error_message
    assert _exit_code(graph) == 0


@pytest.mark.parametrize("layout", ["host-budget", "variable-length"])
def test_synthetic_dump_that_cannot_be_validated_keeps_timings(
    fake_torch, monkeypatch, layout
):
    import psutil

    graph_json, _ = _philox_graph(rng_dump=False)
    if layout == "host-budget":
        monkeypatch.setattr(
            psutil, "virtual_memory", lambda: SimpleNamespace(available=470)
        )
    else:
        for uid, side in ((8, "q"), (9, "kv")):
            graph_json["nodes"][0]["inputs"][f"seq_len_{side}_tensor_uid"] = uid
            graph_json["tensors"].append(
                {
                    "uid": uid,
                    "dims": [1, 1, 1, 1],
                    "strides": [1, 1, 1, 1],
                    "data_type": "int32",
                }
            )
    infos = GraphLoader().extract_tensor_info(graph_json)

    graph, _ = _validate(graph=graph_json, tensors=infos, oracle=True)

    assert len(graph.results) == 2
    assert _exit_code(graph) == 0
    for row in graph.results:
        assert row.verdict == "unchecked"
        assert row.ootb.gpu_kernel_stats is not None
        assert row.ootb.correctness.error_message
        assert row.oracle.correctness is None
    assert "execute_once" not in fake_torch.events


def test_hipdnn_default_validates_a_synthetic_dump_on_the_timed_engine(
    fake_torch, monkeypatch
):
    from dnn_benchmarking.common import torch_support

    monkeypatch.setattr(torch_support, "gpu_available", lambda: False)
    monkeypatch.setattr(
        suite_runner.Executor,
        "active_engine_id",
        property(lambda self: 2),
        raising=False,
    )
    replayed = []

    def dump_pass(graph, infos, inputs, uids, policy, handle, engine_id, *_, **__):
        replayed.append(engine_id)
        raise UnsupportedGraphError("stop after selection")

    monkeypatch.setattr(suite_runner, "hipdnn_rng_dump_pass", dump_pass)
    graph_json, tensors = _philox_graph(rng_dump=False)
    graph, _ = _validate(graph=graph_json, tensors=tensors, hipdnn_default=True)

    assert graph.engine_ids == [2]
    assert replayed == [2]


def _philox_engines(fake, dumps):
    """Each engine writes its own dump and the O that dump gives."""
    for engine_id, dump in dumps.items():
        fake.engine_outputs[(engine_id, DUMP_UID)] = dump
        fake.engine_outputs[(engine_id, O_UID)] = _philox_o(dump)


@pytest.fixture
def philox(fake_torch, monkeypatch):
    """One engine that writes DUMP_A and its O; no PyTorch GPU."""
    from dnn_benchmarking.common import torch_support

    monkeypatch.setattr(torch_support, "gpu_available", lambda: False)
    fake_torch.discovered = [1]
    _philox_engines(fake_torch, {1: DUMP_A})
    return fake_torch


def _run_philox(**config):
    graph_json, tensors = _philox_graph()
    return _validate(graph=graph_json, tensors=tensors, **config)[0]


def _is_philox_reference(event):
    return isinstance(event, tuple) and event[0] == "philox_reference"


def _dumps_seen(fake):
    """The dump that each Philox reference call received, in order."""
    return [e[1][DUMP_UID] for e in fake.events if _is_philox_reference(e)]


def test_a_row_with_a_valid_dump_and_matching_output_passes(philox):
    graph = _run_philox()

    # Each row builds its own reference: no reference row, no PyTorch row.
    assert [(r.role, r.verdict) for r in graph.results] == [("engine", "passed")]
    assert philox.torch_buffer_devices == []
    assert "cpu_reference" not in philox.events


def test_each_engine_row_is_graded_against_its_own_dump(philox):
    philox.discovered = [1, 2]
    _philox_engines(philox, {1: DUMP_A, 2: DUMP_B})

    graph = _run_philox()

    assert [r.verdict for r in graph.results] == ["passed", "passed"]
    seen = _dumps_seen(philox)
    assert len(seen) == 2
    np.testing.assert_array_equal(seen[0], DUMP_A)
    np.testing.assert_array_equal(seen[1], DUMP_B)

    # Row 1 with row 2's O: its own dump gives another reference.
    philox.engine_outputs[(1, O_UID)] = _philox_o(DUMP_B)

    graph = _run_philox()

    assert [r.verdict for r in graph.results] == ["failed", "passed"]


@pytest.mark.parametrize(
    "dump",
    [
        pytest.param(DUMP_A * 0.5, id="value-outside-0-1"),
        pytest.param(np.ones(DUMP_SHAPE, np.float32), id="keep-rate-off"),
    ],
)
def test_a_dump_outside_zero_one_or_off_the_keep_rate_fails_before_any_reference_runs(
    philox, dump
):
    _philox_engines(philox, {1: dump})

    (row,) = _run_philox().results

    assert _dumps_seen(philox) == []
    assert row.verdict == "failed"
    assert "rng_dump" in row.ootb.correctness.error_message


def test_an_engine_that_never_writes_the_dump_fails(philox):
    """At p = 0.9 and n = 32, an all-zero dump passes the keep-rate bound, and
    O matches the reference of a zero dump: only the NaN fill exposes it."""
    philox.dump_unwritten = True
    philox.engine_outputs[(1, O_UID)] = _philox_o(np.zeros(DUMP_SHAPE, np.float32))

    (row,) = _run_philox().results

    assert row.verdict == "failed"
    assert "rng_dump" in row.ootb.correctness.error_message
    fill = philox.events.index(("zero_outputs", (DUMP_UID,)))
    assert philox.events[fill + 1] == "execute_once"


def test_the_rng_dump_output_is_not_compared(philox):
    """The reference has no rng_dump output; only O is compared."""
    (row,) = _run_philox().results

    assert row.verdict == "passed"
    assert row.ootb.correctness.worst_output_uid == O_UID
    assert row.ootb.correctness.n_total == int(np.prod(O_SHAPE))


def test_a_wrong_output_fails_with_a_valid_dump(philox):
    philox.engine_outputs[(1, O_UID)] = _philox_o(DUMP_A) + 1.0

    (row,) = _run_philox().results

    assert row.verdict == "failed"
    assert row.ootb.correctness.worst_output_uid == O_UID


def test_validation_runs_after_the_timed_loop_for_philox(philox):
    _run_philox()

    events = [
        "philox_reference" if _is_philox_reference(e) else e for e in philox.events
    ]
    start = events.index("zero_outputs")
    assert events[start : start + 6] == [
        "zero_outputs",
        ("benchmark", 1, True),
        ("zero_outputs", (DUMP_UID,)),
        "execute_once",
        "read_output",
        "philox_reference",
    ]


@pytest.mark.parametrize(
    "dump, estimated_bytes, verdict",
    [
        pytest.param(DUMP_A, 0, "passed", id="fits"),
        pytest.param(DUMP_A, 9 << 30, "unchecked", id="reference-too-large"),
        pytest.param(DUMP_A * 0.5, 9 << 30, "failed", id="bad-dump-first"),
    ],
)
def test_philox_row_without_a_torch_gpu_is_graded_on_the_host(
    philox, monkeypatch, dump, estimated_bytes, verdict
):
    import psutil

    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: SimpleNamespace(available=10 << 30)
    )
    philox.cpu_reference.estimated_bytes = estimated_bytes  # 80% of 10 GiB fits
    _philox_engines(philox, {1: dump})

    (row,) = _run_philox().results

    assert row.verdict == verdict
    if verdict == "unchecked":
        assert row.ootb.correctness.error_message


@pytest.mark.parametrize("validate", [True, False])
def test_philox_validation_off_leaves_rows_alone(philox, validate):
    graph_json, tensors = _philox_graph()
    config = dict(validation=ValidationConfig(provider="pytorch")) if validate else {}

    graph, _ = _run(graph=graph_json, tensors=tensors, **config)

    (row,) = graph.results
    filled = ("zero_outputs", (DUMP_UID,)) in philox.events
    assert (filled, bool(_dumps_seen(philox))) == (validate, validate)
    assert row.verdict == ("passed" if validate else "unchecked")


@pytest.mark.parametrize(
    "available, fits", [(470, False), (500, True)], ids=["over", "under"]
)
def test_a_philox_row_whose_dump_does_not_fit_host_memory_is_unchecked_before_any_fill(
    philox, monkeypatch, available, fits
):
    """The fill and read of a 128-byte dump peak at 3 x 128 = 384 bytes; the
    budget is 80% of the available memory (376 or 400 bytes here)."""
    import psutil

    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: SimpleNamespace(available=available)
    )

    graph = _run_philox(oracle=True)

    (row,) = graph.results
    if fits:
        assert row.verdict == "passed"
        return
    assert row.verdict == "unchecked"
    assert "host memory" in row.ootb.correctness.error_message
    assert _exit_code(graph) == 0
    timed = philox.events.index(("benchmark", 1, True))
    assert ("zero_outputs", (DUMP_UID,)) not in philox.events
    assert "execute_once" not in philox.events[timed:]
    assert row.oracle.correctness is None


@pytest.mark.parametrize(
    "error, estimated_bytes, verdict, calls",
    [
        pytest.param("oom", 0, "passed", 2, id="oom-retried-on-host"),
        pytest.param("oom", 9 << 30, "unchecked", 1, id="oom-host-too-small"),
        pytest.param("other", 0, "failed", 1, id="other-error-no-retry"),
    ],
)
def test_philox_row_retries_on_the_host_after_a_device_out_of_memory(
    philox, monkeypatch, error, estimated_bytes, verdict, calls
):
    import psutil
    import torch

    from dnn_benchmarking.common import torch_support

    monkeypatch.setattr(torch_support, "gpu_available", lambda: True)
    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: SimpleNamespace(available=10 << 30)
    )
    philox.cpu_reference.estimated_bytes = estimated_bytes
    philox.cpu_reference.device_error = (
        torch.cuda.OutOfMemoryError("HIP out of memory")
        if error == "oom"
        else RuntimeError("device reference exploded")
    )

    (row,) = _run_philox().results

    assert row.verdict == verdict
    assert len(_dumps_seen(philox)) == calls


def test_a_philox_tuned_plan_is_validated_with_its_own_dump(philox):
    philox.tuned_outputs = {DUMP_UID: DUMP_B, O_UID: _philox_o(DUMP_B)}

    (row,) = _run_philox(oracle=True).results

    seen = _dumps_seen(philox)
    assert len(seen) == 2  # the OOTB row, then the tuned plan
    np.testing.assert_array_equal(seen[0], DUMP_A)
    np.testing.assert_array_equal(seen[1], DUMP_B)
    assert row.oracle.correctness.passed


def test_a_tuned_plan_with_a_bad_dump_gets_an_invalid_verdict_and_no_speedup(philox):
    from dnn_benchmarking.reporting.suite_results import oracle_speedup

    bad = DUMP_B * 0.5
    philox.tuned_outputs = {DUMP_UID: bad, O_UID: _philox_o(bad)}

    (row,) = _run_philox(oracle=True).results

    assert oracle_speedup(row) is None
    assert row.oracle.correctness.explicitly_failed
    assert "rng_dump" in row.oracle.correctness.error_message
    assert row.verdict == "passed"  # the OOTB verdict stays


@pytest.mark.parametrize("dump", [None, np.nan], ids=["missing", "all-nan"])
def test_a_missing_or_all_nan_tuned_dump_fails(philox, dump):
    philox.tuned_outputs = {O_UID: _philox_o(DUMP_A)}
    if dump is not None:
        philox.tuned_outputs[DUMP_UID] = np.full(DUMP_SHAPE, dump, np.float32)

    (row,) = _run_philox(oracle=True).results

    correctness = row.oracle.correctness
    assert correctness is not None and correctness.explicitly_failed
    assert "rng_dump" in correctness.error_message


@pytest.mark.parametrize(
    "available, validated", [(470, False), (500, True)], ids=["over", "under"]
)
def test_a_tuned_plan_of_a_philox_graph_too_large_for_host_memory_is_not_validated(
    philox, monkeypatch, available, validated
):
    """Same budget as the OOTB row: 3 x 128 dump bytes against 80% of the
    available memory. No validator means the child saves no outputs."""
    import psutil

    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: SimpleNamespace(available=available)
    )
    philox.tuned_outputs = {DUMP_UID: DUMP_A, O_UID: _philox_o(DUMP_A)}

    (row,) = _run_philox(oracle=True).results

    (tuned,) = philox.tuned
    assert (tuned.get("validate_philox") is not None) is validated
    assert (row.oracle.correctness is not None) is validated


@pytest.mark.parametrize("data_type", ["bfloat16", "unset"])
def test_a_philox_row_whose_rng_dump_is_not_float_fails_and_keeps_its_timings(
    philox, data_type
):
    """The NaN fill needs a FLOAT dump. "unset" takes the graph's io type
    (half). The row must fail validation, not become an error row."""
    graph_json, _ = _philox_graph()
    dump = next(t for t in graph_json["tensors"] if t["uid"] == DUMP_UID)
    dump["data_type"] = data_type
    tensors = GraphLoader().extract_tensor_info(graph_json)

    graph, _ = _validate(graph=graph_json, tensors=tensors, oracle=True)

    (row,) = graph.results
    assert row.verdict == "failed"
    assert row.ootb.gpu_kernel_stats is not None
    assert "rng_dump" in row.ootb.correctness.error_message
    assert ("zero_outputs", (DUMP_UID,)) not in philox.events
    assert philox.tuned[0].get("validate_philox") is None
    assert _exit_code(graph) == 3


# p = 0.4: at n = 32 every keep rate from 0.05 to 1 passes the dump check, so a
# complemented dump reaches the reference.
E2E_P = 0.4


def _expected_philox_o(inputs, dump, p):
    """O = (P * dump / (1 - p)) V, with P the causal softmax, in float64.

    The graph has no attention scale, so the scores are not scaled (hipDNN
    applies 1.0, not 1 / sqrt(d)).
    """
    q, k, v = (inputs[uid].astype(np.float64) for uid in (1, 2, 3))
    scores = q @ np.swapaxes(k, -1, -2)
    s_q, s_kv = scores.shape[-2:]
    # sdpa_graph sets a top-left causal mask: query i sees keys 0..i.
    scores[..., np.triu(np.ones((s_q, s_kv), bool), k=1)] = -np.inf
    probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    return ((probs * dump / (1.0 - p)) @ v).astype(np.float16)


@pytest.fixture
def real_reference(fake, monkeypatch):
    """The real PyTorch reference on the host; a fake engine writes a Philox
    dump and the O that the dump gives."""
    pytest.importorskip("torch")
    from dnn_benchmarking.common import torch_support

    monkeypatch.setattr(torch_support, "gpu_available", lambda: False)
    fake.discovered = [1]
    graph_json, tensors = _philox_graph(p=E2E_P)
    inputs = generate_input_data(tensors, SuiteConfig().seed, graph_json)
    dump = (np.random.default_rng(31).random(DUMP_SHAPE) < 1 - E2E_P).astype(np.float32)
    fake.e2e = SimpleNamespace(
        graph=graph_json,
        tensors=tensors,
        dump=dump,
        o=_expected_philox_o(inputs, dump, E2E_P),
    )
    return fake


@pytest.mark.parametrize("case", ["own-dump", "flipped-o", "dump-complement"])
def test_a_philox_row_is_graded_end_to_end_against_the_real_reference(
    real_reference, case
):
    e2e = real_reference.e2e
    dump, o = e2e.dump, e2e.o
    if case == "flipped-o":
        o = np.flip(o, axis=2)  # query rows in reverse order
    elif case == "dump-complement":
        dump = 1.0 - dump  # a valid dump, but not the one O used
    real_reference.engine_outputs = {(1, DUMP_UID): dump, (1, O_UID): o}

    graph, _ = _validate(graph=e2e.graph, tensors=e2e.tensors)

    (row,) = graph.results
    correctness = row.ootb.correctness
    expected = "passed" if case == "own-dump" else "failed"
    assert row.verdict == expected, correctness
    assert correctness.worst_output_uid == O_UID, correctness


def test_philox_row_passes_under_a_strict_sdpa_backend(real_reference):
    """The per-row reference makes no native SDPA call, so it must run
    outside the strict backend scope."""
    e2e = real_reference.e2e
    real_reference.engine_outputs = {(1, DUMP_UID): e2e.dump, (1, O_UID): e2e.o}

    graph, _ = _validate(
        graph=e2e.graph, tensors=e2e.tensors, pytorch_sdpa_backend="math"
    )

    (row,) = graph.results
    assert row.verdict == "passed", row.ootb.correctness


@pytest.fixture
def fake_aiter(fake_torch, monkeypatch):
    """A bf16 d128 SDPA problem and a fake AITER executor; rows validate
    against the reference of ``fake_torch``. A row in ``wrong`` writes no
    output."""
    from dnn_benchmarking.execution import aiter_executor
    from dnn_benchmarking.execution.aiter_sdpa import aiter_problem
    from dnn_benchmarking.graph.loader import GraphLoader
    from tests.rocke_graphs import sdpa_graph

    fake = fake_torch
    fake.wrong = set()
    graph = sdpa_graph(dtype="bfloat16", d=128)
    problem = aiter_problem(graph, GraphLoader().extract_tensor_info(graph))

    class AiterExecutor:
        def __init__(self, backend, problem, policy):
            self.name, self.policy = backend.row_name, policy
            self.device = "cuda:0"
            self.build_time_ms = 2.5

        def prepare(self, tensors):
            pass

        def benchmark(self):
            return _stall_aware(fake, self.name, self.policy)

        def capture_dispatch(self):
            return {"kernels": [self.name], "sdpa_backend": None, "fa_library": None}

        def execute_once(self):
            fake.torch_outputs_written = self.name not in fake.wrong

    monkeypatch.setattr(suite_runner, "aiter_problem", lambda graph, infos: problem)
    monkeypatch.setattr(aiter_executor, "AiterExecutor", AiterExecutor)
    return fake


def _run_aiter(**config):
    from dnn_benchmarking.execution.aiter_sdpa import AiterDevice

    session = suite_runner.AiterSession(
        device=AiterDevice(arch="gfx942", num_cus=304, gluon=False), version="0.1"
    )
    return suite_runner.run_graph(
        PATH,
        GRAPH,
        TENSORS,
        SuiteConfig(validation=ValidationConfig(provider="pytorch"), **config),
        Reporter(io.StringIO()),
        [suite_runner.aiter_planner(session)],
    )


def test_aiter_rows_are_auto_then_each_backend(fake_aiter):
    fake_aiter.wrong = {"aiter:asm_v3"}

    graph = _run_aiter()

    assert [(r.runtime, r.engine_name, r.verdict) for r in graph.results] == [
        ("pytorch", "pytorch", "reference"),
        ("aiter", "aiter:auto", "passed"),
        ("aiter", "aiter:ck", "passed"),
        ("aiter", "aiter:asm_v3", "failed"),
        ("aiter", "aiter:triton", "passed"),
    ]
    assert graph.results[2].engine_id == "aiter:ck"
    assert graph.results[2].ootb.dispatch["kernels"] == ["aiter:ck"]
    assert graph.results[2].engine_version == "0.1"
    assert graph.results[2].ootb.cpu_build_time_ms == 2.5


def test_aiter_rows_auto_runs_only_aiters_own_selection(fake_aiter):
    graph = _run_aiter(runtime="aiter:auto")

    assert [(r.engine_name, r.verdict) for r in graph.results] == [
        ("pytorch", "reference"),
        ("aiter:auto", "passed"),
    ]


def test_aiter_without_a_problem_records_only_the_reference(fake_aiter, monkeypatch):
    def unsupported(graph, infos):
        raise UnsupportedGraphError("AITER runtime needs 4-D Q/K/V/O tensors")

    monkeypatch.setattr(suite_runner, "aiter_problem", unsupported)

    graph = _run_aiter()

    assert graph.status == "no_engines"
    (reference,) = graph.results
    assert (reference.role, reference.status) == ("reference", "success")
    assert graph.message == "AITER runtime needs 4-D Q/K/V/O tensors"

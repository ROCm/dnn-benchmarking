import io
import json
import sys
from contextlib import nullcontext
from enum import Enum
from types import SimpleNamespace

import numpy as np
import pytest

from dnn_benchmarking.cli import cudnn_tuned_child, hipdnn_tuned_child
from dnn_benchmarking.common import torch_support
from dnn_benchmarking.common.exceptions import UnsupportedGraphError
from dnn_benchmarking.common.work_dir import env_switch_on
from dnn_benchmarking.config import MetricsConfig, SuiteConfig, ValidationConfig
from dnn_benchmarking.execution import (
    buffer_manager,
    cudnn_executor,
    executor,
    oracle,
    pytorch_buffer_manager,
    suite_runner,
)
from dnn_benchmarking.execution.sdpa_dropout import find_rng_dumps
from dnn_benchmarking.execution.timing import Measurement
from dnn_benchmarking.graph.loader import GraphLoader
from dnn_benchmarking.reporting.reporter import Reporter
from tests.rocke_graphs import bshd_tensor, sdpa_graph


def _graph():
    graph = sdpa_graph(b=1, hq=4, hkv=2, s=3, s_kv=8, d=8, dropout_probability=0.5)
    graph["nodes"][0]["attributes"].update(
        causal_mask=False, attn_scale_value=1 / np.sqrt(8.0)
    )
    for uid, name in ((5, "seed"), (6, "offset")):
        graph["tensors"].append(bshd_tensor(uid, name, 1, 1, 1, 1, "int64"))
        graph["nodes"][0]["inputs"][f"{name}_tensor_uid"] = uid
    return graph


def _measurement(latency=1.0):
    return Measurement(
        kernel_ms=[latency] * 3,
        host_ms=[0.1] * 3,
        mode="events",
        timer="torch",
        cache_mode="warm",
        warmup_iters=0,
        first_call_ms=1.0,
    )


@pytest.fixture
def plans(monkeypatch, tmp_path):
    import torch

    monkeypatch.setenv("DNN_BENCH_WORKSPACE", str(tmp_path / "workspace"))
    monkeypatch.delenv("HIPDNN_FORCE_BENCHMARKING", raising=False)
    monkeypatch.setattr(torch_support, "gpu_available", lambda: False)
    monkeypatch.setattr(suite_runner, "_release_torch_cache", lambda: None)
    monkeypatch.setattr(suite_runner, "hipdnn_input_device", lambda spec: None)
    monkeypatch.setattr(hipdnn_tuned_child, "hipdnn_input_device", lambda spec: None)
    calls = []
    child = False
    fault = None

    def launch(graph, tensors, engine, knobs, *, benchmarking=False, searching=False):
        dumps = find_rng_dumps(graph)
        calls.append((child, engine, knobs, bool(dumps), set(tensors)))
        if not dumps:
            return
        (dump,) = dumps
        tuned = child or benchmarking
        pattern = np.indices((1, 4, 3, 8)).sum(axis=0) % 2
        if tuned:
            pattern = 1 - pattern
        if searching:
            tensors[dump.uid].copy_(torch.from_numpy(pattern))
            return
        q, k, v = (tensors[u].numpy().astype(np.float64) for u in (1, 2, 3))
        k, v = (np.repeat(t, 2, axis=1) for t in (k, v))
        scores = q @ k.swapaxes(-1, -2) / np.sqrt(8.0)
        probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        output = (probs * pattern * 2) @ v
        if tuned and fault == "output":
            output += 1
        tensors[4].copy_(torch.from_numpy(output))
        if not (tuned and fault == "dump"):
            tensors[dump.uid].copy_(torch.from_numpy(pattern))

    class Buffers(pytorch_buffer_manager.PyTorchCudaBufferManager):
        def __init__(self, infos, device):
            super().__init__(infos, device="cpu")

        def create_variant_pack(self):
            return self.get_tensors()

    class HipExecutor:
        def __init__(self, graph, policy):
            self.graph = json.loads(graph)
            self.workspace_size = 0
            self.build_time_ms = 1.0

        def discover_engines(self, handle):
            return [42]

        def prime(self, handle, engine_id):
            pass

        def prepare(self, handle, engine_id, knobs=None):
            if fault == "unsupported" and find_rng_dumps(self.graph):
                raise UnsupportedGraphError("rng_dump is unsupported")
            self.engine_id = engine_id
            self.knobs = knobs
            self.benchmarking = (
                env_switch_on("HIPDNN_FORCE_BENCHMARKING")
                or (knobs or {}).get(oracle.BENCHMARKING_KNOB) == 1
            )
            self.search_pending = self.benchmarking and bool(find_rng_dumps(self.graph))

        def engine_knob_ids(self, engine_id):
            return [oracle.BENCHMARKING_KNOB]

        def execute_once(self, handle, tensors):
            launch(
                self.graph,
                tensors,
                self.engine_id,
                self.knobs,
                benchmarking=self.benchmarking,
                searching=self.search_pending,
            )
            self.search_pending = False

        def benchmark(self, handle, tensors):
            self.execute_once(handle, tensors)
            return _measurement()

        def capture_dispatch(self, handle, pack):
            kernels = ["flydsl_attention"]
            if find_rng_dumps(self.graph):
                if self.search_pending:
                    kernels.insert(0, "candidate")
                elif self.benchmarking and fault == "kernel":
                    kernels = ["flydsl_attention_variant_2"]
                elif self.benchmarking and fault == "trace":
                    kernels = []
                kernels.append("sdpa_dropout_mask_kernel_0")
                self.execute_once(handle, pack)
            elif self.benchmarking and fault == "timed_trace":
                kernels = []
            return {"kernels": kernels}

    class CudaGraph:
        _plan_index = 0
        selected_engine = None

        def __init__(self, graph, frontend, handle, tensor_infos, *, fp8_defaults=None):
            self.source = graph
            self.plans = []

        def validate(self):
            pass

        build_operation_graph = check_support = validate

        def create_execution_plans(self):
            self.plans = [(11, {}), (12, {tile: 16})]

        def create_execution_plan(self, engine_id, knobs):
            if fault == "unsupported" and find_rng_dumps(self.source):
                raise NotImplementedError("rng_dump is unsupported")
            if engine_id == 12 and knobs != {tile: 16}:
                raise ValueError("wrong replay knobs")
            self.plans.append((engine_id, knobs))

        def build_plan_at_index(self, index):
            self._plan_index = index

        def build_plans(self, policy):
            self.build_plan_at_index(0)

        def get_engine_and_knobs_at_index(self, index):
            return self.plans[index]

        def get_plan_name_at_index(self, index):
            return f"plan-{index}"

        def get_execution_plan_count(self):
            return len(self.plans)

        def get_workspace_size(self):
            return 0

        def execute(self, tensors, workspace, handle):
            engine, knobs = self.plans[self._plan_index]
            launch(self.source, tensors, engine, knobs)

    tile = Enum("Knob", "TILE").TILE
    stream = SimpleNamespace(
        cuda_stream=0, wait_stream=lambda stream: None, synchronize=lambda: None
    )
    frontend = SimpleNamespace(
        __version__="test",
        create_handle=object,
        destroy_handle=lambda handle: None,
        set_stream=lambda handle, stream: None,
        cudnnGraphNotSupportedError=NotImplementedError,
        build_plan_policy=SimpleNamespace(HEURISTICS_CHOICE=0),
    )

    def cuda_measure(self, enqueue, policy, **kwargs):
        enqueue()
        return _measurement(0.5 if calls[-1][1] == 12 else 1.0)

    for module in (executor, suite_runner, hipdnn_tuned_child):
        monkeypatch.setattr(module, "Executor", HipExecutor)
    for module in (buffer_manager, suite_runner, hipdnn_tuned_child):
        monkeypatch.setattr(module, "BufferManager", Buffers)
    monkeypatch.setattr(pytorch_buffer_manager, "PyTorchCudaBufferManager", Buffers)
    monkeypatch.setattr(cudnn_executor, "translate", CudaGraph)
    monkeypatch.setattr(cudnn_executor.CudnnExecutor, "_run_measure", cuda_measure)
    monkeypatch.setattr(
        cudnn_executor.CudnnExecutor,
        "capture_dispatch",
        lambda self: {"kernels": ["cudnn"]},
    )
    monkeypatch.setattr(cudnn_tuned_child, "require_cuda_frontend", lambda: frontend)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(
        hipdnn_tuned_child,
        "_run",
        lambda args: hipdnn_tuned_child._measure(args, None, None),
    )
    monkeypatch.setitem(
        sys.modules,
        "hipdnn_frontend",
        SimpleNamespace(engine_id_to_name=lambda uid: "test"),
    )

    def run_child(argv, timeout, **kwargs):
        nonlocal child
        entry = (
            hipdnn_tuned_child
            if argv[2].endswith("hipdnn_tuned_child")
            else cudnn_tuned_child
        )
        child = True
        try:
            return SimpleNamespace(
                returncode=entry.main(argv[3:]), stderr="", stdout=""
            )
        finally:
            child = False

    monkeypatch.setattr(oracle, "run_capped", run_child)

    def run(runtime, graph, error, *, autotune=False):
        nonlocal fault
        fault = error
        if autotune:
            monkeypatch.setenv("HIPDNN_FORCE_BENCHMARKING", "1")
        source = tmp_path / "graph.json"
        source.write_text(json.dumps(graph))
        config = SuiteConfig(
            oracle=not autotune,
            autotune=autotune,
            metrics=MetricsConfig(basic=False),
            validation=ValidationConfig(provider="pytorch"),
        )
        planner = (
            suite_runner.hipdnn_planner(object())
            if runtime == "hipdnn"
            else suite_runner.cudnn_planner(frontend, None)
        )
        result = suite_runner.run_graph(
            source,
            graph,
            GraphLoader().extract_tensor_info(graph),
            config,
            Reporter(output=io.StringIO(), quiet=True),
            [planner],
        )
        assert json.loads(source.read_text()) == graph
        return result, calls

    return run


@pytest.mark.parametrize("runtime", ["hipdnn", "cudnn"])
@pytest.mark.parametrize("fault", [None, "dump", "output"])
def test_only_validation_replay_gets_the_dump_and_sets_the_verdict(
    plans, runtime, fault
):
    graph = _graph()
    result, calls = plans(runtime, graph, fault)
    (row,) = result.results

    assert row.verdict == "passed", row.error_message or row.ootb.correctness
    assert row.oracle is not None, row.oracle_error
    assert row.oracle.correctness.passed is (fault is None)
    assert row.ootb.correctness.n_total == 1 * 4 * 3 * 8
    original_uids = {1, 2, 3, 4, 5, 6}
    assert not find_rng_dumps(graph)
    for tuned in (False, True):
        run_calls = [call for call in calls if call[0] == tuned]
        first_dump = next(i for i, call in enumerate(run_calls) if call[3])
        assert first_dump > 0
        for _, _, _, dump, uids in run_calls[:first_dump]:
            assert not dump and uids == original_uids
        for _, selected, knobs, dump, uids in run_calls[first_dump:]:
            assert dump and uids > original_uids and len(uids - original_uids) == 1
            assert (selected, knobs) == run_calls[first_dump - 1][1:3]


@pytest.mark.parametrize(
    "fault,expected", [(None, True), ("kernel", None), ("trace", None)]
)
def test_oracle_hipdnn_replay_compares_attention_kernels_not_mask_writer(
    plans, fault, expected
):
    result, _ = plans("hipdnn", _graph(), fault)
    (row,) = result.results

    assert row.verdict == "passed"
    assert row.oracle is not None, row.oracle_error
    assert row.oracle.gpu_kernel_stats is not None
    assert row.oracle.correctness.tolerance_match is expected


@pytest.mark.parametrize(
    "fault,expected",
    [(None, True), ("kernel", None), ("dump", False), ("timed_trace", None)],
)
def test_autotune_hipdnn_replay_checks_winner_and_refills_dump(plans, fault, expected):
    result, calls = plans("hipdnn", _graph(), fault, autotune=True)
    (row,) = result.results

    assert row.oracle is None
    assert row.ootb.gpu_kernel_stats is not None
    assert row.ootb.correctness.tolerance_match is expected
    if fault == "timed_trace":
        assert not any(dump for _, _, _, dump, _ in calls)


@pytest.mark.parametrize("runtime", ["hipdnn", "cudnn"])
def test_rejected_validation_plan_keeps_both_timings(plans, runtime):
    result, calls = plans(runtime, _graph(), "unsupported")
    (row,) = result.results

    assert row.verdict == "unchecked", row.error_message
    assert row.ootb.gpu_kernel_stats is not None
    assert row.oracle is not None, row.oracle_error
    assert row.oracle.gpu_kernel_stats is not None
    assert row.oracle.correctness.tolerance_match is None
    assert not any(dump for _, _, _, dump, _ in calls)

# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from dnn_benchmarking.common.exceptions import UnsupportedGraphError
from dnn_benchmarking.config import TimingPolicy
from dnn_benchmarking.execution.cudnn_executor import CudnnExecutor
from dnn_benchmarking.execution.cudnn_graph import translate
from dnn_benchmarking.execution.timing import MixedModeFallbackError

GRAPHS = Path(__file__).resolve().parents[3] / "graphs"
_UNSUPPORTED = {
    "sample_batchnorm_inference_variance.json": "BatchnormInferenceAttributesVarianceExt",
    "sample_layernorm.json": "normalized axes",
    "sample_reduction.json": "determinism",
    "sample_resample_fwd.json": "ResampleFwdAttributes",
    "sample_sdpa_paged.json": "mma_core_mode",
}


@pytest.fixture
def frontend():
    # Windows PyTorch loads its bundled cuDNN DLL before Frontend imports it.
    pytest.importorskip("torch")
    return pytest.importorskip("cudnn")


@pytest.mark.parametrize("path", sorted(GRAPHS.glob("*.json")), ids=lambda p: p.stem)
def test_frontend_ir_preserves_serialized_tensor_layout(path, frontend):
    fe = frontend
    graph = json.loads(path.read_text())
    graph["metadata"] = {"source": "sample"}
    if path.name in _UNSUPPORTED:
        with pytest.raises(UnsupportedGraphError, match=_UNSUPPORTED[path.name]):
            translate(graph, fe)
        return
    ir = translate(graph, fe)
    tensors = {
        t.uid: t for n in ir.nodes for t in (*n.inputs.values(), *n.outputs.values())
    }
    for spec in graph["tensors"]:
        t = tensors[spec["uid"]]
        assert (t.dim, t.stride, t.is_virtual) == (
            spec["dims"],
            spec["strides"],
            spec["virtual"],
        )
        assert t.data_type == getattr(fe.data_type, spec["data_type"].upper())
        assert t.is_pass_by_value == ("value" in spec)


def test_frontend_fusion_reuses_the_produced_tensor(frontend):
    fe = frontend
    graph = json.loads((GRAPHS / "sample_add.json").read_text())
    intermediate = graph["tensors"][-1]
    graph["tensors"].append({**intermediate, "uid": 4, "name": "y"})
    intermediate["virtual"] = True
    graph["nodes"].insert(
        0,
        {
            "type": "PointwiseAttributes",
            "inputs": {
                "operation": "relu_fwd",
                "in_0_tensor_uid": 3,
                "relu_upper_clip": 6.0,
            },
            "outputs": {"out_0_tensor_uid": 4},
        },
    )
    add, relu = translate(graph, fe).nodes
    assert relu.inputs["IN_0"] is add.outputs["OUT_0"]
    assert relu.inputs["IN_0"].is_virtual
    assert relu.params["upper_clip"] == 6.0
    assert relu.outputs["OUT_0"].uid == 4
    graph["nodes"][0]["inputs"]["unmapped_tensor_uid"] = 2
    with pytest.raises(UnsupportedGraphError, match="unmapped"):
        translate(graph, fe)


class _Declined(RuntimeError):
    pass


class _Plans:
    selected_engine = None
    _plan_index = 0

    def validate(self):
        pass

    def build_operation_graph(self):
        pass

    def create_execution_plans(self):
        pass

    def check_support(self):
        pass

    def build_plans(self, policy):
        assert policy == "heuristic"
        self._plan_index = 1  # rank 0 cannot build

    def build_plan_at_index(self, index):
        if index == 0:
            raise _Declined("plan cannot build")
        self._plan_index = index

    def get_workspace_size(self):
        return self._plan_index * 16

    def get_engine_and_knobs_at_index(self, index):
        return 71 + index, {}

    def get_plan_name_at_index(self, index):
        return f"plan-{index}"

    def get_execution_plan_count(self):
        return 4


@pytest.fixture
def executor(monkeypatch):
    import torch
    from dnn_benchmarking.execution import cudnn_executor

    stream = SimpleNamespace(cuda_stream=15, wait_stream=lambda stream: None)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kw: stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(cudnn_executor, "translate", lambda *args: _Plans())
    frontend = SimpleNamespace(
        set_stream=lambda *args: None,
        cudnnGraphNotSupportedError=_Declined,
        build_plan_policy=SimpleNamespace(HEURISTICS_CHOICE="heuristic"),
    )
    exe = CudnnExecutor({"tensors": []}, TimingPolicy(), frontend, None)
    monkeypatch.setattr(exe, "_allocate_workspace", lambda size: size)
    return exe


def test_ootb_is_first_buildable_not_first_index(executor):
    executor.build()
    assert executor.selection["plan_index"] == 1
    assert executor.selection["engine_id"] == 72
    assert executor.workspace_size == 16


def test_tuning_selects_median_not_rank_or_fastest_outlier(executor, monkeypatch):
    work = []

    def run(pack, workspace):
        work.append((pack[1], workspace))
        if workspace == 48:
            raise _Declined("plan cannot execute")

    def measure(enqueue, policy, **kwargs):
        for _ in range(policy.iters):
            enqueue()
        samples = [1, 8, 8, 8, 8] if work[-1][1] == 16 else [2, 2, 2, 2, 3]
        return SimpleNamespace(mode="staged", kernel_ms=samples)

    monkeypatch.setattr(executor, "_enqueue", run)
    monkeypatch.setattr(executor, "_run_measure", measure)
    executor.tune([{1: "a"}, {1: "b"}], rotated_bytes=8)
    assert executor.selection["plan_index"] == 2
    assert executor.selection["candidates_timed"] == 2
    assert executor.selection["candidates_declined"] == 2
    assert (executor.graph._plan_index, executor.workspace_size) == (2, 32)
    assert work[:5] == [(name, 16) for name in "ababa"]
    assert work[5:10] == [(name, 32) for name in "ababa"]


def test_tuning_rejects_faster_candidate_that_fails_reference(executor, monkeypatch):
    def measure(*args, **kwargs):
        latency = {1: 4, 2: 1, 3: 6}[executor.graph._plan_index]
        return SimpleNamespace(mode="staged", kernel_ms=[latency] * 5)

    checked = []

    def validate():
        checked.append(executor.graph._plan_index)
        return executor.graph._plan_index != 2

    monkeypatch.setattr(executor, "_run_measure", measure)
    executor.tune([{1: object()}], validate=validate)
    assert checked == [2, 1]
    assert executor.selection["plan_index"] == 1
    assert executor.selection["candidates_invalid"] == 1
    assert executor._workspace == 16


def test_tuning_rejects_mixed_spans(executor, monkeypatch):
    modes = iter(["staged", "events"])
    monkeypatch.setattr(
        executor,
        "_run_measure",
        lambda *a, **kw: SimpleNamespace(mode=next(modes), kernel_ms=[1]),
    )
    with pytest.raises(MixedModeFallbackError):
        executor.tune([{1: object()}])
    assert executor.selection is None

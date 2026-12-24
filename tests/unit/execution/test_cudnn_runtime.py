# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
from hypothesis import given, strategies as st

from dnn_benchmarking.common.exceptions import UnsupportedGraphError
from dnn_benchmarking.config import MetricsConfig, SuiteConfig, TimingPolicy
from dnn_benchmarking.execution import (
    pytorch_buffer_manager,
    pytorch_dispatch,
    suite_runner,
)
from dnn_benchmarking.execution.cudnn_executor import CudnnExecutor
from dnn_benchmarking.execution.cudnn_graph import translate
from dnn_benchmarking.execution.timing import Measurement, MixedModeFallbackError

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


@pytest.mark.parametrize(
    "mode, builder, arity",
    [
        ("tanh_fwd", "tanh", 1),
        ("sigmoid_fwd", "sigmoid", 1),
        ("elu_fwd", "elu", 1),
        ("gelu_approx_tanh_fwd", "gelu_approx_tanh", 1),
        ("softplus_fwd", "softplus", 1),
        ("tanh_bwd", "tanh_backward", 2),
        ("sigmoid_bwd", "sigmoid_backward", 2),
        ("elu_bwd", "elu_backward", 2),
        ("gelu_approx_tanh_bwd", "gelu_approx_tanh_backward", 2),
        ("softplus_bwd", "softplus_backward", 2),
        ("max_op", "max", 2),
        ("min_op", "min", 2),
    ],
)
def test_frontend_pointwise_schema_names(frontend, mode, builder, arity):
    graph = json.loads((GRAPHS / "sample_add.json").read_text())
    node = graph["nodes"][0]
    node["inputs"] = {
        "operation": mode,
        **{f"in_{i}_tensor_uid": i + 1 for i in range(arity)},
    }
    (op,) = translate(graph, frontend).nodes
    assert op.params["mode"] == builder
    assert [t.uid for t in op.inputs.values()] == list(range(1, arity + 1))


@pytest.mark.parametrize(
    "mode, member",
    [("MIN_OP", "MIN"), ("max_op", "MAX"), (None, None), ("NOT_SET", None)],
)
def test_frontend_reduction_schema_names_and_missing_mode(frontend, mode, member):
    graph = json.loads((GRAPHS / "sample_reduction.json").read_text())
    node = graph["nodes"][0]
    del node["is_deterministic"]
    del node["mode"]
    if mode is not None:
        node["mode"] = mode
    if member is None:
        with pytest.raises(UnsupportedGraphError, match="reduction.*mode"):
            translate(graph, frontend)
    else:
        (op,) = translate(graph, frontend).nodes
        assert op.params["mode"] == frontend.reduction_mode[member]


@pytest.mark.parametrize("field", ["compute_data_type", "virtual_data_type"])
def test_frontend_declines_unknown_integer_dtype(frontend, field):
    graph = json.loads((GRAPHS / "sample_add.json").read_text())
    if field == "compute_data_type":
        graph[field] = 2  # hipDNN HALF, cuDNN DOUBLE
    else:
        graph["tensors"][-1].update(virtual=True, data_type=2)
    with pytest.raises(UnsupportedGraphError, match="data_type.*2"):
        translate(graph, frontend)


def test_frontend_declines_integer_moe_mode(frontend):
    graph = json.loads((GRAPHS / "sample_add.json").read_text())
    graph["nodes"] = [
        {
            "type": "MoeGroupedMatmulAttributes",
            "inputs": {"token_tensor_uid": 1, "weight_tensor_uid": 2},
            "outputs": {"output_tensor_uid": 3},
            "mode": 1,  # hipDNN GATHER, cuDNN NONE
        }
    ]
    with pytest.raises(UnsupportedGraphError, match="moe_grouped_matmul_mode.*1"):
        translate(graph, frontend)


def _moe_graph(shape):
    def grouped(name, token, out, *, scatter=False):
        return {
            "name": name,
            "type": "MoeGroupedMatmulAttributes",
            "inputs": {
                "token_tensor_uid": token,
                "weight_tensor_uid": 2,
                "first_token_offset_tensor_uid": 3,
                "token_index_tensor_uid": 4,
                **({"token_ks_tensor_uid": 5} if scatter else {}),
            },
            "outputs": {"output_tensor_uid": out},
            "mode": "SCATTER" if scatter else "GATHER",
            **({"top_k": 1} if scatter else {}),
        }

    def pointwise(op, out, *inputs):
        return {
            "name": op,
            "type": "PointwiseAttributes",
            "inputs": {f"in_{i}_tensor_uid": uid for i, uid in enumerate(inputs)},
            "outputs": {"out_0_tensor_uid": out},
            "operation": op,
        }

    gate = grouped("gate", 1, 6)
    up = grouped("up", 1, 7)
    swish = pointwise("swish", 8, 6)
    mul = pointwise("mul", 9, 8, 7)
    nodes = {
        "single": [gate],
        "parallel": [gate, up, swish, mul],
        "direct": [grouped("down", 6, 10, scatter=True), gate],
        "transitive": [grouped("down", 9, 10, scatter=True), mul, swish, gate, up],
    }[shape]
    output = {"single": 6, "parallel": 9, "direct": 10, "transitive": 10}[shape]
    return {
        "tensors": [
            {
                "uid": uid,
                "dims": dims,
                "data_type": "int32" if 3 <= uid <= 5 else "bfloat16",
                "virtual": uid > 5 and uid != output,
            }
            for uid, dims in enumerate(
                [[1, 4, 8], [2, 8, 8], [2, 1, 1], [1, 4, 1], [1, 4, 1]]
                + [[1, 4, 8]] * 5,
                start=1,
            )
            if uid <= 5 or any(uid in n["outputs"].values() for n in nodes)
        ],
        "nodes": nodes,
    }


class _MoeTensor:
    def __getattr__(self, name):
        if not name.startswith("set_"):
            raise AttributeError(name)

        def set_attr(value):
            setattr(self, name.removeprefix("set_"), value)
            return self

        return set_attr


class _MoeGraph:
    def __init__(self, **kwargs):
        self.ops = {}

    def tensor(self, **kwargs):
        return _MoeTensor()

    def moe_grouped_matmul(
        self, token, weight, offsets, index, slots, *, name, **kwargs
    ):
        return self._emit(name, token, weight, offsets, index, slots)

    def swish(self, x, *, name):
        return self._emit(name, x)

    def mul(self, x, y, *, name):
        return self._emit(name, x, y)

    def _emit(self, name, *inputs):
        out = _MoeTensor()
        self.ops[name] = (tuple(t.uid for t in inputs if t is not None), out)
        return out


def _moe_frontend(version):
    fe = SimpleNamespace(
        pygraph=_MoeGraph,
        data_type=SimpleNamespace(
            __members__={k: k for k in ("NOT_SET", "BFLOAT16", "INT32")}
        ),
        moe_grouped_matmul_mode=SimpleNamespace(
            __members__={"GATHER": "GATHER", "SCATTER": "SCATTER"}
        ),
    )
    if version is not None:
        fe.backend_version = lambda: version
    return fe


@pytest.mark.parametrize(
    "shape,version", [("direct", 92400), ("transitive", 92400), ("direct", 92300)]
)
def test_frontend_declines_chained_moe_on_affected_backend(shape, version):
    fe = SimpleNamespace(backend_version=lambda: version)
    with pytest.raises(UnsupportedGraphError):
        translate(_moe_graph(shape), fe)


@pytest.mark.parametrize(
    "shape,version,final_op,inputs,output",
    [
        ("single", 92400, "gate", (1, 2, 3, 4), 6),
        ("parallel", 92400, "mul", (8, 7), 9),
        ("direct", 92500, "down", (6, 2, 3, 4, 5), 10),
        ("transitive", 92500, "down", (9, 2, 3, 4, 5), 10),
        ("direct", None, "down", (6, 2, 3, 4, 5), 10),
        ("direct", "mock", "down", (6, 2, 3, 4, 5), 10),
    ],
)
def test_frontend_translates_moe_outside_guard(
    shape, version, final_op, inputs, output
):
    graph = translate(_moe_graph(shape), _moe_frontend(version))
    actual_inputs, tensor = graph.ops[final_op]
    assert actual_inputs == inputs
    assert (tensor.uid, tensor.is_virtual) == (output, False)


@pytest.mark.parametrize("count", [-1, 4, 1.5])
def test_frontend_declines_layernorm_axes_outside_rank(frontend, count):
    graph = json.loads((GRAPHS / "sample_layernorm.json").read_text())
    source, scale, bias = graph["tensors"][:3]
    for affine in (scale, bias):
        affine.update(dims=source["dims"], strides=source["strides"])
    graph["nodes"][0]["normalized_dim_count"] = count
    with pytest.raises(UnsupportedGraphError, match="normalized_dim_count"):
        translate(graph, frontend)


@pytest.mark.parametrize("phase, member", [(1, "INFERENCE"), (2, "TRAINING")])
def test_frontend_preserves_numeric_norm_phase_and_inferred_axes(
    frontend, phase, member
):
    graph = json.loads((GRAPHS / "sample_layernorm.json").read_text())
    node = graph["nodes"][0]
    node.update(normalized_dim_count=0, forward_phase=phase)
    for affine in graph["tensors"][1:3]:
        affine.update(dims=[1, 1, 4], strides=[4, 4, 1])
    if phase == 1:
        node["outputs"] = {"y_tensor_uid": 5}
        graph["tensors"] = graph["tensors"][:5]
    (op,) = translate(graph, frontend).nodes
    assert op.params["norm_forward_phase"] == frontend.norm_forward_phase[member]


@given(deterministic=st.booleans())
def test_frontend_preserves_sdpa_backward_determinism(deterministic):
    pytest.importorskip("torch")
    fe = pytest.importorskip("cudnn")
    graph = json.loads((GRAPHS / "sample_sdpa_backward.json").read_text())
    graph["nodes"][0]["is_deterministic_algorithm"] = deterministic
    (op,) = translate(graph, fe).nodes
    assert op.params["use_deterministic_algorithm"] is deterministic


def test_frontend_declines_bfloat16_sdpa_sink(frontend):
    graph = json.loads((GRAPHS / "sample_sdpa.json").read_text())
    graph["nodes"][0]["inputs"]["sink_token_tensor_uid"] = 99
    graph["tensors"].append(
        {
            "uid": 99,
            "dims": [1, graph["tensors"][0]["dims"][1], 1, 1],
            "data_type": "bfloat16",
        }
    )
    with pytest.raises(UnsupportedGraphError):
        translate(graph, frontend)


def _layernorm_backward_graph(epsilon=True):
    shapes = {
        1: [2, 3, 4],
        2: [2, 3, 4],
        3: [1, 1, 4],
        4: [2, 3, 1],
        5: [2, 3, 1],
        6: [1, 1, 1],
        7: [2, 3, 4],
        8: [1, 1, 4],
        9: [1, 1, 4],
    }
    inputs = {
        "dy_tensor_uid": 1,
        "x_tensor_uid": 2,
        "scale_tensor_uid": 3,
        "mean_tensor_uid": 4,
        "inv_variance_tensor_uid": 5,
    }
    if epsilon:
        inputs["epsilon_tensor_uid"] = 6
    return {
        "io_data_type": "float",
        "compute_data_type": "float",
        "tensors": [
            {"uid": uid, "dims": shape, "data_type": "float"}
            for uid, shape in shapes.items()
            if epsilon or uid != 6
        ],
        "nodes": [
            {
                "type": "LayernormBackwardAttributes",
                "normalized_dim_count": 1,
                "inputs": inputs,
                "outputs": {
                    "dx_tensor_uid": 7,
                    "dscale_tensor_uid": 8,
                    "dbias_tensor_uid": 9,
                },
            }
        ],
    }


@pytest.mark.parametrize("epsilon", [False, True])
def test_frontend_layernorm_backward_uses_saved_statistics(frontend, epsilon):
    graph = _layernorm_backward_graph(epsilon)
    (op,) = translate(graph, frontend).nodes
    assert {tensor.uid for tensor in op.inputs.values()} == {1, 2, 3, 4, 5}
    assert {tensor.uid for tensor in op.outputs.values()} == {7, 8, 9}


@pytest.mark.parametrize("missing", ["mean_tensor_uid", "inv_variance_tensor_uid"])
def test_frontend_layernorm_backward_declines_missing_statistics(frontend, missing):
    graph = _layernorm_backward_graph()
    graph["nodes"][0]["inputs"].pop(missing)
    with pytest.raises(UnsupportedGraphError):
        translate(graph, frontend)


@given(
    sink_dtype=st.sampled_from(("float", "half", "bfloat16")),
    grad_dtype=st.sampled_from((None, "float", "half", "bfloat16")),
)
def test_frontend_backward_sink_ports_and_dtypes(sink_dtype, grad_dtype):
    pytest.importorskip("torch")
    fe = pytest.importorskip("cudnn")
    graph = json.loads((GRAPHS / "sample_sdpa_backward.json").read_text())
    node = graph["nodes"][0]
    dims = [1, graph["tensors"][0]["dims"][1], 1, 1]
    node["inputs"]["sink_token_tensor_uid"] = 99
    graph["tensors"].append({"uid": 99, "dims": dims, "data_type": sink_dtype})
    if grad_dtype is not None:
        node["outputs"]["dsink_token_tensor_uid"] = 100
        graph["tensors"].append({"uid": 100, "dims": dims, "data_type": grad_dtype})
    if sink_dtype != "float":
        with pytest.raises(UnsupportedGraphError, match=r"\bsink_token\b.*FLOAT"):
            translate(graph, fe)
    elif grad_dtype not in (None, "float"):
        with pytest.raises(UnsupportedGraphError, match=r"\bdSink_token\b.*FLOAT"):
            translate(graph, fe)
    else:
        (op,) = translate(graph, fe).nodes
        (sink,) = (t for t in op.inputs.values() if t.uid == 99)
        assert (sink.dim, sink.data_type) == (dims, fe.data_type.FLOAT)
        grads = [t for t in op.outputs.values() if t.uid == 100]
        assert [(t.dim, t.data_type) for t in grads] == (
            [] if grad_dtype is None else [(dims, fe.data_type.FLOAT)]
        )


def test_frontend_layernorm_backward_declines_recomputed_statistics(frontend):
    graph = _layernorm_backward_graph()
    graph["nodes"][0]["inputs"].pop("mean_tensor_uid")
    graph["nodes"][0]["inputs"].pop("inv_variance_tensor_uid")
    with pytest.raises(UnsupportedGraphError):
        translate(graph, frontend)


def test_frontend_layernorm_backward_declines_mismatched_geometry(frontend):
    graph = _layernorm_backward_graph()
    graph["tensors"][2]["dims"] = [1, 4, 1]
    with pytest.raises(UnsupportedGraphError):
        translate(graph, frontend)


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
    monkeypatch.setattr(cudnn_executor, "translate", lambda *args, **kwargs: _Plans())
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
    executor.tune(lambda: [{1: "a"}, {1: "b"}], rotated_bytes=8)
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
    executor.tune(lambda: [{1: object()}], validate=validate)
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
        executor.tune(lambda: [{1: object()}])
    assert executor.selection is None


def test_cudnn_records_one_launch_of_the_timed_plan(executor, monkeypatch):
    calls = []
    pack = {1: object()}
    cuda = executor._torch.cuda
    monkeypatch.setattr(cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(cuda, "synchronize", lambda: calls.append("sync"))
    monkeypatch.setattr(pytorch_dispatch, "preload_torch", lambda: None)

    class Buffers(nullcontext):
        def __init__(self, infos, device):
            super().__init__(self)

        def allocate_all(self):
            pass

        def load_input_data(self, inputs):
            pass

        def zero_outputs(self):
            calls.append("zero")

        def get_tensors(self):
            return pack

    def measure(enqueue, policy, **kwargs):
        enqueue()
        return Measurement(
            kernel_ms=[0.5],
            host_ms=[0.01],
            mode="staged",
            timer="torch",
            cache_mode="warm",
            warmup_iters=0,
            first_call_ms=1.0,
        )

    def profile(launch):
        calls.append("start")
        launch()
        calls.append("stop")
        return [{"cat": "kernel", "name": "cudnn-gemm"}]

    monkeypatch.setattr(pytorch_buffer_manager, "PyTorchCudaBufferManager", Buffers)
    monkeypatch.setattr(executor, "_run_measure", measure)
    monkeypatch.setattr(
        executor, "_enqueue", lambda tensors, ws: calls.append((tensors, ws))
    )
    monkeypatch.setattr(pytorch_dispatch, "profile_launch", profile)
    executor.build()
    ctx = suite_runner._GraphContext(
        Path("g.json"),
        {},
        "g",
        [],
        SuiteConfig(metrics=MetricsConfig(basic=False)),
        None,
        {},
    )

    row = suite_runner._run_executor_row(
        ctx, "cudnn", "cudnn", "test", lambda: executor
    )

    assert row.status == "success", row.error_message
    assert row.ootb.gpu_kernel_stats.median_ms == 0.5
    assert calls == ["zero", (pack, 16), "sync", "start", (pack, 16), "sync", "stop"]
    assert row.ootb.dispatch == {
        "sdpa_backend": None,
        "fa_library": None,
        "kernels": ["cudnn-gemm"],
    }

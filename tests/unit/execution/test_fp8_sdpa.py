import math

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from dnn_benchmarking.common.exceptions import UnsupportedGraphError
from dnn_benchmarking.execution.buffer_manager import generate_input_data
from dnn_benchmarking.execution.cudnn_graph import translate
from dnn_benchmarking.execution.sdpa_dropout import synthesize_rng_dumps
from dnn_benchmarking.graph.loader import GraphLoader
from dnn_benchmarking.graph.tensor_info import TensorInfo, VarlenLayout
from dnn_benchmarking.validation.providers.pytorch_provider import (
    PyTorchReferenceProvider,
)

torch = pytest.importorskip("torch")

from dnn_benchmarking.execution.cudnn_buffer_manager import CudnnPackedBufferManager
from dnn_benchmarking.execution.pytorch_ops import execute_graph, use_philox_dumps


def _graph(dtype="fp8_e4m3", mixed=False, paged=False, out="bfloat16"):
    q_shape = (2, 2, 2, 16) if paged else (1, 2, 2, 16)
    kv_shape = (3, 1, 2, 16) if paged else (1, 1, 3, 16)
    node = {
        "type": "SdpaAttributes",
        "attributes": {"attn_scale_value": 0.25},
        "inputs": {},
        "outputs": {},
    }
    graph = {
        "io_data_type": "bfloat16",
        "intermediate_data_type": "float",
        "compute_data_type": "float",
        "tensors": [],
        "nodes": [node],
    }

    def port(name, shape=(1, 1, 1, 1), dtype="float", output=False):
        uid = len(graph["tensors"]) + 1
        graph["tensors"].append(
            dict(
                uid=uid,
                name=name,
                dims=list(shape),
                data_type=dtype,
                virtual=False,
                strides=[math.prod(shape[i + 1 :]) for i in range(len(shape))],
            )
        )
        node["outputs" if output else "inputs"][f"{name}_tensor_uid"] = uid

    port("q", q_shape, "bfloat16" if mixed else dtype)
    port("k", kv_shape, dtype)
    port("v", kv_shape, dtype)
    port("o", q_shape, out, output=True)
    port("stats", (*q_shape[:-1], 1), output=True)
    if not mixed:
        for name in ("descale_q", "scale_s", "descale_s", "scale_o"):
            port(name)
        for name in ("amax_s", "amax_o"):
            port(name, output=True)
    for name in ("descale_k", "descale_v"):
        port(name)
    if paged:
        for name in ("page_table_k", "page_table_v"):
            port(name, (2, 1, 2, 1), "int32")
        for name in ("seq_len_q", "seq_len_kv"):
            port(name, (2, 1, 1, 1), "int32")
        node["attributes"].update(padding_mask=True, max_seq_len_kv=4)
    return graph, node, port


def _values(graph, node, **scales):
    inputs = node["inputs"]
    values = {}
    for spec in graph["tensors"]:
        uid, name, shape = spec["uid"], spec["name"], spec["dims"]
        if name in ("q", "k", "v"):
            dtype = {
                "bfloat16": torch.bfloat16,
                "fp8_e4m3": torch.float8_e4m3fn,
                "fp8_e5m2": torch.float8_e5m2,
            }[spec["data_type"]]
            values[uid] = (
                (torch.arange(math.prod(shape)).reshape(shape) % 9 - 4) / 8
            ).to(dtype)
        elif name in scales:
            values[uid] = torch.full(shape, scales[name])
        elif (
            name.startswith("scale_") or name.startswith("descale_")
        ) and f"{name}_tensor_uid" in inputs:
            values[uid] = torch.ones(shape)
    return values


def _score_reference(q, k, *, keep=None, sink=None, bias=None):
    scores = q @ k.transpose(-2, -1) * 0.25
    if bias is not None:
        scores = scores + bias
    if keep is not None:
        scores = scores.masked_fill(~keep, -torch.inf)
    if sink is not None:
        scores = torch.cat((scores, sink.expand(*scores.shape[:-1], 1)), dim=-1)
    probs = torch.softmax(scores, dim=-1).nan_to_num()[..., : k.shape[-2]]
    return probs, torch.logsumexp(scores, dim=-1, keepdim=True)


@pytest.mark.parametrize("dtype", ["fp8_e4m3", "fp8_e5m2"])
def test_full_fp8_preserves_band_sink_bias_and_output_scales(dtype):
    graph, node, port = _graph(dtype=dtype, out=dtype)
    node["attributes"].update(
        left_bound=2, right_bound=0, diagonal_alignment="BOTTOM_RIGHT"
    )
    port("sink_token", (1, 2, 1, 1))
    port("attn_mask", (1, 1, 2, 3))
    values = _values(
        graph,
        node,
        descale_q=2.0,
        descale_k=0.5,
        descale_v=3.0,
        scale_s=7.0,
        descale_s=0.25,
        scale_o=2.0,
    )
    q, k, v = (values[i] for i in (1, 2, 3))
    bias = torch.tensor([[[[0.0, 0.125, 0.25], [-0.125, 0.0, 0.125]]]])
    sink = torch.tensor([[[[0.25]], [[-0.25]]]])
    values[node["inputs"]["attn_mask_tensor_uid"]] = bias
    values[node["inputs"]["sink_token_tensor_uid"]] = sink
    probs, stats = _score_reference(
        q.float() * 2,
        k.float() * 0.5,
        keep=torch.tensor([[True, True, False], [False, True, True]]),
        sink=sink,
        bias=bias,
    )
    result = ((probs * 7).to(q.dtype).float() * 0.25) @ (v.float() * 3)
    execute_graph(graph, values)
    output = {
        name.removesuffix("_tensor_uid"): values[uid]
        for name, uid in node["outputs"].items()
    }
    torch.testing.assert_close(output["stats"], stats)
    torch.testing.assert_close(output["amax_s"].reshape(()), probs.amax())
    torch.testing.assert_close(output["amax_o"].reshape(()), result.abs().amax())
    assert output["o"].dtype == q.dtype
    torch.testing.assert_close(
        output["o"].float(), (result * 2).to(q.dtype).float(), atol=0, rtol=0
    )


def test_mixed_paged_fp8_gathers_k_and_v_from_independent_tables():
    graph, node, _ = _graph(mixed=True, paged=True)
    values = _values(graph, node, descale_k=1.75, descale_v=2.5)
    q, k, v = (values[i].float() for i in (1, 2, 3))
    ids_k, ids_v = [[2, 0], [1, 2]], [[0, 1], [2, 0]]
    for name, data in dict(
        page_table_k=ids_k, page_table_v=ids_v, seq_len_q=[2, 1], seq_len_kv=[3, 1]
    ).items():
        values[node["inputs"][f"{name}_tensor_uid"]] = torch.tensor(
            data, dtype=torch.int32
        ).reshape(2, 1, -1, 1)
    expected = torch.zeros_like(q)
    expected_stats = torch.full((*q.shape[:-1], 1), -torch.inf)
    for b, (lq, lkv) in enumerate(((2, 3), (1, 1))):
        k_live = k[ids_k[b]].reshape(1, 4, 16)[..., :lkv, :] * 1.75
        v_live = v[ids_v[b]].reshape(1, 4, 16)[..., :lkv, :] * 2.5
        probs, stats = _score_reference(q[b, :, :lq], k_live)
        expected[b, :, :lq] = probs @ v_live
        expected_stats[b, :, :lq] = stats
    execute_graph(graph, values)
    torch.testing.assert_close(
        values[4].float(), expected.bfloat16().float(), atol=0, rtol=0
    )
    torch.testing.assert_close(values[5], expected_stats)


def test_ragged_fp8_excludes_padding_from_output_stats_and_amaxes():
    graph, node, port = _graph()
    node["attributes"].update(padding_mask=True)
    port("cu_seq_len_q", (2, 1, 1, 1), "int32")
    port("cu_seq_len_kv", (2, 1, 1, 1), "int32")
    values = _values(graph, node, scale_s=8.0, descale_s=0.125)
    for side, length, payloads in (("q", 1, (1, 4, 5)), ("kv", 2, (2, 3))):
        uid = node["inputs"][f"cu_seq_len_{side}_tensor_uid"]
        values[uid] = torch.tensor([0, length], dtype=torch.int32).reshape(2, 1, 1, 1)
        for payload in payloads:
            graph["tensors"][payload - 1].update(ragged_offset_tensor_uid=uid)
    q, k, v = (values[i].float() for i in (1, 2, 3))
    p, stats = _score_reference(q[..., :1, :], k[..., :2, :])
    expected = ((p * 8).to(values[1].dtype).float() * 0.125) @ v[..., :2, :]
    execute_graph(graph, values)
    torch.testing.assert_close(
        values[4][..., :1, :].float(), expected.bfloat16().float()
    )
    assert not torch.any(values[4][..., 1:, :])
    torch.testing.assert_close(values[5][..., :1, :], stats)
    assert torch.isneginf(values[5][..., 1:, :]).all()
    torch.testing.assert_close(
        values[node["outputs"]["amax_s_tensor_uid"]].reshape(()), p.amax()
    )
    torch.testing.assert_close(
        values[node["outputs"]["amax_o_tensor_uid"]].reshape(()), expected.abs().amax()
    )


@settings(max_examples=25, deadline=None, derandomize=True)
@given(
    q_exponent=st.integers(-3, 3),
    v_exponent=st.integers(-3, 3),
    p_exponent=st.integers(0, 5),
    mixed=st.booleans(),
)
def test_reciprocal_fp8_scales_preserve_attention(
    q_exponent, v_exponent, p_exponent, mixed
):
    graph, node, _ = _graph(mixed=mixed)
    baseline = _values(graph, node, scale_s=32.0, descale_s=1.0 / 32)
    actual = baseline.copy()
    scales = {"descale_k": 2.0**-q_exponent, "descale_v": 2.0**-v_exponent}
    actual[2] = (actual[2].float() * 2.0**q_exponent).to(actual[2].dtype)
    actual[3] = (actual[3].float() * 2.0**v_exponent).to(actual[3].dtype)
    if not mixed:
        scales.update(scale_s=2.0**p_exponent, descale_s=2.0**-p_exponent)
    for port, value in scales.items():
        actual[node["inputs"][f"{port}_tensor_uid"]] = torch.full((1, 1, 1, 1), value)
    execute_graph(graph, baseline)
    execute_graph(graph, actual)
    for uid in node["outputs"].values():
        torch.testing.assert_close(actual[uid], baseline[uid], atol=0, rtol=0)
    if not mixed:
        amax_s = actual[node["outputs"]["amax_s_tensor_uid"]].item()
        amax_o = actual[node["outputs"]["amax_o_tensor_uid"]].item()
        assert 1 / 3 <= amax_s <= 1
        assert 0 <= amax_o <= 1.125 * baseline[3].float().abs().amax().item()


@pytest.mark.parametrize("philox", [False, True], ids=["explicit", "philox"])
def test_fp8_dropout_amax_is_before_probability_scaling(philox):
    graph, node, port = _graph()
    dumps = {}
    if philox:
        node["attributes"]["dropout_probability"] = 0.5
        port("seed", dtype="int32")
        port("offset", dtype="int32")
        replay = synthesize_rng_dumps(graph)
        graph, (dump,) = replay.graph, replay.outputs
    else:
        port("dropout_mask", (1, 1, 2, 3))
        port("dropout_scale")
    values = _values(graph, node, scale_s=4.0, descale_s=0.25, dropout_scale=2.0)
    q, k = (values[i].float() for i in (1, 2))
    mask = torch.tensor([[[[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]]])
    if philox:
        dumps[dump.uid] = mask.expand(1, 2, 2, 3)
    else:
        values[node["inputs"]["dropout_mask_tensor_uid"]] = mask
    p, stats = _score_reference(q, k)
    dropped = p * mask * 2
    with use_philox_dumps(dumps):
        execute_graph(graph, values)
    torch.testing.assert_close(
        values[node["outputs"]["amax_s_tensor_uid"]].reshape(()), dropped.amax()
    )
    torch.testing.assert_close(values[5], stats)


@pytest.mark.parametrize("dtype", ["fp8_e4m3", "fp8_e5m2"])
def test_generated_fp8_operands_and_scales_are_finite(dtype):
    graph, node, _ = _graph(dtype=dtype, out=dtype)
    infos = GraphLoader().extract_tensor_info(graph)
    numpy_values = generate_input_data(infos, seed=5, graph_json=graph)
    values = {
        info.uid: torch.as_tensor(numpy_values[info.uid]).to(info.dtype.torch_dtype())
        for info in infos
        if info.uid in numpy_values
    }
    assert all(np.isfinite(numpy_values[uid]).all() for uid in (1, 2, 3))
    s, ds = (
        values[node["inputs"][f"{key}_tensor_uid"]].item()
        for key in ("scale_s", "descale_s")
    )
    assert s > 1 and s * ds == 1
    execute_graph(graph, values)
    for uid in node["outputs"].values():
        assert torch.isfinite(values[uid].float()).all()
    reference = PyTorchReferenceProvider().compute_reference(graph, numpy_values)
    for uid in node["outputs"].values():
        np.testing.assert_array_equal(reference[uid].data, values[uid].float().numpy())


def test_cudnn_buffer_keeps_fp8_batches_at_physical_offsets():
    layout = VarlenLayout((2, 1), (0, 7), 11)
    x, y = (
        TensorInfo(
            uid,
            str(uid),
            [2, 1, 3, 2],
            [6, 2, 2, 1],
            "fp8_e4m3",
            is_virtual=False,
            is_output=uid == 2,
            ragged_offset_tensor_uid=3,
            varlen=layout,
        )
        for uid in (1, 2)
    )
    data = np.arange(12, dtype=np.float32).reshape(x.dims)
    with CudnnPackedBufferManager([x, y], "cpu") as buffers:
        buffers.allocate_all()
        buffers.load_input_data({x.uid: data})
        packed = {
            uid: tensor.as_strided((layout.end,), (1,))
            for uid, tensor in buffers.get_tensors().items()
        }
        torch.testing.assert_close(packed[x.uid][0:4].float(), torch.arange(4.0))
        torch.testing.assert_close(packed[x.uid][7:9].float(), torch.tensor([6.0, 7.0]))
        buffers.zero_outputs()
        packed[y.uid][7:9] = torch.tensor([3.0, 4.0]).to(packed[y.uid].dtype)
        expected = np.zeros(y.dims, dtype=np.float32)
        expected[1, 0, 0] = [3.0, 4.0]
        np.testing.assert_array_equal(buffers.get_output_data(y.uid), expected)


def test_cudnn_full_fp8_preserves_scales_amaxes_and_ragged_layout():
    fe = pytest.importorskip("cudnn")
    graph, node, port = _graph(out="fp8_e4m3")
    node["attributes"].update(left_bound=2, right_bound=0, padding_mask=True)
    port("cu_seq_len_q", (2, 1, 1, 1), "int32")
    port("cu_seq_len_kv", (2, 1, 1, 1), "int32")
    port("sink_token", (1, 2, 1, 1))
    q_offsets, kv_offsets = (
        node["inputs"][f"cu_seq_len_{side}_tensor_uid"] for side in ("q", "kv")
    )
    for spec in graph["tensors"][:5]:
        spec.update(
            ragged_offset_tensor_uid=(
                q_offsets if spec["uid"] in (1, 4, 5) else kv_offsets
            ),
            ragged_offset_multiplier=16,
        )
    ir = translate(graph, fe)
    (op,) = ir.nodes
    assert op.node_type.name == "SDPA_FP8"
    assert (op.params["left_bound"], op.params["right_bound"]) == (2, 0)
    for port, uid in node["inputs"].items():
        assert op.inputs[port.removesuffix("_tensor_uid")].uid == uid
    for port, name in (
        ("o", "O"),
        ("stats", "Stats"),
        ("amax_s", "Amax_S"),
        ("amax_o", "Amax_O"),
    ):
        assert op.outputs[name].uid == node["outputs"][f"{port}_tensor_uid"]
        assert not op.outputs[name].is_virtual
    assert op.outputs["O"].ragged_offset.uid == q_offsets
    assert op.inputs["k"].ragged_offset_multiplier == 16


@pytest.mark.parametrize("paged", [False, True])
def test_cudnn_scaled_mixed_kv_feeds_descale_results_to_half_sdpa(paged):
    fe = pytest.importorskip("cudnn")
    graph, node, _ = _graph(mixed=True, paged=paged)
    k_descale, v_descale, op = translate(graph, fe).nodes
    assert op.node_type.name == "SDPA"
    for port, descale in (("k", k_descale), ("v", v_descale)):
        assert descale.params["mode"] == "mul"
        assert {t.uid for t in descale.inputs.values()} == {
            node["inputs"][f"{port}_tensor_uid"],
            node["inputs"][f"descale_{port}_tensor_uid"],
        }
        assert op.inputs[port] is descale.outputs["OUT_0"]
        assert op.inputs[port].data_type == fe.data_type.BFLOAT16
    if paged:
        assert (
            op.inputs["paged_attention_k_table"].uid
            == node["inputs"]["page_table_k_tensor_uid"]
        )
        assert op.inputs["seq_len_kv"].uid == node["inputs"]["seq_len_kv_tensor_uid"]


def test_cudnn_binds_only_declared_amaxes_with_optional_scales_absent():
    fe = pytest.importorskip("cudnn")
    graph, node, _ = _graph()
    removed = {
        node["inputs"].pop(f"{port}_tensor_uid")
        for port in ("scale_s", "descale_s", "scale_o")
    }
    removed.add(node["outputs"].pop("amax_s_tensor_uid"))
    graph["tensors"] = [t for t in graph["tensors"] if t["uid"] not in removed]
    defaults = {}
    ir = translate(graph, fe, fp8_defaults=defaults)
    ir.validate()
    (op,) = ir.nodes
    assert op.outputs["Amax_S"].is_virtual
    assert not op.outputs["Amax_O"].is_virtual
    assert defaults == {
        op.inputs["scale_s"].uid: 256.0,
        op.inputs["descale_s"].uid: 1.0 / 256.0,
        op.inputs["scale_o"].uid: 1.0,
    }
    assert all(
        not op.inputs[name].is_pass_by_value
        for name in ("scale_s", "descale_s", "scale_o")
    )


def test_fp8_backward_does_not_silently_run_a_nonquantized_graph():
    graph, node, port = _graph()
    node["type"] = "SdpaBackwardAttributes"
    for key in ("o", "stats"):
        node["inputs"][f"{key}_tensor_uid"] = node["outputs"].pop(f"{key}_tensor_uid")
    port("do", (1, 2, 2, 16), "bfloat16")
    for name in ("dq", "dk", "dv"):
        port(name, (1, 2, 2, 16), "bfloat16", output=True)
    with pytest.raises(UnsupportedGraphError):
        execute_graph(graph, _values(graph, node))

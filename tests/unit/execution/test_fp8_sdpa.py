import math

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from dnn_benchmarking.common.exceptions import UnsupportedGraphError
from dnn_benchmarking.execution.buffer_manager import generate_input_data
from dnn_benchmarking.execution.cudnn_graph import translate
from dnn_benchmarking.graph.loader import GraphLoader
from dnn_benchmarking.graph.tensor_info import TensorInfo, VarlenLayout
from dnn_benchmarking.validation.providers.pytorch_provider import (
    PyTorchReferenceProvider,
)

torch = pytest.importorskip("torch")

from dnn_benchmarking.execution.cudnn_buffer_manager import CudnnPackedBufferManager
from dnn_benchmarking.execution.pytorch_ops import execute_graph


def _graph(
    dtype="fp8_e4m3",
    mixed=False,
    paged=False,
    out="bfloat16",
    *,
    q_shape=None,
    kv_shape=None,
):
    q_shape = q_shape or ((2, 2, 2, 16) if paged else (1, 2, 2, 16))
    kv_shape = kv_shape or ((3, 1, 2, 16) if paged else (1, 1, 3, 16))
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


@pytest.mark.parametrize("dtype", ["fp8_e4m3", "fp8_e5m2"])
def test_full_fp8_preserves_band_sink_bias_and_output_scales(dtype):
    graph, node, port = _graph(dtype=dtype, out=dtype)
    node["attributes"].update(
        left_bound=2, right_bound=0, diagonal_alignment="BOTTOM_RIGHT"
    )
    port("sink_token", (1, 2, 1, 1))
    port("attn_mask", (1, 1, 2, 3))
    values = _values(graph, node, scale_s=8.0, descale_s=0.25, scale_o=2.0)
    q = values[1]
    values[1] = torch.zeros(q.shape).to(q.dtype)
    values[3] = (
        torch.tensor([1.0, 3.0, 5.0])
        .reshape(1, 1, 3, 1)
        .expand_as(values[3])
        .to(q.dtype)
    )
    bias = torch.tensor(
        [[0.0, -math.log(2), math.log(8)], [math.log(8), 0.0, -math.log(2)]]
    )
    sink = torch.tensor([-math.log(2), math.log(2)]).reshape(1, 2, 1, 1)
    values[node["inputs"]["attn_mask_tensor_uid"]] = bias.reshape(1, 1, 2, 3)
    values[node["inputs"]["sink_token_tensor_uid"]] = sink
    execute_graph(graph, values)
    output = {
        name.removesuffix("_tensor_uid"): values[uid]
        for name, uid in node["outputs"].items()
    }
    expected_stats = torch.tensor([math.log(2), math.log(3.5)]).reshape(1, 2, 1, 1)
    torch.testing.assert_close(
        output["stats"], expected_stats.expand_as(output["stats"])
    )
    assert output["amax_s"].item() == 1.0
    assert output["amax_o"].item() == 5.5
    assert output["o"].dtype == q.dtype
    expected = torch.tensor([[5.0, 11.0], [20 / 7, 44 / 7]]).reshape(1, 2, 2, 1)
    torch.testing.assert_close(
        output["o"].float(), expected.expand_as(q).to(q.dtype).float(), atol=0, rtol=0
    )


@pytest.mark.parametrize(("keys", "scale_s"), [(3, 1.0), (262144, 256.0)])
def test_equal_logits_keep_unit_output_and_amaxes(keys, scale_s):
    graph, node, port = _graph(
        out="float", q_shape=(1, 1, 1, 1), kv_shape=(1, 1, keys, 1)
    )
    node["attributes"]["dropout_probability"] = 0.0
    port("seed", dtype="int32")
    port("offset", dtype="int32")
    values = _values(graph, node, scale_s=scale_s, descale_s=1.0 / scale_s)
    values[1] = torch.zeros(values[1].shape).to(values[1].dtype)
    values[3] = torch.ones(values[3].shape).to(values[3].dtype)
    execute_graph(graph, values)
    assert values[4].item() == 1.0
    assert values[5].item() == pytest.approx(math.log(keys))
    for name in ("amax_s", "amax_o"):
        assert values[node["outputs"][f"{name}_tensor_uid"]].item() == 1.0


def test_fp8_numerator_rounds_but_denominator_does_not():
    graph, node, port = _graph(out="float", q_shape=(1, 1, 1, 1), kv_shape=(1, 1, 2, 1))
    port("attn_mask", (1, 1, 1, 2))
    values = _values(graph, node)
    values[1] = torch.zeros(values[1].shape).to(values[1].dtype)
    values[3] = torch.tensor([0.0, 1.0]).reshape(1, 1, 2, 1).to(values[3].dtype)
    values[node["inputs"]["attn_mask_tensor_uid"]] = torch.tensor(
        [[[[0.0, math.log(0.7)]]]]
    )
    execute_graph(graph, values)
    assert values[4].item() == pytest.approx(0.6875 / 1.7)
    assert values[5].item() == pytest.approx(math.log(1.7))


@pytest.mark.parametrize("masked", [False, True])
def test_fp8_sink_contributes_only_to_normalizer(masked):
    graph, node, port = _graph(out="float", q_shape=(1, 1, 1, 1), kv_shape=(1, 1, 1, 1))
    port("sink_token")
    port("attn_mask")
    values = _values(graph, node)
    values[1] = torch.zeros(values[1].shape).to(values[1].dtype)
    values[3] = torch.ones(values[3].shape).to(values[3].dtype)
    values[node["inputs"]["sink_token_tensor_uid"]] = torch.full(
        (1, 1, 1, 1), math.log(2)
    )
    values[node["inputs"]["attn_mask_tensor_uid"]] = torch.full(
        (1, 1, 1, 1), -torch.inf if masked else 0.0
    )
    execute_graph(graph, values)
    assert values[4].item() == pytest.approx(0.0 if masked else 1.0 / 3)
    assert values[5].item() == pytest.approx(math.log(2 if masked else 3))
    assert values[node["outputs"]["amax_s_tensor_uid"]].item() == pytest.approx(
        0.0 if masked else 0.5
    )


@pytest.mark.parametrize("port", ["descale_q", "descale_k", "descale_v"])
def test_fp8_grouped_attention_applies_descales_by_batch_and_head(port):
    graph, node, _ = _graph(out="float", q_shape=(2, 4, 1, 1), kv_shape=(2, 2, 2, 1))
    node["attributes"]["attn_scale_value"] = math.log(2)
    uid = node["inputs"][f"{port}_tensor_uid"]
    graph["tensors"][uid - 1].update(dims=[2, 2, 1, 1], strides=[2, 1, 1, 1])
    values = _values(graph, node)
    values[1] = torch.ones(values[1].shape).to(values[1].dtype)
    key_pattern = torch.tensor([0.0, 1.0]).reshape(1, 1, 2, 1)
    values[2] = key_pattern.expand_as(values[2]).to(values[2].dtype)
    factors = (1, 4, 2, 8)
    values[uid] = torch.tensor(factors, dtype=torch.float32).reshape(2, 2, 1, 1)
    if port == "descale_v":
        values[3] = torch.ones(values[3].shape).to(values[3].dtype)
        expected = factors
    else:
        values[3] = key_pattern.expand_as(values[3]).to(values[3].dtype)
        expected = tuple((2**n) / (1 + 2**n) for n in factors)
    execute_graph(graph, values)
    expected = (
        torch.tensor(expected, dtype=torch.float32)
        .reshape(2, 2)
        .repeat_interleave(2, dim=1)
    )
    torch.testing.assert_close(values[4].reshape(2, 4), expected)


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
        scores = q[b, :, :lq] @ k_live.transpose(-2, -1) * 0.25
        expected[b, :, :lq] = scores.softmax(dim=-1) @ v_live
        expected_stats[b, :, :lq] = scores.logsumexp(dim=-1, keepdim=True)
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
    values[1] = torch.zeros(values[1].shape).to(values[1].dtype)
    values[3] = (
        torch.tensor([1.0, 3.0, 8.0])
        .reshape(1, 1, 3, 1)
        .expand_as(values[3])
        .to(values[3].dtype)
    )
    execute_graph(graph, values)
    assert torch.all(values[4][..., :1, :] == 2)
    assert not torch.any(values[4][..., 1:, :])
    assert torch.allclose(values[5][..., :1, :], torch.tensor(math.log(2)))
    assert torch.isneginf(values[5][..., 1:, :]).all()
    assert values[node["outputs"]["amax_s_tensor_uid"]].item() == 1.0
    assert values[node["outputs"]["amax_o_tensor_uid"]].item() == 2.0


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
        assert amax_s == 1.0
        assert 0 <= amax_o <= 1.125 * baseline[3].float().abs().amax().item()


@pytest.mark.parametrize("runtime", ["pytorch", "reference", "cudnn"])
@pytest.mark.parametrize("form", ["explicit", "philox", "zero_with_dump"])
def test_fp8_scaling_declines_active_dropout(form, runtime):
    graph, node, port = _graph()
    if form == "explicit":
        port("dropout_mask", (1, 1, 2, 3))
        port("dropout_scale")
    else:
        node["attributes"]["dropout_probability"] = 0.5 if form == "philox" else 0.0
        port("seed", dtype="int32")
        port("offset", dtype="int32")
        port("rng_dump", (1, 2, 2, 3), output=True)
    values = _values(graph, node)
    if runtime == "cudnn":
        fe = pytest.importorskip("cudnn")
        with pytest.raises(UnsupportedGraphError, match="FP8 SDPA.*dropout"):
            translate(graph, fe)
    elif runtime == "reference":
        inputs = {uid: tensor.float().numpy() for uid, tensor in values.items()}
        with pytest.raises(UnsupportedGraphError, match="FP8 SDPA.*dropout"):
            PyTorchReferenceProvider().compute_reference(graph, inputs)
    else:
        with pytest.raises(UnsupportedGraphError, match="FP8 SDPA.*dropout"):
            execute_graph(graph, values)


def test_mixed_fp8_kv_descales_preserve_dense_dropout():
    graph, node, port = _graph(mixed=True)
    port("dropout_mask", (1, 1, 2, 3))
    port("dropout_scale")
    values = _values(graph, node, descale_v=2.0, dropout_scale=3.0)
    values[1] = torch.zeros_like(values[1])
    values[3] = (
        torch.tensor([1.0, 2.0, 4.0])
        .reshape(1, 1, 3, 1)
        .expand_as(values[3])
        .to(values[3].dtype)
    )
    values[node["inputs"]["dropout_mask_tensor_uid"]] = torch.tensor(
        [[[[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]]]
    )
    execute_graph(graph, values)
    expected = torch.tensor([4.0, 8.0], dtype=torch.bfloat16).reshape(1, 1, 2, 1)
    torch.testing.assert_close(values[4], expected.expand_as(values[4]), rtol=0, atol=0)
    torch.testing.assert_close(values[5], torch.full_like(values[5], math.log(3)))


@pytest.mark.parametrize("port", ["descale_k", "descale_v"])
def test_paged_fp8_declines_per_sequence_kv_descales(port):
    graph, node, _ = _graph(mixed=True, paged=True)
    values = _values(graph, node)
    uid = node["inputs"][f"{port}_tensor_uid"]
    graph["tensors"][uid - 1].update(dims=[2, 1, 1, 1], strides=[1, 1, 1, 1])
    values[uid] = torch.tensor([1.0, 4.0]).reshape(2, 1, 1, 1)
    for name, data in dict(
        page_table_k=[[0, 1], [1, 2]],
        page_table_v=[[0, 1], [1, 2]],
        seq_len_q=[2, 1],
        seq_len_kv=[3, 1],
    ).items():
        values[node["inputs"][f"{name}_tensor_uid"]] = torch.tensor(
            data, dtype=torch.int32
        ).reshape(2, 1, -1, 1)
    with pytest.raises(UnsupportedGraphError, match=port):
        execute_graph(graph, values)
    fe = pytest.importorskip("cudnn")
    with pytest.raises(UnsupportedGraphError, match=port):
        translate(graph, fe)


@pytest.mark.parametrize(
    "dtype", ["fp8_e4m3", "fp8_e5m2", "fp8_e4m3_fnuz", "fp8_e5m2_fnuz"]
)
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
    assert 1 < s <= torch.finfo(values[1].dtype).max and s * ds == 1
    execute_graph(graph, values)
    for uid in node["outputs"].values():
        assert torch.isfinite(values[uid].float()).all()
    reference = PyTorchReferenceProvider().compute_reference(graph, numpy_values)
    for uid in node["outputs"].values():
        np.testing.assert_array_equal(reference[uid].data, values[uid].float().numpy())


@pytest.mark.parametrize("heads", [1, 4])
def test_generated_fp8_descales_distinguish_operands_and_heads(heads):
    graph, node, _ = _graph(q_shape=(1, 2 * heads, 2, 16), kv_shape=(1, heads, 3, 16))
    uids = [node["inputs"][f"descale_{operand}_tensor_uid"] for operand in "qkv"]
    for uid in uids:
        graph["tensors"][uid - 1].update(
            dims=[1, heads, 1, 1], strides=[heads, 1, 1, 1]
        )
    infos = GraphLoader().extract_tensor_info(graph)
    data = generate_input_data(infos, seed=5, graph_json=graph)
    descales = np.stack([data[uid].reshape(heads) for uid in uids])
    assert np.all((descales >= 0.25) & (descales <= 4) & (descales != 1))
    assert np.all(np.frexp(descales)[0] == 0.5)
    assert all(np.unique(row).size == heads for row in descales)
    assert all(np.unique(column).size == len(uids) for column in descales.T)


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
        packed = buffers.get_tensors()
        x_storage = packed[x.uid].as_strided((11,), (1,))
        torch.testing.assert_close(x_storage[:4].float(), torch.arange(4.0))
        torch.testing.assert_close(x_storage[7:9].float(), torch.tensor([6.0, 7.0]))
        buffers.zero_outputs()
        y_storage = packed[y.uid].as_strided((11,), (1,))
        y_storage[7:9] = torch.tensor([3.0, 4.0]).to(y_storage.dtype)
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
        op.inputs["scale_s"].uid: 128.0,
        op.inputs["descale_s"].uid: 1.0 / 128.0,
        op.inputs["scale_o"].uid: 1.0,
    }
    assert all(
        not op.inputs[name].is_pass_by_value
        for name in ("scale_s", "descale_s", "scale_o")
    )


def test_cudnn_full_fp8_declines_non_scalar_descale():
    fe = pytest.importorskip("cudnn")
    graph, node, _ = _graph(q_shape=(1, 2, 2, 16), kv_shape=(1, 2, 3, 16))
    uid = node["inputs"]["descale_v_tensor_uid"]
    graph["tensors"][uid - 1].update(dims=[1, 2, 1, 1], strides=[2, 1, 1, 1])
    with pytest.raises(UnsupportedGraphError, match="descale_v"):
        translate(graph, fe)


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

# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""SDPA backward inputs: O and stats are the exact forward of Q, K and V,
and dO makes the gradients large enough to validate."""

import numpy as np
import pytest

from dnn_benchmarking.execution import sdpa_backward_inputs
from dnn_benchmarking.execution.buffer_manager import (
    BufferManager,
    InputSpec,
    _rounded,
    generate_input_data,
    make_input_spec,
)
from dnn_benchmarking.execution.correctness import OP_TOLERANCES, TOLERANCES
from dnn_benchmarking.graph.tensor_info import TensorInfo
from dnn_benchmarking.graph.varlen import resolve_varlen_layouts
from dnn_benchmarking.validation import compare


@pytest.fixture(autouse=True, params=["torch", "numpy"])
def implementation(request, monkeypatch) -> None:
    """Run every test with the PyTorch forward (on the host, as unit tests use
    no GPU) and with the NumPy fallback."""
    if request.param == "torch":
        torch = pytest.importorskip("torch")
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    else:
        monkeypatch.setattr(sdpa_backward_inputs, "_torch", lambda: None)


def _info(uid: int, dims, data_type: str) -> TensorInfo:
    strides = [int(np.prod(dims[i + 1 :])) for i in range(len(dims))]
    return TensorInfo(uid, f"t{uid}", list(dims), strides, data_type, is_virtual=False)


def _graph(parameters: dict, mask: bool = False) -> dict:
    inputs = {
        "q_tensor_uid": 1,
        "k_tensor_uid": 2,
        "v_tensor_uid": 3,
        "o_tensor_uid": 4,
        "do_tensor_uid": 5,
        "stats_tensor_uid": 6,
        "attn_mask_tensor_uid": 10 if mask else None,
    }
    return {
        "nodes": [
            {
                "type": "SdpaBackwardAttributes",
                "inputs": inputs,
                "outputs": {"dq_tensor_uid": 7, "dk_tensor_uid": 8, "dv_tensor_uid": 9},
                "parameters": parameters,
            }
        ]
    }


def _expected(data, scale, q_len, kv_len, keep, rep, mask=None):
    """Brute-force float64 forward: (O, stats) per query head."""
    q, k, v = (data[uid].astype(np.float64) for uid in (1, 2, 3))
    k, v = np.repeat(k, rep, axis=1), np.repeat(v, rep, axis=1)
    scores = q @ k.swapaxes(-1, -2) * scale
    if mask is not None:
        scores = scores + mask
    visible = np.array([[keep(i, j) for j in range(kv_len)] for i in range(q_len)])
    scores = np.where(visible, scores, -np.inf)
    stats = np.log(np.exp(scores).sum(-1, keepdims=True))
    return np.exp(scores - stats) @ v, stats


@pytest.mark.parametrize(
    "parameters, q_len, kv_len, keep",
    [
        ({"attn_scale_value": 0.3, "causal_mask": True}, 5, 5, lambda i, j: j <= i),
        (
            {"attn_scale_value": 0.3, "causal_mask_bottom_right": True},
            3,
            6,
            lambda i, j: j <= i + 3,
        ),
        (
            {"attn_scale_value": 0.3, "left_bound": 2, "right_bound": 0},
            6,
            6,
            lambda i, j: i - 1 <= j <= i,
        ),
        # hipDNN composes a deprecated causal flag with the stored alignment
        # and bounds (resolveDiagonalBand): the flag only sets right_bound 0.
        (
            {
                "attn_scale_value": 0.3,
                "causal_mask": True,
                "diagonal_alignment": "BOTTOM_RIGHT",
            },
            3,
            6,
            lambda i, j: j <= i + 3,
        ),
        (
            {"attn_scale_value": 0.3, "causal_mask": True, "left_bound": 2},
            6,
            6,
            lambda i, j: i - 1 <= j <= i,
        ),
        # An absent scale is 1.0 in hipDNN, not 1/sqrt(d).
        ({}, 4, 7, lambda i, j: True),
    ],
    ids=[
        "causal",
        "bottom-right",
        "window",
        "causal-bottom-right-alignment",
        "causal-left-bound",
        "default-scale",
    ],
)
def test_o_and_stats_are_the_forward_of_qkv(parameters, q_len, kv_len, keep) -> None:
    """GQA (4 query heads over 2 K/V heads), with each mask form."""
    infos = [
        _info(1, [2, 4, q_len, 8], "float"),
        _info(2, [2, 2, kv_len, 8], "float"),
        _info(3, [2, 2, kv_len, 8], "float"),
        _info(4, [2, 4, q_len, 8], "float"),
        _info(5, [2, 4, q_len, 8], "float"),
        _info(6, [2, 4, q_len, 1], "float"),
    ]

    data = generate_input_data(infos, seed=3, graph_json=_graph(parameters))

    scale = parameters.get("attn_scale_value", 1.0)
    o, stats = _expected(data, scale, q_len, kv_len, keep, rep=2)
    np.testing.assert_allclose(data[4], o, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(data[6], stats, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("has_keys", [True, False])
def test_backward_sink_inputs_match_forward_with_a_zero_value_sink(has_keys):
    graph = _graph({"causal_mask_bottom_right": True, "attn_scale_value": 0.5})
    graph["nodes"][0]["inputs"]["sink_token_tensor_uid"] = 10
    rng = np.random.default_rng(43)
    q = rng.normal(size=(2, 4, 5, 2)).astype(np.float32)
    k = rng.normal(size=(2, 2, 3 if has_keys else 0, 2)).astype(np.float32)
    v = rng.normal(size=(2, 1, k.shape[2], 3)).astype(np.float32)
    sink = np.array([-2.0, 1.0, 3.0, -0.5], dtype=np.float32).reshape(1, 4, 1, 1)
    o = np.zeros((2, 4, 5, 3), dtype=np.float32)
    do = rng.normal(size=o.shape).astype(np.float32)
    stats = np.zeros((2, 4, 5, 1), dtype=np.float32)
    data = dict(zip((1, 2, 3, 4, 5, 6, 10), (q, k, v, o, do, stats, sink)))
    infos = [_info(uid, tensor.shape, "float") for uid, tensor in data.items()]
    sdpa_backward_inputs.set_sdpa_backward_inputs(
        graph, infos, data, lambda values, _: values
    )

    scores = q.astype(np.float64) @ k.astype(np.float64).repeat(2, 1).swapaxes(-1, -2)
    keep = np.arange(k.shape[2]) <= np.arange(5)[:, None] + k.shape[2] - 5
    weights = np.exp(np.where(keep, scores * 0.5, -np.inf))
    denom = weights.sum(axis=-1, keepdims=True) + np.exp(sink.astype(np.float64))
    expected_o = (weights / denom) @ v.astype(np.float64)
    expected_stats = np.log(denom)
    np.testing.assert_allclose(data[4], expected_o, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(data[6], expected_stats, rtol=1e-5, atol=1e-6)

    torch = pytest.importorskip("torch")
    device = {uid: torch.tensor(values) for uid, values in data.items()}
    device[4].zero_()
    device[6].zero_()
    spec = make_input_spec(infos, 43, graph)
    sdpa_backward_inputs.set_sdpa_backward_device_inputs(graph, infos, spec, device.get)
    np.testing.assert_allclose(device[4].numpy(), expected_o, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(device[6].numpy(), expected_stats, rtol=1e-5, atol=1e-6)


def test_additive_mask_enters_the_forward() -> None:
    infos = [
        _info(1, [1, 2, 4, 8], "float"),
        _info(2, [1, 2, 6, 8], "float"),
        _info(3, [1, 2, 6, 8], "float"),
        _info(4, [1, 2, 4, 8], "float"),
        _info(5, [1, 2, 4, 8], "float"),
        _info(6, [1, 2, 4, 1], "float"),
        _info(10, [1, 1, 4, 6], "float"),
    ]

    data = generate_input_data(
        infos, seed=5, graph_json=_graph({"attn_scale_value": 0.5}, mask=True)
    )

    o, stats = _expected(data, 0.5, 4, 6, lambda i, j: True, rep=1, mask=data[10])
    np.testing.assert_allclose(data[4], o, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(data[6], stats, rtol=1e-5, atol=1e-6)


def test_a_row_with_no_visible_key_gets_zero_o_and_stats() -> None:
    """Bottom-right causal with Sq > Skv leaves the first Sq - Skv rows
    empty. O = 0 and stats = 0 there give P = exp(-inf - 0) = 0 in the
    backward; stats = -inf would give NaN gradients."""
    infos = [
        _info(1, [1, 2, 4, 8], "float"),
        _info(2, [1, 2, 2, 8], "float"),
        _info(3, [1, 2, 2, 8], "float"),
        _info(4, [1, 2, 4, 8], "float"),
        _info(5, [1, 2, 4, 8], "float"),
        _info(6, [1, 2, 4, 1], "float"),
    ]
    parameters = {"attn_scale_value": 0.5, "causal_mask_bottom_right": True}

    data = generate_input_data(infos, seed=7, graph_json=_graph(parameters))

    assert not data[4][:, :, :2].any() and not data[6][:, :, :2].any()
    with np.errstate(divide="ignore", invalid="ignore"):  # the empty rows
        o, stats = _expected(data, 0.5, 4, 2, lambda i, j: j <= i - 2, rep=1)
    np.testing.assert_allclose(data[4][:, :, 2:], o[:, :, 2:], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(data[6][:, :, 2:], stats[:, :, 2:], rtol=1e-5, atol=1e-6)


def test_alibi_enters_the_forward() -> None:
    """ALiBi adds slope * (key - query) per query head. With 3 heads, cuDNN's
    schedule gives 2^-4 and 2^-8 for the power-of-two part and 2^-2 for the
    extra head."""
    infos = [
        _info(1, [1, 3, 5, 8], "float"),
        _info(2, [1, 3, 5, 8], "float"),
        _info(3, [1, 3, 5, 8], "float"),
        _info(4, [1, 3, 5, 8], "float"),
        _info(5, [1, 3, 5, 8], "float"),
        _info(6, [1, 3, 5, 1], "float"),
    ]
    parameters = {"attn_scale_value": 0.5, "causal_mask": True, "alibi_mask": True}

    data = generate_input_data(infos, seed=2, graph_json=_graph(parameters))

    slopes = np.array([2.0**-4, 2.0**-8, 2.0**-2]).reshape(1, 3, 1, 1)
    distance = np.arange(5)[None, :] - np.arange(5)[:, None]
    o, stats = _expected(
        data, 0.5, 5, 5, lambda i, j: j <= i, rep=1, mask=slopes * distance
    )
    np.testing.assert_allclose(data[4], o, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(data[6], stats, rtol=1e-5, atol=1e-6)


def test_varlen_rows_are_the_forward_of_the_live_rows_and_keys() -> None:
    """With seq_len and padding_mask, batch b is read on its first lq rows
    over its first lkv keys. O and stats there are the forward of that slice,
    not of the dense shape (non-causal: every row sees the padded keys)."""
    batch, q_len, kv_len = 4, 6, 9
    dims = {
        1: [batch, 4, q_len, 8],
        2: [batch, 2, kv_len, 8],
        3: [batch, 2, kv_len, 8],
        4: [batch, 4, q_len, 8],
        5: [batch, 4, q_len, 8],
        6: [batch, 4, q_len, 1],
        11: [batch, 1, 1, 1],
        12: [batch, 1, 1, 1],
    }
    infos = [_info(uid, d, "int32" if uid > 10 else "float") for uid, d in dims.items()]
    graph = _graph({"attn_scale_value": 0.3, "padding_mask": True})
    graph["nodes"][0]["inputs"].update(
        seq_len_q_tensor_uid=11, seq_len_kv_tensor_uid=12
    )
    graph["tensors"] = [
        {"uid": uid, "dims": d, "data_type": info.data_type}
        for (uid, d), info in zip(dims.items(), infos)
    ]

    data = generate_input_data(infos, seed=4, graph_json=graph)

    q_lens, kv_lens = data[11].reshape(-1), data[12].reshape(-1)
    assert q_lens.min() < q_len and kv_lens.min() < kv_len, "no padded batch"
    for b, (lq, lkv) in enumerate(zip(q_lens, kv_lens)):
        live = {
            1: data[1][b : b + 1, :, :lq],
            2: data[2][b : b + 1, :, :lkv],
            3: data[3][b : b + 1, :, :lkv],
        }
        o, stats = _expected(live, 0.3, lq, lkv, lambda i, j: True, rep=2)
        np.testing.assert_allclose(data[4][b : b + 1, :, :lq], o, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(
            data[6][b : b + 1, :, :lq], stats, rtol=1e-5, atol=1e-6
        )


@pytest.mark.parametrize(
    "parameters, varlen",
    [
        pytest.param(
            {"alibi_mask": True, "causal_mask": True},
            False,
            id="alibi-gqa",
        ),
        pytest.param(
            {"left_bound": 2, "right_bound": 1, "diagonal_alignment": "BOTTOM_RIGHT"},
            True,
            id="band-bias-varlen-scale",
        ),
    ],
)
def test_device_backward_inputs_match_host(parameters, varlen):
    torch = pytest.importorskip("torch")
    batch, heads, q_len, kv_len = 2, 6, 5, 8
    infos = [
        _info(1, [batch, heads, q_len, 8], "float"),
        _info(2, [batch, 2, kv_len, 8], "float"),
        _info(3, [batch, 1, kv_len, 4], "float"),
        _info(4, [batch, heads, q_len, 4], "float"),
        _info(5, [batch, heads, q_len, 4], "float"),
        _info(6, [batch, heads, q_len, 1], "float"),
    ]
    graph = _graph({"attn_scale_value": 0.25, **parameters}, mask=varlen)
    node = graph["nodes"][0]
    if varlen:
        infos.append(_info(10, [batch, 1, 1, kv_len], "float"))
        node["parameters"]["padding_mask"] = True
        node["inputs"].update(seq_len_q_tensor_uid=11, seq_len_kv_tensor_uid=12)
        infos.extend(_info(uid, [batch, 1, 1, 1], "int32") for uid in (11, 12))
        node["inputs"]["scale_tensor_uid"] = 13
        scale = _info(13, [1, 1, 1, 1], "float")
        scale.value = 0.625
        infos.append(scale)
    graph["tensors"] = [
        {"uid": info.uid, "dims": info.dims, "data_type": info.data_type}
        for info in infos
    ]
    spec = make_input_spec(infos, 31, graph)
    q_lengths = [q_len, q_len]
    if varlen:
        q_lengths = [q_len, q_len - 2]
        for uid, lengths in ((11, q_lengths), (12, [kv_len - 3, kv_len])):
            spec.controls[uid] = np.array(lengths, dtype=np.int32).reshape(
                batch, 1, 1, 1
            )
    host = dict(spec.controls)
    host.update(
        (info.uid, spec.logical(info)) for info in infos if info.uid in spec.draws
    )
    host[5] *= np.float32(0.001)
    device = {uid: torch.tensor(data, device="cpu") for uid, data in host.items()}

    def view(uid, b=None, length=None):
        return device[uid] if b is None else device[uid][b, :, :length]

    sdpa_backward_inputs.set_sdpa_backward_inputs(
        graph, infos, host, lambda values, info: values
    )
    sdpa_backward_inputs.set_sdpa_backward_device_inputs(graph, infos, spec, view)

    for b, length in enumerate(q_lengths):
        for uid in (4, 5, 6):
            np.testing.assert_allclose(
                view(uid, b, length).numpy(),
                host[uid][b, :, :length],
                rtol=1e-5,
                atol=1e-6,
            )
        assert np.max(np.abs(host[5][b, :, :length])) > 0.01


def test_bf16_output_is_rounded_and_blocks_cover_every_row(monkeypatch) -> None:
    """O is stored at the graph type. Score blocks smaller than the query
    length must still give the full-size result."""
    monkeypatch.setattr(sdpa_backward_inputs, "_SCORE_BLOCK_ELEMENTS", 2 * 6)
    infos = [
        _info(1, [1, 1, 5, 8], "bfloat16"),
        _info(2, [1, 1, 6, 8], "bfloat16"),
        _info(3, [1, 1, 6, 8], "bfloat16"),
        _info(4, [1, 1, 5, 8], "bfloat16"),
        _info(5, [1, 1, 5, 8], "bfloat16"),
        _info(6, [1, 1, 5, 1], "float"),
    ]

    data = generate_input_data(
        infos, seed=1, graph_json=_graph({"attn_scale_value": 0.4, "causal_mask": True})
    )

    o, stats = _expected(data, 0.4, 5, 6, lambda i, j: j <= i, rep=1)
    bits = data[4].astype(np.float32).view(np.uint32)
    assert not (bits & 0xFFFF).any()  # exactly representable in bfloat16
    np.testing.assert_allclose(data[4], o, rtol=2**-8, atol=1e-6)
    np.testing.assert_allclose(data[6], stats, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("data_type", ["half", "bfloat16"])
def test_unwritten_decode_gradients_fail_validation(data_type) -> None:
    """With one query over 2,048 keys, U[0, 1) inputs put every dK and dV
    element below the fixed atol. The scaled dO must make all-zero dK and dV
    fail at the default SDPA backward tolerance, and keep dO finite."""
    q_len, kv_len, dim, scale = 1, 2048, 64, 0.125
    infos = [
        _info(1, [1, 2, q_len, dim], data_type),
        _info(2, [1, 2, kv_len, dim], data_type),
        _info(3, [1, 2, kv_len, dim], data_type),
        _info(4, [1, 2, q_len, dim], data_type),
        _info(5, [1, 2, q_len, dim], data_type),
        _info(6, [1, 2, q_len, 1], "float"),
    ]

    data = generate_input_data(
        infos, seed=3, graph_json=_graph({"attn_scale_value": scale})
    )

    q, k, v, d_out = (data[uid].astype(np.float64) for uid in (1, 2, 3, 5))
    assert np.isfinite(d_out).all()
    scores = q @ k.swapaxes(-1, -2) * scale
    probs = np.exp(scores - scores.max(-1, keepdims=True))
    probs /= probs.sum(-1, keepdims=True)
    d_v = probs.swapaxes(-1, -2) @ d_out
    d_p = d_out @ v.swapaxes(-1, -2)
    d_s = probs * (d_p - (d_p * probs).sum(-1, keepdims=True))
    d_k = d_s.swapaxes(-1, -2) @ q * scale
    rtol, atol = OP_TOLERANCES.get(
        ("SdpaBackwardAttributes", data_type), TOLERANCES[data_type]
    )
    for gradient in (d_k, d_v):
        result = compare(np.zeros_like(gradient), gradient, rtol=rtol, atol=atol)
        assert not result.passed


@pytest.mark.parametrize(
    "batch, heads, kh, vh, q_len, kv_len, layout, dtype, parameters",
    [
        (
            3,
            128,
            16,
            2,
            3,
            7,
            "dense",
            "half",
            {"causal_mask": True, "alibi_mask": True},
        ),
        (3, 256, 1, 1, 5, 3, "dense", "float", {"causal_mask_bottom_right": True}),
        (512, 2, 2, 2, 2, 3, "padded", "bfloat16", {"left_bound": 2, "right_bound": 1}),
        (513, 4, 1, 2, 2, 3, "ragged", "fp8_e4m3", {"alibi_mask": True}),
    ],
)
def test_device_backward_heads_lengths_and_low_precision(
    batch, heads, kh, vh, q_len, kv_len, layout, dtype, parameters, monkeypatch
):
    pytest.importorskip("torch")
    graph = _graph({"attn_scale_value": 0.125, **parameters}, mask=True)
    node = graph["nodes"][0]
    shapes = [
        (heads, q_len, 4),
        (kh, kv_len, 4),
        (vh, kv_len, 4),
        (heads, q_len, 4),
        (heads, q_len, 4),
        (heads, q_len, 1),
    ]
    infos = [
        _info(uid, [batch, *shape], dtype if uid != 6 else "float")
        for uid, shape in enumerate(shapes, 1)
    ]
    infos.append(_info(10, [batch, 1, q_len, kv_len], "float"))
    lengths = np.full(batch, q_len), np.full(batch, kv_len)
    controls = {}
    if layout != "dense":
        lengths = np.arange(batch) % (q_len + 1), (np.arange(batch) // 3) % (kv_len + 1)
        if layout == "padded":
            node["parameters"]["padding_mask"] = True
            node["inputs"].update(seq_len_q_tensor_uid=11, seq_len_kv_tensor_uid=12)
        for uid, seq in zip((11, 12), lengths):
            values = np.r_[0, seq.cumsum()] if layout == "ragged" else seq
            controls[uid] = values.astype(np.int32)
            infos.append(_info(uid, [values.size], "int32"))
    if layout == "ragged":
        for info in infos[:6]:
            _, nh, _, width = info.dims
            info.strides = [0, 1, nh * width, nh]
            info.ragged_offset_tensor_uid = 12 if info.uid in (2, 3) else 11
            info.ragged_offset_multiplier = nh * width
    graph["tensors"] = [
        {
            "uid": info.uid,
            "data_type": info.data_type,
            "dims": info.dims,
            "strides": info.strides,
            "ragged_offset_tensor_uid": info.ragged_offset_tensor_uid,
            "ragged_offset_multiplier": info.ragged_offset_multiplier,
        }
        for info in infos
    ]
    infos = resolve_varlen_layouts(infos, graph, controls)
    rng = np.random.default_rng(19)
    data = controls | {
        info.uid: _rounded(rng.random(info.dims, dtype=np.float32) / 2, info)
        for info in infos[:7]
    }
    data[10][0, :, 0, :] = -np.inf
    data[10][1, :, 0, :] = np.inf
    divisor = 64 if dtype == "fp8_e4m3" else 4096
    data[5] = _rounded(data[5].astype(np.float32) / divisor, infos[4])
    spec = InputSpec(0, "centered", data, {}, graph)
    expected = data.copy()
    sdpa_backward_inputs.set_sdpa_backward_inputs(graph, infos, expected, _rounded)
    if layout == "dense":
        monkeypatch.setattr(sdpa_backward_inputs, "_SCORE_BLOCK_ELEMENTS", 4096)
    assert np.max(np.abs(expected[5])) > 2 * np.max(np.abs(data[5]))
    live = np.arange(q_len)[None, None, :, None] < lengths[0][:, None, None, None]
    with BufferManager(infos, device="cpu") as bm:
        bm.allocate_all()
        bm.load_input_data(data)
        sdpa_backward_inputs.set_sdpa_backward_device_inputs(
            graph, infos, spec, bm._input_view
        )
        for uid in (4, 5, 6):
            actual = bm.get_output_data(uid)
            selected = np.broadcast_to(live, actual.shape)
            if uid == 5 or (uid == 4 and dtype != "float"):
                np.testing.assert_array_equal(actual[selected], expected[uid][selected])
            else:
                np.testing.assert_allclose(
                    actual[selected], expected[uid][selected], rtol=8e-7, atol=4e-7
                )

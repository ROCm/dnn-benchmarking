# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

import math

import pytest
from hypothesis import example, given, settings, strategies as st

torch = pytest.importorskip("torch")

from dnn_benchmarking.execution import pytorch_ops
from dnn_benchmarking.execution.pytorch_ops.handlers import sdpa
from dnn_benchmarking.execution.pytorch_ops.handlers.norm import (
    _rmsnorm_layout_from_shapes,
)
from dnn_benchmarking.validation.providers.pytorch_provider import (
    PyTorchReferenceProvider,
)


def _attention(q_len, kv_len, left, right, bottom_right):
    attrs = {
        "left_bound": -1 if left is None else left,
        "right_bound": -1 if right is None else right,
        "diagonal_alignment": "BOTTOM_RIGHT" if bottom_right else "TOP_LEFT",
    }
    graph = {
        "nodes": [
            {
                "type": "SdpaAttributes",
                "inputs": {"q_tensor_uid": 1, "k_tensor_uid": 2, "v_tensor_uid": 3},
                "outputs": {"o_tensor_uid": 4, "stats_tensor_uid": 5},
                "attributes": attrs,
            }
        ]
    }
    q = torch.zeros(1, 1, q_len, 1)
    k = torch.zeros(1, 1, kv_len, 1)
    v = torch.arange(kv_len, dtype=torch.float32).reshape(1, 1, kv_len, 1)
    tensors = {1: q, 2: k, 3: v}
    pytorch_ops.execute_graph(graph, tensors)
    expected = []
    stats = []
    for i in range(q_len):
        diagonal = i + (kv_len - q_len if bottom_right else 0)
        keys = [
            j
            for j in range(kv_len)
            if (right is None or j <= diagonal + right)
            and (left is None or j > diagonal - left)
        ]
        expected.append(sum(keys) / len(keys) if keys else 0.0)
        stats.append(math.log(len(keys)) if keys else -math.inf)
    torch.testing.assert_close(tensors[4].flatten(), torch.tensor(expected))
    torch.testing.assert_close(tensors[5].flatten(), torch.tensor(stats))


@pytest.mark.parametrize("right", [128, 256])
@pytest.mark.parametrize("bottom_right", [False, True])
def test_large_forward_looking_windows(right, bottom_right):
    _attention(260, 263, 3, right, bottom_right)


@pytest.mark.parametrize("bottom_right", [False, True])
def test_unbounded_right_edge(bottom_right):
    _attention(5, 6, 2, None, bottom_right)


@settings(max_examples=40, deadline=None, derandomize=True)
@given(
    q_len=st.integers(1, 7),
    kv_len=st.integers(1, 7),
    left=st.one_of(st.none(), st.integers(1, 5)),
    right=st.integers(1, 5),
    bottom_right=st.booleans(),
)
@example(q_len=7, kv_len=2, left=2, right=1, bottom_right=True)
def test_forward_looking_band_matches_key_enumeration(
    q_len, kv_len, left, right, bottom_right
):
    _attention(q_len, kv_len, left, right, bottom_right)


@settings(max_examples=30, deadline=None, derandomize=True)
@given(
    batch=st.integers(1, 3),
    rep=st.integers(1, 3),
    q_len=st.integers(2, 7),
    kv_len=st.integers(1, 7),
    window=st.integers(1, 4),
    write_sink_grad=st.booleans(),
)
@example(batch=2, rep=2, q_len=5, kv_len=3, window=2, write_sink_grad=True)
def test_backward_sink_matches_fp64_autograd(
    batch, rep, q_len, kv_len, window, write_sink_grad
):
    heads = 2 * rep
    rng = torch.Generator().manual_seed(47)

    def operand(*shape):
        return torch.randn(shape, generator=rng).double().requires_grad_()

    q = operand(batch, heads, q_len, 3)
    k = operand(batch, 2, kv_len, 3)
    v = operand(batch, 1, kv_len, 2)
    sink = operand(1, heads, 1, 1)
    do = torch.rand((batch, heads, q_len, 2), generator=rng).double()
    diagonal = torch.arange(q_len)[:, None] + kv_len - q_len
    key = torch.arange(kv_len)
    keep = (diagonal - window < key) & (key <= diagonal)
    scores = q @ k.repeat_interleave(rep, 1).transpose(-2, -1) * 0.5
    logits = torch.cat(
        (scores.masked_fill(~keep, -torch.inf), sink.expand(batch, heads, q_len, 1)),
        dim=-1,
    )
    o = logits.softmax(dim=-1)[..., :-1] @ v
    stats = logits.logsumexp(dim=-1, keepdim=True)
    grads = torch.autograd.grad(o, (q, k, v, sink), do)

    tensors = dict(zip((1, 2, 3, 4, 5, 6, 10), (q, k, v, o, do, stats, sink)))
    expected = dict(zip((7, 8, 9, 11), grads))
    outputs = {"dq_tensor_uid": 7, "dk_tensor_uid": 8, "dv_tensor_uid": 9}
    if write_sink_grad:
        outputs["dsink_token_tensor_uid"] = 11
    else:
        del expected[11]
    graph = {
        "tensors": [
            {"uid": uid, "dims": list(t.shape), "data_type": "float"}
            for uid, t in (tensors | expected).items()
        ],
        "nodes": [
            {
                "type": "SdpaBackwardAttributes",
                "inputs": dict(
                    zip(
                        (
                            "q_tensor_uid",
                            "k_tensor_uid",
                            "v_tensor_uid",
                            "o_tensor_uid",
                            "do_tensor_uid",
                            "stats_tensor_uid",
                            "sink_token_tensor_uid",
                        ),
                        tensors,
                    )
                ),
                "outputs": outputs,
                "parameters": {
                    "attn_scale_value": 0.5,
                    "left_bound": window,
                    "right_bound": 0,
                    "diagonal_alignment": "BOTTOM_RIGHT",
                },
            }
        ],
    }
    inputs = {uid: t.detach().float().numpy() for uid, t in tensors.items()}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sdpa, "_SCORE_BLOCK_BYTES", 4 * batch * heads * kv_len * 2)
        actual = PyTorchReferenceProvider().compute_reference(graph, inputs)
    assert actual.keys() == expected.keys()
    for uid, grad in expected.items():
        torch.testing.assert_close(
            torch.from_numpy(actual[uid].data), grad.float(), atol=1e-6, rtol=1e-5
        )


def test_large_channel_shape_uses_saved_stat_layout():
    layout, dims, broadcast, normalized = _rmsnorm_layout_from_shapes(
        (4096, 16384, 1, 1), (1, 16384, 1, 1), (4096, 1, 1, 1)
    )
    assert (layout, dims, broadcast, normalized) == (
        "trailing",
        (1, 2, 3),
        (1, 16384, 1, 1),
        (16384, 1, 1),
    )


@settings(max_examples=25, deadline=None, derandomize=True)
@given(
    n=st.integers(2, 4),
    c=st.integers(2, 5),
    channel=st.booleans(),
    spatial=st.integers(1, 3),
)
def test_rmsnorm_forward_backward_match_autograd(n, c, channel, spatial):
    h = spatial if channel else 1
    x = (
        torch.arange(1, n * c * h + 1, dtype=torch.float32).reshape(n, c, h, 1) / 10
    ).requires_grad_()
    scale = torch.linspace(0.5, 1.5, c).reshape(1, c, 1, 1).requires_grad_()
    dy = torch.linspace(-0.5, 0.5, x.numel()).reshape_as(x)
    dims = (2, 3) if channel else (1, 2, 3)
    inv = torch.rsqrt(x.square().mean(dim=dims, keepdim=True) + 1e-5)
    expected = x * inv * scale
    expected.backward(dy)
    stat_shape = list(inv.shape)
    graph = {
        "tensors": [{"uid": 5, "dims": list(x.shape)}, {"uid": 6, "dims": stat_shape}],
        "nodes": [
            {
                "type": "RMSNormAttributes",
                "inputs": {
                    "x_tensor_uid": 1,
                    "scale_tensor_uid": 2,
                    "epsilon_tensor_uid": 3,
                },
                "outputs": {"y_tensor_uid": 5, "inv_rms_tensor_uid": 6},
            }
        ],
    }
    tensors = {1: x.detach(), 2: scale.detach(), 3: torch.tensor([1e-5])}
    pytorch_ops.execute_graph(graph, tensors)
    torch.testing.assert_close(tensors[5], expected.detach())
    torch.testing.assert_close(tensors[6], inv.detach())
    backward = {
        "nodes": [
            {
                "type": "RMSNormBackwardAttributes",
                "inputs": {
                    "dy_tensor_uid": 1,
                    "x_tensor_uid": 2,
                    "scale_tensor_uid": 3,
                    "inv_rms_tensor_uid": 4,
                },
                "outputs": {"dx_tensor_uid": 5, "dscale_tensor_uid": 6},
            }
        ]
    }
    tensors = {1: dy, 2: x.detach(), 3: scale.detach(), 4: inv.detach()}
    pytorch_ops.execute_graph(backward, tensors)
    torch.testing.assert_close(tensors[5], x.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(tensors[6], scale.grad, rtol=1e-4, atol=1e-5)

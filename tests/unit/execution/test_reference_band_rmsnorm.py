# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

import math

import pytest
from hypothesis import example, given, settings, strategies as st

torch = pytest.importorskip("torch")

from dnn_benchmarking.execution import pytorch_ops
from dnn_benchmarking.execution.pytorch_ops.handlers.norm import (
    _rmsnorm_layout_from_shapes,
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

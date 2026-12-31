# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Unit tests for PyTorch operation handlers error paths."""

from collections import Counter
from contextlib import nullcontext
from unittest.mock import MagicMock, patch

import pytest
from hypothesis import given, settings, strategies as st

torch = pytest.importorskip("torch")

from dnn_benchmarking.common.exceptions import UnsupportedGraphError
from dnn_benchmarking.execution import pytorch_ops
from tests.rocke_graphs import bshd_tensor, sdpa_graph


class TestPyTorchOpsErrorPaths:
    """Tests for error handling in pytorch_ops."""

    def test_execute_graph_unsupported_operation_raises(self) -> None:
        """Test that unsupported operation raises ValueError."""
        graph_json = {"nodes": [{"type": "UnknownOperation"}]}

        with pytest.raises(UnsupportedGraphError, match="Unsupported operation type"):
            pytorch_ops.execute_graph(graph_json, {})

    def test_conv_missing_x_tensor_uid_raises(self) -> None:
        """Test that conv with missing x tensor UID raises ValueError."""
        graph_json = {
            "nodes": [
                {
                    "type": "ConvolutionFwdAttributes",
                    "inputs": {"w_tensor_uid": 2},  # missing x_tensor_uid
                    "outputs": {"y_tensor_uid": 0},
                    "parameters": {},
                }
            ]
        }

        with pytest.raises(UnsupportedGraphError, match="missing required tensor UIDs"):
            pytorch_ops.execute_graph(graph_json, {2: torch.zeros(1)})

    def test_conv_missing_w_tensor_uid_raises(self) -> None:
        """Test that conv with missing w tensor UID raises ValueError."""
        graph_json = {
            "nodes": [
                {
                    "type": "ConvolutionFwdAttributes",
                    "inputs": {"x_tensor_uid": 1},  # missing w_tensor_uid
                    "outputs": {"y_tensor_uid": 0},
                    "parameters": {},
                }
            ]
        }

        with pytest.raises(UnsupportedGraphError, match="missing required tensor UIDs"):
            pytorch_ops.execute_graph(graph_json, {1: torch.zeros(1)})

    def test_conv_missing_y_tensor_uid_raises(self) -> None:
        """Test that conv with missing y tensor UID raises ValueError."""
        graph_json = {
            "nodes": [
                {
                    "type": "ConvolutionFwdAttributes",
                    "inputs": {"x_tensor_uid": 1, "w_tensor_uid": 2},
                    "outputs": {},  # missing y_tensor_uid
                    "parameters": {},
                }
            ]
        }

        with pytest.raises(UnsupportedGraphError, match="missing required tensor UIDs"):
            pytorch_ops.execute_graph(
                graph_json, {1: torch.zeros(1), 2: torch.zeros(1)}
            )

    def test_matmul_missing_tensor_uids_raises(self) -> None:
        """Test that matmul with missing tensor UIDs raises ValueError."""
        graph_json = {
            "nodes": [
                {
                    "type": "MatmulAttributes",
                    "inputs": {"a_tensor_uid": 1},  # missing b_tensor_uid
                    "outputs": {"c_tensor_uid": 3},
                }
            ]
        }

        with pytest.raises(UnsupportedGraphError, match="missing required tensor UIDs"):
            pytorch_ops.execute_graph(graph_json, {1: torch.zeros(2, 2)})

    def test_pointwise_missing_input_raises(self) -> None:
        """Test that pointwise with missing input tensor raises ValueError."""
        graph_json = {
            "nodes": [
                {
                    "type": "PointwiseAttributes",
                    "inputs": {"operation": "relu_fwd"},  # missing in_0_tensor_uid
                    "outputs": {"out_0_tensor_uid": 2},
                }
            ]
        }

        with pytest.raises(UnsupportedGraphError, match="missing required tensor UIDs"):
            pytorch_ops.execute_graph(graph_json, {})

    def test_pointwise_add_missing_second_input_raises(self) -> None:
        """Test that add operation without second input raises ValueError."""
        graph_json = {
            "nodes": [
                {
                    "type": "PointwiseAttributes",
                    "inputs": {
                        "operation": "add",
                        "in_0_tensor_uid": 1,
                        # missing in_1_tensor_uid
                    },
                    "outputs": {"out_0_tensor_uid": 2},
                }
            ]
        }

        with pytest.raises(
            UnsupportedGraphError, match="Add operation requires two inputs"
        ):
            pytorch_ops.execute_graph(graph_json, {1: torch.zeros(3)})

    def test_pointwise_mul_missing_second_input_raises(self) -> None:
        """Test that mul operation without second input raises ValueError."""
        graph_json = {
            "nodes": [
                {
                    "type": "PointwiseAttributes",
                    "inputs": {
                        "operation": "mul",
                        "in_0_tensor_uid": 1,
                    },
                    "outputs": {"out_0_tensor_uid": 2},
                }
            ]
        }

        with pytest.raises(
            UnsupportedGraphError, match="Mul operation requires two inputs"
        ):
            pytorch_ops.execute_graph(graph_json, {1: torch.zeros(3)})

    def test_pointwise_sub_missing_second_input_raises(self) -> None:
        """Test that sub operation without second input raises ValueError."""
        graph_json = {
            "nodes": [
                {
                    "type": "PointwiseAttributes",
                    "inputs": {
                        "operation": "sub",
                        "in_0_tensor_uid": 1,
                    },
                    "outputs": {"out_0_tensor_uid": 2},
                }
            ]
        }

        with pytest.raises(
            UnsupportedGraphError, match="Sub operation requires two inputs"
        ):
            pytorch_ops.execute_graph(graph_json, {1: torch.zeros(3)})

    def test_pointwise_div_missing_second_input_raises(self) -> None:
        """Test that div operation without second input raises ValueError."""
        graph_json = {
            "nodes": [
                {
                    "type": "PointwiseAttributes",
                    "inputs": {
                        "operation": "div",
                        "in_0_tensor_uid": 1,
                    },
                    "outputs": {"out_0_tensor_uid": 2},
                }
            ]
        }

        with pytest.raises(
            UnsupportedGraphError, match="Div operation requires two inputs"
        ):
            pytorch_ops.execute_graph(graph_json, {1: torch.zeros(3)})

    def test_pointwise_unsupported_operation_raises(self) -> None:
        """Test that unsupported pointwise operation raises ValueError."""
        graph_json = {
            "nodes": [
                {
                    "type": "PointwiseAttributes",
                    "inputs": {
                        "operation": "unknown_op",
                        "in_0_tensor_uid": 1,
                    },
                    "outputs": {"out_0_tensor_uid": 2},
                }
            ]
        }

        with pytest.raises(
            UnsupportedGraphError, match="Unsupported pointwise operation"
        ):
            pytorch_ops.execute_graph(graph_json, {1: torch.zeros(3)})


class TestPyTorchOpsGetHandler:
    """Tests for get_handler function."""

    def test_get_handler_returns_handler_for_supported(self) -> None:
        """Test that get_handler returns handler for supported operations."""
        handler = pytorch_ops.get_handler("ConvolutionFwdAttributes")
        assert handler is not None
        assert callable(handler)

    def test_get_handler_returns_none_for_unsupported(self) -> None:
        """Test that get_handler returns None for unsupported operations."""
        handler = pytorch_ops.get_handler("UnknownOp")
        assert handler is None


class TestPyTorchOpsSupportsGraph:
    """Tests for graph support checking."""

    def test_supported_operations(self) -> None:
        """Test that expected operations are registered as supported."""
        supported = pytorch_ops.get_supported_operations()
        assert "ConvolutionFwdAttributes" in supported
        assert "MatmulAttributes" in supported
        assert "PointwiseAttributes" in supported
        assert "SdpaAttributes" in supported

    def test_supports_graph_empty_nodes(self) -> None:
        """Test that empty graph is supported."""
        graph_json = {"nodes": []}
        assert pytorch_ops.supports_graph(graph_json) is True

    def test_supports_graph_mixed_supported_unsupported(self) -> None:
        """Test that graph with unsupported ops returns False."""
        graph_json = {
            "nodes": [
                {"type": "ConvolutionFwdAttributes"},
                {"type": "UnknownOp"},
            ]
        }
        assert pytorch_ops.supports_graph(graph_json) is False

    def test_get_unsupported_operations_returns_all_unsupported(self) -> None:
        """Test that all unsupported ops are returned."""
        graph_json = {
            "nodes": [
                {"type": "ConvolutionFwdAttributes"},
                {"type": "Unknown1"},
                {"type": "Unknown2"},
            ]
        }
        unsupported = pytorch_ops.get_unsupported_operations(graph_json)
        assert "Unknown1" in unsupported
        assert "Unknown2" in unsupported
        assert "ConvolutionFwdAttributes" not in unsupported

    @pytest.mark.parametrize(
        "op_type",
        [
            "CustomOpAttributes",
            "BlockScaleDequantizeAttributes",
            "BlockScaleQuantizeAttributes",
        ],
    )
    def test_intentionally_unsupported_ops_remain_unsupported(
        self, op_type: str
    ) -> None:
        graph_json = {"nodes": [{"type": op_type}]}

        assert pytorch_ops.supports_graph(graph_json) is False
        assert pytorch_ops.get_handler(op_type) is None


class TestPyTorchOpsNewHandlers:
    """Registration and focused correctness checks for hipDNN op references."""

    @pytest.mark.parametrize(
        "op_type",
        [
            "ConvolutionBwdAttributes",
            "ConvolutionWrwAttributes",
            "BatchnormAttributes",
            "BatchnormInferenceAttributes",
            "BatchnormInferenceAttributesVarianceExt",
            "BatchnormBackwardAttributes",
            "SdpaAttributes",
            "SdpaBackwardAttributes",
            "LayernormAttributes",
            "RMSNormAttributes",
            "RMSNormBackwardAttributes",
            "ReductionAttributes",
            "ResampleFwdAttributes",
        ],
    )
    def test_get_handler_returns_handler_for_new_ops(self, op_type: str) -> None:
        assert callable(pytorch_ops.get_handler(op_type))

    def test_conv_dgrad_matches_torch_grad(self) -> None:
        graph_json = {
            "tensors": [
                {"uid": 1, "dims": [1, 1, 3, 3]},
                {"uid": 2, "dims": [1, 1, 2, 2]},
                {"uid": 3, "dims": [1, 1, 4, 4]},
            ],
            "nodes": [
                {
                    "type": "ConvolutionBwdAttributes",
                    "inputs": {"dy_tensor_uid": 1, "w_tensor_uid": 2},
                    "outputs": {"dx_tensor_uid": 3},
                    "parameters": {
                        "conv_mode": "CROSS_CORRELATION",
                        "pre_padding": [0, 0],
                        "post_padding": [0, 0],
                        "stride": [1, 1],
                        "dilation": [1, 1],
                    },
                }
            ],
        }
        dy = torch.ones(1, 1, 3, 3)
        w = torch.ones(1, 1, 2, 2)
        tensors = {1: dy, 2: w}
        pytorch_ops.execute_graph(graph_json, tensors)

        expected = torch.nn.grad.conv2d_input((1, 1, 4, 4), w, dy)
        torch.testing.assert_close(tensors[3], expected)

    def test_conv_wgrad_matches_torch_grad(self) -> None:
        graph_json = {
            "tensors": [
                {"uid": 1, "dims": [1, 1, 4, 4]},
                {"uid": 2, "dims": [1, 1, 3, 3]},
                {"uid": 3, "dims": [1, 1, 2, 2]},
            ],
            "nodes": [
                {
                    "type": "ConvolutionWrwAttributes",
                    "inputs": {"x_tensor_uid": 1, "dy_tensor_uid": 2},
                    "outputs": {"dw_tensor_uid": 3},
                    "parameters": {
                        "conv_mode": "CROSS_CORRELATION",
                        "pre_padding": [0, 0],
                        "post_padding": [0, 0],
                        "stride": [1, 1],
                        "dilation": [1, 1],
                    },
                }
            ],
        }
        x = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)
        dy = torch.ones(1, 1, 3, 3)
        tensors = {1: x, 2: dy}
        pytorch_ops.execute_graph(graph_json, tensors)

        expected = torch.nn.grad.conv2d_weight(x, (1, 1, 2, 2), dy)
        torch.testing.assert_close(tensors[3], expected)

    def test_grouped_conv_fwd_matches_torch(self) -> None:
        graph_json = {
            "nodes": [
                {
                    "type": "ConvolutionFwdAttributes",
                    "inputs": {"x_tensor_uid": 1, "w_tensor_uid": 2},
                    "outputs": {"y_tensor_uid": 3},
                    "parameters": {
                        "conv_mode": "CROSS_CORRELATION",
                        "pre_padding": [0, 0],
                        "post_padding": [0, 0],
                        "stride": [1, 1],
                        "dilation": [1, 1],
                    },
                }
            ]
        }
        x = torch.arange(64, dtype=torch.float32).reshape(1, 4, 4, 4) / 10
        w = torch.arange(108, dtype=torch.float32).reshape(6, 2, 3, 3) / 20
        tensors = {1: x, 2: w}
        pytorch_ops.execute_graph(graph_json, tensors)

        torch.testing.assert_close(
            tensors[3], torch.nn.functional.conv2d(x, w, groups=2)
        )

    def test_grouped_conv_dgrad_and_wgrad_match_torch(self) -> None:
        params = {
            "conv_mode": "CROSS_CORRELATION",
            "pre_padding": [0, 0],
            "post_padding": [0, 0],
            "stride": [1, 1],
            "dilation": [1, 1],
        }
        dgrad_graph = {
            "tensors": [{"uid": 3, "dims": [1, 4, 4, 4]}],
            "nodes": [
                {
                    "type": "ConvolutionBwdAttributes",
                    "inputs": {"dy_tensor_uid": 1, "w_tensor_uid": 2},
                    "outputs": {"dx_tensor_uid": 3},
                    "parameters": params,
                }
            ],
        }
        wrw_graph = {
            "tensors": [{"uid": 4, "dims": [6, 2, 3, 3]}],
            "nodes": [
                {
                    "type": "ConvolutionWrwAttributes",
                    "inputs": {"x_tensor_uid": 3, "dy_tensor_uid": 1},
                    "outputs": {"dw_tensor_uid": 4},
                    "parameters": params,
                }
            ],
        }
        dy = torch.arange(24, dtype=torch.float32).reshape(1, 6, 2, 2) / 10
        w = torch.arange(108, dtype=torch.float32).reshape(6, 2, 3, 3) / 20
        x = torch.arange(64, dtype=torch.float32).reshape(1, 4, 4, 4) / 30

        dgrad_tensors = {1: dy, 2: w}
        pytorch_ops.execute_graph(dgrad_graph, dgrad_tensors)
        torch.testing.assert_close(
            dgrad_tensors[3],
            torch.nn.grad.conv2d_input((1, 4, 4, 4), w, dy, groups=2),
        )

        wrw_tensors = {1: dy, 3: x}
        pytorch_ops.execute_graph(wrw_graph, wrw_tensors)
        torch.testing.assert_close(
            wrw_tensors[4],
            torch.nn.grad.conv2d_weight(x, (6, 2, 3, 3), dy, groups=2),
        )

    # x dims, w dims, pre_padding, post_padding, stride, channels-last tensors.
    _CONV_BACKWARD_CASES = [
        pytest.param(
            (2, 4, 7, 6), (3, 4, 3, 3), [1, 1], [1, 1], [1, 1], False, id="sym"
        ),
        pytest.param(
            (2, 4, 7, 6), (3, 4, 3, 3), [1, 1], [1, 1], [2, 2], True, id="sym-nhwc"
        ),
        pytest.param(
            (2, 4, 7, 6), (3, 4, 3, 3), [0, 1], [1, 2], [2, 2], False, id="asym"
        ),
        pytest.param(
            (2, 4, 7, 6), (3, 4, 3, 2), [0, 1], [1, 0], [2, 1], True, id="asym-nhwc"
        ),
        pytest.param((2, 4, 9), (3, 4, 3), [2], [0], [2], False, id="asym-1d"),
    ]

    @staticmethod
    def _autograd_conv_backward(x_shape, w_shape, pre, post, stride, channels_last):
        """Return x, w, dy and the autograd dx, dw of conv(pad(x, pre, post), w)."""
        torch.manual_seed(0)
        x = torch.randn(x_shape, requires_grad=True)
        w = torch.randn(w_shape, requires_grad=True)
        pad = []
        for before, after in reversed(list(zip(pre, post))):
            pad.extend((before, after))
        conv = {1: torch.nn.functional.conv1d, 2: torch.nn.functional.conv2d}
        y = conv[len(pre)](torch.nn.functional.pad(x, pad), w, stride=stride)
        dy = torch.randn_like(y)
        y.backward(dy)
        result = [x.detach(), w.detach(), dy, x.grad, w.grad]
        if channels_last:
            result = [t.contiguous(memory_format=torch.channels_last) for t in result]
        return result

    @staticmethod
    def _conv_backward_graph(op_type, inputs, outputs, out, pre, post, stride):
        """One-node graph whose output declares the dims and strides of ``out``."""
        (out_uid,) = outputs.values()
        return {
            "tensors": [
                {"uid": out_uid, "dims": list(out.shape), "strides": list(out.stride())}
            ],
            "nodes": [
                {
                    "type": op_type,
                    "inputs": inputs,
                    "outputs": outputs,
                    "parameters": {
                        "conv_mode": "CROSS_CORRELATION",
                        "pre_padding": pre,
                        "post_padding": post,
                        "stride": stride,
                        "dilation": [1] * len(stride),
                    },
                }
            ],
        }

    @pytest.mark.parametrize(
        "x_shape, w_shape, pre, post, stride, channels_last", _CONV_BACKWARD_CASES
    )
    def test_conv_dgrad_matches_autograd(
        self, x_shape, w_shape, pre, post, stride, channels_last
    ) -> None:
        _, w, dy, dx, _ = self._autograd_conv_backward(
            x_shape, w_shape, pre, post, stride, channels_last
        )
        graph = self._conv_backward_graph(
            "ConvolutionBwdAttributes",
            {"dy_tensor_uid": 1, "w_tensor_uid": 2},
            {"dx_tensor_uid": 3},
            dx,
            pre,
            post,
            stride,
        )
        tensors = {1: dy, 2: w}
        pytorch_ops.execute_graph(graph, tensors)

        torch.testing.assert_close(tensors[3], dx)

    @pytest.mark.parametrize(
        "x_shape, w_shape, pre, post, stride, channels_last", _CONV_BACKWARD_CASES
    )
    def test_conv_wgrad_matches_autograd(
        self, x_shape, w_shape, pre, post, stride, channels_last
    ) -> None:
        x, _, dy, _, dw = self._autograd_conv_backward(
            x_shape, w_shape, pre, post, stride, channels_last
        )
        graph = self._conv_backward_graph(
            "ConvolutionWrwAttributes",
            {"x_tensor_uid": 1, "dy_tensor_uid": 2},
            {"dw_tensor_uid": 3},
            dw,
            pre,
            post,
            stride,
        )
        tensors = {1: x, 2: dy}
        pytorch_ops.execute_graph(graph, tensors)

        torch.testing.assert_close(tensors[3], dw)

    def test_batchnorm_backward_outputs_expected_reductions(self) -> None:
        graph_json = {
            "nodes": [
                {
                    "type": "BatchnormBackwardAttributes",
                    "inputs": {
                        "dy_tensor_uid": 1,
                        "x_tensor_uid": 2,
                        "mean_tensor_uid": 3,
                        "inv_variance_tensor_uid": 4,
                        "scale_tensor_uid": 5,
                    },
                    "outputs": {
                        "dx_tensor_uid": 6,
                        "dscale_tensor_uid": 7,
                        "dbias_tensor_uid": 8,
                    },
                }
            ]
        }
        x = torch.tensor([[[[1.0, 3.0]]]])
        dy = torch.tensor([[[[2.0, 4.0]]]])
        tensors = {
            1: dy,
            2: x,
            3: torch.tensor([[[[2.0]]]]),
            4: torch.tensor([[[[1.0]]]]),
            5: torch.tensor([[[[1.0]]]]),
        }

        pytorch_ops.execute_graph(graph_json, tensors)

        torch.testing.assert_close(tensors[7], torch.tensor([[[[2.0]]]]))
        torch.testing.assert_close(tensors[8], torch.tensor([[[[6.0]]]]))
        torch.testing.assert_close(tensors[6], torch.zeros(1, 1, 1, 2))

    def test_batchnorm_backward_matches_autograd(self) -> None:
        torch.manual_seed(0)
        x_t = torch.randn(4, 3, 2, 2, requires_grad=True)
        gamma = torch.randn(3, requires_grad=True)
        beta = torch.randn(3, requires_grad=True)
        dy = torch.randn(4, 3, 2, 2)

        # Independent oracle: differentiate the batchnorm-training forward
        # expression with autograd. The handler uses a hand-derived closed-form
        # backward, so autograd is a genuinely independent check (recompute path:
        # no saved mean/inv-variance, epsilon 1e-5, biased variance).
        reduce = (0, 2, 3)
        mean = x_t.mean(dim=reduce, keepdim=True)
        var = x_t.var(dim=reduce, unbiased=False, keepdim=True)
        x_hat = (x_t - mean) * torch.rsqrt(var + 1e-5)
        y = gamma.view(1, 3, 1, 1) * x_hat + beta.view(1, 3, 1, 1)
        y.backward(dy)

        graph_json = {
            "nodes": [
                {
                    "type": "BatchnormBackwardAttributes",
                    "inputs": {
                        "dy_tensor_uid": 1,
                        "x_tensor_uid": 2,
                        "scale_tensor_uid": 3,
                    },
                    "outputs": {
                        "dx_tensor_uid": 4,
                        "dscale_tensor_uid": 5,
                        "dbias_tensor_uid": 6,
                    },
                }
            ]
        }
        tensors = {1: dy, 2: x_t.detach(), 3: gamma.detach()}

        pytorch_ops.execute_graph(graph_json, tensors)

        torch.testing.assert_close(tensors[4], x_t.grad, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(
            tensors[5].reshape(-1), gamma.grad, rtol=1e-4, atol=1e-5
        )
        torch.testing.assert_close(
            tensors[6].reshape(-1), beta.grad, rtol=1e-4, atol=1e-5
        )

    def _bn_training_graph(self) -> dict:
        return {
            "nodes": [
                {
                    "type": "BatchnormAttributes",
                    "inputs": {
                        "x_tensor_uid": 1,
                        "scale_tensor_uid": 2,
                        "bias_tensor_uid": 3,
                        "epsilon_tensor_uid": 4,
                    },
                    "outputs": {"y_tensor_uid": 5},
                }
            ]
        }

    def test_batchnorm_training_preserves_graph_param_dtype(self) -> None:
        # Same input conditions as the engine: bf16 activations + bf16 scale/bias
        # must run in bf16 (not be silently promoted to fp32) so the timed
        # reference measures the same precision workload.
        x = torch.randn(4, 3, 2, 2, dtype=torch.bfloat16)
        tensors = {
            1: x,
            2: torch.randn(3, dtype=torch.bfloat16),
            3: torch.randn(3, dtype=torch.bfloat16),
            4: torch.tensor([1e-5]),
        }

        pytorch_ops.execute_graph(self._bn_training_graph(), tensors)

        assert tensors[5].dtype == torch.bfloat16

    def test_batchnorm_training_accepts_fp32_params_with_low_precision_input(
        self,
    ) -> None:
        # fp32 scale/bias are eligible for any input dtype (MIOpen's mixed-precision
        # contract), and the output keeps the input dtype.
        x = torch.randn(4, 3, 2, 2, dtype=torch.bfloat16)
        tensors = {
            1: x,
            2: torch.randn(3, dtype=torch.float32),
            3: torch.randn(3, dtype=torch.float32),
            4: torch.tensor([1e-5]),
        }

        pytorch_ops.execute_graph(self._bn_training_graph(), tensors)

        assert tensors[5].dtype == torch.bfloat16

    def test_batchnorm_training_rejects_ineligible_param_dtype(self) -> None:
        x = torch.randn(4, 3, 2, 2, dtype=torch.bfloat16)
        tensors = {
            1: x,
            2: torch.randn(3, dtype=torch.float16),
            3: torch.randn(3, dtype=torch.float16),
            4: torch.tensor([1e-5]),
        }

        with pytest.raises(UnsupportedGraphError):
            pytorch_ops.execute_graph(self._bn_training_graph(), tensors)

    def test_batchnorm_training_rejects_mismatched_scale_bias_dtype(self) -> None:
        x = torch.randn(4, 3, 2, 2, dtype=torch.bfloat16)
        tensors = {
            1: x,
            2: torch.randn(3, dtype=torch.bfloat16),
            3: torch.randn(3, dtype=torch.float32),
            4: torch.tensor([1e-5]),
        }

        with pytest.raises(UnsupportedGraphError):
            pytorch_ops.execute_graph(self._bn_training_graph(), tensors)

    def test_batchnorm_training_fp32_accumulation_invariant(self) -> None:
        # The reference relies on native_batch_norm accumulating bf16 reductions
        # in float32. A many-element reduction of values near 1.0 collapses to
        # 1.0 under bf16 accumulation; fp32 accumulation yields 1.00390625.
        n = 1 << 16
        x = torch.full((1, 1, n), 1.0, dtype=torch.bfloat16)
        x[0, 0, ::2] = 1.0078125
        graph = {
            "nodes": [
                {
                    "type": "BatchnormAttributes",
                    "inputs": {
                        "x_tensor_uid": 1,
                        "scale_tensor_uid": 2,
                        "bias_tensor_uid": 3,
                        "epsilon_tensor_uid": 4,
                    },
                    "outputs": {"y_tensor_uid": 5, "mean_tensor_uid": 6},
                }
            ]
        }
        tensors = {
            1: x,
            2: torch.ones(1, dtype=torch.float32),
            3: torch.zeros(1, dtype=torch.float32),
            4: torch.tensor([1e-5]),
        }

        pytorch_ops.execute_graph(graph, tensors)

        assert abs(float(tensors[6].reshape(-1)[0]) - 1.00390625) < 1e-6

    def test_batchnorm_non_fp32_compute_warns(self) -> None:
        graph = self._bn_training_graph()
        graph["nodes"][0]["compute_data_type"] = "half"
        tensors = {
            1: torch.randn(4, 3, 2, 2, dtype=torch.bfloat16),
            2: torch.randn(3, dtype=torch.bfloat16),
            3: torch.randn(3, dtype=torch.bfloat16),
            4: torch.tensor([1e-5]),
        }

        pytorch_ops.execute_graph(graph, tensors)

        assert 5 in tensors
        warnings = pytorch_ops.get_reference_warnings(graph)
        assert any("compute_data_type" in w and "half" in w for w in warnings)

    def test_non_fp32_compute_warns_for_any_op(self) -> None:
        graph_json = {
            "nodes": [
                {
                    "name": "mm",
                    "type": "MatmulAttributes",
                    "compute_data_type": "half",
                    "inputs": {"a_tensor_uid": 1, "b_tensor_uid": 2},
                    "outputs": {"c_tensor_uid": 3},
                }
            ],
        }

        warnings = pytorch_ops.get_reference_warnings(graph_json)

        assert any("compute_data_type" in w and "half" in w for w in warnings)

    def test_layernorm_preserves_graph_dtype(self) -> None:
        x = torch.randn(2, 3, 4, dtype=torch.bfloat16)
        graph_json = {
            "tensors": [
                {"uid": 5, "dims": [2, 3, 4]},
            ],
            "nodes": [
                {
                    "type": "LayernormAttributes",
                    "inputs": {
                        "x_tensor_uid": 1,
                        "scale_tensor_uid": 2,
                        "bias_tensor_uid": 3,
                        "epsilon_tensor_uid": 4,
                    },
                    "outputs": {"y_tensor_uid": 5},
                    "attributes": {"normalized_dim_count": 1},
                }
            ],
        }
        tensors = {
            1: x,
            2: torch.randn(4, dtype=torch.bfloat16),
            3: torch.randn(4, dtype=torch.bfloat16),
            4: torch.tensor([1e-5]),
        }

        pytorch_ops.execute_graph(graph_json, tensors)

        assert tensors[5].dtype == torch.bfloat16

    def _bn_inference_variance_graph(self) -> dict:
        return {
            "nodes": [
                {
                    "type": "BatchnormInferenceAttributesVarianceExt",
                    "inputs": {
                        "x_tensor_uid": 1,
                        "mean_tensor_uid": 2,
                        "variance_tensor_uid": 3,
                        "scale_tensor_uid": 4,
                        "bias_tensor_uid": 5,
                        "epsilon_tensor_uid": 6,
                    },
                    "outputs": {"y_tensor_uid": 7},
                }
            ]
        }

    def test_batchnorm_inference_variance_rejects_ineligible_dtype(self) -> None:
        tensors = {
            1: torch.randn(4, 3, 2, 2, dtype=torch.bfloat16),
            2: torch.zeros(3, dtype=torch.float32),
            3: torch.ones(3, dtype=torch.float32),
            4: torch.ones(3, dtype=torch.float16),
            5: torch.zeros(3, dtype=torch.float16),
            6: torch.tensor([1e-5]),
        }

        with pytest.raises(UnsupportedGraphError):
            pytorch_ops.execute_graph(self._bn_inference_variance_graph(), tensors)

    def test_batchnorm_inference_affine_outputs_bf16(self) -> None:
        # The affine inference path computes in fp32 and stores to the graph
        # output dtype (bf16 here). Stat tensors (mean/inv_variance) are fp32 per
        # the engine's batchnorm stat-dtype contract.
        x = torch.randn(2, 3, 2, 2, dtype=torch.bfloat16)
        mean = torch.randn(3, dtype=torch.float32)
        inv = torch.rand(3, dtype=torch.float32) + 0.5
        scale = torch.randn(3, dtype=torch.bfloat16)
        bias = torch.randn(3, dtype=torch.bfloat16)
        graph = {
            "nodes": [
                {
                    "type": "BatchnormInferenceAttributes",
                    "inputs": {
                        "x_tensor_uid": 1,
                        "mean_tensor_uid": 2,
                        "inv_variance_tensor_uid": 3,
                        "scale_tensor_uid": 4,
                        "bias_tensor_uid": 5,
                    },
                    "outputs": {"y_tensor_uid": 6},
                }
            ]
        }
        tensors = {
            1: x,
            2: mean,
            3: inv,
            4: scale,
            5: bias,
            6: torch.empty(2, 3, 2, 2, dtype=torch.bfloat16),
        }

        pytorch_ops.execute_graph(graph, tensors)

        def bc(t: torch.Tensor) -> torch.Tensor:
            return t.reshape(1, 3, 1, 1).float()

        expected = (bc(scale) * ((x.float() - bc(mean)) * bc(inv)) + bc(bias)).to(
            torch.bfloat16
        )
        assert tensors[6].dtype == torch.bfloat16
        torch.testing.assert_close(tensors[6], expected)

    def test_batchnorm_inference_variance_rejects_non_fp32_stat(self) -> None:
        # Engine requires float32 mean/variance stats; a bf16 stat graph is
        # inapplicable even when activations and affine params are bf16.
        tensors = {
            1: torch.randn(4, 3, 2, 2, dtype=torch.bfloat16),
            2: torch.zeros(3, dtype=torch.bfloat16),
            3: torch.ones(3, dtype=torch.bfloat16),
            4: torch.ones(3, dtype=torch.bfloat16),
            5: torch.zeros(3, dtype=torch.bfloat16),
            6: torch.tensor([1e-5]),
        }

        with pytest.raises(UnsupportedGraphError, match="stat tensor"):
            pytorch_ops.execute_graph(self._bn_inference_variance_graph(), tensors)

    def test_batchnorm_backward_rejects_non_fp32_stat(self) -> None:
        graph_json = {
            "nodes": [
                {
                    "type": "BatchnormBackwardAttributes",
                    "inputs": {
                        "dy_tensor_uid": 1,
                        "x_tensor_uid": 2,
                        "mean_tensor_uid": 3,
                        "inv_variance_tensor_uid": 4,
                        "scale_tensor_uid": 5,
                    },
                    "outputs": {
                        "dx_tensor_uid": 6,
                        "dscale_tensor_uid": 7,
                        "dbias_tensor_uid": 8,
                    },
                }
            ]
        }
        tensors = {
            1: torch.randn(4, 3, 2, 2, dtype=torch.bfloat16),
            2: torch.randn(4, 3, 2, 2, dtype=torch.bfloat16),
            3: torch.zeros(3, dtype=torch.bfloat16),
            4: torch.ones(3, dtype=torch.bfloat16),
            5: torch.ones(3, dtype=torch.bfloat16),
        }

        with pytest.raises(UnsupportedGraphError, match="stat tensor"):
            pytorch_ops.execute_graph(graph_json, tensors)

    def test_layernorm_matches_torch_and_aux_outputs(self) -> None:
        x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        graph_json = {
            "tensors": [
                {"uid": 5, "dims": [2, 3, 4]},
                {"uid": 6, "dims": [2, 3, 1]},
                {"uid": 7, "dims": [2, 3, 1]},
            ],
            "nodes": [
                {
                    "type": "LayernormAttributes",
                    "inputs": {
                        "x_tensor_uid": 1,
                        "scale_tensor_uid": 2,
                        "bias_tensor_uid": 3,
                        "epsilon_tensor_uid": 4,
                    },
                    "outputs": {
                        "y_tensor_uid": 5,
                        "mean_tensor_uid": 6,
                        "inv_variance_tensor_uid": 7,
                    },
                    "attributes": {"normalized_dim_count": 1},
                }
            ],
        }
        tensors = {
            1: x,
            2: torch.tensor([1.0, 0.5, 2.0, -1.0]),
            3: torch.tensor([0.0, 1.0, -0.5, 0.25]),
            4: torch.tensor([1e-5]),
        }

        pytorch_ops.execute_graph(graph_json, tensors)

        expected = torch.nn.functional.layer_norm(
            x, (4,), weight=tensors[2], bias=tensors[3], eps=1e-5
        )
        torch.testing.assert_close(tensors[5], expected)
        torch.testing.assert_close(tensors[6], x.mean(dim=2, keepdim=True))
        torch.testing.assert_close(
            tensors[7], torch.rsqrt(x.var(dim=2, unbiased=False, keepdim=True) + 1e-5)
        )

    @pytest.mark.parametrize("saved", [False, True])
    @pytest.mark.parametrize("epsilon", [False, True])
    def test_layernorm_backward_matches_autograd(self, saved, epsilon) -> None:
        x = (
            torch.arange(24, dtype=torch.float32).reshape(2, 3, 4) / 7
        ).requires_grad_()
        scale = torch.tensor([1.0, 0.5, 2.0, -1.0], requires_grad=True)
        bias = torch.tensor([0.3, -0.5, 0.1, 0.4], requires_grad=True)
        dy = torch.linspace(-0.5, 0.7, 24).reshape_as(x)
        used_epsilon = 0.125 if epsilon and not saved else 1e-5
        y = torch.nn.functional.layer_norm(x, (4,), scale, bias, used_epsilon)
        y.backward(dy)
        inputs = {"dy_tensor_uid": 1, "x_tensor_uid": 2, "scale_tensor_uid": 3}
        tensors = {1: dy, 2: x.detach(), 3: scale.detach().reshape(1, 1, 4)}
        if saved:
            inputs.update(mean_tensor_uid=4, inv_variance_tensor_uid=5)
            tensors[4] = x.detach().mean(dim=-1, keepdim=True)
            tensors[5] = torch.rsqrt(
                x.detach().var(dim=-1, unbiased=False, keepdim=True) + used_epsilon
            )
        if epsilon:
            inputs["epsilon_tensor_uid"] = 6
            tensors[6] = torch.tensor([0.125])
        graph_json = {
            "tensors": [
                {"uid": 7, "dims": [2, 3, 4]},
                {"uid": 8, "dims": [1, 1, 4]},
                {"uid": 9, "dims": [1, 1, 4]},
            ],
            "nodes": [
                {
                    "type": "LayernormBackwardAttributes",
                    "inputs": inputs,
                    "outputs": {
                        "dx_tensor_uid": 7,
                        "dscale_tensor_uid": 8,
                        "dbias_tensor_uid": 9,
                    },
                    "normalized_dim_count": 1,
                }
            ],
        }

        pytorch_ops.execute_graph(graph_json, tensors)

        torch.testing.assert_close(tensors[7], x.grad, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(
            tensors[8].reshape(4), scale.grad, rtol=1e-4, atol=1e-5
        )
        torch.testing.assert_close(tensors[9].reshape(4), bias.grad)

    def test_layernorm_backward_declines_mismatched_geometry(self) -> None:
        graph_json = {
            "nodes": [
                {
                    "type": "LayernormBackwardAttributes",
                    "inputs": {
                        "dy_tensor_uid": 1,
                        "x_tensor_uid": 2,
                        "scale_tensor_uid": 3,
                        "mean_tensor_uid": 4,
                        "inv_variance_tensor_uid": 5,
                    },
                    "outputs": {
                        "dx_tensor_uid": 7,
                        "dscale_tensor_uid": 8,
                        "dbias_tensor_uid": 9,
                    },
                    "normalized_dim_count": 1,
                }
            ]
        }
        tensors = {
            1: torch.ones(2, 4, 1, 1),
            2: torch.ones(2, 4, 1, 1),
            3: torch.ones(1, 1, 1, 4),
            4: torch.zeros(2, 1, 1, 1),
            5: torch.ones(2, 1, 1, 1),
        }
        with pytest.raises(UnsupportedGraphError):
            pytorch_ops.execute_graph(graph_json, tensors)

    def test_layernorm_backward_declines_partial_statistics(self) -> None:
        graph_json = {
            "nodes": [
                {
                    "type": "LayernormBackwardAttributes",
                    "inputs": {
                        "dy_tensor_uid": 1,
                        "x_tensor_uid": 2,
                        "scale_tensor_uid": 3,
                        "mean_tensor_uid": 4,
                    },
                    "outputs": {
                        "dx_tensor_uid": 7,
                        "dscale_tensor_uid": 8,
                        "dbias_tensor_uid": 9,
                    },
                }
            ]
        }
        with pytest.raises(UnsupportedGraphError):
            pytorch_ops.execute_graph(graph_json, {})

    def test_layernorm_backward_uses_supplied_statistics(self) -> None:
        graph_json = {
            "nodes": [
                {
                    "type": "LayernormBackwardAttributes",
                    "inputs": {
                        "dy_tensor_uid": 1,
                        "x_tensor_uid": 2,
                        "scale_tensor_uid": 3,
                        "mean_tensor_uid": 4,
                        "inv_variance_tensor_uid": 5,
                        "epsilon_tensor_uid": 6,
                    },
                    "outputs": {
                        "dx_tensor_uid": 7,
                        "dscale_tensor_uid": 8,
                        "dbias_tensor_uid": 9,
                    },
                    "normalized_dim_count": 1,
                }
            ]
        }
        x = torch.tensor([[1.0, 2.0, 4.0]])
        dy = torch.tensor([[0.5, 1.5, -0.5]])
        scale = torch.tensor([1.0, 2.0, -1.0])
        mean = torch.tensor([[0.25]])
        inv = torch.tensor([[0.75]])
        tensors = {
            1: dy,
            2: x,
            3: scale,
            4: mean,
            5: inv,
            6: torch.tensor([10.0]),
        }
        normalized = (x - mean) * inv
        weighted = dy * scale
        expected_dx = inv * (
            weighted
            - weighted.mean(dim=-1, keepdim=True)
            - normalized * (weighted * normalized).mean(dim=-1, keepdim=True)
        )
        pytorch_ops.execute_graph(graph_json, tensors)
        torch.testing.assert_close(tensors[7], expected_dx)
        torch.testing.assert_close(tensors[8], (dy * normalized).sum(dim=0))
        torch.testing.assert_close(tensors[9], dy.sum(dim=0))

    def test_rmsnorm_trailing_matches_manual_formula(self) -> None:
        x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4) / 10.0
        scale = torch.tensor([1.0, 0.5, 2.0, -1.0])
        graph_json = {
            "tensors": [{"uid": 4, "dims": [2, 3, 4]}],
            "nodes": [
                {
                    "type": "RMSNormAttributes",
                    "inputs": {
                        "x_tensor_uid": 1,
                        "scale_tensor_uid": 2,
                        "epsilon_tensor_uid": 3,
                    },
                    "outputs": {"y_tensor_uid": 4},
                }
            ],
        }
        tensors = {1: x, 2: scale, 3: torch.tensor([1e-5])}

        pytorch_ops.execute_graph(graph_json, tensors)

        inv = torch.rsqrt(x.square().mean(dim=2, keepdim=True) + 1e-5)
        torch.testing.assert_close(tensors[4], x * inv * scale.reshape(1, 1, 4))

    @pytest.mark.parametrize("inv_shape", [None, [1, 1, 1, 1], [1, 2, 1, 1]])
    def test_rmsnorm_ambiguous_scale_defaults_to_trailing_layout(self, inv_shape):
        shape = [1, 2, 1, 1]
        outputs = {"y_tensor_uid": 4}
        specs = [{"uid": 4, "dims": shape}]
        if inv_shape is not None:
            outputs["inv_rms_tensor_uid"] = 5
            specs.append({"uid": 5, "dims": inv_shape})
        graph = {
            "tensors": specs,
            "nodes": [
                {
                    "type": "RMSNormAttributes",
                    "inputs": {
                        "x_tensor_uid": 1,
                        "scale_tensor_uid": 2,
                        "epsilon_tensor_uid": 3,
                    },
                    "outputs": outputs,
                }
            ],
        }
        x = torch.tensor([1.0, 3.0]).reshape(shape)
        tensors = {1: x, 2: torch.ones(shape), 3: torch.tensor([0.0])}
        pytorch_ops.execute_graph(graph, tensors)

        if inv_shape == shape:
            torch.testing.assert_close(tensors[4], torch.ones_like(x))
            torch.testing.assert_close(tensors[5], x.reciprocal())
        else:
            torch.testing.assert_close(tensors[4], x / 5**0.5)
            if inv_shape is not None:
                torch.testing.assert_close(tensors[5], torch.full(inv_shape, 5**-0.5))

    def test_rmsnorm_channel_bias_and_inv_outputs(self) -> None:
        x = torch.arange(1, 17, dtype=torch.float32).reshape(1, 2, 2, 4)
        scale = torch.tensor([[[[2.0]], [[0.5]]]])
        bias = torch.tensor([[[[0.25]], [[-1.0]]]])
        graph_json = {
            "tensors": [
                {"uid": 5, "dims": [1, 2, 2, 4]},
                {"uid": 6, "dims": [1, 2, 1, 1]},
            ],
            "nodes": [
                {
                    "type": "RMSNormAttributes",
                    "inputs": {
                        "x_tensor_uid": 1,
                        "scale_tensor_uid": 2,
                        "epsilon_tensor_uid": 3,
                        "bias_tensor_uid": 4,
                    },
                    "outputs": {"y_tensor_uid": 5, "inv_rms_tensor_uid": 6},
                }
            ],
        }
        tensors = {1: x, 2: scale, 3: torch.tensor([1e-5]), 4: bias}

        pytorch_ops.execute_graph(graph_json, tensors)

        inv = torch.rsqrt(x.square().mean(dim=(2, 3), keepdim=True) + 1e-5)
        torch.testing.assert_close(tensors[6], inv)
        torch.testing.assert_close(tensors[5], x * inv * scale + bias)

    def test_rmsnorm_backward_matches_autograd(self) -> None:
        x = (
            torch.arange(24, dtype=torch.float32).reshape(2, 3, 4) / 10
        ).requires_grad_()
        scale = torch.tensor([1.0, 0.5, 2.0, -1.0], requires_grad=True)
        dy = torch.linspace(-0.2, 0.3, steps=24).reshape(2, 3, 4)
        y = x * torch.rsqrt(x.square().mean(dim=2, keepdim=True) + 1e-5) * scale
        y.backward(dy)

        inv = torch.rsqrt(x.detach().square().mean(dim=2, keepdim=True) + 1e-5)
        graph_json = {
            "tensors": [
                {"uid": 5, "dims": [2, 3, 4]},
                {"uid": 6, "dims": [4]},
                {"uid": 7, "dims": [4]},
            ],
            "nodes": [
                {
                    "type": "RMSNormBackwardAttributes",
                    "inputs": {
                        "dy_tensor_uid": 1,
                        "x_tensor_uid": 2,
                        "scale_tensor_uid": 3,
                        "inv_rms_tensor_uid": 4,
                    },
                    "outputs": {
                        "dx_tensor_uid": 5,
                        "dscale_tensor_uid": 6,
                        "dbias_tensor_uid": 7,
                    },
                }
            ],
        }
        tensors = {1: dy, 2: x.detach(), 3: scale.detach(), 4: inv}

        pytorch_ops.execute_graph(graph_json, tensors)

        torch.testing.assert_close(tensors[5], x.grad)
        torch.testing.assert_close(tensors[6], scale.grad)
        torch.testing.assert_close(tensors[7], dy.sum(dim=(0, 1)))

    def test_rmsnorm_backward_rejects_non_fp32_inv_rms(self) -> None:
        # hip-kernel-provider hard-requires fp32 inv_rms; a bf16 saved stat is
        # inapplicable rather than silently promoted.
        x = torch.randn(2, 3, 4)
        scale = torch.randn(4)
        dy = torch.randn(2, 3, 4)
        inv = torch.rsqrt(x.square().mean(dim=2, keepdim=True) + 1e-5).to(
            torch.bfloat16
        )
        graph_json = {
            "tensors": [{"uid": 5, "dims": [2, 3, 4]}, {"uid": 6, "dims": [4]}],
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
            ],
        }
        tensors = {1: dy, 2: x, 3: scale, 4: inv}

        with pytest.raises(UnsupportedGraphError, match="inv_rms"):
            pytorch_ops.execute_graph(graph_json, tensors)

    def test_batchnorm_variance_ext_uses_builtin_batch_norm(self) -> None:
        x = torch.randn(2, 3, 4, 4)
        mean = torch.randn(3)
        variance = torch.rand(3) + 0.5
        scale = torch.randn(3)
        bias = torch.randn(3)
        graph_json = {
            "tensors": [{"uid": 7, "dims": [2, 3, 4, 4]}],
            "nodes": [
                {
                    "type": "BatchnormInferenceAttributesVarianceExt",
                    "inputs": {
                        "x_tensor_uid": 1,
                        "mean_tensor_uid": 2,
                        "variance_tensor_uid": 3,
                        "scale_tensor_uid": 4,
                        "bias_tensor_uid": 5,
                        "epsilon_tensor_uid": 6,
                    },
                    "outputs": {"y_tensor_uid": 7},
                }
            ],
        }
        tensors = {
            1: x,
            2: mean.reshape(1, 3, 1, 1),
            3: variance.reshape(1, 3, 1, 1),
            4: scale.reshape(1, 3, 1, 1),
            5: bias.reshape(1, 3, 1, 1),
            6: torch.tensor([1e-4]),
        }

        pytorch_ops.execute_graph(graph_json, tensors)

        expected = torch.nn.functional.batch_norm(
            x, mean, variance, weight=scale, bias=bias, training=False, eps=1e-4
        )
        torch.testing.assert_close(tensors[7], expected)
        # Uses the PyTorch batchnorm primitive, so it is not flagged as manual.
        assert pytorch_ops.get_reference_warnings(graph_json) == []

    @pytest.mark.parametrize(
        "mode,expected",
        [
            ("ADD", torch.tensor([1.0])),
            ("MUL", torch.tensor([0.0])),
            ("MIN", torch.tensor([-5.0])),
            ("MAX", torch.tensor([4.0])),
            ("AMAX", torch.tensor([5.0])),
            ("AVG", torch.tensor([1.0 / 6.0])),
            ("NORM1", torch.tensor([15.0])),
            ("NORM2", torch.tensor([(55.0) ** 0.5])),
            ("MUL_NO_ZEROS", torch.tensor([120.0])),
        ],
    )
    def test_reduction_modes_match_torch(
        self, mode: str, expected: torch.Tensor
    ) -> None:
        graph_json = {
            "tensors": [{"uid": 2, "dims": [1]}],
            "nodes": [
                {
                    "type": "ReductionAttributes",
                    "inputs": {"in_tensor_uid": 1},
                    "outputs": {"out_tensor_uid": 2},
                    "attributes": {"mode": mode},
                }
            ],
        }
        tensors = {1: torch.tensor([[-2.0, 0.0, 3.0], [4.0, -5.0, 1.0]])}

        pytorch_ops.execute_graph(graph_json, tensors)

        torch.testing.assert_close(tensors[2], expected)

    def test_reduction_accumulates_in_fp32(self) -> None:
        # A bf16 reduction must accumulate in float32 and store at the graph
        # dtype: the result equals the fp32 reduction rounded to bf16, which for a
        # product differs from a low-precision accumulation (104.0 vs 102.5 here).
        x = torch.full((1, 48), 1.1, dtype=torch.bfloat16)
        graph_json = {
            "tensors": [{"uid": 2, "dims": [1, 1]}],
            "nodes": [
                {
                    "type": "ReductionAttributes",
                    "inputs": {"in_tensor_uid": 1},
                    "outputs": {"out_tensor_uid": 2},
                    "attributes": {"mode": "MUL"},
                }
            ],
        }
        tensors = {1: x}

        pytorch_ops.execute_graph(graph_json, tensors)

        expected = x.to(torch.float32).prod(dim=1, keepdim=True).to(torch.bfloat16)
        assert tensors[2].dtype == torch.bfloat16
        assert tensors[2] != x.prod(dim=1, keepdim=True)  # not naive bf16 accumulation
        torch.testing.assert_close(tensors[2], expected)

    def test_resample_maxpool_matches_torch_and_indices(self) -> None:
        x = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)
        graph_json = {
            "tensors": [
                {"uid": 2, "dims": [1, 1, 2, 2]},
                {"uid": 3, "dims": [1, 1, 2, 2]},
            ],
            "nodes": [
                {
                    "type": "ResampleFwdAttributes",
                    "inputs": {"x_tensor_uid": 1},
                    "outputs": {"y_tensor_uid": 2, "index_tensor_uid": 3},
                    "attributes": {
                        "window": [2, 2],
                        "stride": [2, 2],
                        "pre_padding": [0, 0],
                        "post_padding": [0, 0],
                        "resample_mode": "MAXPOOL",
                        "padding_mode": "NEG_INF_PAD",
                    },
                }
            ],
        }
        tensors = {1: x}

        pytorch_ops.execute_graph(graph_json, tensors)

        expected, indices = torch.nn.functional.max_pool2d(
            x, kernel_size=(2, 2), stride=(2, 2), return_indices=True
        )
        torch.testing.assert_close(tensors[2], expected)
        torch.testing.assert_close(tensors[3], indices)

    def test_resample_avgpool_asymmetric_exclude_matches_valid_count(self) -> None:
        x = torch.arange(1, 6, dtype=torch.float32).reshape(1, 1, 5)
        graph_json = {
            "tensors": [{"uid": 2, "dims": [1, 1, 2]}],
            "nodes": [
                {
                    "type": "ResampleFwdAttributes",
                    "inputs": {"x_tensor_uid": 1},
                    "outputs": {"y_tensor_uid": 2},
                    "attributes": {
                        "pre_padding": [1],
                        "post_padding": [0],
                        "window": [3],
                        "stride": [2],
                        "resample_mode": "AVGPOOL_EXCLUDE_PADDING",
                        "padding_mode": "ZERO_PAD",
                    },
                }
            ],
        }
        tensors = {1: x}

        pytorch_ops.execute_graph(graph_json, tensors)

        torch.testing.assert_close(tensors[2], torch.tensor([[[1.5, 3.0]]]))

    def test_reference_warnings_describe_manual_paths(self) -> None:
        graph_json = {
            "tensors": [
                {"uid": 1, "dims": [2, 3, 4]},
                {"uid": 2, "dims": [4]},
                {"uid": 8, "dims": [1, 1, 5]},
            ],
            "nodes": [
                {
                    "name": "ln",
                    "type": "LayernormAttributes",
                    "inputs": {
                        "x_tensor_uid": 1,
                        "scale_tensor_uid": 2,
                        "bias_tensor_uid": 2,
                        "epsilon_tensor_uid": 3,
                    },
                    "outputs": {"y_tensor_uid": 4, "mean_tensor_uid": 5},
                },
                {
                    "name": "rms_bwd",
                    "type": "RMSNormBackwardAttributes",
                    "inputs": {
                        "dy_tensor_uid": 1,
                        "x_tensor_uid": 1,
                        "scale_tensor_uid": 2,
                        "inv_rms_tensor_uid": 6,
                    },
                    "outputs": {"dx_tensor_uid": 4, "dscale_tensor_uid": 2},
                },
                {
                    "name": "mul_no_zeros",
                    "type": "ReductionAttributes",
                    "inputs": {"in_tensor_uid": 1},
                    "outputs": {"out_tensor_uid": 7},
                    "attributes": {"mode": "MUL_NO_ZEROS"},
                },
                {
                    "name": "avgpool",
                    "type": "ResampleFwdAttributes",
                    "inputs": {"x_tensor_uid": 8},
                    "outputs": {"y_tensor_uid": 9},
                    "attributes": {
                        "pre_padding": [1],
                        "post_padding": [0],
                        "window": [3],
                        "stride": [2],
                        "resample_mode": "AVGPOOL_EXCLUDE_PADDING",
                        "padding_mode": "ZERO_PAD",
                    },
                },
                {
                    "name": "sdpa_bwd",
                    "type": "SdpaBackwardAttributes",
                    "inputs": {
                        "q_tensor_uid": 1,
                        "k_tensor_uid": 1,
                        "v_tensor_uid": 1,
                        "o_tensor_uid": 1,
                        "do_tensor_uid": 1,
                        "stats_tensor_uid": 2,
                    },
                    "outputs": {
                        "dq_tensor_uid": 1,
                        "dk_tensor_uid": 1,
                        "dv_tensor_uid": 1,
                    },
                },
            ],
        }

        warnings = pytorch_ops.get_reference_warnings(graph_json)

        assert len(warnings) == 3
        assert all("not solely built-in PyTorch operator time" in w for w in warnings)
        assert not any("LayernormAttributes" in w for w in warnings)
        assert any("RMSNormBackwardAttributes" in w for w in warnings)
        assert any("MUL_NO_ZEROS" in w for w in warnings)
        assert any("AVGPOOL_EXCLUDE_PADDING" in w for w in warnings)
        # The backward runs a fused SDPA kernel on a GPU, so it adds no warning.
        assert not any("SdpaBackwardAttributes" in w for w in warnings)

    def test_sdpa_forward_warns_for_unexpressible_features(self) -> None:
        """Paged KV, sliding windows, bottom-right causal, sinks and Hk != Hv
        each make the row time a workaround. Plain GQA does not."""

        def node(name, k_uid, v_uid, **extra):
            inputs = {"q_tensor_uid": 1, "k_tensor_uid": k_uid, "v_tensor_uid": v_uid}
            inputs.update(extra.pop("inputs", {}))
            return {
                "name": name,
                "type": "SdpaAttributes",
                "inputs": inputs,
                "outputs": {"o_tensor_uid": 9},
                "attributes": extra,
            }

        graph_json = {
            "tensors": [
                {"uid": 1, "dims": [1, 8, 4, 16], "data_type": "float"},
                {"uid": 2, "dims": [1, 2, 4, 16], "data_type": "float"},
                {"uid": 3, "dims": [1, 1, 4, 16], "data_type": "float"},
            ],
            "nodes": [
                node("gqa", 2, 2, causal_mask=True),
                node("window", 2, 2, left_bound=3, right_bound=0),
                node("hk_ne_hv", 2, 3),
                node("paged", 2, 2, inputs={"page_table_k_tensor_uid": 5}),
                node("bottom_right", 2, 2, causal_mask_bottom_right=True),
                node("sink", 2, 2, inputs={"sink_token_tensor_uid": 6}),
                node("alibi", 2, 2, causal_mask=True, alibi_mask=True),
                node(
                    "varlen",
                    2,
                    2,
                    inputs={"seq_len_q_tensor_uid": 7, "seq_len_kv_tensor_uid": 8},
                ),
                node(
                    "bias_causal",
                    2,
                    2,
                    causal_mask=True,
                    inputs={"attn_mask_tensor_uid": 10},
                ),
            ],
        }

        warnings = pytorch_ops.get_reference_warnings(graph_json)

        flagged = {w.split(":")[0]: w for w in warnings}
        assert set(flagged) == {
            "window",
            "hk_ne_hv",
            "paged",
            "bottom_right",
            "sink",
            "varlen",
            "alibi",
            "bias_causal",
        }
        assert "sliding-window" in flagged["window"]
        assert "enable_gqa cannot express" in flagged["hk_ne_hv"]
        assert "paged SDPA" in flagged["paged"]
        assert "bottom-right" in flagged["bottom_right"]
        assert "attention-sink" in flagged["sink"]
        assert "own SDPA call" in flagged["varlen"]
        assert "ALiBi" in flagged["alibi"]
        assert "attn_mask combined with a causal mask" in flagged["bias_causal"]

    def test_sdpa_forward_warns_for_an_explicit_dropout_mask(self) -> None:
        """PyTorch SDPA takes no dropout mask, so the row times separate ops."""
        graph_json = {
            "tensors": [
                {"uid": uid, "dims": dims, "data_type": "float"}
                for uid, dims in (
                    (1, [1, 2, 4, 16]),
                    (2, [1, 2, 4, 16]),
                    (3, [1, 2, 4, 16]),
                    (4, [1, 2, 4, 16]),
                    (5, [1, 2, 4, 4]),
                    (6, [1]),
                )
            ],
            "nodes": [
                {
                    "name": "dropout",
                    "type": "SdpaAttributes",
                    "inputs": {
                        "q_tensor_uid": 1,
                        "k_tensor_uid": 2,
                        "v_tensor_uid": 3,
                        "dropout_mask_tensor_uid": 5,
                        "dropout_scale_tensor_uid": 6,
                    },
                    "outputs": {"o_tensor_uid": 4},
                    "attributes": {"dropout_probability": None},
                }
            ],
        }

        warnings = pytorch_ops.get_reference_warnings(graph_json)

        assert len(warnings) == 1
        assert "dropout mask" in warnings[0]

    def test_builtin_rmsnorm_reference_has_no_warning_when_available(self) -> None:
        graph_json = {
            "tensors": [{"uid": 1, "dims": [2, 3, 4]}, {"uid": 2, "dims": [4]}],
            "nodes": [
                {
                    "type": "RMSNormAttributes",
                    "inputs": {
                        "x_tensor_uid": 1,
                        "scale_tensor_uid": 2,
                        "epsilon_tensor_uid": 3,
                    },
                    "outputs": {"y_tensor_uid": 4},
                }
            ],
        }

        warnings = pytorch_ops.get_reference_warnings(graph_json)

        if hasattr(torch.nn.functional, "rms_norm"):
            assert warnings == []
        else:
            assert warnings

    @staticmethod
    def _sdpa_autograd_reference(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        do: torch.Tensor,
        scale: float,
        causal: bool,
        repeat_k: int,
        repeat_v: int,
        keep: "torch.Tensor | None" = None,
    ):
        q_g = q.clone().requires_grad_()
        k_g = k.clone().requires_grad_()
        v_g = v.clone().requires_grad_()
        k_e = k_g.repeat_interleave(repeat_k, dim=1) if repeat_k > 1 else k_g
        v_e = v_g.repeat_interleave(repeat_v, dim=1) if repeat_v > 1 else v_g
        scores = (q_g @ k_e.transpose(-2, -1)) * scale
        if causal:
            keep = torch.ones(
                scores.shape[-2], scores.shape[-1], dtype=torch.bool
            ).tril()
        if keep is not None:
            scores = scores.masked_fill(~keep, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out = probs @ v_e
        lse = torch.logsumexp(scores, dim=-1, keepdim=True)
        out.backward(do)
        return out.detach(), lse.detach(), q_g.grad, k_g.grad, v_g.grad

    @staticmethod
    def _run_sdpa_backward(q, k, v, o, do, stats, attrs):
        graph_json = {
            "tensors": [
                {"uid": 10, "dims": list(q.shape)},
                {"uid": 11, "dims": list(k.shape)},
                {"uid": 12, "dims": list(v.shape)},
            ],
            "nodes": [
                {
                    "type": "SdpaBackwardAttributes",
                    "inputs": {
                        "q_tensor_uid": 1,
                        "k_tensor_uid": 2,
                        "v_tensor_uid": 3,
                        "o_tensor_uid": 4,
                        "do_tensor_uid": 5,
                        "stats_tensor_uid": 6,
                    },
                    "outputs": {
                        "dq_tensor_uid": 10,
                        "dk_tensor_uid": 11,
                        "dv_tensor_uid": 12,
                    },
                    "attributes": attrs,
                }
            ],
        }
        tensors = {1: q, 2: k, 3: v, 4: o, 5: do, 6: stats}
        pytorch_ops.execute_graph(graph_json, tensors)
        return tensors[10], tensors[11], tensors[12]

    @pytest.mark.parametrize("causal", [False, True])
    def test_sdpa_backward_matches_autograd_with_consistent_stats(
        self, causal: bool
    ) -> None:
        torch.manual_seed(0)
        scale = 1.0 / (8**0.5)
        q = torch.randn(2, 3, 5, 8)
        k = torch.randn(2, 3, 5, 8)
        v = torch.randn(2, 3, 5, 8)
        do = torch.randn(2, 3, 5, 8)
        o, lse, dq_ref, dk_ref, dv_ref = self._sdpa_autograd_reference(
            q, k, v, do, scale, causal, 1, 1
        )

        attrs = {"attn_scale_value": scale}
        if causal:
            attrs["causal_mask"] = True
        dq, dk, dv = self._run_sdpa_backward(q, k, v, o, do, lse, attrs)

        torch.testing.assert_close(dq, dq_ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(dk, dk_ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(dv, dv_ref, rtol=1e-4, atol=1e-4)

    @settings(derandomize=True, max_examples=20, deadline=None)
    @given(
        batch=st.integers(1, 3),
        repeats=st.integers(1, 3),
        keys=st.integers(2, 8),
        dqk=st.integers(1, 8),
        dv=st.integers(1, 8),
    )
    def test_single_query_backward_matches_matmul_autograd(
        self, batch, repeats, keys, dqk, dv
    ):
        rng = torch.Generator().manual_seed(4)
        q = torch.randn(batch, 2 * repeats, 1, dqk, generator=rng)
        k = torch.randn(batch, 2, keys, dqk, generator=rng)
        v = torch.randn(batch, 2, keys, dv, generator=rng)
        do = torch.randn(batch, 2 * repeats, 1, dv, generator=rng)
        scale = dqk**-0.5
        o, stats, *expected = self._sdpa_autograd_reference(
            q, k, v, do, scale, False, repeats, repeats
        )
        matmul = torch.matmul

        def reject_outer_product(a, b):
            if a.shape[-1] == b.shape[-2] == 1 and a.shape[-2] == keys:
                raise AssertionError(
                    "single-query backward used an outer-product matmul"
                )
            return matmul(a, b)

        with patch.object(torch, "matmul", reject_outer_product):
            actual = self._run_sdpa_backward(
                q, k, v, o, do, stats, {"attn_scale_value": scale}
            )
        for grad, reference in zip(actual, expected):
            torch.testing.assert_close(grad, reference, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize(
        "d_qk, d_v, flash_qk, flash_v, kv_heads, fallback",
        [
            (60, 60, 64, 64, 2, False),
            (100, 100, 104, 104, 1, False),
            (61, 61, 64, 64, 1, True),
            (61, 61, 72, 72, 2, False),
            (60, 64, 64, 64, 2, False),
            (64, 60, 64, 64, 2, False),
            (64, 64, 64, 64, 2, False),
        ],
    )
    def test_flash_backward_uses_padded_operands_and_returns_original_dims(
        self, monkeypatch, d_qk, d_v, flash_qk, flash_v, kv_heads, fallback
    ) -> None:
        from dnn_benchmarking.execution.pytorch_ops.handlers import sdpa

        q = torch.full((1, 2, 3, d_qk), 1.0)
        k = torch.full((1, kv_heads, 5, d_qk), 2.0)
        v = torch.full((1, kv_heads, 5, d_v), 3.0)
        o = torch.full((1, 2, 3, d_v), 4.0)
        do = torch.full_like(o, 5.0)
        stats = torch.full((1, 2, 3, 1), 6.0)
        probe_output = torch.full((1, 3, 2, flash_v), -1.0).transpose(1, 2)
        probe_stats = torch.full((1, 2, 3), -2.0)
        rep = q.shape[1] // kv_heads
        k_kernel = k.repeat_interleave(rep, dim=1) if fallback else k
        v_kernel = v.repeat_interleave(rep, dim=1) if fallback else v

        def pad(tensor, width):
            return torch.nn.functional.pad(tensor, (0, width - tensor.shape[-1]))

        class FlashAttention(torch.autograd.Function):
            @staticmethod
            def forward(ctx, query, key, value):
                ctx._saved_query = pad(query, flash_qk)
                ctx._saved_key = pad(key, flash_qk)
                ctx._saved_value = pad(value, flash_v)
                ctx._saved_output = probe_output.detach()
                ctx._saved_logsumexp = probe_stats
                ctx._saved_cum_seq_q = ctx._saved_cum_seq_k = None
                ctx._saved_max_q, ctx._saved_max_k = 3, 5
                ctx._saved_is_causal = False
                ctx._saved_rng_state = ctx._saved_unused = None
                return probe_output

        def backward_probe(q_arg, k_arg, v_arg, mask, causal, scale, enable_gqa):
            if fallback and enable_gqa:
                return probe_output
            out = FlashAttention.apply(q_arg.detach().requires_grad_(), k_arg, v_arg)
            return out if d_v == flash_v else out[..., :d_v]

        def aten(do_arg, q_arg, k_arg, v_arg, o_arg, lse, *args, scale):
            assert scale == 0.125
            assert o_arg.stride() == probe_output.stride()
            for original, operand, width in (
                (q, q_arg, flash_qk),
                (k_kernel, k_arg, flash_qk),
                (v_kernel, v_arg, flash_v),
                (o, o_arg, flash_v),
                (do, do_arg, flash_v),
            ):
                assert operand.shape == (*original.shape[:-1], width)
                torch.testing.assert_close(operand[..., : original.shape[-1]], original)
                assert torch.count_nonzero(operand[..., original.shape[-1] :]) == 0
            if d_qk == flash_qk and d_v == flash_v:
                assert q_arg is q and k_arg is k and v_arg is v and do_arg is do
            torch.testing.assert_close(lse, stats[..., 0])
            return q_arg + 10, k_arg + 20, v_arg + 30

        monkeypatch.setattr(sdpa, "_backward_probe", backward_probe)
        monkeypatch.setattr(
            torch.ops.aten,
            "_scaled_dot_product_flash_attention_backward",
            MagicMock(
                side_effect=aten,
                default=torch.ops.aten._scaled_dot_product_flash_attention_backward.default,
            ),
        )

        backward = sdpa._prepare_fused_backward(
            q, k, v, o, do, stats, None, False, 0.125, rep, rep, False
        )
        expected_rep = rep if fallback else 1
        assert (backward.rep_k, backward.rep_v) == (expected_rep, expected_rep)
        with patch.object(torch.nn.functional, "pad", side_effect=AssertionError):
            dq, dk, dv = backward.call()
        torch.testing.assert_close(dq, q + 10)
        torch.testing.assert_close(
            sdpa._sum_head_groups(dk, backward.rep_k), (k + 20) * expected_rep
        )
        torch.testing.assert_close(
            sdpa._sum_head_groups(dv, backward.rep_v), (v + 30) * expected_rep
        )

    def test_sdpa_backward_gqa_matches_autograd(self) -> None:
        torch.manual_seed(1)
        scale = 1.0 / (8**0.5)
        q = torch.randn(2, 4, 5, 8)
        k = torch.randn(2, 2, 5, 8)
        v = torch.randn(2, 2, 5, 8)
        do = torch.randn(2, 4, 5, 8)
        o, lse, dq_ref, dk_ref, dv_ref = self._sdpa_autograd_reference(
            q, k, v, do, scale, False, 2, 2
        )

        dq, dk, dv = self._run_sdpa_backward(
            q, k, v, o, do, lse, {"attn_scale_value": scale}
        )

        torch.testing.assert_close(dq, dq_ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(dk, dk_ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(dv, dv_ref, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("causal", [False, True])
    def test_sdpa_across_query_blocks_matches_autograd(
        self, causal: bool, monkeypatch
    ) -> None:
        """150 query rows span three 64-row blocks, the last one partial; the
        causal mask must use absolute query indices in every block."""
        from dnn_benchmarking.execution.pytorch_ops.handlers import sdpa

        # Scores of one query row: 4 heads x 150 keys x 4 bytes.
        monkeypatch.setattr(sdpa, "_SCORE_BLOCK_BYTES", 64 * 4 * 150 * 4)
        torch.manual_seed(3)
        scale = 1.0 / (8**0.5)
        q = torch.randn(1, 4, 150, 8)
        k = torch.randn(1, 2, 150, 8)
        v = torch.randn(1, 2, 150, 8)
        do = torch.randn(1, 4, 150, 8)
        o, lse, dq_ref, dk_ref, dv_ref = self._sdpa_autograd_reference(
            q, k, v, do, scale, causal, 2, 2
        )
        attrs = {"attn_scale_value": scale, "causal_mask": causal}

        dq, dk, dv = self._run_sdpa_backward(q, k, v, o, do, lse, attrs)
        forward = {1: q, 2: k, 3: v}
        pytorch_ops.execute_graph(
            {
                "nodes": [
                    {
                        "type": "SdpaAttributes",
                        "inputs": {
                            "q_tensor_uid": 1,
                            "k_tensor_uid": 2,
                            "v_tensor_uid": 3,
                        },
                        "outputs": {"o_tensor_uid": 4, "stats_tensor_uid": 5},
                        "attributes": attrs,
                    }
                ]
            },
            forward,
        )

        torch.testing.assert_close(forward[5], lse, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(dq, dq_ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(dk, dk_ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(dv, dv_ref, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize(
        "attrs, sink, bottom_right, width",
        [
            ({"causal_mask": True}, True, False, None),
            ({"causal_mask_bottom_right": True}, False, True, None),
            ({"left_bound": 21, "right_bound": 0}, False, False, 21),
            ({"left_bound": 21, "right_bound": 0}, True, False, 21),
        ],
        ids=["sink-causal", "bottom-right", "window", "sink-window"],
    )
    def test_sdpa_masks_and_sink_across_query_blocks(
        self, attrs, sink, bottom_right, width, monkeypatch
    ) -> None:
        """150 query rows span three 64-row blocks; every block must see its
        own rows of the mask. 170 keys make bottom-right differ from top-left."""
        from dnn_benchmarking.execution.pytorch_ops.handlers import sdpa

        # Scores of one query row: 2 heads x 170 keys x 4 bytes.
        monkeypatch.setattr(sdpa, "_SCORE_BLOCK_BYTES", 64 * 2 * 170 * 4)
        torch.manual_seed(7)
        scale = 1.0 / (8**0.5)
        q_len, kv_len = 150, 170
        q = torch.randn(1, 2, q_len, 8)
        k = torch.randn(1, 2, kv_len, 8)
        v = torch.randn(1, 2, kv_len, 8)
        sink_logits = torch.tensor([0.5, 2.0])
        inputs = {"q_tensor_uid": 1, "k_tensor_uid": 2, "v_tensor_uid": 3}
        tensors = {1: q, 2: k, 3: v}
        if sink:
            inputs["sink_token_tensor_uid"] = 6
            tensors[6] = sink_logits

        pytorch_ops.execute_graph(
            {
                "nodes": [
                    {
                        "type": "SdpaAttributes",
                        "inputs": inputs,
                        "outputs": {"o_tensor_uid": 4, "stats_tensor_uid": 5},
                        "attributes": {"attn_scale_value": scale, **attrs},
                    }
                ]
            },
            tensors,
        )

        # Full-matrix float64 reference; the sink logit joins the softmax
        # denominator only.
        scores = (q.double() @ k.double().transpose(-2, -1)) * scale
        rows = torch.arange(q_len).unsqueeze(-1)
        diagonal = rows + (kv_len - q_len if bottom_right else 0)
        cols = torch.arange(kv_len).unsqueeze(0)
        keep = cols <= diagonal
        if width is not None:
            keep &= cols > diagonal - width
        scores = scores.masked_fill(~keep, float("-inf"))
        log_denom = torch.logsumexp(scores, dim=-1, keepdim=True)
        if sink:
            log_denom = torch.logaddexp(
                log_denom, sink_logits.double().reshape(1, 2, 1, 1)
            )
        expected_o = torch.exp(scores - log_denom) @ v.double()

        torch.testing.assert_close(
            tensors[4].double(), expected_o, rtol=1e-4, atol=1e-4
        )
        torch.testing.assert_close(tensors[5].double(), log_denom, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("masked", [False, True])
    def test_stats_fallback_across_query_blocks(self, masked, monkeypatch) -> None:
        """The log-sum-exp the kernel did not save is computed block by block;
        each block must see its own rows of the additive mask."""
        from dnn_benchmarking.execution.pytorch_ops.handlers import sdpa

        torch.manual_seed(5)
        q_len, kv_len, scale = 150, 170, 0.25
        q = torch.randn(1, 2, q_len, 8)
        k_t = torch.randn(1, 2, 8, kv_len)
        mask = None
        if masked:
            mask = torch.zeros(q_len, kv_len)
            mask[torch.rand(q_len, kv_len) < 0.3] = float("-inf")
            mask[:, 0] = 0.0  # every row keeps a key
        scores = (q @ k_t) * scale
        expected = torch.logsumexp(
            scores if mask is None else scores + mask, dim=-1, keepdim=True
        )

        # Scores of one query row: 2 heads x 170 keys x 4 bytes; 64 rows a block.
        monkeypatch.setattr(sdpa, "_SCORE_BLOCK_BYTES", 64 * 2 * kv_len * 4)
        assert len(sdpa._query_blocks(q, kv_len)) == 3
        torch.testing.assert_close(
            sdpa._sdpa_stats(q, k_t, mask, scale), expected, rtol=1e-5, atol=1e-5
        )

    def test_sdpa_backward_consumes_stats_input(self) -> None:
        torch.manual_seed(2)
        scale = 1.0 / (8**0.5)
        q = torch.randn(1, 2, 4, 8)
        k = torch.randn(1, 2, 4, 8)
        v = torch.randn(1, 2, 4, 8)
        do = torch.randn(1, 2, 4, 8)
        o, lse, _, _, _ = self._sdpa_autograd_reference(q, k, v, do, scale, False, 1, 1)

        dq_true, _, _ = self._run_sdpa_backward(
            q, k, v, o, do, lse, {"attn_scale_value": scale}
        )
        dq_shift, _, _ = self._run_sdpa_backward(
            q, k, v, o, do, lse + 0.5, {"attn_scale_value": scale}
        )

        # hipDNN consumes stats verbatim (no renormalization); perturbing it must
        # change the gradient, which is exactly why autograd cannot be used.
        assert (dq_true - dq_shift).abs().max().item() > 1e-3

    def test_sdpa_backward_rejects_dbias_without_bias(self) -> None:
        """hipDNN's dBias is the gradient of the attn_mask bias, so a graph
        without a bias has no dBias to compute."""
        q = torch.randn(1, 1, 2, 4)
        graph_json = {
            "tensors": [{"uid": 10, "dims": [1, 1, 2, 4]}],
            "nodes": [
                {
                    "type": "SdpaBackwardAttributes",
                    "inputs": {
                        "q_tensor_uid": 1,
                        "k_tensor_uid": 2,
                        "v_tensor_uid": 3,
                        "o_tensor_uid": 4,
                        "do_tensor_uid": 5,
                        "stats_tensor_uid": 6,
                    },
                    "outputs": {
                        "dq_tensor_uid": 10,
                        "dk_tensor_uid": 11,
                        "dv_tensor_uid": 12,
                        "dbias_tensor_uid": 13,
                    },
                }
            ],
        }
        stats = torch.zeros(1, 1, 2, 1)
        with pytest.raises(UnsupportedGraphError, match="dBias"):
            pytorch_ops.execute_graph(
                graph_json, {1: q, 2: q, 3: q, 4: q, 5: q, 6: stats}
            )

    def test_sdpa_backward_rejects_dbias_dims_other_than_the_bias_dims(self) -> None:
        """hipDNN's dBias has the dims of the bias (isSupportedSdpaBwdNode).
        A dBias at the full score shape for a broadcast bias is declined, not
        filled with a gradient summed to other dims."""
        q = torch.randn(1, 1, 2, 4)
        graph_json = {
            "tensors": [
                {"uid": 7, "dims": [1, 1, 1, 2]},
                {"uid": 13, "dims": [1, 1, 2, 2]},
            ],
            "nodes": [
                {
                    "type": "SdpaBackwardAttributes",
                    "inputs": {
                        "q_tensor_uid": 1,
                        "k_tensor_uid": 2,
                        "v_tensor_uid": 3,
                        "o_tensor_uid": 4,
                        "do_tensor_uid": 5,
                        "stats_tensor_uid": 6,
                        "attn_mask_tensor_uid": 7,
                    },
                    "outputs": {
                        "dq_tensor_uid": 10,
                        "dk_tensor_uid": 11,
                        "dv_tensor_uid": 12,
                        "dbias_tensor_uid": 13,
                    },
                }
            ],
        }
        stats = torch.zeros(1, 1, 2, 1)
        bias = torch.zeros(1, 1, 1, 2)
        with pytest.raises(UnsupportedGraphError):
            pytorch_ops.execute_graph(
                graph_json, {1: q, 2: q, 3: q, 4: q, 5: q, 6: stats, 7: bias}
            )

    @pytest.mark.parametrize(
        "bias_dims",
        [(1, 4, 6, 7), (2, 1, 6, 7), (2, 4, 1, 7), (6, 7), (2, 4, 6, 7)],
        ids=["shared-batch", "shared-heads", "per-key", "rank2", "full"],
    )
    @pytest.mark.parametrize(
        "attrs, keep",
        [
            ({}, lambda i, j: True),
            ({"causal_mask": True}, lambda i, j: j <= i),
            ({"left_bound": 3, "right_bound": 0}, lambda i, j: i - 2 <= j <= i),
            ({"causal_mask_bottom_right": True}, lambda i, j: j <= i + 1),
            ({"causal_mask": True, "alibi_mask": True}, lambda i, j: j <= i),
        ],
        ids=["no-band", "causal", "window", "bottom-right", "alibi-causal"],
    )
    def test_sdpa_backward_dbias_matches_float64(
        self, bias_dims, attrs, keep, monkeypatch
    ) -> None:
        """dBias is dS = P * (dP - D) before the scale, summed over each
        broadcast bias dim (hipDNN CpuFpReferenceSdpa::backward). GQA graph,
        three query blocks of two rows each."""
        from dnn_benchmarking.execution.pytorch_ops.handlers import sdpa
        from dnn_benchmarking.metrics.analytical.sdpa import alibi_slopes

        batch, heads_q, heads_kv, q_len, kv_len, dim = 2, 4, 2, 6, 7, 8
        # Scores of one query row: 2 batches x 4 heads x 7 keys x 4 bytes.
        monkeypatch.setattr(
            sdpa, "_SCORE_BLOCK_BYTES", 2 * batch * heads_q * kv_len * 4
        )
        torch.manual_seed(11)
        scale = dim**-0.5
        q = torch.randn(batch, heads_q, q_len, dim)
        k = torch.randn(batch, heads_kv, kv_len, dim)
        v = torch.randn(batch, heads_kv, kv_len, dim)
        do = torch.randn(batch, heads_q, q_len, dim)
        bias = torch.randn(bias_dims)

        # Float64 autograd oracle: the bias broadcasts, so its gradient sums
        # over every broadcast dim.
        q64, k64, v64, bias64 = (t.double().requires_grad_() for t in (q, k, v, bias))
        k_e = k64.repeat_interleave(heads_q // heads_kv, dim=1)
        v_e = v64.repeat_interleave(heads_q // heads_kv, dim=1)
        scores = (q64 @ k_e.transpose(-2, -1)) * scale + bias64
        rows = torch.arange(q_len, dtype=torch.float64).unsqueeze(-1)
        cols = torch.arange(kv_len, dtype=torch.float64).unsqueeze(0)
        if attrs.get("alibi_mask"):
            slopes = torch.from_numpy(alibi_slopes(heads_q)).reshape(heads_q, 1, 1)
            scores = scores + (cols - rows) * slopes
        visible = torch.tensor(
            [[keep(i, j) for j in range(kv_len)] for i in range(q_len)]
        )
        scores = scores.masked_fill(~visible, float("-inf"))
        lse = torch.logsumexp(scores, dim=-1, keepdim=True)
        out = torch.softmax(scores, dim=-1) @ v_e
        out.backward(do.double())

        graph_json = {
            "tensors": [
                {"uid": 7, "dims": list(bias_dims)},
                {"uid": 13, "dims": list(bias_dims)},
            ],
            "nodes": [
                {
                    "type": "SdpaBackwardAttributes",
                    "inputs": {
                        "q_tensor_uid": 1,
                        "k_tensor_uid": 2,
                        "v_tensor_uid": 3,
                        "o_tensor_uid": 4,
                        "do_tensor_uid": 5,
                        "stats_tensor_uid": 6,
                        "attn_mask_tensor_uid": 7,
                    },
                    "outputs": {
                        "dq_tensor_uid": 10,
                        "dk_tensor_uid": 11,
                        "dv_tensor_uid": 12,
                        "dbias_tensor_uid": 13,
                    },
                    "attributes": {"attn_scale_value": scale, **attrs},
                }
            ],
        }
        tensors = {
            1: q,
            2: k,
            3: v,
            4: out.detach().float(),
            5: do,
            6: lse.detach().float(),
            7: bias,
        }
        pytorch_ops.execute_graph(graph_json, tensors)

        assert tensors[13].shape == bias.shape
        torch.testing.assert_close(
            tensors[13].double(), bias64.grad, rtol=1e-4, atol=1e-5
        )
        torch.testing.assert_close(tensors[10].double(), q64.grad, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(tensors[11].double(), k64.grad, rtol=1e-4, atol=1e-5)

    @pytest.mark.parametrize(
        "optional_inputs,attributes,match",
        [
            (("cu_seq_len_q_tensor_uid",), {}, "cu_seq_len_q_tensor_uid"),
            (("page_table_k_tensor_uid",), {}, "page_table_k_tensor_uid"),
        ],
    )
    def test_sdpa_backward_rejects_forward_only_features(
        self, optional_inputs, attributes, match
    ) -> None:
        inputs = {
            "q_tensor_uid": 1,
            "k_tensor_uid": 2,
            "v_tensor_uid": 3,
            "o_tensor_uid": 4,
            "do_tensor_uid": 5,
            "stats_tensor_uid": 6,
        }
        for uid, key in enumerate(optional_inputs, start=7):
            inputs[key] = uid
        graph_json = {
            "nodes": [
                {
                    "type": "SdpaBackwardAttributes",
                    "inputs": inputs,
                    "outputs": {
                        "dq_tensor_uid": 10,
                        "dk_tensor_uid": 11,
                        "dv_tensor_uid": 12,
                    },
                    "attributes": attributes,
                }
            ]
        }

        with pytest.raises(UnsupportedGraphError, match=match):
            pytorch_ops.compile_graph(graph_json)

    @pytest.mark.parametrize(
        "attrs, q_len, kv_len, keep",
        [
            # Bottom-right causal with fewer queries than keys: row i sees
            # keys up to i + (kv_len - q_len).
            ({"causal_mask_bottom_right": True}, 4, 7, lambda i, j: j <= i + 3),
            # Top-left sliding window of 3 keys (left_bound 3).
            ({"left_bound": 3, "right_bound": 0}, 6, 6, lambda i, j: i - 2 <= j <= i),
            # Bottom-right sliding window of 2 keys.
            (
                {
                    "left_bound": 2,
                    "right_bound": 0,
                    "diagonal_alignment": "BOTTOM_RIGHT",
                },
                3,
                6,
                lambda i, j: i + 2 <= j <= i + 3,
            ),
            (
                {"left_bound": 2, "right_bound": 1, "diagonal_alignment": "TOP_LEFT"},
                3,
                6,
                lambda i, j: i - 1 <= j <= i + 1,
            ),
            (
                {
                    "left_bound": 2,
                    "right_bound": 2,
                    "diagonal_alignment": "BOTTOM_RIGHT",
                },
                3,
                6,
                lambda i, j: i + 2 <= j <= i + 5,
            ),
        ],
        ids=[
            "bottom-right",
            "window",
            "bottom-right-window",
            "forward-top",
            "forward-bottom",
        ],
    )
    def test_sdpa_backward_bounds_match_autograd(
        self, attrs, q_len: int, kv_len: int, keep
    ) -> None:
        torch.manual_seed(7)
        scale = 1.0 / (8**0.5)
        q = torch.randn(1, 2, q_len, 8)
        k = torch.randn(1, 2, kv_len, 8)
        v = torch.randn(1, 2, kv_len, 8)
        do = torch.randn(1, 2, q_len, 8)
        visible = torch.tensor(
            [[keep(i, j) for j in range(kv_len)] for i in range(q_len)]
        )
        o, lse, dq_ref, dk_ref, dv_ref = self._sdpa_autograd_reference(
            q, k, v, do, scale, False, 1, 1, keep=visible
        )

        dq, dk, dv = self._run_sdpa_backward(
            q, k, v, o, do, lse, {"attn_scale_value": scale, **attrs}
        )

        torch.testing.assert_close(dq, dq_ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(dk, dk_ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(dv, dv_ref, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize(
        "optional_input",
        ["seed_tensor_uid", "page_table_k_tensor_uid"],
    )
    def test_sdpa_backward_refuses_optional_tensors_under_parameters(
        self, optional_input
    ) -> None:
        # The backward node keeps its attributes under "parameters". A tensor
        # key there is refused like one under "inputs", whichever check owns it.
        graph_json = {
            "nodes": [
                {
                    "type": "SdpaBackwardAttributes",
                    "inputs": {
                        "q_tensor_uid": 1,
                        "k_tensor_uid": 2,
                        "v_tensor_uid": 3,
                        "o_tensor_uid": 4,
                        "do_tensor_uid": 5,
                        "stats_tensor_uid": 6,
                    },
                    "outputs": {
                        "dq_tensor_uid": 10,
                        "dk_tensor_uid": 11,
                        "dv_tensor_uid": 12,
                    },
                    "parameters": {optional_input: 7},
                }
            ]
        }

        with pytest.raises(UnsupportedGraphError, match=optional_input):
            pytorch_ops.compile_graph(graph_json)

    def test_sdpa_backward_independent_kv_heads(self) -> None:
        # Hq == Hk but Hv < Hq: regression for the single-flag GQA bug that
        # skipped V expansion/reduction whenever Hq == Hk.
        torch.manual_seed(3)
        scale = 1.0 / (8**0.5)
        q = torch.randn(2, 4, 5, 8)
        k = torch.randn(2, 4, 5, 8)
        v = torch.randn(2, 1, 5, 8)
        do = torch.randn(2, 4, 5, 8)
        o, lse, dq_ref, dk_ref, dv_ref = self._sdpa_autograd_reference(
            q, k, v, do, scale, False, 1, 4
        )

        dq, dk, dv = self._run_sdpa_backward(
            q, k, v, o, do, lse, {"attn_scale_value": scale}
        )

        assert dk.shape == k.shape
        assert dv.shape == v.shape
        torch.testing.assert_close(dq, dq_ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(dk, dk_ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(dv, dv_ref, rtol=1e-4, atol=1e-4)

    def test_sdpa_backward_distinct_kv_head_counts(self) -> None:
        # Hk != Hv, both < Hq.
        torch.manual_seed(4)
        scale = 1.0 / (8**0.5)
        q = torch.randn(2, 8, 5, 8)
        k = torch.randn(2, 4, 5, 8)
        v = torch.randn(2, 2, 5, 8)
        do = torch.randn(2, 8, 5, 8)
        o, lse, dq_ref, dk_ref, dv_ref = self._sdpa_autograd_reference(
            q, k, v, do, scale, False, 2, 4
        )

        dq, dk, dv = self._run_sdpa_backward(
            q, k, v, o, do, lse, {"attn_scale_value": scale}
        )

        assert dk.shape == k.shape
        assert dv.shape == v.shape
        torch.testing.assert_close(dq, dq_ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(dk, dk_ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(dv, dv_ref, rtol=1e-4, atol=1e-4)

    def test_sdpa_backward_rejects_indivisible_v_heads(self) -> None:
        scale = 1.0 / (8**0.5)
        q = torch.randn(1, 4, 4, 8)
        v = torch.randn(1, 3, 4, 8)  # 3 does not divide Hq=4
        stats = torch.zeros(1, 4, 4, 1)
        with pytest.raises(UnsupportedGraphError, match="V head count"):
            self._run_sdpa_backward(q, q, v, q, q, stats, {"attn_scale_value": scale})

    def test_sdpa_backward_rejects_non_fp32_stats(self) -> None:
        # hip-kernel-provider hard-requires fp32 log-sum-exp stats; a bf16 stats
        # tensor is inapplicable rather than silently promoted.
        scale = 1.0 / (8**0.5)
        q = torch.randn(1, 2, 4, 8)
        stats = torch.zeros(1, 2, 4, 1, dtype=torch.bfloat16)
        with pytest.raises(UnsupportedGraphError, match="stat tensor"):
            self._run_sdpa_backward(q, q, q, q, q, stats, {"attn_scale_value": scale})

    def test_sdpa_backward_requires_native_forward_for_strict_selection(self) -> None:
        from dnn_benchmarking.config import PyTorchSdpaBackendName

        torch.manual_seed(6)
        scale = 1.0 / (4**0.5)
        q = torch.randn(1, 1, 2, 4)
        do = torch.randn_like(q)
        o, lse, _, _, _ = self._sdpa_autograd_reference(q, q, q, do, scale, False, 1, 1)
        state = pytorch_ops.PyTorchSdpaBackendState(PyTorchSdpaBackendName.MATH)

        with pytest.raises(pytorch_ops.PyTorchSdpaBackendUnavailableError):
            with pytorch_ops.use_pytorch_sdpa_backend(state):
                self._run_sdpa_backward(
                    q, q, q, o, do, lse, {"attn_scale_value": scale}
                )

    @pytest.mark.parametrize("selection", ["MATH", "FLASH", "EFFICIENT"])
    def test_sdpa_backward_reference_pass_grades_under_a_strict_selection(
        self, selection: str
    ) -> None:
        """The reference pass of a strictly selected row runs the fp32 formula:
        it gives the autograd gradients and passes the strict-selection check,
        which the timed row has to satisfy."""
        from dnn_benchmarking.config import PyTorchSdpaBackendName

        torch.manual_seed(7)
        scale = 1.0 / (8**0.5)
        q, k, v, do = (torch.randn(1, 2, 4, 8) for _ in range(4))
        o, lse, dq_ref, dk_ref, dv_ref = self._sdpa_autograd_reference(
            q, k, v, do, scale, False, 1, 1
        )
        state = pytorch_ops.PyTorchSdpaBackendState(PyTorchSdpaBackendName[selection])

        with (
            pytorch_ops.use_pytorch_sdpa_backend(state),
            pytorch_ops.reference_sdpa_pass(),
        ):
            dq, dk, dv = self._run_sdpa_backward(
                q, k, v, o, do, lse, {"attn_scale_value": scale}
            )

        torch.testing.assert_close(dq, dq_ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(dk, dk_ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(dv, dv_ref, rtol=1e-4, atol=1e-4)

    def test_sdpa_forward_independent_kv_heads(self) -> None:
        # Hk != Hv (2 and 1, both divide Hq=4): explicit independent repeat.
        torch.manual_seed(5)
        q = torch.randn(1, 4, 3, 8)
        k = torch.randn(1, 2, 3, 8)
        v = torch.randn(1, 1, 3, 8)
        graph_json = {
            "tensors": [{"uid": 4, "dims": [1, 4, 3, 8]}],
            "nodes": [
                {
                    "type": "SdpaAttributes",
                    "inputs": {
                        "q_tensor_uid": 1,
                        "k_tensor_uid": 2,
                        "v_tensor_uid": 3,
                    },
                    "outputs": {"o_tensor_uid": 4},
                }
            ],
        }
        tensors = {1: q, 2: k, 3: v}

        pytorch_ops.execute_graph(graph_json, tensors)

        expected = torch.nn.functional.scaled_dot_product_attention(
            q,
            k.repeat_interleave(2, dim=-3),
            v.repeat_interleave(4, dim=-3),
            scale=1.0,
        )
        torch.testing.assert_close(tensors[4], expected, rtol=1e-5, atol=1e-5)


class TestPyTorchSdpaBackendSelection:
    """Strict PyTorch SDPA backend selection behavior."""

    @staticmethod
    def _inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        query = torch.rand(1, 1, 2, 4)
        return query, query, query

    @staticmethod
    def _execute() -> torch.Tensor:
        query, key, value = TestPyTorchSdpaBackendSelection._inputs()
        return pytorch_ops.execute_selected_sdpa(
            query,
            key,
            value,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=False,
            scale=None,
        )

    @staticmethod
    def _patch_rocm_preference(**kwargs):
        """Patch ROCm-only preference API on CUDA and ROCm torch builds."""
        return patch.object(
            torch.backends.cuda,
            "preferred_rocm_fa_library",
            create=True,
            **kwargs,
        )

    @pytest.mark.parametrize(
        "backend, member, library",
        [
            ("default", None, "ck"),
            ("flash", "FLASH_ATTENTION", "ck"),
            ("efficient", "EFFICIENT_ATTENTION", "ck"),
            ("flash", "FLASH_ATTENTION", "third-party-library"),
        ],
    )
    def test_sdpa_scopes_and_restores_rocm_preference(
        self, backend, member, library
    ) -> None:
        from torch.nn import attention

        from dnn_benchmarking.execution.pytorch_ops import _sdpa_backend

        selected = []
        preference = ["aotriton"]

        def fake_preferred_rocm_fa_library(value=None):
            if value is None:
                return preference[0]
            preference[0] = value
            return value

        def fake_sdpa_kernel(backend):
            selected.append(backend)
            return nullcontext()

        def successful_sdpa(*args, **kwargs):
            assert preference[0] == library
            return torch.empty(0)

        sdpa = MagicMock(side_effect=successful_sdpa)
        state = pytorch_ops.PyTorchSdpaBackendState(backend, library)
        with (
            patch.object(
                _sdpa_backend.torch_support,
                "is_rocm_build",
                return_value=True,
            ),
            patch.object(attention, "sdpa_kernel", side_effect=fake_sdpa_kernel),
            self._patch_rocm_preference(
                side_effect=fake_preferred_rocm_fa_library,
            ),
            patch.object(torch.nn.functional, "scaled_dot_product_attention", sdpa),
            pytorch_ops.use_pytorch_sdpa_backend(state),
        ):
            self._execute()

        assert selected == (
            [] if member is None else [getattr(attention.SDPBackend, member)]
        )
        assert preference == ["aotriton"]

    def test_rocm_preference_is_restored_when_sdpa_raises(self) -> None:
        from torch.nn import attention

        from dnn_benchmarking.config import PyTorchSdpaBackendName
        from dnn_benchmarking.execution.pytorch_ops import _sdpa_backend

        preference = ["ck"]

        def fake_preference(value=None):
            if value is None:
                return preference[0]
            preference[0] = value
            return value

        failure = RuntimeError("unexpected operator failure")
        state = pytorch_ops.PyTorchSdpaBackendState(
            PyTorchSdpaBackendName.FLASH,
            "aotriton",
        )
        with (
            pytest.raises(RuntimeError) as caught,
            patch.object(
                _sdpa_backend.torch_support, "is_rocm_build", return_value=True
            ),
            patch.object(attention, "sdpa_kernel", return_value=nullcontext()),
            self._patch_rocm_preference(side_effect=fake_preference),
            patch.object(
                torch.nn.functional,
                "scaled_dot_product_attention",
                side_effect=failure,
            ),
            pytorch_ops.use_pytorch_sdpa_backend(state),
        ):
            self._execute()

        assert caught.value is failure
        assert preference == ["ck"]

    def test_replayed_native_call_runs_under_rocm_preference(self) -> None:
        """A fused backward replayed outside execute_selected_sdpa runs under
        the selected ROCm Flash library and satisfies the strict selection."""
        from dnn_benchmarking.config import PyTorchSdpaBackendName
        from dnn_benchmarking.execution.pytorch_ops import _sdpa_backend

        preference = ["aotriton"]

        def fake_preference(value=None):
            if value is None:
                return preference[0]
            preference[0] = value
            return value

        state = pytorch_ops.PyTorchSdpaBackendState(
            PyTorchSdpaBackendName.FLASH,
            "ck",
        )
        seen = []
        with (
            patch.object(
                _sdpa_backend.torch_support, "is_rocm_build", return_value=True
            ),
            self._patch_rocm_preference(side_effect=fake_preference),
            pytorch_ops.use_pytorch_sdpa_backend(state),
        ):
            with _sdpa_backend.native_sdpa_call():
                seen.append(preference[0])

        assert seen == ["ck"]
        assert preference == ["aotriton"]

    def test_default_opens_no_selection_context(self) -> None:
        from torch.nn import attention

        from dnn_benchmarking.config import PyTorchSdpaBackendName

        state = pytorch_ops.PyTorchSdpaBackendState(PyTorchSdpaBackendName.DEFAULT)
        with (
            patch.object(attention, "sdpa_kernel") as sdpa_kernel,
            self._patch_rocm_preference() as preferred_library,
            pytorch_ops.use_pytorch_sdpa_backend(state),
        ):
            self._execute()

        sdpa_kernel.assert_not_called()
        preferred_library.assert_not_called()

    @staticmethod
    def _enabled_backends_at_call(state, reference_pass: bool) -> set[str]:
        """Run one SDPA call and return the PyTorch backends it was allowed."""
        seen: set[str] = set()

        def recording_sdpa(*args, **kwargs):
            backends = torch.backends.cuda
            for name, enabled in (
                ("flash", backends.flash_sdp_enabled()),
                ("efficient", backends.mem_efficient_sdp_enabled()),
                ("math", backends.math_sdp_enabled()),
            ):
                if enabled:
                    seen.add(name)
            return torch.empty(0)

        with (
            patch.object(
                torch.nn.functional,
                "scaled_dot_product_attention",
                side_effect=recording_sdpa,
            ),
            pytorch_ops.use_pytorch_sdpa_backend(state),
            pytorch_ops.reference_sdpa_pass() if reference_pass else nullcontext(),
        ):
            TestPyTorchSdpaBackendSelection._execute()
        return seen

    def test_default_reference_pass_runs_on_math_only(self) -> None:
        """The fused ROCm kernels are not repeatable; a reference must be."""
        from dnn_benchmarking.config import PyTorchSdpaBackendName

        state = pytorch_ops.PyTorchSdpaBackendState(PyTorchSdpaBackendName.DEFAULT)

        assert self._enabled_backends_at_call(state, reference_pass=True) == {"math"}
        # Timed default-dispatch calls keep every backend PyTorch offers.
        assert {"flash", "math"} <= self._enabled_backends_at_call(
            state, reference_pass=False
        )

    @pytest.mark.parametrize(
        "selection", ["FLASH", "EFFICIENT", "CUDNN", "OVERRIDEABLE"]
    )
    def test_reference_pass_overrides_a_strict_selection(self, selection: str) -> None:
        """--pytorch-sdpa-backend chooses what is timed. The graded outputs come
        from MATH whatever it asked for, so they do not move with it."""
        from dnn_benchmarking.config import PyTorchSdpaBackendName

        state = pytorch_ops.PyTorchSdpaBackendState(PyTorchSdpaBackendName[selection])

        assert self._enabled_backends_at_call(state, reference_pass=True) == {"math"}

    def test_strict_selection_reads_as_math_inside_a_reference_pass(self) -> None:
        """The handler builds its operands for the backend that will run."""
        from dnn_benchmarking.config import PyTorchSdpaBackendName
        from dnn_benchmarking.execution.pytorch_ops._sdpa_backend import (
            strict_sdpa_selection,
        )

        assert strict_sdpa_selection() is None
        with pytorch_ops.reference_sdpa_pass():
            assert strict_sdpa_selection() is PyTorchSdpaBackendName.MATH
        assert strict_sdpa_selection() is None

    @pytest.mark.parametrize("missing", ["sdpa_kernel", "backend_member"])
    def test_missing_public_api_or_backend_member_does_not_call_sdpa(
        self, missing: str
    ) -> None:
        from types import SimpleNamespace

        from torch.nn import attention

        from dnn_benchmarking.config import PyTorchSdpaBackendName

        sdpa = MagicMock()
        state = pytorch_ops.PyTorchSdpaBackendState(PyTorchSdpaBackendName.MATH)
        api_patch = (
            patch.object(attention, "sdpa_kernel", None)
            if missing == "sdpa_kernel"
            else patch.object(attention, "SDPBackend", SimpleNamespace())
        )
        with (
            pytest.raises(
                pytorch_ops.PyTorchSdpaBackendUnavailableError,
                match="Requested PyTorch SDPA backend 'math' is unavailable; "
                "no fallback is used.",
            ),
            api_patch,
            patch.object(torch.nn.functional, "scaled_dot_product_attention", sdpa),
            pytorch_ops.use_pytorch_sdpa_backend(state),
        ):
            self._execute()

        sdpa.assert_not_called()

    def test_rejected_rocm_preference_does_not_call_sdpa(self) -> None:
        from torch.nn import attention

        from dnn_benchmarking.config import PyTorchSdpaBackendName
        from dnn_benchmarking.execution.pytorch_ops import _sdpa_backend

        sdpa = MagicMock()

        def rejected_preference(value=None):
            if value is None:
                return "ck"
            raise RuntimeError(f"unknown ROCm Flash library: {value}")

        state = pytorch_ops.PyTorchSdpaBackendState(
            PyTorchSdpaBackendName.FLASH,
            "third-party-library",
        )
        with (
            pytest.raises(
                pytorch_ops.PyTorchSdpaBackendUnavailableError,
                match=(
                    "Requested PyTorch ROCm Flash Attention library "
                    "'third-party-library' is unavailable; no fallback is used."
                ),
            ),
            patch.object(
                _sdpa_backend.torch_support, "is_rocm_build", return_value=True
            ),
            patch.object(attention, "sdpa_kernel", return_value=nullcontext()),
            self._patch_rocm_preference(side_effect=rejected_preference),
            patch.object(torch.nn.functional, "scaled_dot_product_attention", sdpa),
            pytorch_ops.use_pytorch_sdpa_backend(state),
        ):
            self._execute()

        sdpa.assert_not_called()

    def test_missing_rocm_preference_api_does_not_call_sdpa(self) -> None:
        from torch.nn import attention

        from dnn_benchmarking.config import PyTorchSdpaBackendName
        from dnn_benchmarking.execution.pytorch_ops import _sdpa_backend

        sdpa = MagicMock()
        state = pytorch_ops.PyTorchSdpaBackendState(
            PyTorchSdpaBackendName.FLASH,
            "aotriton",
        )
        with (
            pytest.raises(
                pytorch_ops.PyTorchSdpaBackendUnavailableError,
                match=(
                    "Requested PyTorch ROCm Flash Attention library 'aotriton' "
                    "is unavailable; no fallback is used."
                ),
            ),
            patch.object(
                _sdpa_backend.torch_support, "is_rocm_build", return_value=True
            ),
            patch.object(attention, "sdpa_kernel", return_value=nullcontext()),
            self._patch_rocm_preference(new=None),
            patch.object(torch.nn.functional, "scaled_dot_product_attention", sdpa),
            pytorch_ops.use_pytorch_sdpa_backend(state),
        ):
            self._execute()

        sdpa.assert_not_called()

    def test_non_rocm_preference_does_not_call_sdpa(self) -> None:
        from dnn_benchmarking.config import PyTorchSdpaBackendName
        from dnn_benchmarking.execution.pytorch_ops import _sdpa_backend

        sdpa = MagicMock()
        preference = MagicMock()
        state = pytorch_ops.PyTorchSdpaBackendState(
            PyTorchSdpaBackendName.FLASH,
            "aotriton",
        )
        with (
            pytest.raises(
                pytorch_ops.PyTorchSdpaBackendUnavailableError,
                match=(
                    "Requested PyTorch ROCm Flash Attention library 'aotriton' "
                    "is unavailable; no fallback is used."
                ),
            ),
            patch.object(
                _sdpa_backend.torch_support, "is_rocm_build", return_value=False
            ),
            self._patch_rocm_preference(new=preference),
            patch.object(torch.nn.functional, "scaled_dot_product_attention", sdpa),
            pytorch_ops.use_pytorch_sdpa_backend(state),
        ):
            self._execute()

        preference.assert_not_called()
        sdpa.assert_not_called()

    def test_unavailable_kernel_errors_without_default_retry(self) -> None:
        from torch.nn import attention

        from dnn_benchmarking.config import PyTorchSdpaBackendName

        sdpa = MagicMock(
            side_effect=RuntimeError("No available kernel for selected backend")
        )
        state = pytorch_ops.PyTorchSdpaBackendState(PyTorchSdpaBackendName.MATH)
        with (
            pytest.raises(
                pytorch_ops.PyTorchSdpaBackendUnavailableError,
                match="Requested PyTorch SDPA backend 'math' is unavailable; "
                "no fallback is used.",
            ),
            patch.object(attention, "sdpa_kernel", return_value=nullcontext()),
            patch.object(torch.nn.functional, "scaled_dot_product_attention", sdpa),
            pytorch_ops.use_pytorch_sdpa_backend(state),
        ):
            self._execute()

        sdpa.assert_called_once()

    def test_unrelated_runtime_error_propagates_unchanged(self) -> None:
        from torch.nn import attention

        from dnn_benchmarking.config import PyTorchSdpaBackendName

        dispatch_error = RuntimeError("backend refused the selected operation")
        sdpa = MagicMock(side_effect=dispatch_error)
        state = pytorch_ops.PyTorchSdpaBackendState(PyTorchSdpaBackendName.MATH)
        with (
            pytest.raises(RuntimeError) as caught,
            patch.object(attention, "sdpa_kernel", return_value=nullcontext()),
            patch.object(torch.nn.functional, "scaled_dot_product_attention", sdpa),
            pytorch_ops.use_pytorch_sdpa_backend(state),
        ):
            self._execute()

        assert caught.value is dispatch_error
        sdpa.assert_called_once()

    def test_successful_forward_satisfies_strict_selection(self) -> None:
        from torch.nn import attention

        from dnn_benchmarking.config import PyTorchSdpaBackendName

        state = pytorch_ops.PyTorchSdpaBackendState(PyTorchSdpaBackendName.MATH)

        with (
            patch.object(attention, "sdpa_kernel", return_value=nullcontext()),
            patch.object(
                torch.nn.functional,
                "scaled_dot_product_attention",
                return_value=torch.empty(0),
            ),
            pytorch_ops.use_pytorch_sdpa_backend(state),
        ):
            self._execute()

    def test_strict_selection_errors_without_native_forward_sdpa(self) -> None:
        from dnn_benchmarking.config import PyTorchSdpaBackendName

        state = pytorch_ops.PyTorchSdpaBackendState(PyTorchSdpaBackendName.MATH)
        with pytest.raises(pytorch_ops.PyTorchSdpaBackendUnavailableError):
            with pytorch_ops.use_pytorch_sdpa_backend(state):
                pass

    def test_contextvar_nested_and_exception_scopes_restore_outer_state(self) -> None:
        from dnn_benchmarking.config import PyTorchSdpaBackendName
        from dnn_benchmarking.execution.pytorch_ops import _sdpa_backend

        outer = pytorch_ops.PyTorchSdpaBackendState(PyTorchSdpaBackendName.DEFAULT)
        inner = pytorch_ops.PyTorchSdpaBackendState(PyTorchSdpaBackendName.DEFAULT)
        assert _sdpa_backend._ACTIVE_SDPA_BACKEND.get() is None

        with pytorch_ops.use_pytorch_sdpa_backend(outer):
            assert _sdpa_backend._ACTIVE_SDPA_BACKEND.get() is outer
            with pytest.raises(ValueError, match="boom"):
                with pytorch_ops.use_pytorch_sdpa_backend(inner):
                    assert _sdpa_backend._ACTIVE_SDPA_BACKEND.get() is inner
                    raise ValueError("boom")
            assert _sdpa_backend._ACTIVE_SDPA_BACKEND.get() is outer

        assert _sdpa_backend._ACTIVE_SDPA_BACKEND.get() is None


class TestReplayTensorsScalarCache:
    """ReplayTensors memoizes host scalar reads; plain dicts do not."""

    def test_replay_tensors_caches_scalar_read(self) -> None:
        from dnn_benchmarking.execution.pytorch_ops._common import _scalar_value

        scalar = torch.tensor([0.5])
        tensors = pytorch_ops.ReplayTensors({1: scalar})

        assert _scalar_value(tensors, 1, {}) == 0.5
        # Mutating the source tensor must not be observed: the cached value is
        # served without a second .item() read (the property that keeps the
        # staged benchmark's timed iterations free of device->host syncs).
        scalar.fill_(9.0)
        assert _scalar_value(tensors, 1, {}) == 0.5

    def test_plain_dict_resolves_scalar_each_call(self) -> None:
        from dnn_benchmarking.execution.pytorch_ops._common import _scalar_value

        scalar = torch.tensor([0.5])
        tensors = {1: scalar}

        assert _scalar_value(tensors, 1, {}) == 0.5
        scalar.fill_(9.0)
        # No cache on a plain dict: the read reflects the current tensor value,
        # preserving the one-shot reference path's behavior.
        assert _scalar_value(tensors, 1, {}) == 9.0


class _GpuTensor(torch.Tensor):
    """CPU tensor that reports ``is_cuda`` so CPU torch reaches the GPU branch."""

    @property
    def is_cuda(self) -> bool:
        return True


_BN_NODES = {
    "miopen_batch_norm": {
        "type": "BatchnormAttributes",
        "inputs": {
            "x_tensor_uid": 1,
            "scale_tensor_uid": 2,
            "bias_tensor_uid": 3,
            "epsilon_tensor_uid": 4,
        },
        "outputs": {"y_tensor_uid": 5},
    },
    "miopen_batch_norm_backward": {
        "type": "BatchnormBackwardAttributes",
        "inputs": {"dy_tensor_uid": 3, "x_tensor_uid": 1, "scale_tensor_uid": 2},
        "outputs": {
            "dx_tensor_uid": 5,
            "dscale_tensor_uid": 6,
            "dbias_tensor_uid": 7,
        },
    },
}


@pytest.mark.parametrize("miopen_op", sorted(_BN_NODES))
@pytest.mark.parametrize("rocm_build", [True, False])
def test_gpu_batchnorm_uses_miopen_only_on_rocm_builds(
    monkeypatch, miopen_op, rocm_build
) -> None:
    """CUDA torch has no aten.miopen_batch_norm*, even for GPU tensors; ROCm
    torch must use it so the reference runs the engine's MIOpen primitive."""
    from dnn_benchmarking.execution.pytorch_ops.handlers import batchnorm

    native_fwd = torch.native_batch_norm
    native_bwd = torch.ops.aten.native_batch_norm_backward
    calls = []

    def miopen(*args):
        calls.append(miopen_op)
        if miopen_op == "miopen_batch_norm":
            return native_fwd(*args)
        x, dy, w, rm, rv, sm, si, eps = args
        return native_bwd(dy, x, w, rm, rv, sm, si, True, eps, [True] * 3)

    monkeypatch.setattr(torch.ops.aten, miopen_op, miopen)
    monkeypatch.setattr(batchnorm.torch_support, "is_rocm_build", lambda: rocm_build)
    tensors = {
        1: torch.randn(4, 3, 2, 2).as_subclass(_GpuTensor),
        2: torch.randn(3),
        3: torch.randn(4, 3, 2, 2) if "backward" in miopen_op else torch.randn(3),
        4: torch.tensor([1e-5]),
    }

    pytorch_ops.execute_graph({"nodes": [_BN_NODES[miopen_op]]}, tensors)

    assert calls == ([miopen_op] if rocm_build else [])
    assert 5 in tensors


class TestStorePlanned:
    """The shared store-with-declared-shape helper used by norm/reduction/resample."""

    def test_store_planned_reshapes_to_declared_shape(self) -> None:
        from dnn_benchmarking.execution.pytorch_ops._common import _store_planned

        tensors: dict = {}
        value = torch.arange(6, dtype=torch.float32)
        _store_planned(tensors, 1, value, (2, 3))
        assert tuple(tensors[1].shape) == (2, 3)
        torch.testing.assert_close(
            tensors[1], torch.arange(6, dtype=torch.float32).reshape(2, 3)
        )

    def test_store_planned_live_tensor_shape_wins(self) -> None:
        from dnn_benchmarking.execution.pytorch_ops._common import _store_planned

        tensors = {1: torch.zeros((2, 3), dtype=torch.float32)}
        # Live tensor shape (2, 3) wins over the declared (3, 2).
        _store_planned(tensors, 1, torch.arange(6, dtype=torch.float32), (3, 2))
        assert tuple(tensors[1].shape) == (2, 3)

    def test_store_planned_raises_on_numel_mismatch(self) -> None:
        from dnn_benchmarking.execution.pytorch_ops._common import _store_planned

        with pytest.raises(ValueError, match="Cannot store tensor UID"):
            _store_planned({}, 7, torch.arange(6, dtype=torch.float32), (2, 2))

    def test_store_planned_no_shape_stores_as_is(self) -> None:
        from dnn_benchmarking.execution.pytorch_ops._common import _store_planned

        tensors: dict = {}
        value = torch.arange(6, dtype=torch.float32)
        _store_planned(tensors, 1, value, None)
        assert tensors[1] is value
        assert tuple(tensors[1].shape) == (6,)


class TestNodeParamNullAttributes:
    """Producers that emit optional attributes as explicit nulls."""

    def test_null_attribute_takes_the_default(self) -> None:
        from dnn_benchmarking.execution.pytorch_ops._common import _node_param

        node = {"inputs": {"relu_upper_clip": None}}
        assert _node_param(node, "relu_upper_clip", float("inf")) == float("inf")

    def test_falsy_but_valid_values_are_preserved(self) -> None:
        from dnn_benchmarking.execution.pytorch_ops._common import _node_param

        node = {"inputs": {"relu_upper_clip": 0.0, "use_padding_mask": False}}
        assert _node_param(node, "relu_upper_clip", float("inf")) == 0.0
        assert _node_param(node, "use_padding_mask", True) is False

    def test_top_level_null_takes_the_default(self) -> None:
        from dnn_benchmarking.execution.pytorch_ops._common import _node_param

        assert _node_param({"mode": None}, "mode", "NOT_SET") == "NOT_SET"

    def test_pointwise_add_with_null_clips_runs(self) -> None:
        """A null clip triple must not kill a node that does no clipping."""
        graph_json = {
            "nodes": [
                {
                    "type": "PointwiseAttributes",
                    "inputs": {
                        "operation": "add",
                        "in_0_tensor_uid": 1,
                        "in_1_tensor_uid": 2,
                        "relu_lower_clip": None,
                        "relu_upper_clip": None,
                        "relu_lower_clip_slope": None,
                    },
                    "outputs": {"out_0_tensor_uid": 3},
                }
            ]
        }
        tensors = {1: torch.ones(4), 2: torch.full((4,), 2.0)}
        pytorch_ops.execute_graph(graph_json, tensors)
        torch.testing.assert_close(tensors[3], torch.full((4,), 3.0))

    def test_pointwise_relu_with_null_clips_is_plain_relu(self) -> None:
        graph_json = {
            "nodes": [
                {
                    "type": "PointwiseAttributes",
                    "inputs": {
                        "operation": "relu_fwd",
                        "in_0_tensor_uid": 1,
                        "relu_lower_clip": None,
                        "relu_upper_clip": None,
                    },
                    "outputs": {"out_0_tensor_uid": 2},
                }
            ]
        }
        tensors = {1: torch.tensor([-1.0, 0.5, 7.0])}
        pytorch_ops.execute_graph(graph_json, tensors)
        torch.testing.assert_close(tensors[2], torch.tensor([0.0, 0.5, 7.0]))

    def test_pointwise_relu_zero_upper_clip_still_clamps(self) -> None:
        """0.0 is a legitimate bound, not a stand-in for "unset"."""
        graph_json = {
            "nodes": [
                {
                    "type": "PointwiseAttributes",
                    "inputs": {
                        "operation": "relu_fwd",
                        "in_0_tensor_uid": 1,
                        "relu_lower_clip": 0.0,
                        "relu_upper_clip": 0.0,
                    },
                    "outputs": {"out_0_tensor_uid": 2},
                }
            ]
        }
        tensors = {1: torch.tensor([-1.0, 0.5, 7.0])}
        pytorch_ops.execute_graph(graph_json, tensors)
        torch.testing.assert_close(tensors[2], torch.zeros(3))


class TestVirtualTensorRelease:
    """Virtual tensors leave the map after their last reader."""

    @staticmethod
    def _pointwise(operation, inputs, out):
        node_inputs = {"operation": operation}
        node_inputs.update({f"in_{i}_tensor_uid": uid for i, uid in enumerate(inputs)})
        return {
            "type": "PointwiseAttributes",
            "inputs": node_inputs,
            "outputs": {"out_0_tensor_uid": out},
        }

    def test_intermediates_reach_readers_then_leave_the_map(self) -> None:
        # x(1) -> relu -> v(2); v + x -> y(3); x -> relu -> dead(4), never read.
        graph_json = {
            "tensors": [
                {"uid": 1, "virtual": False},
                {"uid": 2, "virtual": True},
                {"uid": 3, "virtual": False},
                {"uid": 4, "virtual": True},
            ],
            "nodes": [
                self._pointwise("relu_fwd", [1], 2),
                self._pointwise("relu_fwd", [1], 4),
                self._pointwise("add", [2, 1], 3),
            ],
        }
        tensors = {1: torch.tensor([-1.0, 2.0])}

        pytorch_ops.execute_graph(graph_json, tensors)

        assert set(tensors) == {1, 3}
        torch.testing.assert_close(tensors[3], torch.tensor([-1.0, 4.0]))


# Ops a timed SDPA forward iteration may run besides the (stubbed) SDPA call:
# Q slicing and the paged re-pack.
_SDPA_TIMED_OPS = {"aten.slice.Tensor", "aten.cat.default"}


def _record_aten_ops(fn) -> Counter:
    """Count the aten ops ``fn`` dispatches, e.g. ``aten.slice.Tensor``."""
    from torch.utils._python_dispatch import TorchDispatchMode

    ops: Counter = Counter()

    class Recorder(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            ops[str(func)] += 1
            return func(*args, **(kwargs or {}))

    with Recorder():
        fn()
    return ops


def _replay_sdpa(graph_json, tensors, selection=None, bounds=None):
    """Prime a ReplayTensors map once, then record a second (timed) run.

    The SDPA call is stubbed so its own decomposition stays out of the
    recorded ops. Returns (priming ops, timed ops, stub calls), each call as
    (K heads, V heads, enable_gqa). When ``bounds`` is a list, each call also
    appends ``(attn_mask is not None, is_causal)`` to it.
    """
    from dnn_benchmarking.execution.pytorch_ops.handlers import sdpa

    calls = []

    def fake_sdpa(q, k, v, *, enable_gqa, attn_mask=None, is_causal=False, **_):
        calls.append((int(k.shape[-3]), int(v.shape[-3]), enable_gqa))
        if bounds is not None:
            bounds.append((attn_mask is not None, is_causal))
        return q

    replay = pytorch_ops.ReplayTensors(tensors)
    graph = pytorch_ops.compile_graph(graph_json)
    with (
        patch.object(sdpa, "execute_selected_sdpa", fake_sdpa),
        patch.object(sdpa, "strict_sdpa_selection", return_value=selection),
    ):
        primed = _record_aten_ops(lambda: graph.execute(replay))
        timed = _record_aten_ops(lambda: graph.execute(replay))
    return primed, timed, calls


def _force_gpu_gqa_dispatch(monkeypatch, native_fused: bool, expanded_fused: bool):
    """Make a CPU replay take the GPU benchmark path's GQA dispatch probe.

    ``native_fused`` is the probe's answer for an ``enable_gqa=True`` call and
    ``expanded_fused`` for the same call on expanded K/V. Returns the list of
    ``enable_gqa`` values the probe was asked about.
    """
    from dnn_benchmarking.execution.pytorch_ops.handlers import sdpa

    probes = []

    def probe(q, k, v, *, enable_gqa, **_):
        probes.append(enable_gqa)
        return native_fused if enable_gqa else expanded_fused

    monkeypatch.setattr(
        sdpa, "_gqa_call_is_timed_on_gpu", lambda tensors, q, enable_gqa: enable_gqa
    )
    monkeypatch.setattr(sdpa, "default_sdpa_avoids_math", probe)
    return probes


def _run_replay(graph_json, tensors):
    """Run a graph once on a ReplayTensors map with the real SDPA call.

    Returns the map and each SDPA call as (K heads, enable_gqa, K requires grad).
    """
    from dnn_benchmarking.execution.pytorch_ops.handlers import sdpa

    real = sdpa.execute_selected_sdpa
    calls = []

    def spy(q, k, v, *, enable_gqa, **kwargs):
        calls.append((int(k.shape[-3]), enable_gqa, k.requires_grad))
        return real(q, k, v, enable_gqa=enable_gqa, **kwargs)

    replay = pytorch_ops.ReplayTensors(tensors)
    graph = pytorch_ops.compile_graph(graph_json)
    with patch.object(sdpa, "execute_selected_sdpa", spy):
        graph.execute(replay)
    return replay, calls


class TestPyTorchSdpaPaged:
    """Paged (KV-cache) SDPA support.

    PyTorch has no paged SDPA API, so the handler gathers K/V through the page
    table into dense per-sequence tensors before calling it. That gather runs on
    the benchmark path and the ``--validate pytorch`` reference path alike -- both
    walk these handlers -- so it is worth pinning against an independent dense
    computation rather than against itself.

    The default layout is hipDNN's (``SdpaFwdNode::validatePagedKv``): Q and O
    ``[num_seqs, H, S_max, D]``, page tables ``[num_seqs, 1, max_blocks, 1]``
    and seq_len ``[num_seqs, 1, 1, 1]``. ``packed`` is the older layout: Q and
    O ``[1, H, total_q, D]``, rank-2 page tables and rank-1 seq_len.
    """

    PAGE = 16
    HQ, HKV, D = 8, 2, 64
    KV_LENS = [40, 27]  # deliberately not page-aligned
    Q_LENS = [5, 3]
    BLOCKS_PER_SEQ = 4
    NUM_BLOCKS = 16

    def _build(self, seed: int = 0, packed: bool = False):
        """A paged cache that is a known permutation of a dense one.

        Blocks are assigned out of order and unused slots are filled with a
        sentinel, so a gather that assumes contiguous blocks -- or that reads past
        a sequence's true length -- produces a visibly wrong answer instead of a
        subtly wrong one. Per-batch Q rows past ``q_len`` hold a sentinel too.
        """
        torch.manual_seed(seed)
        num_seqs = len(self.KV_LENS)
        dense_k = [
            torch.randn(self.HKV, n, self.D, dtype=torch.float32) for n in self.KV_LENS
        ]
        dense_v = [
            torch.randn(self.HKV, n, self.D, dtype=torch.float32) for n in self.KV_LENS
        ]

        k_pages = torch.full(
            (self.NUM_BLOCKS, self.HKV, self.PAGE, self.D), 999.0, dtype=torch.float32
        )
        v_pages = torch.full(
            (self.NUM_BLOCKS, self.HKV, self.PAGE, self.D), -999.0, dtype=torch.float32
        )
        page_table = torch.zeros(num_seqs, self.BLOCKS_PER_SEQ, dtype=torch.int32)

        scrambled = [13, 2, 7, 11, 0, 5, 9, 3]
        nxt = 0
        for s in range(num_seqs):
            needed = (self.KV_LENS[s] + self.PAGE - 1) // self.PAGE
            for b in range(needed):
                blk = scrambled[nxt]
                nxt += 1
                page_table[s, b] = blk
                lo = b * self.PAGE
                hi = min(lo + self.PAGE, self.KV_LENS[s])
                k_pages[blk, :, : hi - lo, :] = dense_k[s][:, lo:hi, :]
                v_pages[blk, :, : hi - lo, :] = dense_v[s][:, lo:hi, :]

        if packed:
            q = torch.randn(1, self.HQ, sum(self.Q_LENS), self.D, dtype=torch.float32)
            return q, k_pages, v_pages, page_table, dense_k, dense_v
        q = torch.full((num_seqs, self.HQ, max(self.Q_LENS), self.D), 99.0)
        for s, q_len in enumerate(self.Q_LENS):
            q[s, :, :q_len, :] = torch.randn(self.HQ, q_len, self.D)
        page_table = page_table.reshape(num_seqs, 1, self.BLOCKS_PER_SEQ, 1)
        return q, k_pages, v_pages, page_table, dense_k, dense_v

    def _graph(self, **attr_overrides):
        attributes = {
            "causal_mask": False,
            "causal_mask_bottom_right": False,
            "padding_mask": False,
            "alibi_mask": False,
            "attn_scale_value": 1.0 / (self.D**0.5),
            "left_bound": -1,
            "right_bound": -1,
            "diagonal_alignment": "TOP_LEFT",
        }
        attributes.update(attr_overrides)
        return {
            "name": "paged",
            "compute_data_type": "float",
            "io_data_type": "float",
            "tensors": [],
            "nodes": [
                {
                    "name": "",
                    "type": "SdpaAttributes",
                    "compute_data_type": "float",
                    "inputs": {
                        "q_tensor_uid": 1,
                        "k_tensor_uid": 2,
                        "v_tensor_uid": 3,
                        "seq_len_q_tensor_uid": 7,
                        "seq_len_kv_tensor_uid": 8,
                        "page_table_k_tensor_uid": 5,
                        "page_table_v_tensor_uid": 6,
                    },
                    "outputs": {"o_tensor_uid": 4, "stats_tensor_uid": None},
                    "attributes": attributes,
                }
            ],
        }

    def _tensors(self, q, k_pages, v_pages, page_table):
        # hipDNN's seq_len is [num_seqs, 1, 1, 1]; the packed layout's is rank 1.
        lengths = (-1,) if page_table.ndim == 2 else (-1, 1, 1, 1)
        return {
            1: q,
            2: k_pages,
            3: v_pages,
            5: page_table,
            6: page_table,
            7: torch.tensor(self.Q_LENS, dtype=torch.int32).reshape(lengths),
            8: torch.tensor(self.KV_LENS, dtype=torch.int32).reshape(lengths),
        }

    def _dense_reference(
        self, q, dense_k, dense_v, is_causal=False, bottom_right=False
    ):
        """Packed Q: the sequences concatenated along the query axis. Per-batch
        Q: each sequence in its batch row, and 0 in the rows past its q_len."""
        import torch.nn.functional as F

        rep = self.HQ // self.HKV
        packed = q.shape[0] == 1
        out, start = [], 0
        for s, q_len in enumerate(self.Q_LENS):
            if packed:
                q_s = q[:, :, start : start + q_len, :]
            else:
                q_s = q[s : s + 1, :, :q_len, :]
            start += q_len
            mask = None
            if bottom_right:
                # Each sequence's own offset: query i sees keys up to i + Skv - Sq.
                kv_len = self.KV_LENS[s]
                rows = torch.arange(q_len).unsqueeze(1)
                cols = torch.arange(kv_len).unsqueeze(0)
                mask = cols <= rows + (kv_len - q_len)
            out.append(
                F.scaled_dot_product_attention(
                    q_s,
                    dense_k[s].repeat_interleave(rep, dim=0).unsqueeze(0),
                    dense_v[s].repeat_interleave(rep, dim=0).unsqueeze(0),
                    attn_mask=mask,
                    scale=1.0 / (self.D**0.5),
                    is_causal=is_causal and not bottom_right,
                )
            )
        if packed:
            return torch.cat(out, dim=-2)
        expected = torch.zeros_like(q)
        for s, (q_len, o) in enumerate(zip(self.Q_LENS, out)):
            expected[s, :, :q_len, :] = o[0]
        return expected

    @pytest.mark.parametrize("packed", [False, True])
    def test_paged_gather_matches_dense_attention(self, packed: bool) -> None:
        q, k_pages, v_pages, page_table, dense_k, dense_v = self._build(packed=packed)
        tensors = self._tensors(q, k_pages, v_pages, page_table)
        pytorch_ops.execute_graph(self._graph(), tensors)

        expected = self._dense_reference(q, dense_k, dense_v)
        assert tensors[4].shape == expected.shape
        assert torch.allclose(tensors[4], expected, atol=1e-5)

    def test_page_table_is_actually_followed(self) -> None:
        """Negative control. If corrupting a page id does not change the answer,
        the gather is not reading the table and the test above proves nothing."""
        q, k_pages, v_pages, page_table, dense_k, dense_v = self._build()
        expected = self._dense_reference(q, dense_k, dense_v)

        corrupted = page_table.clone()
        corrupted.view(len(self.KV_LENS), -1)[0, 0] = 12  # only the sentinel fill
        tensors = self._tensors(q, k_pages, v_pages, corrupted)
        pytorch_ops.execute_graph(self._graph(), tensors)

        assert not torch.allclose(tensors[4], expected, atol=1e-3)

    def test_trailing_page_slots_do_not_leak(self) -> None:
        """The last page of a sequence is partly unused. Those slots hold a
        sentinel; if the trim to seq_len_kv is missing they dominate the softmax
        and the output diverges wildly rather than slightly."""
        q, k_pages, v_pages, page_table, dense_k, dense_v = self._build()
        tensors = self._tensors(q, k_pages, v_pages, page_table)
        pytorch_ops.execute_graph(self._graph(), tensors)
        assert torch.isfinite(tensors[4]).all()
        assert tensors[4].abs().max().item() < 100.0

    def test_paged_causal_matches_dense_causal(self) -> None:
        q, k_pages, v_pages, page_table, dense_k, dense_v = self._build()
        tensors = self._tensors(q, k_pages, v_pages, page_table)
        pytorch_ops.execute_graph(self._graph(causal_mask=True), tensors)

        expected = self._dense_reference(q, dense_k, dense_v, is_causal=True)
        assert torch.allclose(tensors[4], expected, atol=1e-5)

    @pytest.mark.parametrize(
        "attributes",
        [
            {"right_bound": 0, "diagonal_alignment": "BOTTOM_RIGHT"},
            {"causal_mask_bottom_right": True},
        ],
    )
    def test_paged_bottom_right_uses_each_sequences_own_offset(
        self, attributes: dict
    ) -> None:
        """Sequences with different Sq and Skv get different diagonal offsets
        (35 and 24 here), so one offset for the packed batch fails this."""
        q, k_pages, v_pages, page_table, dense_k, dense_v = self._build()
        tensors = self._tensors(q, k_pages, v_pages, page_table)
        pytorch_ops.execute_graph(self._graph(**attributes), tensors)

        expected = self._dense_reference(
            q, dense_k, dense_v, is_causal=True, bottom_right=True
        )
        top_left = self._dense_reference(q, dense_k, dense_v, is_causal=True)
        assert torch.allclose(tensors[4], expected, atol=1e-5)
        assert not torch.allclose(tensors[4], top_left, atol=1e-3)

    def test_paged_decode_bottom_right_sink_matches_explicit_softmax(self) -> None:
        q = torch.zeros(1, self.HQ, 1, self.D)
        k_pages = torch.zeros(1, self.HKV, self.PAGE, self.D)
        v_pages = torch.zeros_like(k_pages)
        v_pages[0, :, :4, 0] = torch.arange(1, 5, dtype=torch.float32)
        page_table = torch.zeros(1, 1, 1, 1, dtype=torch.int32)
        sink = torch.arange(2, self.HQ + 2, dtype=torch.float32).log()
        graph = self._graph(causal_mask_bottom_right=True)
        graph["nodes"][0]["inputs"]["sink_token_tensor_uid"] = 9
        tensors = {
            1: q,
            2: k_pages,
            3: v_pages,
            5: page_table,
            6: page_table,
            7: torch.tensor([1], dtype=torch.int32).reshape(1, 1, 1, 1),
            8: torch.tensor([4], dtype=torch.int32).reshape(1, 1, 1, 1),
            9: sink,
        }

        pytorch_ops.execute_graph(graph, tensors)

        dense_v = (
            v_pages[0, :, :4, :]
            .repeat_interleave(self.HQ // self.HKV, dim=0)
            .unsqueeze(0)
        )
        scores = torch.zeros(1, self.HQ, 1, 4)
        log_denom = torch.logaddexp(
            torch.logsumexp(scores, dim=-1, keepdim=True),
            sink.reshape(1, self.HQ, 1, 1),
        )
        expected = torch.exp(scores - log_denom) @ dense_v

        torch.testing.assert_close(tensors[4], expected)

    def test_paged_sliding_window_masks_each_sequence(self) -> None:
        """A width-1 band (left_bound 1, right_bound 0) lets query i of each
        sequence see only that sequence's key i, so O is V's first q_len rows
        per sequence."""
        q, k_pages, v_pages, page_table, _, dense_v = self._build()
        tensors = self._tensors(q, k_pages, v_pages, page_table)
        pytorch_ops.execute_graph(self._graph(left_bound=1, right_bound=0), tensors)

        rep = self.HQ // self.HKV
        expected = torch.zeros_like(q)
        for s, (v, q_len) in enumerate(zip(dense_v, self.Q_LENS)):
            expected[s, :, :q_len, :] = v[:, :q_len, :].repeat_interleave(rep, dim=0)
        assert torch.allclose(tensors[4], expected, atol=1e-5)

    @pytest.mark.parametrize("bottom_right", [False, True])
    def test_paged_forward_looking_band(self, bottom_right) -> None:
        q, k_pages, v_pages, page_table, dense_k, dense_v = self._build()
        tensors = self._tensors(q, k_pages, v_pages, page_table)
        pytorch_ops.execute_graph(
            self._graph(
                left_bound=2,
                right_bound=2,
                diagonal_alignment="BOTTOM_RIGHT" if bottom_right else "TOP_LEFT",
            ),
            tensors,
        )
        expected = torch.zeros_like(q)
        rep = self.HQ // self.HKV
        for s, (qlen, kvlen) in enumerate(zip(self.Q_LENS, self.KV_LENS)):
            shift = kvlen - qlen if bottom_right else 0
            rows = torch.arange(qlen)[:, None] + shift
            keys = torch.arange(kvlen)[None, :]
            keep = (keys > rows - 2) & (keys <= rows + 2)
            scores = q[s, :, :qlen, :] @ dense_k[s].repeat_interleave(rep, 0).transpose(
                -2, -1
            )
            scores = scores / (self.D**0.5)
            expected[s, :, :qlen, :] = scores.masked_fill(~keep, -torch.inf).softmax(
                -1
            ) @ dense_v[s].repeat_interleave(rep, 0)
        torch.testing.assert_close(tensors[4], expected)

    def test_replay_reads_seq_lens_from_host_once(self, monkeypatch) -> None:
        """A seq_len .tolist() on every replay syncs the stream inside the staged
        timer's gated region and hangs; ReplayTensors must read each once."""
        q, k_pages, v_pages, page_table, _, _ = self._build()
        replay = pytorch_ops.ReplayTensors(
            self._tensors(q, k_pages, v_pages, page_table)
        )
        seq_lens = sorted(replay[uid].data_ptr() for uid in (7, 8))
        reads = []
        tolist = torch.Tensor.tolist

        def counting_tolist(t):
            if t.data_ptr() in seq_lens:
                reads.append(t.data_ptr())
            return tolist(t)

        monkeypatch.setattr(torch.Tensor, "tolist", counting_tolist)
        graph = pytorch_ops.compile_graph(self._graph())
        graph.execute(replay)
        graph.execute(replay)

        assert sorted(reads) == seq_lens

    def test_bundle_causal_spelling_matches_boolean_spelling(self) -> None:
        """The shipped paged bundles express causality as (-1, 0) while the model
        traces set causal_mask. Both must resolve to the same mask."""
        q, k_pages, v_pages, page_table, _, _ = self._build()

        via_bool = self._tensors(q, k_pages, v_pages, page_table)
        pytorch_ops.execute_graph(self._graph(causal_mask=True), via_bool)

        via_bounds = self._tensors(q, k_pages, v_pages, page_table)
        pytorch_ops.execute_graph(self._graph(left_bound=-1, right_bound=0), via_bounds)

        assert torch.allclose(via_bool[4], via_bounds[4], atol=1e-6)

    def test_paged_requires_both_page_tables(self) -> None:
        graph = self._graph()
        graph["nodes"][0]["inputs"]["page_table_v_tensor_uid"] = None
        with pytest.raises(UnsupportedGraphError, match="both K and V page tables"):
            pytorch_ops.compile_graph(graph)

    def test_paged_requires_seq_len_kv(self) -> None:
        graph = self._graph()
        graph["nodes"][0]["inputs"]["seq_len_kv_tensor_uid"] = None
        with pytest.raises(UnsupportedGraphError, match="seq_len_kv"):
            pytorch_ops.compile_graph(graph)

    def test_page_table_too_small_is_reported(self) -> None:
        """A sequence needing more blocks than the table holds is a graph error,
        not something to silently truncate."""
        q, k_pages, v_pages, page_table, _, _ = self._build()
        tensors = self._tensors(q, k_pages, v_pages, page_table[:, :, :1, :])
        # The registry normalizes a handler ValueError into UnsupportedGraphError.
        with pytest.raises(UnsupportedGraphError, match="page table holds"):
            pytorch_ops.execute_graph(self._graph(), tensors)

    def test_packed_queries_without_seq_len_q_split_evenly(self) -> None:
        """Without seq_len_q, each sequence takes total_q / num_seqs queries of
        the packed Q, with total_q from the graph's Q dims."""
        self.Q_LENS = [4, 4]
        q, k_pages, v_pages, page_table, dense_k, dense_v = self._build()
        graph = self._graph()
        del graph["nodes"][0]["inputs"]["seq_len_q_tensor_uid"]
        graph["tensors"] = [
            {"uid": 1, "dims": list(q.shape), "data_type": "float"},
        ]
        tensors = self._tensors(q, k_pages, v_pages, page_table)

        pytorch_ops.execute_graph(graph, tensors)

        expected = self._dense_reference(q, dense_k, dense_v)
        torch.testing.assert_close(tensors[4], expected, rtol=1e-5, atol=1e-5)

    def test_per_batch_queries_without_seq_len_q_take_every_row(self) -> None:
        """A Q with one batch row per sequence is not split: without
        seq_len_q, each sequence takes every row of its own batch row."""
        import torch.nn.functional as F

        rows = 4
        _, k_pages, v_pages, page_table, dense_k, dense_v = self._build()
        q = torch.randn(len(self.KV_LENS), self.HQ, rows, self.D)
        graph = self._graph()
        del graph["nodes"][0]["inputs"]["seq_len_q_tensor_uid"]
        graph["tensors"] = [{"uid": 1, "dims": list(q.shape), "data_type": "float"}]
        tensors = self._tensors(q, k_pages, v_pages, page_table)

        pytorch_ops.execute_graph(graph, tensors)

        rep = self.HQ // self.HKV
        expected = torch.cat(
            [
                F.scaled_dot_product_attention(
                    q[s : s + 1],
                    dense_k[s].repeat_interleave(rep, dim=0).unsqueeze(0),
                    dense_v[s].repeat_interleave(rep, dim=0).unsqueeze(0),
                    scale=1.0 / (self.D**0.5),
                )
                for s in range(len(self.KV_LENS))
            ]
        )
        torch.testing.assert_close(tensors[4], expected, rtol=1e-5, atol=1e-5)

    def test_query_batches_must_match_the_sequences(self) -> None:
        """A Q with several batch rows must have one per sequence; hipDNN
        rejects any other count (SdpaFwdNode::validatePagedKv)."""
        _, k_pages, v_pages, page_table, _, _ = self._build()
        q = torch.randn(len(self.KV_LENS) + 1, self.HQ, max(self.Q_LENS), self.D)
        tensors = self._tensors(q, k_pages, v_pages, page_table)

        with pytest.raises(UnsupportedGraphError, match="batches"):
            pytorch_ops.execute_graph(self._graph(), tensors)

    def test_seq_len_q_count_must_match_seq_len_kv(self) -> None:
        q, k_pages, v_pages, page_table, _, _ = self._build()
        tensors = self._tensors(q, k_pages, v_pages, page_table)
        tensors[7] = torch.tensor([3, 3, 2], dtype=torch.int32)

        with pytest.raises(UnsupportedGraphError, match="disagree"):
            pytorch_ops.execute_graph(self._graph(), tensors)

    @pytest.mark.parametrize(
        "attributes",
        [{}, {"left_bound": 3, "right_bound": 0}, {"causal_mask_bottom_right": True}],
    )
    def test_timed_run_has_no_gather(self, attributes) -> None:
        """The gather and masks are built once; a timed run only slices Q,
        calls SDPA per sequence and scatters each output into a zeroed O."""
        q, k_pages, v_pages, page_table, _, _ = self._build()
        primed, timed, calls = _replay_sdpa(
            self._graph(**attributes), self._tensors(q, k_pages, v_pages, page_table)
        )

        heads = (self.HKV, self.HKV, True)
        assert calls == [heads] * (2 * len(self.KV_LENS))
        scatter = {"aten.zeros.default", "aten.copy_.default"}
        assert set(timed) <= _SDPA_TIMED_OPS | scatter, f"setup in timed run: {timed}"
        assert "aten.index.Tensor" in primed

    @pytest.mark.parametrize("repeated", [False, True], ids=["distinct", "repeated"])
    def test_gqa_segment_that_hits_math_runs_on_expanded_kv(
        self, repeated, monkeypatch
    ) -> None:
        """When default dispatch sends native enable_gqa to math but the call on
        expanded K/V stays fused, each segment expands K/V in setup and calls
        with enable_gqa=False. The decision is reused for a repeated shape."""
        if repeated:
            self.Q_LENS, self.KV_LENS = [3, 3], [27, 27]
        probes = _force_gpu_gqa_dispatch(
            monkeypatch, native_fused=False, expanded_fused=True
        )
        q, k_pages, v_pages, page_table, dense_k, dense_v = self._build()
        tensors = self._tensors(q, k_pages, v_pages, page_table)

        replay, calls = _run_replay(self._graph(), tensors)

        assert calls == [(self.HQ, False, False)] * len(self.KV_LENS)
        expected = self._dense_reference(q, dense_k, dense_v)
        torch.testing.assert_close(replay[4], expected, rtol=1e-5, atol=1e-5)
        assert len(probes) == (2 if repeated else 4)

    def test_gqa_segment_that_hits_math_even_expanded_is_refused(
        self, monkeypatch
    ) -> None:
        _force_gpu_gqa_dispatch(monkeypatch, native_fused=False, expanded_fused=False)
        q, k_pages, v_pages, page_table, _, _ = self._build()

        with pytest.raises(UnsupportedGraphError, match="math backend"):
            _run_replay(self._graph(), self._tensors(q, k_pages, v_pages, page_table))

    def test_gqa_segment_that_stays_fused_keeps_native_enable_gqa(
        self, monkeypatch
    ) -> None:
        _force_gpu_gqa_dispatch(monkeypatch, native_fused=True, expanded_fused=False)
        q, k_pages, v_pages, page_table, _, _ = self._build()

        _, calls = _run_replay(
            self._graph(), self._tensors(q, k_pages, v_pages, page_table)
        )

        assert calls == [(self.HKV, True, False)] * len(self.KV_LENS)

    def test_sink_timed_run_has_no_setup(self) -> None:
        """Sinks run a manual fp32 attention per sequence. The gather, casts,
        K/V expansion, masks and sink logits are built once; a timed run only
        slices Q, does the attention math and re-packs."""
        q, k_pages, v_pages, page_table, _, _ = self._build()
        graph = self._graph(causal_mask_bottom_right=True)
        graph["nodes"][0]["inputs"]["sink_token_tensor_uid"] = 9
        tensors = self._tensors(q, k_pages, v_pages, page_table)
        tensors[9] = torch.randn(self.HQ)

        primed, timed, _ = _replay_sdpa(graph, tensors)

        # A K/V expansion copies (clone); matmul's own broadcast is an expand view.
        setup = ("index", "clone", "_to_copy", "arange", "masked_fill")
        leaked = [op for op in timed if op.split(".")[1] in setup]
        assert not leaked, f"setup in timed run: {leaked}"
        assert "aten.index.Tensor" in primed

    def test_backward_still_refuses_paged(self) -> None:
        """Only the forward handler gathers. A paged backward would otherwise
        compute a dense gradient and call it correct."""
        graph = {
            "name": "paged_bwd",
            "compute_data_type": "float",
            "io_data_type": "float",
            "tensors": [],
            "nodes": [
                {
                    "name": "",
                    "type": "SdpaBackwardAttributes",
                    "compute_data_type": "float",
                    "inputs": {
                        "q_tensor_uid": 1,
                        "k_tensor_uid": 2,
                        "v_tensor_uid": 3,
                        "o_tensor_uid": 4,
                        "do_tensor_uid": 5,
                        "stats_tensor_uid": 6,
                        "page_table_k_tensor_uid": 7,
                        "page_table_v_tensor_uid": 8,
                        "seq_len_q_tensor_uid": 12,
                        "seq_len_kv_tensor_uid": 13,
                    },
                    "outputs": {
                        "dq_tensor_uid": 9,
                        "dk_tensor_uid": 10,
                        "dv_tensor_uid": 11,
                    },
                    "attributes": {"causal_mask": False},
                }
            ],
        }
        with pytest.raises(UnsupportedGraphError, match="page_table"):
            pytorch_ops.compile_graph(graph)


class TestPyTorchSdpaPagedRagged:
    """Ragged Q/O over a non-ragged paged K/V cache (RFC 0014 limitation 9).

    Reuses the page-table gather of ``TestPyTorchSdpaPaged``; only the query
    side's shape and addressing change, from packed ``[1, H, total_q, D]``
    (a running offset) to per-batch ``[B, H, S_max, D]`` (addressed by
    batch), as a ragged tensor decodes after ``buffer_manager`` resolves it.
    """

    PAGE = 16
    HQ, HKV, D = 8, 2, 64
    KV_LENS = [40, 27]
    Q_LENS = [5, 3]
    S_MAX = 6  # Above max(Q_LENS): padding rows exist and must read as 0.
    BLOCKS_PER_SEQ = 4
    NUM_BLOCKS = 16

    def _build(self, seed: int = 0):
        torch.manual_seed(seed)
        num_seqs = len(self.KV_LENS)
        dense_k = [
            torch.randn(self.HKV, n, self.D, dtype=torch.float32) for n in self.KV_LENS
        ]
        dense_v = [
            torch.randn(self.HKV, n, self.D, dtype=torch.float32) for n in self.KV_LENS
        ]

        k_pages = torch.full(
            (self.NUM_BLOCKS, self.HKV, self.PAGE, self.D), 999.0, dtype=torch.float32
        )
        v_pages = torch.full(
            (self.NUM_BLOCKS, self.HKV, self.PAGE, self.D), -999.0, dtype=torch.float32
        )
        page_table = torch.zeros(num_seqs, self.BLOCKS_PER_SEQ, dtype=torch.int32)

        scrambled = [13, 2, 7, 11, 0, 5, 9, 3]
        nxt = 0
        for s in range(num_seqs):
            needed = (self.KV_LENS[s] + self.PAGE - 1) // self.PAGE
            for b in range(needed):
                blk = scrambled[nxt]
                nxt += 1
                page_table[s, b] = blk
                lo = b * self.PAGE
                hi = min(lo + self.PAGE, self.KV_LENS[s])
                k_pages[blk, :, : hi - lo, :] = dense_k[s][:, lo:hi, :]
                v_pages[blk, :, : hi - lo, :] = dense_v[s][:, lo:hi, :]

        # Per-batch dense Q, as a ragged tensor decodes: random past each
        # q_len, to prove the handler never reads or writes there.
        q = torch.randn(num_seqs, self.HQ, self.S_MAX, self.D, dtype=torch.float32)
        return q, k_pages, v_pages, page_table, dense_k, dense_v

    def _graph(self, **attr_overrides):
        attributes = {
            "causal_mask": False,
            "causal_mask_bottom_right": False,
            "padding_mask": False,
            "alibi_mask": False,
            "attn_scale_value": 1.0 / (self.D**0.5),
            "left_bound": -1,
            "right_bound": -1,
            "diagonal_alignment": "TOP_LEFT",
        }
        attributes.update(attr_overrides)
        return {
            "name": "paged_ragged",
            "compute_data_type": "float",
            "io_data_type": "float",
            "tensors": [
                {
                    "uid": 1,
                    "name": "q",
                    "ragged_offset_tensor_uid": 20,
                    "ragged_offset_multiplier": 1,
                },
                {
                    "uid": 4,
                    "name": "o",
                    "ragged_offset_tensor_uid": 20,
                    "ragged_offset_multiplier": 1,
                },
            ],
            "nodes": [
                {
                    "name": "",
                    "type": "SdpaAttributes",
                    "compute_data_type": "float",
                    "inputs": {
                        "q_tensor_uid": 1,
                        "k_tensor_uid": 2,
                        "v_tensor_uid": 3,
                        "seq_len_q_tensor_uid": 7,
                        "seq_len_kv_tensor_uid": 8,
                        "page_table_k_tensor_uid": 5,
                        "page_table_v_tensor_uid": 6,
                    },
                    "outputs": {"o_tensor_uid": 4, "stats_tensor_uid": None},
                    "attributes": attributes,
                }
            ],
        }

    def _tensors(self, q, k_pages, v_pages, page_table):
        return {
            1: q,
            2: k_pages,
            3: v_pages,
            5: page_table,
            6: page_table,
            7: torch.tensor(self.Q_LENS, dtype=torch.int32),
            8: torch.tensor(self.KV_LENS, dtype=torch.int32),
        }

    def test_ragged_query_matches_the_dense_per_sequence_reference(self) -> None:
        """Each sequence's live rows must match an independent dense SDPA call
        on that sequence's own gathered K/V; padding rows (q_len..S_MAX) must
        read back as 0, proving the handler neither reads nor writes there."""
        import torch.nn.functional as F

        q, k_pages, v_pages, page_table, dense_k, dense_v = self._build()
        tensors = self._tensors(q, k_pages, v_pages, page_table)

        pytorch_ops.execute_graph(self._graph(), tensors)

        o = tensors[4]
        assert o.shape == (len(self.KV_LENS), self.HQ, self.S_MAX, self.D)
        rep = self.HQ // self.HKV
        for s, q_len in enumerate(self.Q_LENS):
            expected = F.scaled_dot_product_attention(
                q[s : s + 1, :, :q_len, :],
                dense_k[s].repeat_interleave(rep, dim=0).unsqueeze(0),
                dense_v[s].repeat_interleave(rep, dim=0).unsqueeze(0),
                scale=1.0 / (self.D**0.5),
            )
            torch.testing.assert_close(o[s : s + 1, :, :q_len, :], expected)
            assert torch.all(o[s : s + 1, :, q_len:, :] == 0), "padding rows must be 0"

    def test_ragged_kv_over_paged_still_refuses(self) -> None:
        """The page pool itself must stay non-ragged (RFC 0014 limitation 9)."""
        q, k_pages, v_pages, page_table, _, _ = self._build()
        tensors = self._tensors(q, k_pages, v_pages, page_table)
        graph = self._graph()
        graph["tensors"].append(
            {
                "uid": 2,
                "name": "k",
                "ragged_offset_tensor_uid": 20,
                "ragged_offset_multiplier": 1,
            }
        )
        with pytest.raises(UnsupportedGraphError, match="ragged"):
            pytorch_ops.execute_graph(graph, tensors)


def _paired_sdpa(b, hq, hkv, sq, skv, dqk, dv, causal, dtype):
    graph = sdpa_graph(
        b=b,
        hq=hq,
        hkv=hkv,
        s=sq,
        s_kv=skv,
        d=dqk,
        d_v=dv,
        dtype=dtype,
        causal_mask=causal,
        padding_mask=True,
    )
    node = graph["nodes"][0]
    node["inputs"].update(seq_len_q_tensor_uid=5, seq_len_kv_tensor_uid=6)
    node["outputs"]["stats_tensor_uid"] = 7
    graph["tensors"].extend(
        {
            "uid": uid,
            "dims": [b, 1, 1, 1],
            "strides": [1, 1, 1, 1],
            "data_type": "int32",
        }
        for uid in (5, 6)
    )
    graph["tensors"].append(bshd_tensor(7, "stats", b, hq, sq, 1, "float"))
    return graph


def _paired_inputs(graph, q_lens, kv_lens):
    from dnn_benchmarking.execution.pytorch_buffer_manager import (
        PyTorchCudaBufferManager,
    )
    from dnn_benchmarking.graph.loader import GraphLoader

    bm = PyTorchCudaBufferManager(
        GraphLoader().extract_tensor_info(graph), device="cpu"
    )
    bm.allocate_all()
    tensors = bm.get_tensors()
    q, k, v = (tensors[uid] for uid in (1, 2, 3))
    q.zero_()
    k.zero_()
    q[..., 0] = torch.arange(q.shape[1]).view(1, -1, 1) / 8.0
    k[..., 0] = 1.0
    v.copy_(torch.arange(v.shape[1]).view(1, -1, 1, 1) + 0.5)
    tensors[5].flatten().copy_(torch.tensor(q_lens))
    tensors[6].flatten().copy_(torch.tensor(kv_lens))
    return tensors


def _run_paired_fused_cpu(graph, tensors, keep_last_dim):
    from dnn_benchmarking.execution.pytorch_ops.handlers import sdpa

    class FusedAttention(torch.autograd.Function):
        @staticmethod
        def forward(ctx, query, key, value, causal, scale):
            rows = torch.arange(1, query.shape[-2] + 1)
            counts = (
                rows.clamp(max=key.shape[-2])
                if causal
                else torch.full_like(rows, key.shape[-2])
            )
            lse = query[..., 0].float() * scale + counts.log()
            ctx._saved_logsumexp = lse.unsqueeze(-1) if keep_last_dim else lse
            first = value[..., :1, :]
            if value.shape[1] != query.shape[1]:
                first = first.repeat_interleave(query.shape[1] // value.shape[1], dim=1)
            return first.expand(-1, -1, query.shape[-2], -1)

    def fused(q, k, v, *, is_causal, scale, **kwargs):
        return FusedAttention.apply(q, k, v, is_causal, scale)

    replay = pytorch_ops.ReplayTensors(tensors)
    plan = pytorch_ops.compile_graph(graph)
    with patch.object(sdpa, "execute_selected_sdpa", fused):
        plan.execute(replay)
        plan.execute(replay)
    return replay[4], replay[7]


def test_bshd_asymmetric_paired_sdpa_keeps_fused_stats_shape():
    graph = _paired_sdpa(3, 12, 12, 1536, 1536, 192, 128, True, "bfloat16")
    tensors = _paired_inputs(graph, [1536, 128, 512], [1536, 256, 384])
    with pytorch_ops.reference_sdpa_pass():
        pytorch_ops.execute_graph(graph, tensors)

    output, stats = _run_paired_fused_cpu(graph, tensors, keep_last_dim=True)

    torch.testing.assert_close(output, tensors[4])
    torch.testing.assert_close(stats, tensors[7], rtol=1e-6, atol=1e-6)


@settings(max_examples=24, deadline=None)
@given(
    causal=st.booleans(),
    keep_last_dim=st.booleans(),
    heads=st.integers(1, 4),
    group=st.integers(1, 3),
    q_lens=st.tuples(st.integers(0, 7), st.integers(0, 7)),
    kv_lens=st.tuples(st.integers(0, 9), st.integers(0, 9)),
    dv=st.integers(1, 8),
)
def test_paired_sdpa_fused_output_agrees_across_storage_layouts(
    causal, keep_last_dim, heads, group, q_lens, kv_lens, dv
):
    graph = _paired_sdpa(2, heads * group, heads, 7, 9, 8, dv, causal, "float")
    bshd = _paired_inputs(graph, q_lens, kv_lens)
    for tensor in graph["tensors"]:
        _, h, s, d = tensor["dims"]
        tensor["strides"] = [h * s * d, s * d, d, 1]
    bhsd = _paired_inputs(graph, q_lens, kv_lens)
    with pytorch_ops.reference_sdpa_pass():
        pytorch_ops.execute_graph(graph, bhsd)

    for tensors in (bshd, bhsd):
        output, stats = _run_paired_fused_cpu(graph, tensors, keep_last_dim)
        torch.testing.assert_close(output, bhsd[4])
        torch.testing.assert_close(stats, bhsd[7])


# Varlen forward: the per-batch path also copies each batch into the output.
_VARLEN_TIMED_OPS = _SDPA_TIMED_OPS | {"aten.copy_.default"}


class TestPyTorchSdpaVarlen:
    """Non-paged varlen forward and backward.

    The tensors are logical (batch ``b`` at index ``b``) and the lengths bound
    each batch.
    """

    B, HQ, HKV, SQ, SKV, D = 3, 4, 2, 5, 6, 8
    Q_LENS = [5, 2, 3]
    KV_LENS = [6, 4, 1]
    SCALE = 0.5

    def _graph(self, stats=False, sink=False, cu=(), **attributes):
        inputs = {"q_tensor_uid": 1, "k_tensor_uid": 2, "v_tensor_uid": 3}
        for side in ("q", "kv"):
            prefix = "cu_seq_len" if side in cu else "seq_len"
            inputs[f"{prefix}_{side}_tensor_uid"] = 7 if side == "q" else 8
        if sink:
            inputs["sink_token_tensor_uid"] = 9
        outputs = {"o_tensor_uid": 4}
        if stats:
            outputs["stats_tensor_uid"] = 5
        if cu:
            # cu_seq_len needs padding_mask=true (rocm-libraries#14560 Rule 6c).
            attributes = {"padding_mask": True, **attributes}
        return {
            "nodes": [
                {
                    "type": "SdpaAttributes",
                    "inputs": inputs,
                    "outputs": outputs,
                    "attributes": {"attn_scale_value": self.SCALE, **attributes},
                }
            ]
        }

    def _tensors(self, cu=(), seed=0):
        torch.manual_seed(seed)

        def lengths(side, values):
            if side in cu:
                return torch.tensor([0, *values], dtype=torch.int32).cumsum(0).int()
            return torch.tensor(values, dtype=torch.int32)

        return {
            1: torch.randn(self.B, self.HQ, self.SQ, self.D),
            2: torch.randn(self.B, self.HKV, self.SKV, self.D),
            3: torch.randn(self.B, self.HKV, self.SKV, self.D),
            7: lengths("q", self.Q_LENS),
            8: lengths("kv", self.KV_LENS),
        }

    def test_varlen_default_math_warns_without_dispatch_capture(self) -> None:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        from dnn_benchmarking.execution.pytorch_dispatch import MATH_FORWARD_NOTE

        tensors = self._tensors()
        expected, _ = self._loop(tensors)
        replay = pytorch_ops.ReplayTensors(tensors)
        with sdpa_kernel(SDPBackend.MATH):
            pytorch_ops.compile_graph(self._graph()).execute(replay)

        torch.testing.assert_close(replay[4], expected, rtol=1e-5, atol=1e-5)
        assert MATH_FORWARD_NOTE in replay.notes

    def _loop(self, tensors, mode=None, sink=None, mask=None, width=None):
        """Rows with nothing live get O = 0 and LSE = -inf (the sink logit if any).

        ``width`` keeps the ``width`` keys up to and including the diagonal of
        the ``bottom_right`` mode, where every row at or past ``dead`` has one."""
        q, k, v = tensors[1], tensors[2], tensors[3]
        rep = self.HQ // self.HKV
        o = torch.zeros(self.B, self.HQ, self.SQ, self.D)
        lse = torch.full((self.B, self.HQ, self.SQ, 1), float("-inf"))
        for b, (lq, lkv) in enumerate(zip(self.Q_LENS, self.KV_LENS)):
            if sink is not None:
                lse[b : b + 1, :, :lq] = sink.reshape(1, -1, 1, 1)
            dead = max(0, lq - lkv) if mode == "bottom_right" else 0
            if lq <= dead:
                continue
            q_b = q[b : b + 1, :, dead:lq]
            k_b = k[b : b + 1, :, :lkv].repeat_interleave(rep, dim=1)
            v_b = v[b : b + 1, :, :lkv].repeat_interleave(rep, dim=1)
            keep = None
            if mode == "causal":
                keep = torch.ones(lq, lkv, dtype=torch.bool).tril()
            elif mode == "bottom_right":
                keep = torch.ones(lq, lkv, dtype=torch.bool).tril(lkv - lq)
            if width is not None:
                keep &= torch.ones(lq, lkv, dtype=torch.bool).triu(lkv - lq - width + 1)
            if keep is not None:
                keep = keep[dead:]
            scores = (q_b @ k_b.transpose(-2, -1)) * self.SCALE
            if mask is not None:
                scores = scores + mask[b : b + 1, :, dead:lq, :lkv]
            if keep is not None:
                scores = scores.masked_fill(~keep, float("-inf"))
            row_lse = torch.logsumexp(scores, dim=-1, keepdim=True)
            if sink is not None:
                row_lse = torch.logaddexp(row_lse, sink.reshape(1, -1, 1, 1))
            o_b = torch.exp(scores - row_lse) @ v_b
            o[b : b + 1, :, dead:lq] = o_b
            lse[b : b + 1, :, dead:lq] = row_lse
        return o, lse

    @pytest.mark.parametrize(
        "attributes,mode",
        [
            ({}, None),
            ({"causal_mask": True}, "causal"),
            ({"causal_mask_bottom_right": True}, "bottom_right"),
        ],
        ids=["full", "causal", "bottom-right"],
    )
    @pytest.mark.parametrize(
        "cu", [(), ("q", "kv"), ("kv",)], ids=["seq", "cu", "mixed"]
    )
    def test_forward_matches_the_dense_loop(self, attributes, mode, cu) -> None:
        tensors = self._tensors(cu)
        expected_o, expected_lse = self._loop(tensors, mode)

        pytorch_ops.execute_graph(self._graph(stats=True, cu=cu, **attributes), tensors)

        torch.testing.assert_close(tensors[4], expected_o, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(tensors[5], expected_lse, rtol=1e-5, atol=1e-5)

    def test_cpu_varlen_reference_keeps_fp32_stats(self, monkeypatch):
        from dnn_benchmarking.execution.pytorch_ops.handlers import sdpa

        tensors = self._tensors()
        _, expected = self._loop(tensors)
        monkeypatch.setattr(
            sdpa, "fused_logsumexp", lambda output, rows: output[..., :rows, :1] + 1
        )

        pytorch_ops.execute_graph(self._graph(stats=True), tensors)

        torch.testing.assert_close(tensors[5], expected)

    @pytest.mark.parametrize("sink", [False, True], ids=["no-sink", "sink"])
    def test_bottom_right_window_with_more_queries_than_keys(self, sink) -> None:
        """Batch 2 (lq=5, lkv=3), bottom-right, width 2: rows 0 and 1 are dead,
        and row 4 keeps keys 1 and 2 only. The live block starts at row 2, so
        it must keep the window rather than run as plain causal."""
        self.Q_LENS, self.KV_LENS = [5, 2, 5], [6, 4, 3]
        tensors = self._tensors()
        sink_logits = None
        if sink:
            tensors[9] = sink_logits = torch.randn(self.HQ)
        expected_o, expected_lse = self._loop(
            tensors, "bottom_right", sink=sink_logits, width=2
        )

        pytorch_ops.execute_graph(
            self._graph(
                stats=True,
                sink=sink,
                left_bound=2,
                right_bound=0,
                diagonal_alignment="BOTTOM_RIGHT",
            ),
            tensors,
        )

        torch.testing.assert_close(tensors[4], expected_o, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(tensors[5], expected_lse, rtol=1e-5, atol=1e-5)

    def test_lengths_under_parameters_bound_each_batch(self) -> None:
        """The layout resolver finds seq_len in any node section. The handler
        must find it there too and compute each batch on its lengths, not the
        dense problem."""
        tensors = self._tensors()
        expected_o, expected_lse = self._loop(tensors)
        graph = self._graph(stats=True)
        node = graph["nodes"][0]
        node["parameters"] = {
            key: node["inputs"].pop(key)
            for key in ("seq_len_q_tensor_uid", "seq_len_kv_tensor_uid")
        }

        pytorch_ops.execute_graph(graph, tensors)

        torch.testing.assert_close(tensors[4], expected_o, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(tensors[5], expected_lse, rtol=1e-5, atol=1e-5)

    def test_rows_without_live_keys_or_past_a_length_are_zero_with_minus_inf_stats(
        self,
    ) -> None:
        tensors = self._tensors()
        pytorch_ops.execute_graph(
            self._graph(stats=True, causal_mask_bottom_right=True), tensors
        )

        for b, (lq, lkv) in enumerate(zip(self.Q_LENS, self.KV_LENS)):
            dead = max(0, lq - lkv)
            empty = list(range(dead)) + list(range(lq, self.SQ))
            assert not tensors[4][b, :, empty].any()
            assert torch.isneginf(tensors[5][b, :, empty]).all()
            assert torch.isfinite(tensors[5][b, :, dead:lq]).all()

    @pytest.mark.parametrize("sink", [False, True], ids=["no-sink", "sink"])
    def test_window_rows_past_the_keys_are_dead_not_nan(self, sink) -> None:
        """Top-left window w=2, lq >= lkv + w: batch 2 (lq=3, lkv=1) has row 2 with
        no key in the band."""
        tensors = self._tensors()
        if sink:
            tensors[9] = torch.randn(self.HQ)
        width = 2
        rep = self.HQ // self.HKV
        expected_o = torch.zeros(self.B, self.HQ, self.SQ, self.D)
        expected_lse = torch.full((self.B, self.HQ, self.SQ, 1), float("-inf"))
        for b, (lq, lkv) in enumerate(zip(self.Q_LENS, self.KV_LENS)):
            keep = torch.ones(lq, lkv, dtype=torch.bool).tril().triu(1 - width)
            k_b = tensors[2][b : b + 1, :, :lkv].repeat_interleave(rep, dim=1)
            v_b = tensors[3][b : b + 1, :, :lkv].repeat_interleave(rep, dim=1)
            scores = tensors[1][b : b + 1, :, :lq] @ k_b.transpose(-2, -1)
            scores = (scores * self.SCALE).masked_fill(~keep, float("-inf"))
            lse = torch.logsumexp(scores, dim=-1, keepdim=True)
            if sink:
                lse = torch.logaddexp(lse, tensors[9].reshape(1, -1, 1, 1))
            live = keep.any(-1) | sink
            expected_o[b : b + 1, :, :lq][:, :, live] = (torch.exp(scores - lse) @ v_b)[
                :, :, live
            ]
            expected_lse[b : b + 1, :, :lq][:, :, live] = lse[:, :, live]
        assert not keep.all() and not keep.any(-1).all()

        pytorch_ops.execute_graph(
            self._graph(stats=True, sink=sink, left_bound=width, right_bound=0),
            tensors,
        )

        assert not torch.isnan(tensors[4]).any()
        assert not torch.isnan(tensors[5]).any()
        torch.testing.assert_close(tensors[4], expected_o, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(tensors[5], expected_lse, rtol=1e-5, atol=1e-5)
        assert not tensors[4][2, :, 2].any()

    def test_bottom_right_rows_past_the_keys_run_as_native_causal(self) -> None:
        """Batch 2 (lq=3, lkv=1) has two dead rows. Its live block is top-left
        causal, so the call must stay native (no ``attn_mask``) to remain
        eligible for the fused kernels."""
        from dnn_benchmarking.execution.pytorch_ops.handlers import sdpa

        real = sdpa.execute_selected_sdpa
        calls = []

        def spy(q, k, v, *, attn_mask=None, is_causal=False, **kwargs):
            calls.append(
                (int(q.shape[-2]), int(k.shape[-2]), attn_mask is None, is_causal)
            )
            return real(q, k, v, attn_mask=attn_mask, is_causal=is_causal, **kwargs)

        tensors = self._tensors()
        expected_o, _ = self._loop(tensors, "bottom_right")
        with patch.object(sdpa, "execute_selected_sdpa", spy):
            pytorch_ops.execute_graph(
                self._graph(causal_mask_bottom_right=True), tensors
            )

        assert (1, 1, True, True) in calls
        assert not [c for c in calls if c[:2] == (1, 1) and not c[2]]
        torch.testing.assert_close(tensors[4], expected_o, rtol=1e-5, atol=1e-5)

    @pytest.mark.parametrize(
        "masked_first", [False, True], ids=["native-first", "masked-first"]
    )
    @pytest.mark.parametrize("masked_hits_math", [False, True], ids=["fused", "math"])
    def test_gqa_math_refusal_covers_a_masked_batch_in_any_position(
        self, monkeypatch, masked_first, masked_hits_math
    ) -> None:
        """Bottom-right batches (lq=4, lkv=4) and (lq=3, lkv=5): the first is a
        native causal call, the second a masked one. When only a masked call
        would run on math, native or expanded, the graph is refused whichever
        batch comes first."""
        from dnn_benchmarking.execution.pytorch_ops.handlers import sdpa

        q_lens, kv_lens = [[4, 3], [4, 5]]
        if masked_first:
            q_lens, kv_lens = q_lens[::-1], kv_lens[::-1]
        torch.manual_seed(0)
        tensors = {
            1: torch.randn(2, self.HQ, 4, self.D),
            2: torch.randn(2, self.HKV, 5, self.D),
            3: torch.randn(2, self.HKV, 5, self.D),
            7: torch.tensor(q_lens, dtype=torch.int32),
            8: torch.tensor(kv_lens, dtype=torch.int32),
        }
        monkeypatch.setattr(
            sdpa, "_gqa_call_is_timed_on_gpu", lambda tensors, q, enable_gqa: enable_gqa
        )
        monkeypatch.setattr(
            sdpa,
            "default_sdpa_avoids_math",
            lambda q, k, v, *, attn_mask, **_: not (
                masked_hits_math and attn_mask is not None
            ),
        )
        graph = self._graph(causal_mask_bottom_right=True)

        if masked_hits_math:
            with pytest.raises(UnsupportedGraphError, match="math"):
                pytorch_ops.execute_graph(graph, tensors)
        else:
            pytorch_ops.execute_graph(graph, tensors)

    @pytest.mark.parametrize(
        "shape",
        [(3, 1, 5, 6), (1, 1, 5, 6), (3, 1, 1, 6)],
        ids=["per-batch", "broadcast-batch", "broadcast-rows"],
    )
    @pytest.mark.parametrize(
        "attributes,mode",
        [
            ({}, None),
            ({"causal_mask": True}, "causal"),
            ({"causal_mask_bottom_right": True}, "bottom_right"),
        ],
    )
    def test_explicit_attn_mask_is_sliced_per_batch(self, shape, attributes, mode):
        self.Q_LENS, self.KV_LENS = [5, 2, 5], [6, 4, 3]
        tensors = self._tensors()
        mask = torch.randn(*shape)
        tensors[10] = mask
        mask = mask.expand(self.B, 1, self.SQ, self.SKV)
        expected_o, expected_lse = self._loop(tensors, mode=mode, mask=mask)
        graph = self._graph(stats=True, **attributes)
        graph["nodes"][0]["inputs"]["attn_mask_tensor_uid"] = 10

        pytorch_ops.execute_graph(graph, tensors)

        torch.testing.assert_close(tensors[4], expected_o, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(tensors[5], expected_lse, rtol=1e-5, atol=1e-5)

    @pytest.mark.parametrize("mode", [None, "bottom_right"])
    def test_sinks_enter_the_denominator_and_fill_empty_rows(self, mode) -> None:
        tensors = self._tensors()
        tensors[9] = torch.randn(self.HQ)
        expected_o, expected_lse = self._loop(tensors, mode, sink=tensors[9])
        attributes = {"causal_mask_bottom_right": True} if mode else {}

        pytorch_ops.execute_graph(
            self._graph(stats=True, sink=True, **attributes), tensors
        )

        torch.testing.assert_close(tensors[4], expected_o, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(tensors[5], expected_lse, rtol=1e-5, atol=1e-5)

    @pytest.mark.parametrize("cu", [(), ("q", "kv")], ids=["seq", "cu"])
    def test_timed_run_only_calls_sdpa_and_copies(self, cu) -> None:
        primed, timed, calls = _replay_sdpa(
            self._graph(cu=cu, causal_mask_bottom_right=True), self._tensors(cu)
        )

        assert len(calls) == 2 * self.B
        assert set(timed) <= _VARLEN_TIMED_OPS, f"setup in timed run: {timed}"
        assert timed["aten.copy_.default"] == self.B
        assert set(primed) - _VARLEN_TIMED_OPS

    @pytest.mark.parametrize("stats", [False, True], ids=["no-stats", "stats"])
    def test_gqa_batch_that_hits_math_runs_on_expanded_kv(
        self, stats, monkeypatch
    ) -> None:
        """When default dispatch sends native enable_gqa to math but the call on
        expanded K/V stays fused, each batch expands K/V in setup and calls with
        enable_gqa=False. With stats the expanded K/V still record autograd, so
        the fused kernel emits the log-sum-exp."""
        _force_gpu_gqa_dispatch(monkeypatch, native_fused=False, expanded_fused=True)
        tensors = self._tensors()
        expected_o, expected_lse = self._loop(tensors)

        replay, calls = _run_replay(self._graph(stats=stats), tensors)

        assert calls == [(self.HQ, False, stats)] * self.B
        torch.testing.assert_close(replay[4], expected_o, rtol=1e-5, atol=1e-5)
        if stats:
            torch.testing.assert_close(replay[5], expected_lse, rtol=1e-5, atol=1e-5)

    def test_gqa_batch_that_hits_math_even_expanded_is_refused(
        self, monkeypatch
    ) -> None:
        _force_gpu_gqa_dispatch(monkeypatch, native_fused=False, expanded_fused=False)

        with pytest.raises(UnsupportedGraphError, match="math backend"):
            _run_replay(self._graph(), self._tensors())

    def test_gqa_batch_that_stays_fused_keeps_native_enable_gqa(
        self, monkeypatch
    ) -> None:
        _force_gpu_gqa_dispatch(monkeypatch, native_fused=True, expanded_fused=False)

        _, calls = _run_replay(self._graph(), self._tensors())

        assert calls == [(self.HKV, True, False)] * self.B

    def test_expanded_kv_is_built_in_setup_not_timed(self, monkeypatch) -> None:
        _force_gpu_gqa_dispatch(monkeypatch, native_fused=False, expanded_fused=True)

        _, timed, calls = _replay_sdpa(self._graph(), self._tensors())

        assert calls == [(self.HQ, self.HQ, False)] * (2 * self.B)
        assert set(timed) <= _VARLEN_TIMED_OPS, f"setup in timed run: {timed}"

    def test_lengths_are_read_from_the_host_once(self, monkeypatch) -> None:
        """A seq_len .tolist() on every replay syncs the stream inside the
        staged timer's gated region and deadlocks."""
        replay = pytorch_ops.ReplayTensors(self._tensors())
        length_ptrs = sorted(replay[uid].data_ptr() for uid in (7, 8))
        reads = []
        tolist = torch.Tensor.tolist

        def counting_tolist(t):
            if t.data_ptr() in length_ptrs:
                reads.append(t.data_ptr())
            return tolist(t)

        monkeypatch.setattr(torch.Tensor, "tolist", counting_tolist)
        graph = pytorch_ops.compile_graph(self._graph())
        graph.execute(replay)
        graph.execute(replay)

        assert sorted(reads) == length_ptrs

    @staticmethod
    def _backward_graph(**attributes):
        return {
            "nodes": [
                {
                    "type": "SdpaBackwardAttributes",
                    "inputs": {
                        "q_tensor_uid": 1,
                        "k_tensor_uid": 2,
                        "v_tensor_uid": 3,
                        "o_tensor_uid": 4,
                        "do_tensor_uid": 5,
                        "stats_tensor_uid": 6,
                        "seq_len_q_tensor_uid": 7,
                        "seq_len_kv_tensor_uid": 8,
                    },
                    "outputs": {
                        "dq_tensor_uid": 10,
                        "dk_tensor_uid": 11,
                        "dv_tensor_uid": 12,
                    },
                    "attributes": {"attn_scale_value": 0.5, **attributes},
                }
            ]
        }

    @pytest.mark.parametrize(
        "mode,width,attributes",
        [
            (None, None, {}),
            ("causal", None, {"causal_mask": True}),
            ("bottom_right", None, {"causal_mask_bottom_right": True}),
            ("bottom_right", 2, {"causal_mask_bottom_right": True, "left_bound": 2}),
        ],
        ids=["full", "causal", "bottom-right", "bottom-right-window"],
    )
    def test_backward_matches_per_batch_autograd_and_is_zero_past_lengths(
        self, mode, width, attributes
    ) -> None:
        tensors = self._tensors()
        o, lse = self._loop(tensors, mode, width=width)
        do = torch.randn(self.B, self.HQ, self.SQ, self.D)
        tensors.update({4: o, 5: do, 6: lse})
        rep = self.HQ // self.HKV

        dq_ref = torch.zeros_like(tensors[1])
        dk_ref = torch.zeros_like(tensors[2])
        dv_ref = torch.zeros_like(tensors[3])
        for b, (lq, lkv) in enumerate(zip(self.Q_LENS, self.KV_LENS)):
            q_g = tensors[1][b : b + 1, :, :lq].clone().requires_grad_()
            k_g = tensors[2][b : b + 1, :, :lkv].clone().requires_grad_()
            v_g = tensors[3][b : b + 1, :, :lkv].clone().requires_grad_()
            keep = None
            if mode is not None:
                shift = lkv - lq if mode == "bottom_right" else 0
                keep = torch.ones(lq, lkv, dtype=torch.bool).tril(shift)
                if width is not None:
                    keep &= torch.ones_like(keep).triu(shift - width + 1)
            out = torch.nn.functional.scaled_dot_product_attention(
                q_g,
                k_g.repeat_interleave(rep, dim=1),
                v_g.repeat_interleave(rep, dim=1),
                attn_mask=keep,
                scale=self.SCALE,
            )
            out.backward(do[b : b + 1, :, :lq])
            dq_ref[b : b + 1, :, :lq] = q_g.grad
            dk_ref[b : b + 1, :, :lkv] = k_g.grad
            dv_ref[b : b + 1, :, :lkv] = v_g.grad

        pytorch_ops.execute_graph(self._backward_graph(**attributes), tensors)

        torch.testing.assert_close(tensors[10], dq_ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(tensors[11], dk_ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(tensors[12], dv_ref, rtol=1e-4, atol=1e-4)
        for b, (lq, lkv) in enumerate(zip(self.Q_LENS, self.KV_LENS)):
            assert not tensors[10][b, :, lq:].any()
            assert not tensors[11][b, :, lkv:].any()
            assert not tensors[12][b, :, lkv:].any()

    def test_backward_sink_grad_with_per_batch_bottom_right_window(self):
        self.Q_LENS, self.KV_LENS = [5, 2, 5], [6, 4, 3]
        tensors = self._tensors()
        sink = torch.randn(self.HQ, dtype=torch.float64, requires_grad=True)
        o, lse = self._loop(
            tensors, "bottom_right", sink=sink.detach().float(), width=2
        )
        do = torch.randn_like(o)
        tensors.update({4: o, 5: do, 6: lse, 9: sink.detach().float()})
        graph = self._backward_graph(causal_mask_bottom_right=True, left_bound=2)
        node = graph["nodes"][0]
        node["inputs"]["sink_token_tensor_uid"] = 9
        node["outputs"]["dsink_token_tensor_uid"] = 13

        loss = 0.0
        rep = self.HQ // self.HKV
        for b, (lq, lkv) in enumerate(zip(self.Q_LENS, self.KV_LENS)):
            q = tensors[1][b, :, :lq].double()
            k = tensors[2][b, :, :lkv].double().repeat_interleave(rep, dim=0)
            v = tensors[3][b, :, :lkv].double().repeat_interleave(rep, dim=0)
            distance = torch.arange(lq)[:, None] + lkv - lq - torch.arange(lkv)
            scores = q @ k.transpose(-2, -1) * self.SCALE
            scores = scores.masked_fill((distance < 0) | (distance >= 2), -torch.inf)
            logits = torch.cat((scores, sink[:, None, None].expand(-1, lq, 1)), dim=-1)
            output = logits.softmax(dim=-1)[..., :-1] @ v
            loss = loss + (output * do[b, :, :lq]).sum()
        (expected,) = torch.autograd.grad(loss, sink)

        pytorch_ops.execute_graph(graph, tensors)

        torch.testing.assert_close(
            tensors[13].reshape(-1), expected.float(), rtol=1e-5, atol=1e-6
        )

    def test_backward_slices_an_explicit_attn_mask_per_batch(self) -> None:
        tensors = self._tensors()
        mask = torch.randn(self.B, 1, self.SQ, self.SKV)
        o, lse = self._loop(tensors, mask=mask)
        do = torch.randn(self.B, self.HQ, self.SQ, self.D)
        tensors.update({4: o, 5: do, 6: lse, 13: mask})
        rep = self.HQ // self.HKV

        dq_ref = torch.zeros_like(tensors[1])
        dk_ref = torch.zeros_like(tensors[2])
        dv_ref = torch.zeros_like(tensors[3])
        for b, (lq, lkv) in enumerate(zip(self.Q_LENS, self.KV_LENS)):
            q_g = tensors[1][b : b + 1, :, :lq].clone().requires_grad_()
            k_g = tensors[2][b : b + 1, :, :lkv].clone().requires_grad_()
            v_g = tensors[3][b : b + 1, :, :lkv].clone().requires_grad_()
            out = torch.nn.functional.scaled_dot_product_attention(
                q_g,
                k_g.repeat_interleave(rep, dim=1),
                v_g.repeat_interleave(rep, dim=1),
                attn_mask=mask[b : b + 1, :, :lq, :lkv],
                scale=self.SCALE,
            )
            out.backward(do[b : b + 1, :, :lq])
            dq_ref[b : b + 1, :, :lq] = q_g.grad
            dk_ref[b : b + 1, :, :lkv] = k_g.grad
            dv_ref[b : b + 1, :, :lkv] = v_g.grad

        graph = self._backward_graph()
        graph["nodes"][0]["inputs"]["attn_mask_tensor_uid"] = 13
        pytorch_ops.execute_graph(graph, tensors)

        torch.testing.assert_close(tensors[10], dq_ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(tensors[11], dk_ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(tensors[12], dv_ref, rtol=1e-4, atol=1e-4)


class TestSdpaTimedRegion:
    """After priming, a replayed dense SDPA forward runs only the op itself.

    K/V head expansion, sliding-window masks and the stats operands derive
    from constant inputs. The benchmark path builds them once, so they must not
    reappear in timed iterations.
    """

    @staticmethod
    def _graph(stats: bool = False, **attributes):
        outputs = {"o_tensor_uid": 4}
        if stats:
            outputs["stats_tensor_uid"] = 5
        return {
            "nodes": [
                {
                    "type": "SdpaAttributes",
                    "inputs": {"q_tensor_uid": 1, "k_tensor_uid": 2, "v_tensor_uid": 3},
                    "outputs": outputs,
                    "attributes": {"attn_scale_value": 0.5, **attributes},
                }
            ]
        }

    @staticmethod
    def _tensors(
        hk: int, hv: int, dtype=torch.float32, q_len: int = 4, kv_len: int = 4
    ):
        return {
            1: torch.randn(1, 8, q_len, 16, dtype=dtype),
            2: torch.randn(1, hk, kv_len, 16, dtype=dtype),
            3: torch.randn(1, hv, kv_len, 16, dtype=dtype),
        }

    @pytest.mark.parametrize(
        ("hk", "hv", "attributes", "expected_call", "priming_builds_setup"),
        [
            # Equal K/V heads: PyTorch's enable_gqa on the real-size K/V.
            (2, 2, {}, (2, 2, True), False),
            # Hk != Hv: enable_gqa cannot express it; expanded untimed.
            (2, 1, {}, (8, 8, False), True),
            # Sliding window: the additive mask is built untimed.
            (2, 2, {"left_bound": 1, "right_bound": 0}, (2, 2, True), True),
            # Bottom-right causal with q_len == kv_len is top-left causal:
            # native is_causal, no mask to build.
            (2, 2, {"causal_mask_bottom_right": True}, (2, 2, True), False),
        ],
    )
    def test_timed_run_has_no_setup(
        self, hk, hv, attributes, expected_call, priming_builds_setup
    ) -> None:
        primed, timed, calls = _replay_sdpa(
            self._graph(**attributes), self._tensors(hk, hv)
        )

        assert calls == [expected_call, expected_call]
        assert set(timed) <= _SDPA_TIMED_OPS, f"setup in timed run: {timed}"
        priming_tensor_ops = (
            set(primed) - _SDPA_TIMED_OPS - {"aten._fused_sdp_choice.default"}
        )
        assert bool(priming_tensor_ops) == priming_builds_setup

    def test_alibi_timed_run_has_no_setup(self) -> None:
        """The kernel reads the ALiBi bias in the graph dtype. The bias is
        built and rounded once, so a bf16 timed run neither builds nor casts
        it."""
        primed, timed, _ = _replay_sdpa(
            self._graph(causal_mask=True, alibi_mask=True),
            self._tensors(8, 8, torch.bfloat16),
        )

        assert set(timed) <= _SDPA_TIMED_OPS, f"setup in timed run: {timed}"
        assert set(primed) - _SDPA_TIMED_OPS

    def test_explicit_mask_timed_run_has_no_setup(self) -> None:
        """An explicit dropout mask runs as separate fp32 ops. The K/V
        expansion, the bottom-right band and the dropout scale read are built
        once; a timed run does only the attention math."""
        torch.manual_seed(9)
        graph = self._graph(stats=True, causal_mask_bottom_right=True)
        graph["nodes"][0]["inputs"].update(
            dropout_mask_tensor_uid=6, dropout_scale_tensor_uid=7
        )
        graph["tensors"] = [
            {"uid": uid, "dims": dims, "data_type": "float"}
            for uid, dims in (
                (1, [1, 8, 4, 16]),
                (2, [1, 2, 6, 16]),
                (3, [1, 2, 6, 16]),
                (4, [1, 8, 4, 16]),
                (5, [1, 8, 4, 1]),
                (6, [1, 8, 4, 6]),
                (7, [1]),
            )
        ]
        tensors = self._tensors(2, 2, kv_len=6)
        tensors[6] = (torch.rand(1, 8, 4, 6) < 0.9).float()
        tensors[7] = torch.tensor([1 / 0.9])

        primed, timed, _ = _replay_sdpa(graph, tensors)

        setup = (
            "index",
            "clone",
            "_to_copy",
            "arange",
            "masked_fill",
            "repeat_interleave",
            "_local_scalar_dense",
        )
        leaked = [op for op in timed if op.split(".")[1] in setup]
        assert not leaked, f"setup in timed run: {leaked}"
        assert any(op.split(".")[1] == "arange" for op in primed)

    @pytest.mark.parametrize(
        ("selection", "expected_call"),
        [
            # Strict Flash takes enable_gqa on the real-size K/V.
            ("FLASH", (2, 2, True)),
            # Math would expand inside the call; efficient, cuDNN and
            # overrideable may reject enable_gqa. All get K/V expanded untimed.
            ("MATH", (8, 8, False)),
            ("EFFICIENT", (8, 8, False)),
            ("CUDNN", (8, 8, False)),
            ("OVERRIDEABLE", (8, 8, False)),
        ],
    )
    def test_strict_selection_picks_gqa_form(self, selection, expected_call) -> None:
        from dnn_benchmarking.config import PyTorchSdpaBackendName

        _, timed, calls = _replay_sdpa(
            self._graph(), self._tensors(2, 2), PyTorchSdpaBackendName[selection]
        )

        assert calls == [expected_call, expected_call]
        assert set(timed) <= _SDPA_TIMED_OPS

    @pytest.mark.parametrize(
        ("q_len", "kv_len", "attributes", "expected"),
        [
            # (has mask, is_causal) as the SDPA call receives them.
            (4, 4, {"causal_mask_bottom_right": True}, (False, True)),
            (1, 6, {"causal_mask_bottom_right": True}, (False, False)),
            (4, 6, {"causal_mask_bottom_right": True}, (True, False)),
            (
                1,
                6,
                {"diagonal_alignment": "BOTTOM_RIGHT", "right_bound": 0},
                (False, False),
            ),
            # A window bounds the keys even for one query.
            (1, 6, {"left_bound": 2, "right_bound": 0}, (True, False)),
            # Top-left causal stays native.
            (4, 6, {"causal_mask": True}, (False, True)),
        ],
    )
    def test_bounds_use_native_forms_when_equivalent(
        self, q_len, kv_len, attributes, expected
    ) -> None:
        """Flash rejects any attn_mask, so a mask the bounds do not need would
        send a GQA row to math and get it skipped."""
        bounds: list = []
        _replay_sdpa(
            self._graph(**attributes),
            self._tensors(2, 2, q_len=q_len, kv_len=kv_len),
            bounds=bounds,
        )

        assert bounds == [expected, expected]

    @pytest.mark.parametrize(("q_len", "kv_len"), [(4, 4), (1, 6), (4, 6)])
    def test_bottom_right_output_matches_explicit_mask(self, q_len, kv_len) -> None:
        from dnn_benchmarking.execution.pytorch_ops.handlers.sdpa import (
            _diagonal_band_mask,
        )

        torch.manual_seed(11)
        tensors = self._tensors(8, 8, q_len=q_len, kv_len=kv_len)
        pytorch_ops.execute_graph(self._graph(causal_mask_bottom_right=True), tensors)

        mask = _diagonal_band_mask(
            q_len, kv_len, None, bottom_right=True, device="cpu", dtype=torch.float32
        )
        scores = (tensors[1] @ tensors[2].transpose(-2, -1)) * 0.5 + mask
        torch.testing.assert_close(tensors[4], scores.softmax(-1) @ tensors[3])

    @pytest.mark.parametrize(
        "attributes",
        [
            {"causal_mask_bottom_right": True},
            {"diagonal_alignment": "BOTTOM_RIGHT", "right_bound": 0},
        ],
        ids=["boolean", "alignment"],
    )
    def test_bottom_right_with_more_queries_than_keys_matches_hipdnn(
        self, attributes
    ) -> None:
        """Sq > Skv shifts the diagonal above row 0, so the first queries see no
        key. hipDNN defines those rows as output 0 and log-sum-exp -inf
        (CpuFpReferenceSdpa: "For fully masked rows (sumExp = 0), log(0) = -inf
        which is correct"). The reference pass runs on MATH, whose log-sum-exp
        comes from this handler, so the graph is graded, not declined."""
        tensors = self._tensors(8, 8, q_len=5, kv_len=3)
        with pytorch_ops.reference_sdpa_pass():
            pytorch_ops.execute_graph(self._graph(stats=True, **attributes), tensors)
        o, stats = tensors[4], tensors[5]

        keyless, keyed = slice(0, 2), slice(2, 5)
        assert torch.equal(o[..., keyless, :], torch.zeros_like(o[..., keyless, :]))
        assert torch.isneginf(stats[..., keyless, :]).all()
        assert torch.isfinite(o[..., keyed, :]).all()
        assert torch.isfinite(stats[..., keyed, :]).all()
        assert o[..., keyed, :].abs().sum() > 0

    @pytest.mark.parametrize("attributes", [{}, {"causal_mask": True}])
    def test_stats_timed_run_matches_equal_heads(self, attributes) -> None:
        """With stats, a bf16 GQA timed run does exactly the work of an MHA run
        of the same size: no K expansion and no fp32 casts."""
        _, gqa, _ = _replay_sdpa(
            self._graph(stats=True, **attributes),
            self._tensors(2, 2, torch.bfloat16),
        )
        _, mha, _ = _replay_sdpa(
            self._graph(stats=True, **attributes),
            self._tensors(8, 8, torch.bfloat16),
        )

        assert "aten._to_copy.default" not in gqa
        assert gqa == mha

    def test_sink_timed_run_matches_equal_heads(self) -> None:
        """Sinks run a manual fp32 attention. Its casts, K/V expansion and mask
        are built once, so a bf16 GQA timed run does exactly the work of an MHA
        run of the same size, and the only cast left is the output's."""

        def timed_ops(kv_heads: int) -> Counter:
            graph = self._graph(stats=True, causal_mask_bottom_right=True)
            graph["nodes"][0]["inputs"]["sink_token_tensor_uid"] = 6
            tensors = self._tensors(kv_heads, kv_heads, torch.bfloat16)
            tensors[6] = torch.randn(8)
            return _replay_sdpa(graph, tensors)[1]

        gqa = timed_ops(2)

        assert gqa == timed_ops(8)
        assert gqa["aten._to_copy.default"] == 1, gqa

    def test_sink_forward_warns_when_no_native_sdpa_ran(self) -> None:
        from dnn_benchmarking.execution.pytorch_dispatch import MANUAL_FORWARD_NOTE

        graph = self._graph()
        graph["nodes"][0]["inputs"]["sink_token_tensor_uid"] = 6
        tensors = self._tensors(8, 8)
        tensors[6] = torch.zeros(8)
        replay = pytorch_ops.ReplayTensors(tensors)
        pytorch_ops.compile_graph(graph).execute(replay)

        assert MANUAL_FORWARD_NOTE in replay.notes

    @staticmethod
    def _expected_stats(tensors, causal: bool):
        """Log-sum-exp of the scaled scores, computed without any hoisting."""
        k = tensors[2].repeat_interleave(8 // tensors[2].shape[-3], dim=-3)
        scores = (tensors[1] @ k.transpose(-2, -1)) * 0.5
        if causal:
            keep = torch.ones(4, 4, dtype=torch.bool).tril()
            scores = scores.masked_fill(~keep, float("-inf"))
        return torch.logsumexp(scores, dim=-1, keepdim=True)

    def test_stats_match_unhoisted_reference(self) -> None:
        torch.manual_seed(7)
        tensors = self._tensors(2, 2)
        pytorch_ops.execute_graph(self._graph(stats=True, causal_mask=True), tensors)

        torch.testing.assert_close(tensors[5], self._expected_stats(tensors, True))

    def test_cpu_validation_stats_ignore_rounded_fused_stats(self, monkeypatch):
        from dnn_benchmarking.execution.pytorch_ops.handlers import sdpa

        tensors = self._tensors(8, 8)
        expected = self._expected_stats(tensors, False)
        monkeypatch.setattr(sdpa, "fused_logsumexp", lambda *_: expected + 0.01)
        pytorch_ops.execute_graph(self._graph(stats=True), tensors)
        torch.testing.assert_close(tensors[5], expected)

    @pytest.mark.parametrize("causal", [False, True])
    def test_stats_come_from_fused_kernel(self, causal: bool) -> None:
        """The fused SDPA forward emits the log-sum-exp, as in a training step,
        so a timed run must not compute it again with a score matmul.

        MHA, because CPU Flash takes GQA only in newer torch; older torch
        sends CPU GQA to math, which is the fallback tested below. Fused GQA
        is covered by the GPU test in test_pytorch_benchmark.py.
        """
        torch.manual_seed(3)
        tensors = self._tensors(8, 8)
        replay = pytorch_ops.ReplayTensors(tensors)
        graph = pytorch_ops.compile_graph(self._graph(stats=True, causal_mask=causal))
        graph.execute(replay)
        timed = _record_aten_ops(lambda: graph.execute(replay))

        recomputed = {"aten.logsumexp.default", "aten.bmm.default", "aten.mm.default"}
        assert not recomputed & set(timed), f"stats recomputed in timed run: {timed}"
        torch.testing.assert_close(replay[5], self._expected_stats(tensors, causal))

    def test_padded_flash_forward_uses_saved_stats(self, monkeypatch) -> None:
        from dnn_benchmarking.execution.pytorch_ops.handlers import sdpa

        saved_stats = torch.full((1, 1, 4), 3.5)

        class FlashAttention(torch.autograd.Function):
            @staticmethod
            def forward(ctx, query):
                ctx._saved_logsumexp = saved_stats
                return query.new_full((1, 1, 4, 64), 2)

        def flash_forward(query, key, value, **kwargs):
            return FlashAttention.apply(query)[..., :60]

        monkeypatch.setattr(
            torch.nn.functional, "scaled_dot_product_attention", flash_forward
        )
        replay = pytorch_ops.ReplayTensors(
            {uid: torch.zeros(1, 1, 4, 60) for uid in (1, 2, 3)}
        )
        graph = pytorch_ops.compile_graph(self._graph(stats=True))
        graph.execute(replay)

        torch.testing.assert_close(replay[4], torch.full((1, 1, 4, 60), 2.0))
        torch.testing.assert_close(replay[5], saved_stats.unsqueeze(-1))
        assert sdpa._STATS_FALLBACK_WARNING not in replay.notes

    @pytest.mark.parametrize("library", [None, "ck"])
    @pytest.mark.parametrize("mode", ["replay", "reference", "plain"])
    def test_default_math_fallback_warns_only_for_timed_rows(
        self, monkeypatch, library, mode
    ) -> None:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        from dnn_benchmarking.execution.pytorch_dispatch import MATH_FORWARD_NOTE
        from dnn_benchmarking.execution.pytorch_ops import _sdpa_backend

        monkeypatch.setattr(_sdpa_backend.torch_support, "is_rocm_build", lambda: True)
        monkeypatch.setattr(
            torch.backends.cuda,
            "preferred_rocm_fa_library",
            lambda library=None: "aotriton",
            raising=False,
        )
        inputs = {
            1: torch.zeros(1, 1, 2, 4),
            2: torch.zeros(1, 1, 2, 4),
            3: torch.full((1, 1, 2, 6), 2.0),
        }
        tensors = inputs if mode == "plain" else pytorch_ops.ReplayTensors(inputs)
        graph = pytorch_ops.compile_graph(self._graph())
        state = pytorch_ops.PyTorchSdpaBackendState("default", library)
        reference = (
            _sdpa_backend.reference_sdpa_pass()
            if mode == "reference"
            else nullcontext()
        )
        with (
            sdpa_kernel(SDPBackend.MATH),
            pytorch_ops.use_pytorch_sdpa_backend(state),
            reference,
        ):
            graph.execute(tensors)

        torch.testing.assert_close(tensors[4], torch.full((1, 1, 2, 6), 2.0))
        assert (MATH_FORWARD_NOTE in getattr(tensors, "notes", ())) is (
            mode == "replay"
        )

    def test_math_backend_stats_are_computed(self) -> None:
        """The math backend saves no log-sum-exp, so the handler computes it."""
        from dnn_benchmarking.config import PyTorchSdpaBackendName

        torch.manual_seed(5)
        tensors = self._tensors(2, 2)
        replay = pytorch_ops.ReplayTensors(tensors)
        state = pytorch_ops.PyTorchSdpaBackendState(PyTorchSdpaBackendName.MATH)
        with pytorch_ops.use_pytorch_sdpa_backend(state):
            pytorch_ops.compile_graph(
                self._graph(stats=True, causal_mask=True)
            ).execute(replay)

        torch.testing.assert_close(replay[5], self._expected_stats(tensors, True))

    def test_computed_input_is_not_timed(self) -> None:
        """Cached setup assumes the inputs repeat unchanged. A K written by an
        earlier node breaks that, so the benchmark path refuses the graph; the
        one-shot reference path still computes it. The tensor is not marked
        virtual: being a node output is what counts."""
        graph = self._graph()
        graph["nodes"].insert(
            0,
            {
                "type": "PointwiseAttributes",
                "inputs": {
                    "operation": "add",
                    "in_0_tensor_uid": 7,
                    "in_1_tensor_uid": 7,
                },
                "outputs": {"out_0_tensor_uid": 2},
            },
        )
        tensors = self._tensors(2, 2)
        tensors[7] = torch.randn(1, 2, 4, 16)

        with pytest.raises(UnsupportedGraphError, match=r"inputs \[2\] are computed"):
            pytorch_ops.compile_graph(graph).execute(pytorch_ops.ReplayTensors(tensors))
        pytorch_ops.execute_graph(graph, tensors)
        assert tensors[4].shape == (1, 8, 4, 16)

    @pytest.mark.parametrize(
        ("selection", "noted"),
        [(None, True), ("FLASH", True), ("MATH", False)],
    )
    def test_stats_fallback_is_noted_unless_math(self, selection, noted) -> None:
        """Only math saves no log-sum-exp by design. Under another selection
        the fallback puts a score matmul in the timed region, so the row says so."""
        from dnn_benchmarking.config import PyTorchSdpaBackendName
        from dnn_benchmarking.execution.pytorch_ops.handlers import sdpa

        replay = pytorch_ops.ReplayTensors(self._tensors(8, 8))
        chosen = None if selection is None else PyTorchSdpaBackendName[selection]
        with (
            patch.object(sdpa, "execute_selected_sdpa", lambda q, *a, **kw: q),
            patch.object(sdpa, "strict_sdpa_selection", return_value=chosen),
        ):
            pytorch_ops.compile_graph(self._graph(stats=True)).execute(replay)

        assert bool(replay.notes) is noted
        assert "stats_recomputed" in replay.timed_work_notes


class TestDefaultSdpaAvoidsMath:
    """The probe that keeps math-fallback GQA calls out of the timed baseline."""

    @staticmethod
    def _probe():
        from dnn_benchmarking.execution.pytorch_ops._sdpa_backend import (
            default_sdpa_avoids_math,
        )

        q = torch.rand(1, 2, 2, 8)
        return default_sdpa_avoids_math(
            q,
            q,
            q,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=False,
            scale=None,
            enable_gqa=False,
        )

    def test_fused_kernel_accepts(self) -> None:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.MATH]):
            assert self._probe() is True

    def test_no_fused_kernel_means_math(self) -> None:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel(SDPBackend.MATH):
            assert self._probe() is False

    def test_other_failures_propagate(self) -> None:
        failure = RuntimeError("HIP error: out of memory")
        with (
            patch.object(torch, "_fused_sdp_choice", side_effect=failure),
            pytest.raises(RuntimeError) as caught,
        ):
            self._probe()
        assert caught.value is failure


class TestPyTorchSdpaMaskDerivation:
    """The mask a graph is asking for, derived the way hipDNN derives it
    (PlanUtils.hpp::extractDiagonalBandParams, CpuFpReferenceSdpa::isMasked)."""

    @staticmethod
    def _node(**attributes):
        return {
            "type": "SdpaAttributes",
            "inputs": {},
            "outputs": {},
            "attributes": attributes,
        }

    def test_bounds_spelling_is_causal(self) -> None:
        from dnn_benchmarking.execution.pytorch_ops.handlers.sdpa import (
            _sdpa_derive_mask,
        )

        assert _sdpa_derive_mask(self._node(left_bound=-1, right_bound=0)) == (
            True,
            None,
            False,
        )

    def test_boolean_spelling_is_causal(self) -> None:
        from dnn_benchmarking.execution.pytorch_ops.handlers.sdpa import (
            _sdpa_derive_mask,
        )

        assert _sdpa_derive_mask(self._node(causal_mask=True)) == (True, None, False)

    def test_absent_bounds_are_unmasked(self) -> None:
        from dnn_benchmarking.execution.pytorch_ops.handlers.sdpa import (
            _sdpa_derive_mask,
        )

        assert _sdpa_derive_mask(self._node()) == (False, None, False)

    def test_the_deprecated_boolean_composes_with_bounds(self) -> None:
        """hipDNN (resolveDiagonalBand): causal_mask acts as right_bound 0;
        the stored left bound and alignment still apply."""
        from dnn_benchmarking.execution.pytorch_ops.handlers.sdpa import (
            _sdpa_derive_mask,
        )

        assert _sdpa_derive_mask(
            self._node(
                causal_mask=True,
                left_bound=128,
                diagonal_alignment="BOTTOM_RIGHT",
            )
        ) == (False, 128, True)
        assert _sdpa_derive_mask(
            self._node(causal_mask=True, diagonal_alignment="BOTTOM_RIGHT")
        ) == (False, None, True)

    def test_bottom_right_boolean_composes_with_bounds(self) -> None:
        """causal_mask_bottom_right forces BOTTOM_RIGHT and keeps the left bound."""
        from dnn_benchmarking.execution.pytorch_ops.handlers.sdpa import (
            _sdpa_derive_mask,
        )

        assert _sdpa_derive_mask(
            self._node(
                causal_mask_bottom_right=True,
                left_bound=128,
                diagonal_alignment="TOP_LEFT",
            )
        ) == (False, 128, True)

    def test_bottom_right_alignment_applies_to_causal_bounds(self) -> None:
        from dnn_benchmarking.execution.pytorch_ops.handlers.sdpa import (
            _sdpa_derive_mask,
        )

        assert _sdpa_derive_mask(
            self._node(
                left_bound=-1,
                right_bound=0,
                diagonal_alignment="BOTTOM_RIGHT",
            )
        ) == (False, None, True)

    def test_left_bound_with_causal_right_bound_is_a_window(self) -> None:
        from dnn_benchmarking.execution.pytorch_ops.handlers.sdpa import (
            _sdpa_derive_mask,
        )

        assert _sdpa_derive_mask(self._node(left_bound=128, right_bound=0)) == (
            False,
            128,
            False,
        )

    def test_window_width_includes_the_current_token(self) -> None:
        from dnn_benchmarking.execution.pytorch_ops.handlers.sdpa import (
            _diagonal_band_mask,
        )

        keep = (
            _diagonal_band_mask(
                4,
                4,
                2,
                bottom_right=False,
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
            == 0
        )
        expected = torch.tensor(
            [
                [True, False, False, False],
                [True, True, False, False],
                [False, True, True, False],
                [False, False, True, True],
            ]
        )
        assert torch.equal(keep, expected)

    def test_width_one_is_the_diagonal(self) -> None:
        from dnn_benchmarking.execution.pytorch_ops.handlers.sdpa import (
            _diagonal_band_mask,
        )

        keep = (
            _diagonal_band_mask(
                3,
                3,
                1,
                bottom_right=False,
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
            == 0
        )
        assert torch.equal(keep, torch.eye(3, dtype=torch.bool))

    def test_bottom_right_diagonal_tracks_sequence_end(self) -> None:
        from dnn_benchmarking.execution.pytorch_ops.handlers.sdpa import (
            _diagonal_band_mask,
        )

        keep = (
            _diagonal_band_mask(
                2,
                4,
                None,
                bottom_right=True,
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
            == 0
        )
        assert torch.equal(
            keep,
            torch.tensor(
                [
                    [True, True, True, False],
                    [True, True, True, True],
                ]
            ),
        )

    @pytest.mark.parametrize(
        "attributes, match",
        [
            ({"left_bound": -5}, "below -1"),
            # cuDNN's left_bound counts the diagonal, so 0 keeps no keys.
            ({"left_bound": 0, "right_bound": 0}, "left_bound 0"),
        ],
    )
    def test_illegal_bounds_are_declined(self, attributes, match) -> None:
        from dnn_benchmarking.execution.pytorch_ops.handlers.sdpa import (
            _sdpa_derive_mask,
        )

        with pytest.raises(ValueError, match=match):
            _sdpa_derive_mask(self._node(**attributes))

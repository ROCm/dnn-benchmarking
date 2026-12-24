# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""PyTorch reference provider for hipDNN graph validation.

Computes reference outputs by parsing graph JSON and executing
equivalent PyTorch operations on the host or on a GPU.
"""

from math import prod
from typing import Any, Dict, List, Mapping, Optional, Set

import numpy as np

from ...common import torch_support
from ...common.dtypes import get_dtype
from ...common.exceptions import UnsupportedGraphError
from ...config.benchmark_config import ReferencePrecision, ReferenceProviderName
from ...execution.buffer_manager import InputSpec
from ...execution.sdpa_dropout import read_dropout
from ...graph.loader import output_uids, tensor_data_type

from ..reference_provider import (
    ReferenceOutput,
    ReferenceProvider,
    ReferenceProviderRegistry,
)


def _get_pytorch_ops():
    """Import PyTorch operation handlers only when the provider is used."""
    from ...execution import pytorch_ops

    return pytorch_ops


def _tensor_metadata(graph_json: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    return {
        int(tensor["uid"]): tensor
        for tensor in graph_json.get("tensors", [])
        if "uid" in tensor
    }


def _uid_tensor(
    inputs: Dict[str, Any], key: str, tensors: Dict[int, Dict[str, Any]]
) -> Optional[Dict[str, Any]]:
    try:
        return tensors.get(int(inputs[key]))
    except (KeyError, TypeError, ValueError):
        return None


def _dims(tensor_json: Optional[Dict[str, Any]]) -> List[int]:
    return [int(d) for d in (tensor_json or {}).get("dims", [])]


def _element_size(tensor_json: Dict[str, Any], graph_json: Dict[str, Any]) -> int:
    try:
        return get_dtype(tensor_data_type(tensor_json, graph_json)).size
    except (UnsupportedGraphError, KeyError, TypeError, ValueError):
        return 4


def _sdpa_scratch_bytes(
    node: Dict[str, Any],
    tensors: Dict[int, Dict[str, Any]],
    graph_json: Dict[str, Any],
) -> int:
    """Scratch of one SDPA node beyond its graph tensors.

    A forward without sinks or dropout calls torch's fused SDPA, which keeps
    no score matrix on the host. Backward and a forward with sinks or dropout
    (an explicit mask, or Philox with ``rng_dump``) compute scores by hand,
    one query block at a time: scores/probabilities, d_scores and one
    reduction temporary. For the whole node: K and V expanded to the query
    heads, the backward dK/dV accumulators, the full ``[q_len, kv_len]`` band
    mask of a windowed or bottom-right node with its boolean temporaries
    (torch takes bottom-right bounds natively when ``q_len == kv_len`` or
    ``q_len == 1``), and the float32 mask of a sink or dropout node with
    bounds. A paged node counts the KV length its page table can address.

    ALiBi builds its bias one query block at a time: a float64 bias and its
    float32 copy per block. A backward adds them to its score blocks. A
    forward keeps one full ``[heads, q_len, kv_len]`` mask (broadcast with
    ``attn_mask``): float32 with sinks or dropout, else in the graph dtype for
    the SDPA call. Below float32, the stats output is then computed again
    from the float32 bias, in score blocks.
    """
    from ...execution.pytorch_ops.handlers.sdpa import (
        _block_rows,
        _sdpa_bool,
        _sdpa_derive_mask,
    )
    from ...execution.sdpa_graph import (
        FP8_SDPA_DTYPES,
        FP8_SDPA_INPUTS,
        FP8_SDPA_OUTPUTS,
    )
    from ...metrics.analytical.sdpa import sdpa_band

    inputs = node.get("inputs") or {}
    q = _dims(_uid_tensor(inputs, "q_tensor_uid", tensors))
    k = _dims(_uid_tensor(inputs, "k_tensor_uid", tensors))
    if len(q) < 3 or len(k) < 2:
        return 0
    rows = prod(q[:-3]) * q[-3]  # batch * query heads
    heads = q[-3]
    q_len, kv_len, head_dim = q[-2], k[-2], q[-1]
    page_table = _dims(_uid_tensor(inputs, "page_table_k_tensor_uid", tensors))
    if len(page_table) >= 2:
        kv_len *= prod(page_table[1:])  # pages per sequence * page size
    backward = node.get("type") == "SdpaBackwardAttributes"
    has_sink = _uid_tensor(inputs, "sink_token_tensor_uid", tensors) is not None
    dropout = read_dropout(node)
    has_dropout = not backward and (
        dropout.mask_uid is not None
        or (dropout.rng_dump_uid is not None and dropout.probability is not None)
    )
    outputs = node.get("outputs") or {}
    fp8 = not backward and (
        any(inputs.get(f"{port}_tensor_uid") is not None for port in FP8_SDPA_INPUTS)
        or any(
            outputs.get(f"{port}_tensor_uid") is not None for port in FP8_SDPA_OUTPUTS
        )
        or any(
            tensor_data_type(
                _uid_tensor(inputs, f"{port}_tensor_uid", tensors) or {}, graph_json
            )
            in FP8_SDPA_DTYPES
            for port in ("q", "k", "v")
        )
    )
    manual = not backward and (has_sink or has_dropout or fp8)
    alibi = _sdpa_bool(node, "alibi_mask")
    try:
        causal, window, bottom_right = _sdpa_derive_mask(node)
        _, right_bound, _ = sdpa_band(node)
    except ValueError:
        causal, window, bottom_right, right_bound = False, None, False, None

    row_bytes = rows * kv_len * 4  # one query row of float32 scores
    block_rows = _block_rows(q_len, row_bytes)
    temporaries = 3 if backward or manual else 0
    alibi_mask = 0
    if alibi and not backward:
        mask_rows = _broadcast_rows(
            heads, _dims(_uid_tensor(inputs, "attn_mask_tensor_uid", tensors))
        )
        q_size = _element_size(
            _uid_tensor(inputs, "q_tensor_uid", tensors) or {}, graph_json
        )
        alibi_mask = mask_rows * q_len * kv_len * (4 if manual else q_size)
        # The fill keeps a float64 bias, its float32 copy and the float32 sum
        # with attn_mask per block: 16 bytes per mask element.
        fill_row = mask_rows * kv_len * 16
        alibi_mask += fill_row * _block_rows(q_len, fill_row)
        has_stats = _uid_tensor(node.get("outputs") or {}, "stats_tensor_uid", tensors)
        if not manual and q_size < 4 and has_stats is not None:
            temporaries = 3
    block = row_bytes * block_rows * temporaries
    if (
        backward
        and _uid_tensor(node.get("outputs") or {}, "dsink_token_tensor_uid", tensors)
        is not None
    ):
        block += rows * block_rows * 4
    if alibi and temporaries:
        # The per-block ALiBi bias (float64, then float32) has no batch
        # dimension: it broadcasts across batch, unlike the score blocks.
        block += heads * kv_len * block_rows * (8 + 4)
    expanded = rows * kv_len * head_dim * 4 * 2
    if backward:
        expanded *= 2
    needs_band = (
        window is not None
        or right_bound not in (None, 0)
        or (bottom_right and q_len not in (1, kv_len))
    )
    # Two float32 masks (zeros, then masked_fill) and two bool masks.
    band = q_len * kv_len * (2 * 4 + 2) if needs_band else 0
    has_bounds = causal or window is not None or right_bound is not None
    sink_mask = q_len * kv_len * 4 if manual and has_bounds else 0
    return block + expanded + band + sink_mask + alibi_mask


def _broadcast_rows(heads: int, mask_dims: List[int]) -> int:
    """Leading elements of ``[heads, q, kv]`` broadcast with ``mask_dims``."""
    lead = list(mask_dims[:-2])
    shape = [1] * (len(lead) - 1) + [heads] if lead else [heads]
    return prod(max(a, b) for a, b in zip(shape, lead or [1]))


def estimate_reference_host_bytes(
    graph_json: Dict[str, Any],
    precision: ReferencePrecision = ReferencePrecision.NATIVE,
) -> int:
    """Estimate the host memory of the CPU reference, inputs excluded.

    Each tensor counts once in its graph dtype and once as a working copy:
    float32 (most handlers compute in float32), or float64 for a float64
    reference. Each graph output adds its host copy in the working dtype.
    Each SDPA node adds its scratch. The estimate ignores that virtual
    tensors are freed after their last reader, so it is high.
    """
    work = 8 if precision is ReferencePrecision.FLOAT64 else 4
    tensors = _tensor_metadata(graph_json)
    outputs = output_uids(graph_json)
    total = 0
    for uid, tensor_json in tensors.items():
        numel = prod(_dims(tensor_json))
        total += numel * (_element_size(tensor_json, graph_json) + work)
        if uid in outputs and not tensor_json.get("virtual", False):
            total += numel * work
    for node in graph_json.get("nodes", []):
        if str(node.get("type", "")).startswith("Sdpa"):
            total += _sdpa_scratch_bytes(node, tensors, graph_json)
    return total


@ReferenceProviderRegistry.register(ReferenceProviderName.PYTORCH.value)
class PyTorchReferenceProvider(ReferenceProvider):
    """Reference provider using PyTorch for computation.

    Parses hipDNN graph JSON and executes equivalent PyTorch operations
    to produce reference outputs for validation.

    Uses the shared operation handlers from pytorch_ops module, executing
    on host tensors, or on a GPU when the caller names a device.
    """

    @property
    def name(self) -> str:
        """Provider name."""
        return ReferenceProviderName.PYTORCH.value

    def is_available(self) -> bool:
        """Check if PyTorch is available.

        Returns:
            True if torch can be imported.
        """
        return torch_support.module_available()

    def supported_operations(self) -> Set[str]:
        """Get set of supported operation types.

        Returns:
            Set of operation type strings that have handlers.
        """
        return _get_pytorch_ops().get_supported_operations()

    def supports_graph(self, graph_json: Dict[str, Any]) -> bool:
        """Check if all graph operations are supported.

        Args:
            graph_json: The graph as a parsed JSON dictionary.

        Returns:
            True if all node types have handlers.
        """
        return _get_pytorch_ops().supports_graph(graph_json)

    def get_unsupported_operations(self, graph_json: Dict[str, Any]) -> List[str]:
        """Get list of unsupported operation types in graph.

        Args:
            graph_json: The graph as a parsed JSON dictionary.

        Returns:
            List of unsupported operation type strings.
        """
        return _get_pytorch_ops().get_unsupported_operations(graph_json)

    def supports_float64(self, graph_json: Dict[str, Any]) -> bool:
        """See :func:`pytorch_ops.float64_reference_supported`."""
        return _get_pytorch_ops().float64_reference_supported(graph_json)

    def estimate_host_bytes(
        self,
        graph_json: Dict[str, Any],
        precision: ReferencePrecision = ReferencePrecision.NATIVE,
    ) -> Optional[int]:
        """See :func:`estimate_reference_host_bytes`."""
        return estimate_reference_host_bytes(graph_json, precision)

    def compute_reference(
        self,
        graph_json: Dict[str, Any],
        input_data: Dict[int, np.ndarray] | InputSpec,
        *,
        precision: ReferencePrecision = ReferencePrecision.NATIVE,
        device: Optional[str] = None,
        philox_dumps: Optional[Mapping[int, np.ndarray]] = None,
    ) -> Dict[int, ReferenceOutput]:
        """Compute reference outputs using PyTorch.

        ``FLOAT64`` rounds every input to its graph dtype, as the engine sees
        it, and then widens it to float64 without loss. The graph then runs in
        float64 and the outputs stay float64: a cast to fp16, bf16 or fp8
        goes through float32 in torch and would round twice.

        Args:
            graph_json: The graph as a parsed JSON dictionary.
            input_data: Mapping of tensor UID to input numpy arrays.
            precision: ``FLOAT64`` requires :meth:`supports_float64`.
            device: Torch device to compute on; None is the host. GPU
                outputs stay on the device (``ReferenceOutput.device_data``).
            philox_dumps: ``rng_dump`` UID -> the engine row's dump, a host
                float array ``[B, Hq, Sq, Skv]``. Each dump goes to ``device``
                and the graph runs in its ``use_philox_dumps`` scope. The dump
                is not put in the tensor map and is not an output.

        Returns:
            Mapping of output tensor UID to ReferenceOutput.

        Raises:
            ImportError: If PyTorch is not available.
            UnsupportedGraphError: If the graph contains operations, attributes,
                or parameters the PyTorch reference does not support.
        """
        if not self.is_available():
            raise ImportError(
                "PyTorch is not available. Install with: pip install torch"
            )

        import torch

        # Check for unsupported operations
        unsupported = self.get_unsupported_operations(graph_json)
        if unsupported:
            raise UnsupportedGraphError(
                f"Graph contains unsupported operations: {unsupported}. "
                f"Supported: {list(self.supported_operations())}"
            )
        float64 = ReferencePrecision(precision) is ReferencePrecision.FLOAT64
        if float64 and not self.supports_float64(graph_json):
            raise UnsupportedGraphError(
                "The float64 reference supports only convolution graphs "
                "(convolution and pointwise nodes)"
            )

        # Convert input data to torch tensors. When graph metadata names a
        # dtype, force PyTorch to execute with that dtype; validating a BF16
        # hipDNN graph against FP32 PyTorch math is a different computation.
        # from_numpy shares the caller's memory: no handler writes its inputs
        # in place (each stores a new tensor), so no defensive copy is made.
        tensor_json_by_uid = _tensor_metadata(graph_json)
        tensors: Dict[int, torch.Tensor] = {}
        if isinstance(input_data, InputSpec):
            from ...execution.pytorch_buffer_manager import PyTorchCudaBufferManager
            from ...graph.loader import GraphLoader
            from ...graph.varlen import resolve_varlen_layouts

            infos = resolve_varlen_layouts(
                GraphLoader().extract_tensor_info(graph_json),
                graph_json,
                input_data.controls,
            )
            inputs = [
                info for info in infos if not info.is_output and not info.is_virtual
            ]
            buffers = PyTorchCudaBufferManager(inputs, device=device or "cpu")
            buffers.allocate_all()
            buffers.load_input_data(input_data)
            tensors = buffers.get_tensors()
        else:
            tensors = {}
            for uid, data in input_data.items():
                tensor = torch.from_numpy(data)
                if device is not None:
                    tensor = tensor.to(device)
                data_type = tensor_data_type(
                    tensor_json_by_uid.get(uid, {}), graph_json
                )
                if data_type is not None:
                    tensor = tensor.to(get_dtype(data_type).torch_dtype())
                tensors[uid] = tensor
        if float64:
            for uid, tensor in tensors.items():
                if tensor.is_floating_point():
                    tensors[uid] = tensor.to(torch.float64)

        pytorch_ops = _get_pytorch_ops()
        dumps = {
            uid: torch.as_tensor(dump, device=device)
            for uid, dump in (philox_dumps or {}).items()
        }
        with pytorch_ops.use_philox_dumps(dumps):
            pytorch_ops.execute_graph(graph_json, tensors)

        # NumPy has no bfloat16 or fp8, so those host outputs are returned as
        # the float32 values BufferManager also uses for comparison. Virtual
        # (intermediate) tensors are not graph outputs and get no copy.
        from ...execution.pytorch_buffer_manager import host_numpy

        label = ReferencePrecision.FLOAT64 if float64 else ReferencePrecision.NATIVE

        def output(uid: int) -> ReferenceOutput:
            tensor = tensors[uid]
            if tensor.is_cuda:
                return ReferenceOutput(
                    data=None,
                    tensor_uid=uid,
                    device_data=tensor,
                    precision=label.value,
                )
            return ReferenceOutput(
                data=host_numpy(tensor), tensor_uid=uid, precision=label.value
            )

        return {
            uid: output(uid)
            for uid in output_uids(graph_json)
            if uid in tensors
            and not tensor_json_by_uid.get(uid, {}).get("virtual", False)
        }

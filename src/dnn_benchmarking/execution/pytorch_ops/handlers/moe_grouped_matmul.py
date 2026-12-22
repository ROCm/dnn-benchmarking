import torch

from ....common.dtypes import get_dtype
from ....graph.loader import tensor_data_type, tensors_by_uid
from ...moe_routing import offset_groups, routing_mode
from .._common import (
    _host_ints,
    _node_param,
    _optional_uid,
    _replay_constant,
    _required_input_uid,
    _required_output_uid,
    _store_tensor,
    _tensor,
)
from .._registry import register_handler


def _output_spec(graph, uid):
    spec = tensors_by_uid(graph).get(uid, {})
    dtype = spec.get("data_type")
    if spec.get("virtual") and dtype in (None, "unset"):
        dtype = graph.get("intermediate_data_type")
    else:
        dtype = tensor_data_type(spec, graph)
    return tuple(spec.get("dims") or ()), (
        None if dtype in (None, "unset") else get_dtype(dtype).torch_dtype()
    )


def _matrix(tensor):
    if tensor.ndim != 3 or tensor.shape[0] != 1:
        raise ValueError(
            "Grouped matmul token matrices must have shape [1, rows, features]"
        )
    return tensor[0]


def _boundaries(tensors, uid, offsets, experts, rows, backward):
    def resolve():
        if (
            offsets.ndim != 3
            or offsets.shape[1:] != (1, 1)
            or offsets.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(
                "Grouped matmul offsets must be integers with shape [count, 1, 1]"
            )
        ends = _host_ints(tensors, uid, offsets)
        groups = offset_groups(len(ends), experts)
        if groups == len(ends):
            ends = [*ends, rows]
        elif ends[0] != 0:
            raise ValueError("Grouped matmul explicit offsets must start at zero")
        if (
            (backward and ends[0] != 0)
            or not 0 <= ends[0] <= ends[-1] <= rows
            or any(a > b for a, b in zip(ends, ends[1:]))
        ):
            raise ValueError(
                "Grouped matmul offsets must be nondecreasing and within the routed row capacity"
            )
        return ends

    return _replay_constant(
        tensors, ("moe_offsets", uid, experts, rows, backward), resolve
    )


def _routing_vector(tensors, uid, node):
    indices = _tensor(tensors, uid, node)
    if (
        indices.ndim != 3
        or indices.shape[0] != 1
        or indices.shape[2] != 1
        or indices.dtype != torch.int32
    ):
        raise ValueError(
            "Grouped matmul routing indices must have type int32 and shape [1, rows, 1]"
        )
    return indices


@register_handler("MoeGroupedMatmulAttributes")
def compile_moe_grouped_matmul(node, graph):
    token_uid = _required_input_uid(node, "token_tensor_uid")
    weight_uid = _required_input_uid(node, "weight_tensor_uid")
    offset_uid = _required_input_uid(node, "first_token_offset_tensor_uid")
    out_uid = _required_output_uid(node, "output_tensor_uid")
    index_uid = _optional_uid(node, "token_index_tensor_uid")
    ks_uid = _optional_uid(node, "token_ks_tensor_uid")
    mode = routing_mode(_node_param(node, "mode"))
    top_k = _node_param(node, "top_k", 0)
    if (
        mode not in ("NONE", "GATHER", "SCATTER")
        or (mode != "NONE") != (index_uid is not None)
        or (mode == "SCATTER") != (ks_uid is not None)
    ):
        raise ValueError("Grouped matmul mode does not match the routing tensors")
    if mode == "SCATTER" and (type(top_k) is not int or top_k < 1):
        raise ValueError("Grouped matmul SCATTER needs a positive top_k")
    shape, dtype = _output_spec(graph, out_uid)

    def run(tensors):
        token = _matrix(_tensor(tensors, token_uid, node))
        weight = _tensor(tensors, weight_uid, node)
        if weight.ndim != 3 or token.shape[1] != weight.shape[1]:
            raise ValueError(
                "Grouped matmul weight must have shape [experts, token features, output features]"
            )
        experts, _, width = weight.shape
        indices = (
            None if index_uid is None else _routing_vector(tensors, index_uid, node)
        )
        rows = indices.shape[1] if mode == "GATHER" else token.shape[0]
        out_shape = (1, rows, width)
        if shape and shape != out_shape:
            raise ValueError(f"Grouped matmul output must have shape {out_shape}")
        offsets = _tensor(tensors, offset_uid, node)
        ends = _boundaries(tensors, offset_uid, offsets, experts, rows, False)
        active = slice(ends[0], ends[-1])
        destinations = None
        if mode == "GATHER":

            def validate_indices():
                sources = _host_ints(tensors, index_uid, indices)[active]
                if any(not 0 <= row < token.shape[0] for row in sources):
                    raise ValueError("Grouped matmul GATHER source row is out of range")

            _replay_constant(tensors, ("moe_gather", out_uid), validate_indices)
        elif mode == "SCATTER":
            ks = _routing_vector(tensors, ks_uid, node)
            if indices.shape[1] != rows or ks.shape[1] != rows or top_k > experts:
                raise ValueError(
                    "Grouped matmul SCATTER routing shape or top_k is invalid"
                )

            def scatter_destinations():
                src = _host_ints(tensors, index_uid, indices)[active]
                slots = _host_ints(tensors, ks_uid, ks)[active]
                dest = [idx * top_k + slot for idx, slot in zip(src, slots)]
                if (
                    any(not 0 <= slot < top_k for slot in slots)
                    or any(not 0 <= row < rows for row in dest)
                    or len(set(dest)) != len(dest)
                ):
                    raise ValueError(
                        "Grouped matmul SCATTER destinations must be unique and within the output"
                    )
                return torch.tensor(dest, device=token.device, dtype=torch.long)

            destinations = _replay_constant(
                tensors, ("moe_scatter", out_uid), scatter_destinations
            )

        allocate = token.new_empty if ends[-1] - ends[0] == rows else token.new_zeros
        out = allocate(out_shape, dtype=dtype or token.dtype)
        for group, (start, end) in enumerate(zip(ends, ends[1:])):
            if start == end:
                continue
            src = (
                token.index_select(0, indices[0, start:end, 0])
                if mode == "GATHER"
                else token[start:end]
            )
            result = torch.mm(src.float(), weight[group % experts].float())
            if destinations is None:
                out[0, start:end].copy_(result)
            else:
                out[0].index_copy_(
                    0,
                    destinations[start - active.start : end - active.start],
                    result.to(out.dtype),
                )
        _store_tensor(tensors, out_uid, out)

    return run


@register_handler("MoeGroupedMatmulBwdAttributes")
def compile_moe_grouped_matmul_bwd(node, graph):
    token_uid = _required_input_uid(node, "token_tensor_uid")
    grad_uid = _required_input_uid(node, "doutput_tensor_uid")
    offset_uid = _required_input_uid(node, "first_token_offset_tensor_uid")
    out_uid = _required_output_uid(node, "dweight_tensor_uid")
    shape, dtype = _output_spec(graph, out_uid)

    def run(tensors):
        token = _matrix(_tensor(tensors, token_uid, node))
        grad = _matrix(_tensor(tensors, grad_uid, node))
        offsets = _tensor(tensors, offset_uid, node)
        rows, hidden = token.shape
        if grad.shape[0] != rows:
            raise ValueError(
                "Grouped matmul backward needs matching token and doutput row counts"
            )
        experts = shape[0] if shape else offsets.shape[0]
        out_shape = (experts, hidden, grad.shape[1])
        if shape and shape != out_shape:
            raise ValueError(f"Grouped matmul dweight must have shape {out_shape}")
        ends = _boundaries(tensors, offset_uid, offsets, experts, rows, True)
        out = token.new_empty(out_shape, dtype=dtype or token.dtype)
        for expert in range(experts):
            acc = None
            for group in range(expert, len(ends) - 1, experts):
                start, end = ends[group], ends[group + 1]
                if start == end:
                    continue
                lhs, rhs = token[start:end].float().T, grad[start:end].float()
                if acc is None:
                    acc = torch.mm(lhs, rhs)
                else:
                    acc.addmm_(lhs, rhs)
            if acc is None:
                out[expert].zero_()
            else:
                out[expert].copy_(acc)
        _store_tensor(tensors, out_uid, out)

    return run

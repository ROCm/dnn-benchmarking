# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Translate hipDNN graph JSON to cuDNN Frontend IR."""

from ..common.exceptions import UnsupportedGraphError
from ..graph.loader import output_uids, tensor_data_type, tensors_by_uid
from ..graph.tensor_info import ragged_fields
from ..graph.varlen import check_ragged_shape, sdpa_operands
from .sdpa_graph import (
    FP8_SDPA_DTYPES,
    FP8_SDPA_INPUTS,
    FP8_SDPA_OUTPUTS,
    FP8_SDPA_PROBABILITY_SCALE,
)

# JSON ports (without the _tensor_uid suffix), in builder argument order.
_OPS = {
    "ConvolutionFwdAttributes": ("conv_fprop", "x w", "y"),
    "ConvolutionBwdAttributes": ("conv_dgrad", "dy w", "dx"),
    "ConvolutionWrwAttributes": ("conv_wgrad", "x dy", "dw"),
    "MatmulAttributes": ("matmul", "a b", "c"),
    "ReductionAttributes": ("reduction", "in", "out"),
    "BatchnormAttributes": (
        "batchnorm",
        "x scale bias prev_running_mean prev_running_variance epsilon momentum peer_stats",
        "y mean inv_variance next_running_mean next_running_variance",
    ),
    "BatchnormInferenceAttributes": (
        "batchnorm_inference",
        "x mean inv_variance scale bias",
        "y",
    ),
    "BatchnormBackwardAttributes": (
        "batchnorm_backward",
        "dy x scale mean inv_variance peer_stats",
        "dx dscale dbias",
    ),
    "LayernormAttributes": ("layernorm", "x scale bias epsilon", "y mean inv_variance"),
    "LayernormBackwardAttributes": (
        "layernorm_backward",
        "dy x scale mean inv_variance",
        "dx dscale dbias",
    ),
    "RMSNormAttributes": ("rmsnorm", "x scale bias epsilon", "y inv_rms"),
    "RMSNormBackwardAttributes": (
        "rmsnorm_backward",
        "dy x scale inv_rms",
        "dx dscale dbias",
    ),
    "BlockScaleQuantizeAttributes": ("block_scale_quantize", "x", "y scale"),
    "BlockScaleDequantizeAttributes": ("block_scale_dequantize", "x scale", "y"),
    "MoeGroupedMatmulAttributes": (
        "moe_grouped_matmul",
        "token weight first_token_offset token_index token_ks",
        "output",
    ),
    "MoeGroupedMatmulBwdAttributes": (
        "moe_grouped_matmul_bwd",
        "doutput token first_token_offset",
        "dweight",
    ),
}
_UNARY = frozenset(
    "abs ceil cos elu erf exp floor gelu gelu_approx_tanh identity log logical_not neg reciprocal rsqrt sigmoid sin softplus sqrt tan tanh relu swish".split()
)
_BINARY = frozenset(
    "add add_square div logical_and logical_or mul sub max min mod pow cmp_eq cmp_ge cmp_gt cmp_le cmp_lt cmp_neq relu_backward swish_backward gelu_backward gelu_approx_tanh_backward elu_backward sigmoid_backward softplus_backward tanh_backward".split()
)
# hipDNN names for the activation builders that cuDNN exposes.
_ACTIVATIONS = (
    "elu",
    "gelu_approx_tanh",
    "gelu",
    "relu",
    "sigmoid",
    "softplus",
    "swish",
    "tanh",
)
_POINTWISE_ALIASES = {
    **{f"{op}_fwd": op for op in _ACTIVATIONS},
    **{f"{op}_bwd": f"{op}_backward" for op in _ACTIVATIONS},
    "max_op": "max",
    "min_op": "min",
}
# Numeric forward phases occur in hipDNN JSON. Decode the source schema,
# not the target enum's numeric values.
_NORM_PHASES = {0: "NOT_SET", 1: "INFERENCE", 2: "TRAINING"}


def _reject_extra(fields, allowed, where):
    extra = sorted(k for k, v in fields.items() if k not in allowed and v is not None)
    if extra:
        raise UnsupportedGraphError(
            f"cuDNN cannot translate {where}: {', '.join(extra)}"
        )


def _enum(enum, value):
    # hipDNN and cuDNN enum ordinals can mean different things.
    if isinstance(value, str) and value.upper() in enum.__members__:
        return enum.__members__[value.upper()]
    raise UnsupportedGraphError(f"cuDNN has no {enum.__name__} for {value!r}")


def _dtype(fe, value):
    return _enum(fe.data_type, "NOT_SET" if value in (None, "unset") else value)


def _ports(fields):
    return {
        k.removesuffix("_tensor_uid"): v for k, v in fields.items() if v is not None
    }


def _operation(node):
    # Serializers use separate parameter objects for some ops, and inline
    # attributes for others. Reject conflicting duplicates instead of guessing.
    params = {}
    for group in (
        {
            k: v
            for k, v in node.items()
            if k
            not in (
                "type",
                "name",
                "inputs",
                "outputs",
                "parameters",
                "attributes",
                "compute_data_type",
            )
        },
        node.get("parameters") or {},
        node.get("attributes") or {},
    ):
        for k, v in group.items():
            if k in params and params[k] != v:
                raise UnsupportedGraphError(f"Conflicting cuDNN input attribute {k!r}")
            params[k] = v
    raw_inputs = node.get("inputs") or {}
    ins = _ports({k: v for k, v in raw_inputs.items() if k.endswith("_tensor_uid")})
    outs = _ports(node.get("outputs") or {})
    for k, v in raw_inputs.items():
        if not k.endswith("_tensor_uid"):
            if k in params and params[k] != v:
                raise UnsupportedGraphError(f"Conflicting cuDNN input attribute {k!r}")
            params[k] = v
    return ins, outs, params


def _args(values, ports, tensors, where):
    names = ports.split()
    _reject_extra(values, names, where)
    result = []
    for name in names:
        uid = values.get(name)
        if name == "peer_stats":
            result.append([tensors[u] for u in uid or []])
        else:
            result.append(tensors[uid] if uid is not None else None)
    return result


def _pointwise(g, ins, outs, p, tensors, common):
    mode = str(p.pop("operation", "")).lower()
    op = _POINTWISE_ALIASES.get(mode, mode)
    n = 1 if op in _UNARY else 2 if op in _BINARY else 3 if op == "binary_select" else 0
    if not n:
        raise UnsupportedGraphError(
            f"cuDNN cannot translate pointwise operation {mode!r}"
        )
    kwargs = {}
    if op in ("relu", "relu_backward"):
        for src, dst in (
            ("relu_lower_clip", "lower_clip"),
            ("relu_upper_clip", "upper_clip"),
            ("relu_lower_clip_slope", "negative_slope"),
        ):
            if (value := p.pop(src, None)) is not None:
                kwargs[dst] = value
    if (
        op in ("swish", "swish_backward")
        and (beta := p.pop("swish_beta", None)) is not None
    ):
        kwargs["swish_beta"] = beta
    _reject_extra(p, (), mode)
    args = _args(ins, " ".join(f"in_{i}" for i in range(n)), tensors, mode)
    return getattr(g, op)(*args, **common, **kwargs), "out_0"


def _sdpa(g, fe, backward, ins, outs, p, tensors, descriptor, scale_descriptor, common):
    dtype = {
        port: getattr(tensors[ins[port]].data_type, "name", "").lower()
        for port in ("q", "k", "v")
    }
    fp8_inputs = set(dtype.values()) & FP8_SDPA_DTYPES
    fp8_ports = set(ins) & set(FP8_SDPA_INPUTS)
    fp8_outputs = set(outs) & set(FP8_SDPA_OUTPUTS)
    mma = p.get("mma_core_mode")
    fp8 = bool(
        fp8_inputs or fp8_ports or fp8_outputs or str(mma).lower() in FP8_SDPA_DTYPES
    )
    if backward and fp8:
        raise UnsupportedGraphError(
            "cuDNN FP8 SDPA backward requires scale and descale ports absent from "
            "SdpaBackwardAttributes"
        )
    mixed_kv = (
        dtype["q"] in ("half", "bfloat16")
        and dtype["k"] in FP8_SDPA_DTYPES
        and dtype["v"] in FP8_SDPA_DTYPES
    )
    full_fp8 = fp8 and not mixed_kv
    args = {}
    ports = dict(
        q="q",
        k="k",
        v="v",
        scale="attn_scale",
        attn_mask="bias",
        seq_len_q="seq_len_q",
        seq_len_kv="seq_len_kv",
        sink_token="sink_token",
    )
    if backward:
        ports.update(o="o", do="dO", stats="stats")
        auxiliary = {"dbias": "dBias", "dsink_token": "dSink_token"}
        result_ports = "dq dk dv"
        if (deterministic := p.pop("is_deterministic_algorithm", None)) is not None:
            if type(deterministic) is not bool:
                raise UnsupportedGraphError("SDPA determinism must be a boolean")
            args["use_deterministic_algorithm"] = deterministic
    else:
        ports.update(
            page_table_k="paged_attention_k_table",
            page_table_v="paged_attention_v_table",
            block_mask="block_mask",
            cu_seq_len_q="cu_seq_len_q",
            cu_seq_len_kv="cu_seq_len_kv",
        )
        auxiliary = {
            "max": "score_max",
            "sum_exp": "score_sum_exp",
            "rng_dump": "rng_dump",
        }
        result_ports = "o stats"
        args["generate_stats"] = p.pop("generate_stats", None)
        if args["generate_stats"] is None:
            args["generate_stats"] = "stats" in outs
        if (implementation := p.pop("implementation", None)) is not None:
            args["implementation"] = _enum(fe.attention_implementation, implementation)
        if full_fp8:
            ports.update((port, port) for port in FP8_SDPA_INPUTS)
            result_ports += " " + " ".join(FP8_SDPA_OUTPUTS)
            if mma is None or str(mma).lower() in ("unset", dtype["q"]):
                p.pop("mma_core_mode", None)
            if "block_mask" in ins:
                raise UnsupportedGraphError("cuDNN sdpa_fp8 has no block_mask port")
        if mixed_kv:
            _reject_extra(
                dict.fromkeys(fp8_ports | fp8_outputs, True),
                ("descale_k", "descale_v"),
                "mixed FP8 KV attention ports",
            )
        # No per-matmul compute override in the ordinary SDPA Python builder.
        if p.get("mma_core_mode") in (None, "UNSET", "unset"):
            p.pop("mma_core_mode", None)
        if (limit := p.pop("max_seq_len_kv", None)) is not None:
            args["paged_attention_max_seq_len_kv"] = limit
        for key in ("max_total_seq_len_q", "max_total_seq_len_kv"):
            if (total := p.pop(key, None)) is not None:
                args[key] = total
    for src, dst in ports.items():
        if src in ins:
            args[dst] = tensors[ins.pop(src)]
    if "sink_token" in args and args["sink_token"].data_type != fe.data_type.FLOAT:
        raise UnsupportedGraphError("cuDNN SDPA sink_token must use FLOAT")
    if mixed_kv and fp8_ports:
        for port in ("k", "v"):
            descale = ins.pop(f"descale_{port}", None)
            storage = args[port]
            if storage.ragged_offset is not None:
                raise UnsupportedGraphError("cuDNN cannot descale a ragged FP8 KV pool")
            if descale is not None:
                shape = tuple(tensors[descale].dim)
                if any(dim != 1 for dim in shape) and (
                    f"paged_attention_{port}_table" in args
                    or shape != (*storage.dim[:2], 1, 1)
                ):
                    raise UnsupportedGraphError(
                        f"cuDNN SDPA descale_{port} needs a scalar for paged KV "
                        "or a scalar or [B, Hkv, 1, 1] for dense KV"
                    )
            options = dict(
                compute_data_type=fe.data_type.FLOAT,
                name=f"{common['name']}::descale_{port}",
            )
            dequantized = (
                g.identity(storage, **options)
                if descale is None
                else g.mul(storage, tensors[descale], **options)
            )
            args[port] = (
                dequantized.set_dim(storage.dim)
                .set_stride(storage.stride)
                .set_data_type(args["q"].data_type)
            )
    if full_fp8:
        for port in fp8_ports:
            if any(dim != 1 for dim in args[port].dim):
                raise UnsupportedGraphError(f"cuDNN sdpa_fp8 {port} must be scalar")
        defaults = dict.fromkeys(FP8_SDPA_INPUTS, 1.0)
        if "scale_s" not in args and "descale_s" not in args:
            defaults.update(
                scale_s=FP8_SDPA_PROBABILITY_SCALE,
                descale_s=1.0 / FP8_SDPA_PROBABILITY_SCALE,
            )
        for port, value in defaults.items():
            if port not in args:
                args[port] = scale_descriptor(port, value)
    scale = p.pop("attn_scale_value", None)
    if scale is not None and "attn_scale" in args:
        raise UnsupportedGraphError(
            "cuDNN SDPA has both a scale tensor and a scale value"
        )
    if scale is not None:
        args["attn_scale"] = scale
    for flag in ("alibi_mask", "padding_mask"):
        if (value := p.pop(flag, None)) is not None:
            args[f"use_{flag}"] = value
    causal = p.pop("causal_mask", False)
    bottom = p.pop("causal_mask_bottom_right", False)
    if causal and bottom:
        raise UnsupportedGraphError("SDPA has both legacy causal masks enabled")
    # Older serializers emit TOP_LEFT with the deprecated bottom-right
    # flag; hipDNN gives the flag precedence in that case.
    alignment = p.pop("diagonal_alignment", None) or "TOP_LEFT"
    args["diagonal_alignment"] = _enum(
        fe.diagonal_alignment, "BOTTOM_RIGHT" if bottom else alignment
    )
    for side in ("left", "right"):
        bound = p.pop(f"{side}_bound", None)
        if bound is not None and (bound < -1 or side == "left" and bound == 0):
            raise UnsupportedGraphError(f"Invalid SDPA {side} bound: {bound}")
        if bound in (-1, None) and side == "right" and (causal or bottom):
            bound = 0
        if bound not in (-1, None):
            args[f"{side}_bound" if full_fp8 else f"diagonal_band_{side}_bound"] = bound
    probability = p.pop("dropout_probability", None)
    if full_fp8:
        if (
            probability not in (None, 0.0)
            or {"dropout_mask", "dropout_scale"} & ins.keys()
            or "rng_dump" in outs
        ):
            raise UnsupportedGraphError("FP8 SDPA does not support dropout")
        if probability == 0.0:
            ins.pop("seed", None)
            ins.pop("offset", None)
            probability = None
    if probability is not None:
        if not {"seed", "offset"} <= ins.keys():
            raise UnsupportedGraphError(
                "cuDNN SDPA Philox dropout needs seed and offset"
            )
        args["dropout"] = (
            probability,
            tensors[ins.pop("seed")],
            tensors[ins.pop("offset")],
        )
    elif not backward and {"dropout_mask", "dropout_scale"} <= ins.keys():
        args["dropout"] = (
            tensors[ins.pop("dropout_mask")],
            tensors[ins.pop("dropout_scale")],
        )
    _reject_extra(ins, (), "SDPA input ports")
    _reject_extra(p, (), "SDPA attributes")
    for src, dst in auxiliary.items():
        if src in outs:
            uid = outs.pop(src)
            if uid in tensors:
                raise UnsupportedGraphError(
                    f"Multiple producers for cuDNN tensor {uid}"
                )
            tensor = descriptor(uid)
            if dst == "dSink_token" and tensor.data_type != fe.data_type.FLOAT:
                raise UnsupportedGraphError("cuDNN SDPA dSink_token must use FLOAT")
            args[dst] = tensors[uid] = tensor
    if full_fp8:
        result = g.sdpa_fp8(**args, **common)
        return (
            tuple(
                tensor if port in outs or port not in FP8_SDPA_OUTPUTS else None
                for port, tensor in zip(result_ports.split(), result, strict=True)
            ),
            result_ports,
        )
    fn = g.sdpa_backward if backward else g.sdpa
    return fn(**args, **common), result_ports


def _structured(g, fe, kind, ins, outs, p, tensors, common):
    try:
        op, input_ports, output_ports = _OPS[kind]
    except KeyError:
        raise UnsupportedGraphError(
            f"cuDNN cannot translate operation {kind}"
        ) from None
    if op == "layernorm_backward":
        if ins.get("mean") is None or ins.get("inv_variance") is None:
            raise UnsupportedGraphError(
                "cuDNN LayerNorm backward requires saved mean and inverse variance"
            )
        ins.pop("epsilon", None)
    args = _args(ins, input_ports, tensors, kind)
    kwargs = {}
    if input_ports.endswith(" peer_stats"):
        kwargs["peer_stats"] = args.pop()
    if op.startswith("conv_"):
        mode = p.pop("conv_mode", "CROSS_CORRELATION")
        # The Python module does not re-export this enum in Frontend 1.33.
        kwargs["convolution_mode"] = _enum(fe._pybind_module.convolution_mode, mode)
        for attr in ("padding", "pre_padding", "post_padding", "stride", "dilation"):
            if (value := p.pop(attr, None)) is not None:
                kwargs[attr] = value
        if "padding" in kwargs and (
            "pre_padding" in kwargs or "post_padding" in kwargs
        ):
            raise UnsupportedGraphError(
                "Convolution has both symmetric and separate padding"
            )
    elif op == "matmul":
        if (padding := p.pop("padding", None)) is not None:
            kwargs["padding"] = padding
    elif op == "reduction":
        for port in ("in", "out"):
            duplicate = p.pop(f"{port}_tensor_uid", None)
            if (
                duplicate is not None
                and (ins if port == "in" else outs).get(port) != duplicate
            ):
                raise UnsupportedGraphError(f"Conflicting reduction {port} tensor UID")
        mode = p.pop("mode", None)
        if isinstance(mode, str):
            mode = {"MIN_OP": "MIN", "MAX_OP": "MAX"}.get(mode.upper(), mode)
        if mode is None or isinstance(mode, str) and mode.upper() == "NOT_SET":
            raise UnsupportedGraphError("cuDNN reduction requires a mode")
        kwargs["mode"] = _enum(fe.reduction_mode, mode)
        if p.pop("is_deterministic", False):
            raise UnsupportedGraphError(
                "cuDNN Python reduction cannot require determinism"
            )
    elif op in ("layernorm", "layernorm_backward"):
        # cuDNN infers axes from the scale. Permit explicit axes only when
        # the scale has the same rank and describes exactly those axes.
        count = p.pop("normalized_dim_count", None)
        x, scale = args[:2] if op == "layernorm" else args[1:3]
        if x is None:
            raise UnsupportedGraphError("cuDNN LayerNorm requires an input tensor")
        # FlatBuffers defaults to zero when the axes are inferred.
        if count is not None and (
            type(count) is not int or not 0 <= count <= len(x.dim)
        ):
            raise UnsupportedGraphError(
                f"Invalid LayerNorm normalized_dim_count={count!r} for rank {len(x.dim)}"
            )
        if count:
            expected = [1] * (len(x.dim) - count) + list(x.dim[-count:])
            if scale is None or list(scale.dim) != expected:
                raise UnsupportedGraphError(
                    "cuDNN LayerNorm cannot express the requested normalized axes without changing tensor layout"
                )
        if op == "layernorm_backward":
            dy, _, _, mean, inv = args
            if dy is None or x is None or scale is None or list(dy.dim) != list(x.dim):
                raise UnsupportedGraphError(
                    "Invalid cuDNN LayerNorm backward input shapes"
                )
            if count:
                stat_shape = list(x.dim[:-count]) + [1] * count
                if list(mean.dim) != stat_shape or list(inv.dim) != stat_shape:
                    raise UnsupportedGraphError(
                        "Invalid cuDNN LayerNorm backward statistic shapes"
                    )
    if op in ("rmsnorm", "layernorm"):
        phase = p.pop("forward_phase", None)
        if type(phase) is int:
            phase = _NORM_PHASES.get(phase, phase)
        if (
            phase is None
            or isinstance(phase, str)
            and phase.upper() in ("NOT_SET", "UNSET")
        ):
            phase = "TRAINING" if len(outs) > 1 else "INFERENCE"
        kwargs["norm_forward_phase"] = _enum(fe.norm_forward_phase, phase)
    if op == "rmsnorm_backward":
        kwargs["has_dbias"] = "dbias" in outs
    if op.startswith("block_scale_"):
        attrs = (
            ("block_size", "axis", "transpose")
            if op == "block_scale_quantize"
            else ("block_size", "is_negative_scale")
        )
        for attr in attrs:
            if (value := p.pop(attr, None)) is not None:
                kwargs[attr] = value
    if op == "moe_grouped_matmul":
        if (mode := p.pop("mode", None)) is not None:
            kwargs["mode"] = _enum(fe.moe_grouped_matmul_mode, mode)
        if (top_k := p.pop("top_k", None)) is not None:
            kwargs["top_k"] = top_k
    _reject_extra(p, (), kind)
    return getattr(g, op)(*args, **common, **kwargs), output_ports


def _ragged_tensor_specs(specs, produced, graph_json):
    ragged = {}
    for uid, spec in specs.items():
        offset_uid, multiplier = ragged_fields(spec)
        if offset_uid is None:
            if multiplier != 1:
                raise UnsupportedGraphError(
                    f"cuDNN tensor {uid} has a ragged multiplier without an offset table"
                )
            continue
        check_ragged_shape(spec["dims"], spec.get("strides") or [], f"tensor {uid}")
        offsets = specs.get(offset_uid)
        if (
            multiplier < 1
            or offsets is None
            or offset_uid in produced
            or offsets.get("virtual")
            or offsets.get("value") is not None
            or ragged_fields(offsets) != (None, 1)
            or offsets["dims"] != [spec["dims"][0] + 1, 1, 1, 1]
            or (offsets.get("strides") or [1])[0] != 1
            or tensor_data_type(offsets, graph_json) not in ("int32", "int64")
        ):
            raise UnsupportedGraphError(
                f"cuDNN ragged tensor {uid} needs a positive multiplier and a "
                f"contiguous INT32 or INT64 input offset table (uid {offset_uid})"
            )
        ragged[uid] = offset_uid, multiplier
    return ragged


def _sdpa_packed_totals(node, specs, packed):
    operands = sdpa_operands(node)
    totals = {}
    for side, uids in (("q", operands.q_side), ("kv", operands.kv_side)):
        end = max((packed.get(uid, 0) for uid in uids), default=0)
        if end:
            totals[f"max_total_seq_len_{side}"] = end
    stats = specs.get(operands.stats)
    if stats is not None and ragged_fields(stats)[0] is not None:
        _, heads, _, width = stats["dims"]
        _, hs, ts, _ = stats["strides"]
        if width != 1 or not ((hs == 1 and ts == heads) or ts == 1):
            raise UnsupportedGraphError(
                f"cuDNN ragged SDPA stats tensor {operands.stats} needs packed "
                "token-major or head-major strides"
            )
        if ts == 1 and heads > 1 and hs < totals.get("max_total_seq_len_q", 0):
            raise UnsupportedGraphError(
                f"cuDNN ragged SDPA stats tensor {operands.stats} head stride {hs} "
                f"does not cover {totals['max_total_seq_len_q']} packed query tokens"
            )
    return totals


def _port_uids(ports):
    for value in ports.values():
        yield from value if isinstance(value, list) else (value,)


def _reject_chained_moe(pending, fe):
    grouped = [
        (ins, outs)
        for ins, outs, _, node in pending
        if node["type"] == "MoeGroupedMatmulAttributes"
    ]
    if len(grouped) < 2:
        return
    backend_version = getattr(fe, "backend_version", None)
    version = backend_version() if callable(backend_version) else None
    if type(version) is not int or not 0 < version <= 92400:
        return

    grouped_inputs = {uid for ins, _ in grouped for uid in _port_uids(ins)}
    derived = {uid for _, outs in grouped for uid in _port_uids(outs)}
    while True:
        if not derived.isdisjoint(grouped_inputs):
            raise UnsupportedGraphError(
                "cuDNN <= 9.24.0 can crash with SIGSEGV in heuristics engine 7 "
                "on chained MoeGroupedMatmul operations. "
                "Skip cuDNN before lowering so reference rows can still run."
            )
        count = len(derived)
        for ins, outs, _, node in pending:
            if node["type"] != "MoeGroupedMatmulAttributes" and not derived.isdisjoint(
                _port_uids(ins)
            ):
                derived.update(_port_uids(outs))
        if len(derived) == count:
            return


def translate(graph_json, fe, handle=None, tensor_infos=(), *, fp8_defaults=None):
    """Return IR and, when requested, record added device scalars by UID."""
    _reject_extra(
        graph_json,
        {
            "name",
            "metadata",
            "tensors",
            "nodes",
            "io_data_type",
            "compute_data_type",
            "intermediate_data_type",
        },
        "graph attributes",
    )
    pending = [_operation(node) + (node,) for node in graph_json["nodes"]]
    _reject_chained_moe(pending, fe)
    g = fe.pygraph(
        name=graph_json.get("name") or "",
        handle=handle,
        **{
            k: _dtype(fe, graph_json.get(k))
            for k in ("io_data_type", "compute_data_type", "intermediate_data_type")
        },
    )
    specs = tensors_by_uid(graph_json)
    produced = output_uids(graph_json)
    tensors = {}
    ragged = _ragged_tensor_specs(specs, produced, graph_json)
    packed = {
        info.uid: info.varlen.end // info.strides[2]
        for info in tensor_infos
        if info.uid in ragged and info.varlen is not None
    }

    def attach_ragged(t, uid):
        if uid in ragged:
            offset_uid, multiplier = ragged[uid]
            t.set_ragged_offset(tensors[offset_uid])
            if multiplier != 1:
                t.set_ragged_offset_multiplier(multiplier)
        return t

    next_uid = max(specs, default=-1) + 1

    def scale_descriptor(port, value):
        nonlocal next_uid
        uid = next_uid
        next_uid += 1
        if fp8_defaults is not None:
            fp8_defaults[uid] = value
        return g.tensor(
            uid=uid,
            name=port,
            dim=[1] * 4,
            stride=[1] * 4,
            data_type=fe.data_type.FLOAT,
        )

    def stamp(t, uid):
        spec = specs[uid]
        t.set_uid(uid).set_name(spec.get("name") or f"tensor_{uid}")
        if spec.get("dims"):
            t.set_dim(spec["dims"])
        if spec.get("strides"):
            t.set_stride(spec["strides"])
        elif not spec.get("virtual"):
            # The buffer manager allocates contiguous storage when strides
            # are absent. Do not let the backend choose a different layout.
            stride, extent = [], 1
            for dim in reversed(spec["dims"]):
                stride.append(extent)
                extent *= max(1, dim)
            t.set_stride(stride[::-1])
        dtype = (
            spec.get("data_type")
            if spec.get("virtual")
            else tensor_data_type(spec, graph_json)
        )
        t.set_data_type(None if dtype in (None, "unset") else _dtype(fe, dtype))
        t.set_is_virtual(bool(spec.get("virtual")))
        if spec.get("alignment") not in (None, 1):
            raise UnsupportedGraphError(
                f"cuDNN Python lowering cannot preserve tensor {uid} alignment"
            )
        return t

    def descriptor(uid):
        spec = specs[uid]
        # Bind embedded values from host storage. tensor_scalar would lower
        # to a rank-4 descriptor regardless of the source rank and strides.
        t = g.tensor(
            dim=spec["dims"], uid=uid, is_pass_by_value=spec.get("value") is not None
        )
        t = stamp(t, uid)
        return attach_ragged(t, uid) if uid in produced else t

    for uid, spec in specs.items():
        _reject_extra(
            spec,
            {
                "uid",
                "name",
                "dims",
                "strides",
                "data_type",
                "virtual",
                "value",
                "value_type",
                "alignment",
                "ragged_offset_tensor_uid",
                "ragged_offset_multiplier",
            },
            f"tensor {uid} attributes",
        )
        if not spec.get("virtual") and (
            not spec.get("dims") or any(d <= 0 for d in spec["dims"])
        ):
            raise UnsupportedGraphError(
                f"cuDNN tensor {uid} needs explicit positive dimensions"
            )
        if uid < 0:
            raise UnsupportedGraphError(
                f"cuDNN cannot preserve negative tensor UID {uid}"
            )
        if spec.get("value") is not None and (
            uid in produced or not spec.get("dims") or any(d != 1 for d in spec["dims"])
        ):
            raise UnsupportedGraphError(
                f"cuDNN pass-by-value tensor {uid} is not a scalar input"
            )
        if uid not in produced:
            if spec.get("virtual"):
                raise UnsupportedGraphError(f"cuDNN graph input {uid} is virtual")
            tensors[uid] = descriptor(uid)

    for uid in ragged.keys() & tensors.keys():
        attach_ragged(tensors[uid], uid)

    # Some serialized graphs list consumers before their producers.
    while pending:
        deferred = []
        for ins, outs, params, node in pending:
            dependencies = set(_port_uids(ins))
            if not dependencies <= tensors.keys():
                deferred.append((ins, outs, params, node))
                continue
            kind = node["type"]
            cdt = node.get("compute_data_type")
            common = {"name": node.get("name") or ""}
            if cdt not in (None, "unset"):
                common["compute_data_type"] = _dtype(fe, cdt)
            if kind == "PointwiseAttributes":
                results, ports = _pointwise(g, ins, outs, params, tensors, common)
            elif kind in ("SdpaAttributes", "SdpaBackwardAttributes"):
                common.update(_sdpa_packed_totals(node, specs, packed))
                results, ports = _sdpa(
                    g,
                    fe,
                    kind == "SdpaBackwardAttributes",
                    ins,
                    outs,
                    params,
                    tensors,
                    descriptor,
                    scale_descriptor,
                    common,
                )
            else:
                results, ports = _structured(
                    g, fe, kind, ins, outs, params, tensors, common
                )
            _reject_extra(outs, ports.split(), f"{kind} output ports")
            results = results if isinstance(results, (tuple, list)) else (results,)
            for port, result in zip(ports.split(), results, strict=True):
                if port in outs and result is not None:
                    uid = outs[port]
                    if uid in tensors:
                        raise UnsupportedGraphError(
                            f"Multiple producers for cuDNN tensor {uid}"
                        )
                    tensors[uid] = attach_ragged(stamp(result, uid), uid)
                elif port in outs or result is not None:
                    raise UnsupportedGraphError(
                        f"cuDNN {kind} output {port} does not match the graph"
                    )
        if len(deferred) == len(pending):
            raise UnsupportedGraphError("cuDNN graph has a cycle or an unwired tensor")
        pending = deferred
    return g

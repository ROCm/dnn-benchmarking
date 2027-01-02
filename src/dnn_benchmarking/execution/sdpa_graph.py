# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Read one dense SDPA graph for a runtime that launches kernels directly.

The rocKE and AITER runtimes launch attention kernels on the graph tensors
without hipDNN. Both accept the same graph form: one ``SdpaAttributes`` node,
fp16 or bf16 Q/K/V/O in packed BSHD memory, and a mask that is either absent
or causal. AITER also accepts training forward and backward with packed stats.

This module needs neither torch nor a kernel library at import time.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from ..common.exceptions import UnsupportedGraphError
from ..graph.tensor_info import TensorInfo

#: hipDNN data types that the direct runtimes launch.
DENSE_DTYPES = ("half", "bfloat16")

FP8_SDPA_INPUTS = (
    "descale_q",
    "descale_k",
    "descale_v",
    "descale_s",
    "scale_s",
    "scale_o",
)
FP8_SDPA_OUTPUTS = ("amax_s", "amax_o")
FP8_SDPA_DTYPES = frozenset({"fp8_e4m3", "fp8_e5m2", "fp8_e4m3_fnuz", "fp8_e5m2_fnuz"})
FP8_SDPA_PROBABILITY_SCALE = 128.0


_UNSUPPORTED_INPUTS = (
    "attn_mask_tensor_uid",
    "scale_tensor_uid",
    "seq_len_q_tensor_uid",
    "seq_len_kv_tensor_uid",
    "cu_seq_len_q_tensor_uid",
    "cu_seq_len_kv_tensor_uid",
    "seed_tensor_uid",
    "offset_tensor_uid",
    "dropout_mask_tensor_uid",
    "dropout_scale_tensor_uid",
    "page_table_k_tensor_uid",
    "page_table_v_tensor_uid",
    "block_mask_tensor_uid",
    "sink_token_tensor_uid",
    *(f"{port}_tensor_uid" for port in FP8_SDPA_INPUTS),
)
_UNSUPPORTED_OUTPUTS = (
    "max_tensor_uid",
    "sum_exp_tensor_uid",
    "rng_dump_tensor_uid",
    "amax_s_tensor_uid",
    "amax_o_tensor_uid",
)


@dataclass(frozen=True)
class DenseSdpa:
    """One dense SDPA problem read from a graph.

    Q is ``[batch, num_query_heads, seqlen_q, head_size_qk]``, K is
    ``[batch, num_kv_heads, seqlen_kv, head_size_qk]``, V is
    ``[batch, num_kv_heads, seqlen_kv, head_size_v]`` and O is
    ``[batch, num_query_heads, seqlen_q, head_size_v]`` in graph order. Their
    memory layout is packed BSHD.

    ``causal`` is a top-left causal mask and ``bottom_right`` a bottom-right
    causal mask; at most one of them is set.
    """

    data_type: str
    batch: int
    num_query_heads: int
    num_kv_heads: int
    seqlen_q: int
    seqlen_kv: int
    head_size_qk: int
    head_size_v: int
    causal: bool
    bottom_right: bool
    scale: float
    q_uid: int
    k_uid: int
    v_uid: int
    o_uid: int
    stats_uid: Optional[int] = None
    do_uid: Optional[int] = None
    dq_uid: Optional[int] = None
    dk_uid: Optional[int] = None
    dv_uid: Optional[int] = None


def is_packed_bshd(dims: Sequence[int], strides: Sequence[int]) -> bool:
    """Whether ``[B, H, S, D]`` (graph order) is packed BSHD in memory.

    The stride of a size-1 dimension never addresses memory, so it is free.
    """
    _, heads, seq, head_size = dims
    packed = (seq * heads * head_size, head_size, heads * head_size, 1)
    return all(n == 1 or s == p for n, s, p in zip(dims, strides, packed))


def dense_sdpa(
    graph_json: Dict[str, Any],
    tensor_infos: List[TensorInfo],
    runtime: str,
    *,
    allow_training: bool = False,
) -> DenseSdpa:
    """Read the dense SDPA problem from a graph.

    Args:
        graph_json: The hipDNN graph.
        tensor_infos: The graph's tensors.
        runtime: Runtime label for the error messages, for example ``rocKE``.
        allow_training: Accept forward with LSE and backward with supplied LSE.

    Raises:
        UnsupportedGraphError: The graph is not one supported dense SDPA node
            in the form described in the module docstring.
    """
    from .pytorch_ops._common import _node_param, _node_uid, _optional_uid
    from .pytorch_ops.handlers.sdpa import _sdpa_derive_mask
    from ..metrics.analytical.sdpa import sdpa_band

    nodes = graph_json.get("nodes") or []
    types = (
        ("SdpaAttributes", "SdpaBackwardAttributes")
        if allow_training
        else ("SdpaAttributes",)
    )
    if len(nodes) != 1 or nodes[0].get("type") not in types:
        raise UnsupportedGraphError(
            f"{runtime} runtime runs graphs with one {' or '.join(types)} node only"
        )
    node = nodes[0]
    backward = node["type"] == "SdpaBackwardAttributes"
    stats = _optional_uid(node, "stats_tensor_uid")

    present = [
        key
        for key in _UNSUPPORTED_INPUTS + _UNSUPPORTED_OUTPUTS
        if _optional_uid(node, key) is not None
    ]
    for flag in ("alibi_mask", "padding_mask"):
        if _node_param(node, flag, False):
            present.append(flag)
    if not allow_training and stats is not None:
        present.append("stats_tensor_uid")
    if allow_training:
        for key in ("dbias_tensor_uid", "dropout_scale_inv_tensor_uid"):
            if _optional_uid(node, key) is not None:
                present.append(key)
    if not backward and _node_param(node, "generate_stats", stats is not None) != (
        stats is not None
    ):
        present.append("generate_stats")
    # The planner sees unresolved TensorInfo; ``is_ragged`` needs no layout.
    if any(info.is_ragged for info in tensor_infos):
        present.append("ragged_offset_tensor_uid")
    if float(_node_param(node, "dropout_probability", 0.0) or 0.0) != 0.0:
        present.append("dropout_probability")
    if present:
        raise UnsupportedGraphError(
            f"{runtime} runtime does not support SDPA features: {', '.join(present)}"
        )
    # The mask resolves as hipDNN resolves it: a deprecated causal boolean
    # acts as right_bound 0, and the bounds and the alignment still apply.
    try:
        causal, window, bottom_right = _sdpa_derive_mask(node)
        _, right_bound, _ = sdpa_band(node)
    except ValueError as e:
        raise UnsupportedGraphError(str(e)) from e
    if right_bound is not None and right_bound != 0:
        raise UnsupportedGraphError(
            f"{runtime} runtime does not support SDPA right_bound {right_bound}"
        )
    if window is not None:
        raise UnsupportedGraphError(
            f"{runtime} runtime does not support sliding windows"
        )

    infos = {info.uid: info for info in tensor_infos}
    uids = {}
    inputs = ("q", "k", "v")
    outputs = ("o",)
    if backward:
        inputs += ("o", "do", "stats")
        outputs = ("dq", "dk", "dv")
    elif stats is not None:
        outputs += ("stats",)
    for role in inputs + outputs:
        key = f"{role}_tensor_uid"
        section = "inputs" if role in inputs else "outputs"
        uid = (
            _node_uid(node, key, (section,), required=False)
            if backward or stats is not None
            else _optional_uid(node, key)
        )
        if uid is None or uid not in infos:
            raise UnsupportedGraphError(f"SDPA node has no {role} tensor")
        uids[role] = uid
    q, k, v, o = (infos[uids[r]] for r in ("q", "k", "v", "o"))

    dtypes = {t.data_type for t in (q, k, v, o)}
    if len(dtypes) != 1 or next(iter(dtypes)) not in DENSE_DTYPES:
        raise UnsupportedGraphError(
            f"{runtime} runtime needs one fp16 or bf16 dtype for Q/K/V/O, "
            f"got {sorted(dtypes)}"
        )
    if any(len(t.dims) != 4 for t in (q, k, v, o)):
        raise UnsupportedGraphError(f"{runtime} runtime needs 4-D Q/K/V/O tensors")
    batch, hq, sq, dqk = q.dims
    _, hkv, skv, dk = k.dims
    dv = v.dims[3]
    if (
        dk != dqk
        or list(v.dims[:3]) != list(k.dims[:3])
        or list(o.dims) != [batch, hq, sq, dv]
    ):
        raise UnsupportedGraphError(
            f"{runtime} runtime needs K with Q's head size, V shaped like K except "
            "the head size, and O shaped like Q with V's head size"
        )
    if k.dims[0] != batch or hkv <= 0 or hq % hkv != 0:
        raise UnsupportedGraphError(
            f"{runtime} runtime needs matching batch and Hq divisible by Hkv "
            f"(Hq={hq}, Hkv={hkv})"
        )
    for t in (q, k, v, o):
        if not is_packed_bshd(t.dims, t.strides):
            raise UnsupportedGraphError(
                f"{runtime} runtime needs packed BSHD tensors; '{t.name}' has "
                f"strides {list(t.strides)}"
            )

    if stats is not None:
        if len(set(uids.values())) != len(uids):
            raise UnsupportedGraphError(
                f"{runtime} training needs distinct tensor UIDs"
            )
        lse = infos[stats]
        if (
            lse.data_type != "float"
            or list(lse.dims) != [batch, hq, sq, 1]
            or any(
                n != 1 and s != expected
                for n, s, expected in zip(lse.dims, lse.strides, (hq * sq, sq, 1, 1))
            )
        ):
            raise UnsupportedGraphError(
                f"{runtime} needs packed float32 stats [B,H,S,1]"
            )
    if backward:
        for role, source in (("do", o), ("dq", q), ("dk", k), ("dv", v)):
            grad = infos[uids[role]]
            if (
                grad.data_type != source.data_type
                or list(grad.dims) != list(source.dims)
                or not is_packed_bshd(grad.dims, grad.strides)
            ):
                raise UnsupportedGraphError(
                    f"{runtime} needs packed BSHD {role} matching {source.name}"
                )

    scale = _node_param(node, "attn_scale_value", None)
    return DenseSdpa(
        data_type=q.data_type,
        batch=batch,
        num_query_heads=hq,
        num_kv_heads=hkv,
        seqlen_q=sq,
        seqlen_kv=skv,
        head_size_qk=dqk,
        head_size_v=dv,
        causal=causal,
        bottom_right=bottom_right,
        # hipDNN reads an absent attn_scale as 1.0 (cuDNN semantics).
        scale=1.0 if scale is None else float(scale),
        q_uid=uids["q"],
        k_uid=uids["k"],
        v_uid=uids["v"],
        o_uid=uids["o"],
        stats_uid=stats,
        do_uid=uids.get("do"),
        dq_uid=uids.get("dq"),
        dk_uid=uids.get("dk"),
        dv_uid=uids.get("dv"),
    )

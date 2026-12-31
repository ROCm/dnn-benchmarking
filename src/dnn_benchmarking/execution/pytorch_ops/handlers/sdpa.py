# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Scaled-dot-product-attention forward/backward reference handlers."""

from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import torch

from ....common.dtypes import get_dtype
from ....common.exceptions import UnsupportedGraphError
from ....config.benchmark_config import PyTorchSdpaBackendName
from ....graph.loader import tensor_data_type, tensors_by_uid
from ....graph.tensor_info import ragged_fields
from ....graph.varlen import (
    has_varlen_source,
    live_rows,
    padding_rule,
    sdpa_lengths,
    sdpa_varlen_alibi_skip_reason,
    sdpa_operands,
)
from ....metrics.analytical.sdpa import alibi_slopes, sdpa_band
from ...pytorch_dispatch import (
    MANUAL_FORWARD_NOTE,
    MATH_BACKWARD_NOTE,
    MATH_FORWARD_NOTE,
)
from ...sdpa_dropout import SdpaDropout, read_dropout
from ...sdpa_graph import FP8_SDPA_DTYPES, FP8_SDPA_INPUTS, FP8_SDPA_OUTPUTS
from .._common import *  # noqa: F401,F403
from .._registry import CompiledOp, register_handler
from .._sdpa_backend import (
    _sdpa_grad_fn,
    current_philox_dumps,
    default_sdpa_avoids_math,
    execute_selected_sdpa,
    fused_logsumexp,
    native_sdpa_call,
    reference_sdpa_call,
    strict_sdpa_selection,
)

_STATS_FALLBACK_WARNING = (
    "PyTorch SDPA: the kernel saved no log-sum-exp, so the timed region "
    "includes a separate fp32 score matmul and logsumexp for the stats output"
)


class _PagedSegment(NamedTuple):
    """One paged sequence, prepared untimed.

    ``k`` and ``v`` are the dense K and V for the SDPA call. With sinks they
    are the fp32 K^T and V of the manual attention instead. ``batch`` is the
    row of a per-batch Q/O to read and write; ``None`` for a packed Q/O,
    whose segments are concatenated along the query axis instead.
    """

    q_start: int
    q_len: int
    k: torch.Tensor
    v: torch.Tensor
    mask: Optional[torch.Tensor]
    is_causal: bool
    enable_gqa: bool
    batch: Optional[int] = None


class _PagedSdpa(NamedTuple):
    """Setup of a paged forward, built once. ``per_batch``: Q and O have one
    batch row per sequence (see ``_plan_paged_sdpa``)."""

    segments: List[_PagedSegment]
    scale: float
    q_float: Optional[torch.Tensor]
    sink: Optional[torch.Tensor]
    per_batch: bool


class _DenseSdpa(NamedTuple):
    """Setup of a dense forward that calls the SDPA kernel, built once."""

    attn_mask: Optional[torch.Tensor]
    is_causal: bool
    scale: float
    rep_k: int
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    enable_gqa: bool


class _ManualSdpa(NamedTuple):
    """Setup of a dense forward that runs a manual fp32 attention (sinks or
    dropout)."""

    scale: float
    q_float: torch.Tensor
    k_t: torch.Tensor
    v_float: torch.Tensor
    mask: Optional[torch.Tensor]
    sink: Optional[torch.Tensor]


class _ExplicitDropoutSdpa(NamedTuple):
    """Setup of a dense forward with an explicit dropout mask."""

    attention: _ManualSdpa
    keep: torch.Tensor  # float32 dropout mask
    keep_scale: float  # dropout_scale


class _VarlenBatch(NamedTuple):
    """One batch of a varlen forward, prepared untimed.

    The kernel path holds the SDPA operands. The sink path holds the fp32 Q,
    K^T and V of the manual attention instead. ``o_rows`` and ``stats_rows``
    are views of the preallocated outputs for the batch's live rows.
    """

    index: int
    rows: int
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    k_raw: Optional[torch.Tensor]
    mask: Optional[torch.Tensor]
    is_causal: bool
    o_rows: torch.Tensor
    stats_rows: Optional[torch.Tensor]
    enable_gqa: bool


class _VarlenSdpa(NamedTuple):
    """Setup of a non-paged varlen forward, built once."""

    batches: List[_VarlenBatch]
    scale: float
    rep_k: int
    sink: Optional[torch.Tensor]
    o: torch.Tensor
    stats: Optional[torch.Tensor]


def _sdpa_bool(node: Dict[str, Any], key: str, default: bool = False) -> bool:
    return bool(_node_param(node, key, default))


def _unsupported_optional(key: str) -> ValueError:
    return ValueError(f"Unsupported SDPA optional tensor '{key}' in PyTorch reference")


def _sdpa_unsupported_if_present(node: Dict[str, Any], keys: Sequence[str]) -> None:
    for key in keys:
        if _optional_uid(node, key) is not None:
            raise _unsupported_optional(key)


def _sdpa_resolve_scale(
    node: Dict[str, Any],
    tensors: Dict[int, torch.Tensor],
    scale_uid: Optional[int],
    attn_scale_value: Any,
) -> float:
    # hipDNN reads an absent attn_scale as 1.0 (cuDNN semantics), not 1/sqrt(d).
    if scale_uid is not None:
        return _scalar_value(tensors, scale_uid, node)
    return 1.0 if attn_scale_value is None else float(attn_scale_value)


def _sdpa_head_repeat(q_heads: int, kv_heads: int, label: str) -> int:
    """Validate and return the per-query-head repeat factor for K or V.

    hipDNN allows independent K and V head counts; each must divide the query
    head count (frontend SdpaBwdNode validation), and the CPU reference maps K
    and V with separate ratios.
    """
    if kv_heads <= 0 or q_heads % kv_heads != 0:
        raise ValueError(
            f"Unsupported SDPA {label} head count: q_heads={q_heads}, "
            f"{label.lower()}_heads={kv_heads}"
        )
    return q_heads // kv_heads


#: Dropout forms of an SDPA node (``_SdpaPlan.dropout_form``). None is no
#: dropout.
_EXPLICIT_DROPOUT = "explicit"
_PHILOX_DROPOUT = "philox"


class _SdpaPlan(NamedTuple):
    mask_uid: Optional[int]
    is_causal: bool
    scale_uid: Optional[int]
    attn_scale_value: Any
    window: Optional[int]
    right_bound: Optional[int]
    bottom_right: bool
    sink_uid: Optional[int]
    alibi: bool
    dropout: SdpaDropout
    dropout_form: Optional[str]


def _forward_dropout_form(dropout: SdpaDropout) -> Optional[str]:
    """The dropout form of a forward node, declined as hipDNN declines it.

    An explicit mask comes with a scale and with no probability, seed, offset
    or ``rng_dump`` (PlanUtils.hpp, rocm-libraries #14358 and #15066).
    Seed, offset and ``rng_dump`` need a
    non-null probability. A probability of 0 without ``rng_dump`` is no
    dropout, and seed and offset are not read. Philox dropout is validated
    only through the engine's ``rng_dump``: it needs a probability in
    [0, 1), a seed and an offset.
    """
    explicit = {
        "dropout_mask_tensor_uid": dropout.mask_uid,
        "dropout_scale_tensor_uid": dropout.scale_uid,
    }
    given = [key for key, uid in explicit.items() if uid is not None]
    if given:
        if (
            dropout.probability is not None
            or dropout.seed_uid is not None
            or dropout.offset_uid is not None
        ):
            raise ValueError(
                f"SDPA {' and '.join(given)} cannot be combined with "
                "dropout_probability, seed_tensor_uid or offset_tensor_uid"
            )
        if dropout.rng_dump_uid is not None:
            raise ValueError(
                f"SDPA {' and '.join(given)} cannot be combined with "
                "rng_dump_tensor_uid"
            )
        if len(given) == 1:
            missing = next(key for key in explicit if key not in given)
            raise ValueError(f"SDPA {given[0]} needs {missing}")
        return _EXPLICIT_DROPOUT

    philox = {
        "seed_tensor_uid": dropout.seed_uid,
        "offset_tensor_uid": dropout.offset_uid,
        "rng_dump_tensor_uid": dropout.rng_dump_uid,
    }
    p = dropout.probability
    if p is None:
        given = [key for key, uid in philox.items() if uid is not None]
        if given:
            raise ValueError(
                f"SDPA {' and '.join(given)} needs a non-null dropout_probability"
            )
        return None
    if dropout.rng_dump_uid is None:
        if p == 0.0:
            return None
        raise ValueError(
            f"SDPA Philox dropout (dropout_probability={p}) can be validated "
            "only against the engine's rng_dump output (rng_dump_tensor_uid), "
            "and this graph has none"
        )
    if not 0.0 <= p < 1.0:
        raise ValueError(f"SDPA Philox dropout_probability {p} is not in [0, 1)")
    missing = [key for key, uid in philox.items() if uid is None]
    if missing:
        raise ValueError(
            f"SDPA Philox dropout with rng_dump_tensor_uid needs "
            f"{' and '.join(missing)}"
        )
    return _PHILOX_DROPOUT


def _plan_sdpa_common(
    node: Dict[str, Any],
    allow_paged: bool = False,
    fp8_scaling: bool = False,
) -> _SdpaPlan:
    _sdpa_unsupported_if_present(node, ("block_mask_tensor_uid",))
    operands = sdpa_operands(node)
    if not allow_paged:
        # Page tables and the cumulative lengths are served by the forward
        # handler only: it gathers the page table into dense per-sequence K/V
        # before calling PyTorch, which has no paged API. Backward has no such
        # path, so for it these remain hard rejections rather than a silently
        # dense gradient.
        for key in (
            "cu_seq_len_q_tensor_uid",
            "cu_seq_len_kv_tensor_uid",
            "page_table_k_tensor_uid",
            "page_table_v_tensor_uid",
        ):
            if getattr(operands, key) is not None:
                raise _unsupported_optional(key)

    try:
        padding_rule(node, operands)
    except (ValueError, UnsupportedGraphError) as e:
        raise ValueError(f"SDPA padding_mask rule: {e}") from e

    dropout = read_dropout(node)
    if fp8_scaling and (
        dropout.probability not in (None, 0.0)
        or dropout.mask_uid is not None
        or dropout.scale_uid is not None
        or dropout.rng_dump_uid is not None
    ):
        raise UnsupportedGraphError("FP8 SDPA does not support dropout")
    dropout_form = _forward_dropout_form(dropout)

    mask_uid = _optional_uid(node, "attn_mask_tensor_uid")
    is_causal, window, bottom_right = _sdpa_derive_mask(node)
    _, right_bound, _ = sdpa_band(node)
    alibi = _sdpa_bool(node, "alibi_mask")
    if alibi:
        # hipDNN's reference (isSupportedSdpaAlibi) requires top-left
        # alignment with right_bound == 0, and allows any left_bound; cuDNN
        # itself requires only right_bound == 0. Bottom-right alignment and
        # an unbounded non-causal call are declined; a top-left window is not.
        if bottom_right:
            raise ValueError(
                "SDPA ALiBi does not support bottom-right causal alignment; "
                "hipDNN's ALiBi form requires top-left alignment"
            )
        if right_bound != 0:
            raise ValueError(
                "SDPA ALiBi requires top-left causal masking or a top-left "
                "sliding window"
            )

    scale_uid = _optional_uid(node, "scale_tensor_uid")
    attn_scale_value = _node_param(node, "attn_scale_value", None)
    sink_uid = _optional_uid(node, "sink_token_tensor_uid")
    return _SdpaPlan(
        mask_uid=mask_uid,
        is_causal=is_causal,
        scale_uid=scale_uid,
        attn_scale_value=attn_scale_value,
        window=window,
        right_bound=right_bound,
        bottom_right=bottom_right,
        sink_uid=sink_uid,
        alibi=alibi,
        dropout=dropout,
        dropout_form=dropout_form,
    )


def _sdpa_derive_mask(
    node: Dict[str, Any],
) -> Tuple[bool, Optional[int], bool]:
    """Resolve ``(is_causal, window_width, bottom_right)`` as hipDNN does.

    The band comes from :func:`sdpa_band`, hipDNN's composition of the
    deprecated causal flags with the bounds and alignment. ``left_bound = L``
    keeps ``L`` keys up to and including the diagonal, so the window width is
    ``L``; ``left_bound = 0`` raises ValueError. ``is_causal`` is reserved for
    PyTorch's native top-left mask; bottom-right masks are materialized as
    additive masks. Other bands are materialized as additive masks.
    """
    left, right, bottom_right = sdpa_band(node)
    if right is None and left is None:
        return False, None, False
    if right != 0:
        return False, left, bottom_right
    if left is None:
        return (False, None, True) if bottom_right else (True, None, False)
    return False, left, bottom_right


def _sdpa_resolve(
    node: Dict[str, Any],
    tensors: Dict[int, torch.Tensor],
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask_uid: Optional[int],
    scale_uid: Optional[int],
    attn_scale_value: Any,
) -> Tuple[Optional[torch.Tensor], float, int, int]:
    attn_mask = _tensor(tensors, mask_uid, node) if mask_uid is not None else None
    scale = _sdpa_resolve_scale(node, tensors, scale_uid, attn_scale_value)
    if q.ndim < 3 or k.ndim < 3 or v.ndim < 3:
        raise ValueError("SDPA expects q/k/v tensors with head and matrix dimensions")
    q_heads = int(q.shape[-3])
    rep_k = _sdpa_head_repeat(q_heads, int(k.shape[-3]), "K")
    rep_v = _sdpa_head_repeat(q_heads, int(v.shape[-3]), "V")
    return attn_mask, scale, rep_k, rep_v


def _diagonal_band_mask(
    q_len: int,
    kv_len: int,
    width: Optional[int],
    *,
    bottom_right: bool,
    right_bound: Optional[int] = 0,
    device: torch.device,
    dtype: torch.dtype,
    rows: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    """Build the additive diagonal-band mask used by hipDNN SDPA.

    Bottom-right alignment shifts the diagonal by ``kv_len - q_len``. A
    ``None`` width or right bound leaves that edge unbounded. ``rows`` limits
    the mask to query rows ``[start, end)``.
    """
    start, end = (0, q_len) if rows is None else rows
    q_idx = torch.arange(start, end, device=device).unsqueeze(-1)
    k_idx = torch.arange(kv_len, device=device).unsqueeze(0)
    diagonal = q_idx + (kv_len - q_len if bottom_right else 0)
    keep = (
        torch.ones((end - start, kv_len), device=device, dtype=torch.bool)
        if right_bound is None
        else k_idx <= diagonal + right_bound
    )
    if width is not None:
        keep &= k_idx > diagonal - width
    mask = torch.zeros((end - start, kv_len), device=device, dtype=dtype)
    return mask.masked_fill(~keep, float("-inf"))


def _alibi_slopes(
    num_heads: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """cuDNN's per-query-head ALiBi slopes (:func:`alibi_slopes`)."""
    return torch.from_numpy(alibi_slopes(num_heads)).to(device=device, dtype=dtype)


def _alibi_bias_block(
    start: int,
    end: int,
    kv_len: int,
    slopes: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """fp32 ALiBi bias ``(j - i) * slope(h)`` for query rows ``[start, end)``.

    ``slopes`` is cuDNN's per-query-head schedule (``_alibi_slopes``), in
    float64. Shaped ``[H, end - start, kv_len]``, broadcasting against scores
    shaped ``[..., H, end - start, kv_len]``. Generated one query block at a
    time so a blocked caller (``_block_scores``) never holds the full
    ``[H, q_len, kv_len]`` bias; stays in float32 past this point so a low
    graph precision never rounds the bias before it reaches the scores.
    """
    q_idx = torch.arange(start, end, device=device, dtype=torch.float64).unsqueeze(-1)
    k_idx = torch.arange(kv_len, device=device, dtype=torch.float64).unsqueeze(0)
    return ((k_idx - q_idx) * slopes.reshape(-1, 1, 1)).to(dtype=torch.float32)


def _alibi_mask_rows(
    start: int,
    end: int,
    q_len: int,
    kv_len: int,
    slopes: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    window: Optional[int],
) -> torch.Tensor:
    """float32 additive mask of an ALiBi call for query rows ``[start, end)``.

    The ALiBi bias and the explicit ``attn_mask`` go first, the band second
    (SEM-006). ``_plan_sdpa_common`` leaves ALiBi only top-left causal or
    top-left windowed bounds, so the band is always part of the mask.
    """
    mask = _alibi_bias_block(start, end, kv_len, slopes, slopes.device)
    if attn_mask is not None:
        mask = mask + _rows(attn_mask, start, end).to(dtype=torch.float32)
    return mask.add_(
        _diagonal_band_mask(
            q_len,
            kv_len,
            window,
            bottom_right=False,
            device=mask.device,
            dtype=torch.float32,
            rows=(start, end),
        )
    )


def _alibi_mask(
    q_len: int,
    kv_len: int,
    slopes: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    window: Optional[int],
    dtype: torch.dtype,
) -> torch.Tensor:
    """The whole additive mask of an ALiBi call (``_alibi_mask_rows``).

    Shaped ``[H, Sq, Skv]``, or broadcast with ``attn_mask``. For a call that
    takes the mask in one tensor: the SDPA kernel, in the graph dtype, or the
    manual fp32 paths. It is filled one query block at a time, so each value
    is rounded to ``dtype`` once and no full-size float32 copy exists.
    """
    shape: Sequence[int] = (int(slopes.numel()), q_len, kv_len)
    if attn_mask is not None:
        shape = torch.broadcast_shapes(shape, attn_mask.shape)
    mask = torch.empty(shape, device=slopes.device, dtype=dtype)
    # A block holds the float64 bias, its float32 copy and the float32 sum
    # with ``attn_mask``: 16 bytes per mask element.
    row_bytes = torch.Size(shape[:-2]).numel() * kv_len * 16
    for start, end in _row_blocks(q_len, row_bytes):
        mask[..., start:end, :] = _alibi_mask_rows(
            start, end, q_len, kv_len, slopes, attn_mask, window
        )
    return mask


def _alibi_stats(
    q: torch.Tensor,
    k: torch.Tensor,
    rep_k: int,
    scale: float,
    attn_mask: Optional[torch.Tensor],
    window: Optional[int],
) -> torch.Tensor:
    """float32 log-sum-exp of an ALiBi forward, from the unrounded bias.

    For the one-shot reference, whose SDPA kernel read the bias rounded to
    the graph dtype. One query block at a time on every device, with each
    block's mask built on the fly (``_alibi_mask_rows``), so no full-size
    score or mask tensor exists.
    """
    q_len, kv_len = int(q.shape[-2]), int(k.shape[-2])
    slopes = _alibi_slopes(int(q.shape[-3]), q.device, torch.float64)
    q_float = q.to(dtype=torch.float32)
    k_float_t = _fp32_at_query_heads(k, rep_k).transpose(-2, -1)
    row_bytes = q.shape[:-2].numel() * kv_len * 4
    return torch.cat(
        [
            torch.logsumexp(
                _scores(
                    q_float[..., start:end, :],
                    k_float_t,
                    _alibi_mask_rows(
                        start, end, q_len, kv_len, slopes, attn_mask, window
                    ),
                    scale,
                ),
                -1,
                keepdim=True,
            )
            for start, end in _row_blocks(q_len, row_bytes)
        ],
        dim=-2,
    )


def _attention_bounds(
    q_len: int,
    kv_len: int,
    window: Optional[int],
    bottom_right: bool,
    extra_bias: Optional[torch.Tensor],
    is_causal: bool,
    like: torch.Tensor,
    *,
    right_bound: Optional[int] = 0,
) -> Tuple[Optional[torch.Tensor], bool]:
    """The ``(attn_mask, is_causal)`` pair that expresses a call's bounds.

    ``extra_bias`` is the explicit ``attn_mask``. The bias goes onto the
    scores first and the band second (SEM-006), so the band is added to the
    bias. ALiBi calls build their mask with ``_alibi_mask`` instead.

    torch's SDPA spells only top-left causal natively (``is_causal``). A window
    or a bottom-right alignment needs an additive band mask, unless the bounds
    equal something native: bottom-right causal with ``q_len == kv_len`` is
    top-left causal, and with ``q_len == 1`` (decode) every key is visible.
    Passing those natively keeps the fused kernels eligible, since Flash
    rejects any ``attn_mask``. A bias always needs the band as a mask tensor.
    """
    if window is None and right_bound is None:
        return extra_bias, False
    if right_bound == 0:
        if extra_bias is None:
            if window is None and not bottom_right:
                return None, is_causal
            if window is None:
                if q_len == kv_len:
                    return None, True
                if q_len == 1:
                    return None, False
        elif window is None and not bottom_right and not is_causal:
            return extra_bias, False
    band = _diagonal_band_mask(
        q_len,
        kv_len,
        window,
        bottom_right=bottom_right,
        right_bound=right_bound,
        device=like.device,
        dtype=like.dtype,
    )
    return (band if extra_bias is None else band + extra_bias), False


def _sink_logits(sink: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """fp32 sink logits shaped to broadcast against scores shaped like ``like``
    (``[..., heads, q_len, kv_len]``)."""
    heads = int(like.shape[-3])
    if sink.numel() != heads:
        raise ValueError(
            f"SDPA sink tensor has {sink.numel()} values for {heads} query heads"
        )
    shape = (1,) * (like.ndim - 3) + (heads, 1, 1)
    return sink.to(dtype=torch.float32).reshape(shape)


def _sdpa_kv_operands(
    k: torch.Tensor, v: torch.Tensor, rep_k: int, rep_v: int
) -> Tuple[torch.Tensor, torch.Tensor, bool]:
    """K and V as the SDPA call takes them, plus its ``enable_gqa`` flag.

    Equal K/V head counts below the query count use PyTorch's own
    ``enable_gqa`` path on the real-size K/V, under default dispatch and a
    strict Flash selection. Every other case gets an explicit expansion here:
    ``enable_gqa`` cannot express Hk != Hv, strict math would expand K/V inside
    the call, and the strict efficient, cuDNN and overrideable backends may
    reject ``enable_gqa``, which would fail rows that run with expanded K/V.
    Callers on the benchmark path build this once, so the expansion is never
    timed.
    """
    if rep_k == rep_v == 1:
        return k, v, False
    if rep_k == rep_v and strict_sdpa_selection() in (
        None,
        PyTorchSdpaBackendName.FLASH,
    ):
        return k, v, True
    return (
        k.repeat_interleave(rep_k, dim=-3),
        v.repeat_interleave(rep_v, dim=-3),
        False,
    )


def _gqa_call_is_timed_on_gpu(
    tensors: Dict[int, torch.Tensor], q: torch.Tensor, enable_gqa: bool
) -> bool:
    """Whether a GQA call is on the GPU benchmark path under default dispatch.

    Only that path (``ReplayTensors``) is checked: the one-shot reference path
    computes outputs, not timings, and math is a correct answer there.
    """
    return (
        enable_gqa
        and isinstance(tensors, ReplayTensors)
        and q.is_cuda
        and strict_sdpa_selection() is None
    )


_MATH_BACKEND_MESSAGE = (
    "PyTorch default SDPA dispatch would use the math backend for this "
    "GQA graph, which expands K/V inside the timed call"
)


def _note_default_math(
    tensors: Dict[int, torch.Tensor],
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    dropout_p: float,
    is_causal: bool,
    scale: Optional[float],
    enable_gqa: bool,
) -> None:
    if (
        isinstance(tensors, ReplayTensors)
        and strict_sdpa_selection() is None
        and MATH_FORWARD_NOTE not in tensors.notes
        and not default_sdpa_avoids_math(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )
    ):
        tensors.note(MATH_FORWARD_NOTE)


def _require_fused_default_sdpa(
    tensors: Dict[int, torch.Tensor],
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    is_causal: bool,
    scale: Optional[float],
    enable_gqa: bool,
) -> None:
    """Refuse to time a GQA call that default dispatch sends to math.

    The math backend expands K/V to the query head count inside the call, the
    copy this handler keeps out of the timed region.
    """
    if not _gqa_call_is_timed_on_gpu(tensors, q, enable_gqa):
        _note_default_math(
            tensors, q, k, v, attn_mask, 0.0, is_causal, scale, enable_gqa
        )
        return
    if not default_sdpa_avoids_math(
        q,
        k,
        v,
        attn_mask=attn_mask,
        dropout_p=0.0,
        is_causal=is_causal,
        scale=scale,
        enable_gqa=enable_gqa,
    ):
        raise UnsupportedGraphError(_MATH_BACKEND_MESSAGE)


def _expand_kv(
    k: torch.Tensor, v: torch.Tensor, rep_k: int, rep_v: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """K and V at the query head count. Autograd recording is kept as it was."""
    return tuple(  # type: ignore[return-value]
        t.detach().repeat_interleave(rep, dim=-3).requires_grad_(t.requires_grad)
        for t, rep in ((k, rep_k), (v, rep_v))
    )


def _fused_kv_for_call(
    tensors: Dict[int, torch.Tensor],
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    dropout_p: float,
    is_causal: bool,
    scale: Optional[float],
    enable_gqa: bool,
    rep_k: int,
    rep_v: int,
) -> Tuple[torch.Tensor, torch.Tensor, bool]:
    """K, V and ``enable_gqa`` for one call that default dispatch keeps fused.

    Operands come back unchanged when the call is off the GPU benchmark path or
    its default dispatch avoids math. Otherwise some shapes reject
    ``enable_gqa`` in the fused kernels (top-left causal with Lq != Lkv): the
    call then takes K/V expanded here, in setup, with ``enable_gqa=False``.
    A call that math would still serve after that is refused.
    """
    if not _gqa_call_is_timed_on_gpu(tensors, q, enable_gqa):
        _note_default_math(
            tensors, q, k, v, attn_mask, dropout_p, is_causal, scale, enable_gqa
        )
        return k, v, enable_gqa
    if default_sdpa_avoids_math(
        q,
        k,
        v,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
        enable_gqa=True,
    ):
        return k, v, True
    k_exp, v_exp = _expand_kv(k, v, rep_k, rep_v)
    if not default_sdpa_avoids_math(
        q,
        k_exp,
        v_exp,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
        enable_gqa=False,
    ):
        raise UnsupportedGraphError(_MATH_BACKEND_MESSAGE)
    return k_exp, v_exp, False


_CallForm = Tuple[int, int, bool, bool]


def _kv_for_call(
    decided: Dict[_CallForm, bool],
    key: _CallForm,
    tensors: Dict[int, torch.Tensor],
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    dropout_p: float,
    is_causal: bool,
    scale: float,
    enable_gqa: bool,
    rep_k: int,
    rep_v: int,
) -> Tuple[torch.Tensor, torch.Tensor, bool]:
    """``_fused_kv_for_call``, decided once per call form and then replayed.

    Dispatch depends on shapes and the call form, not on values. ``key`` is
    ``(q_len, kv_len, attn_mask is None, is_causal)``; ``decided`` records for
    each key whether K/V are expanded because native GQA would hit math.
    """
    if key not in decided:
        k_call, v_call, gqa_call = _fused_kv_for_call(
            tensors,
            q,
            k,
            v,
            attn_mask,
            dropout_p,
            is_causal,
            scale,
            enable_gqa,
            rep_k,
            rep_v,
        )
        decided[key] = enable_gqa and not gqa_call
        return k_call, v_call, gqa_call
    if decided[key]:
        k_exp, v_exp = _expand_kv(k, v, rep_k, rep_v)
        return k_exp, v_exp, False
    return k, v, enable_gqa


def _plan_paged_sdpa(
    node: Dict[str, Any],
    tensors: Dict[int, torch.Tensor],
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    page_table_k_uid: int,
    page_table_v_uid: int,
    tensors_json: Dict[int, Dict[str, Any]],
    attn_mask: Optional[torch.Tensor],
    is_causal: bool,
    scale: float,
    rep_k: int,
    rep_v: int,
    window: Optional[int],
    bottom_right: bool,
    right_bound: Optional[int],
    sink: Optional[torch.Tensor],
    dequantize_kv: Optional[Callable] = None,
) -> List[_PagedSegment]:
    """Gather a paged KV cache into dense per-sequence K/V and masks.

    Layouts, taken from the committed paged bundles and hipDNN's
    ``SdpaFwdNode::validatePagedKv`` rather than assumed:

      * paged K/V are ``[num_blocks, num_kv_heads, page_size, head_size]``
      * the page table holds int32 block ids, ``[num_seqs, 1,
        max_blocks_per_seq, 1]`` in hipDNN and ``[num_seqs,
        max_blocks_per_seq]`` in older graphs; it is read as ``[num_seqs,
        product of the other dims]``
      * ``seq_len_kv`` is ``[num_seqs]`` LENGTHS (not offsets -- the page table
        is itself the per-sequence indirection, so paged K/V carry no ragged
        offsets)
      * Q and O are per batch, ``[num_seqs, num_query_heads, S_max,
        head_size]``, padded or ragged, when Q has one batch row per
        sequence. Sequence ``b`` reads the first ``q_len`` rows of Q row
        ``b``. Otherwise Q is ``[1, num_query_heads, total_q, head_size]``,
        with the sequences packed along ``total_q``.

    Each sequence's live KV is ``ceil(len / page_size)`` blocks gathered in page
    order and then trimmed to the exact length, so trailing slots in the last
    page never contribute. The gather emulates a layout PyTorch has no API for,
    so it is setup: the benchmark path builds it once, untimed.
    """
    if attn_mask is not None:
        raise ValueError("Paged SDPA with an explicit attn_mask is not supported")

    # Host-resolved once per replay map: a .tolist() here would sync the
    # stream inside the staged timer's gated region and deadlock.
    q_lengths, kv_lengths = sdpa_lengths(
        node, tensors_json, lambda uid: _host_ints(tensors, uid, node)
    )

    if k.ndim != 4 or v.ndim != 4:
        raise ValueError("Paged SDPA expects rank-4 paged K/V containers")
    page_size = int(k.shape[-2])
    num_seqs = len(kv_lengths)
    page_table_k = _tensor(tensors, page_table_k_uid, node)
    page_table_v = _tensor(tensors, page_table_v_uid, node)
    if int(page_table_k.shape[0]) != num_seqs:
        raise ValueError(
            f"Paged SDPA page table has {int(page_table_k.shape[0])} rows for "
            f"{num_seqs} sequences"
        )
    page_table_k = page_table_k.reshape(num_seqs, -1)
    page_table_v = page_table_v.reshape(int(page_table_v.shape[0]), -1)
    per_batch = q.ndim == 4 and int(q.shape[0]) == num_seqs
    if q.ndim == 4 and not per_batch and int(q.shape[0]) != 1:
        raise ValueError(
            f"Paged SDPA Q has {int(q.shape[0])} batches for {num_seqs} sequences"
        )

    segments: List[_PagedSegment] = []
    decided: Dict[_CallForm, bool] = {}
    q_start = 0
    for seq, (q_len, kv_len) in enumerate(zip(q_lengths, kv_lengths)):
        if kv_len <= 0:
            raise ValueError(f"Paged SDPA sequence {seq} has non-positive KV length")
        blocks_needed = (kv_len + page_size - 1) // page_size
        if blocks_needed > int(page_table_k.shape[1]):
            raise ValueError(
                f"Paged SDPA sequence {seq} needs {blocks_needed} blocks but the "
                f"page table holds {int(page_table_k.shape[1])}"
            )
        ids_k = page_table_k[seq, :blocks_needed].to(torch.long)
        ids_v = page_table_v[seq, :blocks_needed].to(torch.long)

        def gather(pool, ids):
            if dequantize_kv is not None and pool.element_size() == 1:
                selected = pool.view(torch.uint8)[ids].view(pool.dtype)
            else:
                selected = pool[ids]
            return selected.permute(1, 0, 2, 3).reshape(
                int(pool.shape[1]), blocks_needed * page_size, int(pool.shape[-1])
            )[:, :kv_len, :]

        k_seq, v_seq = gather(k, ids_k), gather(v, ids_v)
        if dequantize_kv is not None:
            k_seq, v_seq = dequantize_kv(k_seq, v_seq)
        if per_batch:
            q_seq = q[seq : seq + 1, :, :q_len, :]
        else:
            q_seq = q[..., q_start : q_start + q_len, :]
        if q_seq.ndim == 4:
            k_seq = k_seq.unsqueeze(0)
            v_seq = v_seq.unsqueeze(0)
        seq_q_len = int(q_seq.shape[-2])
        seq_mask, seq_causal = _attention_bounds(
            seq_q_len,
            kv_len,
            window,
            bottom_right,
            None,
            is_causal,
            q,
            right_bound=right_bound,
        )
        if sink is not None or dequantize_kv is not None:
            # Sinks run the manual fp32 attention: its operands replace K/V.
            k_t, seq_mask = _score_operands(
                k_seq, seq_mask, seq_causal, seq_q_len, rep_k
            )
            segments.append(
                _PagedSegment(
                    q_start,
                    q_len,
                    k_t,
                    _fp32_at_query_heads(v_seq, rep_v),
                    seq_mask,
                    seq_causal,
                    False,
                    seq if per_batch else None,
                )
            )
            q_start += q_len
            continue

        k_seq, v_seq, enable_gqa = _sdpa_kv_operands(
            k_seq.contiguous(), v_seq.contiguous(), rep_k, rep_v
        )
        k_call, v_call, gqa_call = _kv_for_call(
            decided,
            (seq_q_len, kv_len, seq_mask is None, seq_causal),
            tensors,
            q_seq,
            k_seq,
            v_seq,
            seq_mask,
            0.0,
            seq_causal,
            scale,
            enable_gqa,
            rep_k,
            rep_v,
        )
        segments.append(
            _PagedSegment(
                q_start,
                q_len,
                k_call,
                v_call,
                seq_mask,
                seq_causal,
                gqa_call,
                seq if per_batch else None,
            )
        )
        q_start += q_len
    return segments


def _fp32_at_query_heads(t: torch.Tensor, rep: int) -> torch.Tensor:
    t = t.to(dtype=torch.float32)
    return t.repeat_interleave(rep, dim=-3) if rep > 1 else t


#: Bytes of one float32 score block in the explicit (non-fused) SDPA paths on
#: the host. A block takes every query row that fits, so a small graph runs as
#: one block, and a large one keeps a few score-sized temporaries instead of
#: ``q_len * kv_len`` ones. On an MI210 host, 2 GiB blocks ran a B1 H32 S16384
#: causal backward in 28 s with 5 GiB; 64-row blocks took 113 s with 2 GiB, and
#: one full-size block took 32 s with 162 GiB.
_SCORE_BLOCK_BYTES = 2 << 30


def _block_rows(q_len: int, row_bytes: int) -> int:
    """Query rows per block when one row takes ``row_bytes``."""
    return min(max(q_len, 1), max(1, _SCORE_BLOCK_BYTES // max(row_bytes, 1)))


def _row_blocks(q_len: int, row_bytes: int) -> Sequence[Tuple[int, int]]:
    """``(start, end)`` query row ranges of at most ``_SCORE_BLOCK_BYTES``
    each; one empty range when ``q_len`` is 0."""
    step = _block_rows(q_len, row_bytes)
    return [
        (start, min(start + step, q_len)) for start in range(0, max(q_len, 1), step)
    ]


def _query_blocks(q: torch.Tensor, kv_len: int) -> Sequence[Tuple[int, int]]:
    """``(start, end)`` query row ranges of the score matrix (``_row_blocks``).

    Only host tensors are split. On a GPU the timed PyTorch row and the GPU
    reference keep one block: smaller launches would slow the timed row, and
    a GPU out-of-memory error already falls back to the CPU reference.
    """
    q_len = int(q.shape[-2])
    if q.device.type != "cpu":
        return [(0, q_len)]
    return _row_blocks(q_len, q.shape[:-2].numel() * kv_len * 4)


def _rows(
    tensor: Optional[torch.Tensor], start: int, end: int
) -> Optional[torch.Tensor]:
    """Query rows ``start:end`` of a per-row tensor; a broadcast row stays whole."""
    if tensor is None or tensor.ndim < 2 or tensor.shape[-2] == 1:
        return tensor
    return tensor[..., start:end, :]


def _block_scores(
    q_block: torch.Tensor,
    k_f: torch.Tensor,
    mask_block: Optional[torch.Tensor],
    is_causal: bool,
    start: int,
    scale: float,
    alibi_slopes: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """float32 scores of query rows ``start:start+len`` against every key.

    The causal mask uses absolute query indices, so key ``j`` is visible to
    query ``i`` only when ``j <= i`` (top-left alignment). ``alibi_slopes``,
    when given, adds this block's ALiBi bias only (``_alibi_bias_block``), so
    memory never grows with ``q_len * kv_len``.
    """
    scores = torch.matmul(q_block.to(dtype=torch.float32), k_f.transpose(-2, -1))
    scores *= scale
    if mask_block is not None:
        scores += mask_block.to(dtype=torch.float32)
    if alibi_slopes is not None:
        scores += _alibi_bias_block(
            start,
            start + int(scores.shape[-2]),
            int(scores.shape[-1]),
            alibi_slopes,
            scores.device,
        )
    if is_causal:
        rows = torch.arange(
            start, start + int(scores.shape[-2]), device=scores.device
        ).unsqueeze(-1)
        cols = torch.arange(int(scores.shape[-1]), device=scores.device).unsqueeze(0)
        scores.masked_fill_(cols > rows, float("-inf"))
    return scores


def _score_operands(
    k: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    is_causal: bool,
    q_len: int,
    rep_k: int,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """fp32 K^T at the query head count and the fp32 additive mask.

    For the score matmul of the manual paths (stats under math, sinks). These
    depend only on the inputs, so the benchmark path builds them once. A
    causal mask becomes an additive ``-inf`` band that is added to any
    ``attn_mask`` bias.
    """
    mask = None if attn_mask is None else attn_mask.to(dtype=torch.float32)
    if is_causal:
        band = _diagonal_band_mask(
            q_len,
            int(k.shape[-2]),
            None,
            bottom_right=False,
            device=k.device,
            dtype=torch.float32,
        )
        mask = band if mask is None else band + mask
    return _fp32_at_query_heads(k, rep_k).transpose(-2, -1), mask


def _scores(
    q_float: torch.Tensor,
    k_float_t: torch.Tensor,
    mask: Optional[torch.Tensor],
    scale: float,
) -> torch.Tensor:
    scores = torch.matmul(q_float, k_float_t) * scale
    return scores if mask is None else scores + mask


def _sdpa_stats(
    q_float: torch.Tensor,
    k_float_t: torch.Tensor,
    mask: Optional[torch.Tensor],
    scale: float,
) -> torch.Tensor:
    """Log-sum-exp of the masked, scaled scores (``_score_operands``)."""
    blocks = _query_blocks(q_float, int(k_float_t.shape[-1]))
    if len(blocks) == 1:
        return torch.logsumexp(
            _scores(q_float, k_float_t, mask, scale), -1, keepdim=True
        )
    return torch.cat(
        [
            torch.logsumexp(
                _scores(
                    q_float[..., start:end, :],
                    k_float_t,
                    _rows(mask, start, end),
                    scale,
                ),
                -1,
                keepdim=True,
            )
            for start, end in blocks
        ],
        dim=-2,
    )


def _note_stats_fallback(tensors: Dict[int, torch.Tensor]) -> None:
    """Note on the row that the stats fallback runs inside the timed region.

    Reached when the kernel saved no log-sum-exp. Math saves none, and a math
    user computes it. Under any other selection the fallback adds a score
    matmul and a logsumexp to the timed region, so say so on the row.
    """
    if isinstance(tensors, ReplayTensors):
        tensors.timed_work_note("stats_recomputed")
        if strict_sdpa_selection() is not PyTorchSdpaBackendName.MATH:
            tensors.note(_STATS_FALLBACK_WARNING)


def _sink_attention(
    q_float: torch.Tensor,
    k_float_t: torch.Tensor,
    v_float: torch.Tensor,
    mask: Optional[torch.Tensor],
    sink_logits: torch.Tensor,
    scale: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """fp32 attention with sink logits in the softmax denominator.

    PyTorch's SDPA has no sink input, so this is computed by hand. Returns
    the fp32 output and the log-sum-exp including the sinks (the stats).
    Host tensors run one query block at a time (``_query_blocks``), and the
    probabilities overwrite the block's scores.
    """
    blocks = _query_blocks(q_float, int(k_float_t.shape[-1]))
    if len(blocks) == 1:
        scores = _scores(q_float, k_float_t, mask, scale)
        log_denom = torch.logaddexp(
            torch.logsumexp(scores, dim=-1, keepdim=True), sink_logits
        )
        return torch.matmul(torch.exp(scores - log_denom), v_float), log_denom
    outputs, stats = [], []
    for start, end in blocks:
        scores = _scores(
            q_float[..., start:end, :], k_float_t, _rows(mask, start, end), scale
        )
        log_denom = torch.logaddexp(
            torch.logsumexp(scores, dim=-1, keepdim=True), sink_logits
        )
        outputs.append(torch.matmul(scores.sub_(log_denom).exp_(), v_float))
        stats.append(log_denom)
    return torch.cat(outputs, dim=-2), torch.cat(stats, dim=-2)


def _dropout_attention(
    q_float: torch.Tensor,
    k_float_t: torch.Tensor,
    v_float: torch.Tensor,
    mask_rows: Callable[[int, int], Optional[torch.Tensor]],
    sink_logits: Optional[torch.Tensor],
    scale: float,
    keep: torch.Tensor,
    keep_scale: float,
    blocks: Sequence[Tuple[int, int]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """fp32 attention with dropout: ``O = (P * keep * keep_scale) V``.

    ``P`` is the softmax before dropout, normalised with the sink logits when
    there are sinks (CpuFpReferenceSdpa.hpp, rocm-libraries #14358 and
    #15066). ``keep`` is the dropout mask
    (``[B|1, Hq|1, Sq, Skv]``), not renormalised. ``mask_rows(start, end)``
    gives the additive mask of query rows ``[start, end)``. Returns the fp32
    output and the log-sum-exp before dropout (the stats). A query row that
    sees no key gets ``P = 0`` and stats of -inf, as in CpuFpReferenceSdpa.
    One query block of ``blocks`` at a time; the probabilities overwrite the
    block's scores.
    """
    finite_min = torch.finfo(torch.float32).min
    outputs, stats = [], []
    for start, end in blocks:
        scores = _scores(
            q_float[..., start:end, :], k_float_t, mask_rows(start, end), scale
        )
        log_denom = torch.logsumexp(scores, dim=-1, keepdim=True)
        if sink_logits is not None:
            log_denom = torch.logaddexp(log_denom, sink_logits)
        # A -inf denominator (no visible key) would give -inf - -inf = NaN. A
        # finite one keeps exp(-inf - finite) = 0 for those rows.
        probs = scores.sub_(log_denom.clamp(min=finite_min)).exp_()
        probs.mul_(_rows(keep, start, end)).mul_(keep_scale)
        outputs.append(torch.matmul(probs, v_float))
        stats.append(log_denom)
    if len(outputs) == 1:
        return outputs[0], stats[0]
    return torch.cat(outputs, dim=-2), torch.cat(stats, dim=-2)


def _cast_fp8(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    limit = torch.finfo(dtype).max
    return tensor.clamp_(min=-limit, max=limit).to(dtype)


def _fp8_attention(
    q,
    k_t,
    v,
    mask_rows,
    sink,
    scale,
    probability_dtype,
    scale_s,
    descale_s,
    want_amax_s,
):
    outputs, stats, maxima = [], [], []
    row_bytes = q.shape[:-2].numel() * k_t.shape[-1] * 4
    for start, end in _row_blocks(int(q.shape[-2]), row_bytes):
        scores = _scores(q[..., start:end, :], k_t, mask_rows(start, end), scale)
        max_score = (
            scores.amax(dim=-1, keepdim=True)
            if scores.shape[-1]
            else scores.new_full((*scores.shape[:-1], 1), -torch.inf)
        )
        if sink is not None:
            max_score = torch.maximum(max_score, sink)
        shift = max_score.clamp(min=torch.finfo(scores.dtype).min)
        weights = scores.sub_(shift).exp_()
        normalizer = weights.sum(dim=-1, keepdim=True)
        if sink is not None:
            normalizer.add_((sink - shift).exp_())
        if want_amax_s and weights.numel():
            maxima.append(weights.amax())
        if probability_dtype is not None:
            weights = _cast_fp8(weights.mul_(scale_s), probability_dtype).float()
            weights.mul_(descale_s)
        outputs.append(torch.matmul(weights, v).div_(normalizer.clamp_min(1)))
        stats.append(max_score + normalizer.log())
    o, lse = (
        (outputs[0], stats[0])
        if len(outputs) == 1
        else (torch.cat(outputs, dim=-2), torch.cat(stats, dim=-2))
    )
    return o, lse, maxima


def _batch_attn_mask(
    mask: Optional[torch.Tensor], batch: int, start: int, end: int, kv_len: int
) -> Optional[torch.Tensor]:
    """Batch ``batch``, query rows ``start:end`` and keys ``:kv_len`` of an
    explicit attention mask. Size-1 broadcast dims stay whole."""
    if mask is None:
        return None
    if mask.ndim == 4 and mask.shape[0] > 1:
        mask = mask[batch : batch + 1]
    mask = _rows(mask, start, end)
    if mask.ndim >= 2 and mask.shape[-1] > 1:
        mask = mask[..., :kv_len]
    return mask


def _sdpa_varlen_lengths(
    node: Dict[str, Any],
    tensors_json: Dict[int, Dict[str, Any]],
    tensors: Dict[int, torch.Tensor],
    q: torch.Tensor,
    k: torch.Tensor,
) -> Tuple[List[int], List[int]]:
    """Per-batch ``(q_lengths, kv_lengths)`` of a varlen node, read from the host.

    The tensors the handlers see are logical: batch ``b`` is at index ``b``.
    Offsets are only a length source.
    """
    lengths = sdpa_lengths(
        node, tensors_json, lambda uid: _host_ints(tensors, uid, node)
    )
    if lengths is None:
        raise ValueError("SDPA varlen graph has no sequence length source")
    q_lens, kv_lens = lengths
    batches = int(q.shape[0])
    if len(q_lens) != batches or len(kv_lens) != batches:
        raise ValueError(
            f"SDPA lengths cover {len(q_lens)} q and {len(kv_lens)} kv batches "
            f"for {batches} batches"
        )
    for b, (lq, lkv) in enumerate(zip(q_lens, kv_lens)):
        if not 0 <= lq <= int(q.shape[-2]) or not 0 <= lkv <= int(k.shape[-2]):
            raise ValueError(
                f"SDPA batch {b} lengths (q={lq}, kv={lkv}) exceed the tensor "
                f"sequence dims (q={int(q.shape[-2])}, kv={int(k.shape[-2])})"
            )
    return list(q_lens), list(kv_lens)


def _plan_varlen_sdpa(
    node: Dict[str, Any],
    tensors_json: Dict[int, Dict[str, Any]],
    tensors: Dict[int, torch.Tensor],
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    plan: _SdpaPlan,
    attn_mask: Optional[torch.Tensor],
    scale: float,
    rep_k: int,
    rep_v: int,
    sink: Optional[torch.Tensor],
    want_stats: bool,
    manual: bool = False,
) -> _VarlenSdpa:
    """Slice a non-paged varlen forward into per-batch SDPA calls.

    Each batch runs on its live rows ``start:stop`` and keys ``:lkv`` only,
    with bounds built for those live lengths (bottom-right alignment follows
    them). Rows at or past ``lq`` keep O = 0 and stats = -inf, also with
    sinks. Dead rows below ``lq`` keep O = 0 and stats = -inf, or the sink
    logit with sinks.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("Varlen SDPA expects rank-4 q/k/v tensors [B, H, S, D]")
    q_lens, kv_lens = _sdpa_varlen_lengths(node, tensors_json, tensors, q, k)

    q_op, k_op, v_op, enable_gqa = q, k, v, False
    if sink is None and not manual:
        k_op, v_op, enable_gqa = _sdpa_kv_operands(k, v, rep_k, rep_v)
        if want_stats:
            # Recording autograd makes the fused kernel emit the log-sum-exp.
            q_op, k_op, v_op = (t.detach().requires_grad_() for t in (q, k_op, v_op))

    o = torch.zeros((*q.shape[:-1], int(v.shape[-1])), dtype=q.dtype, device=q.device)
    stats = None
    if want_stats:
        stats = torch.full(
            (*q.shape[:-1], 1), float("-inf"), dtype=torch.float32, device=q.device
        )
        if sink is not None:
            for b, lq in enumerate(q_lens):
                stats[b : b + 1, :, :lq] = sink

    batches: List[_VarlenBatch] = []
    decided: Dict[_CallForm, bool] = {}
    for b, (lq, lkv) in enumerate(zip(q_lens, kv_lens)):
        if lkv == 0:
            continue
        start, stop = live_rows(
            lq,
            lkv,
            plan.is_causal,
            plan.window,
            plan.bottom_right,
            right_bound=plan.right_bound,
        )
        rows = stop - start
        if rows <= 0:
            continue
        if (
            start
            and plan.window is None
            and plan.bottom_right
            and plan.right_bound == 0
        ):
            # The trimmed block is top-left causal: keep the call native.
            band, causal = _attention_bounds(
                rows, lkv, None, True, None, plan.is_causal, q
            )
            mask = band
        else:
            band, causal = _attention_bounds(
                lq,
                lkv,
                plan.window,
                plan.bottom_right,
                None,
                plan.is_causal,
                q,
                right_bound=plan.right_bound,
            )
            mask = None
            if band is not None:
                mask = band[start:stop] if (start or stop < lq) else band
        bias = _batch_attn_mask(attn_mask, b, start, stop, lkv)
        if mask is None and bias is not None:
            mask, causal = _attention_bounds(rows, lkv, None, False, bias, causal, q)
        elif bias is not None:
            mask = bias + mask
        q_rows = slice(start, stop)
        o_rows = o[b : b + 1, :, q_rows]
        stats_rows = None if stats is None else stats[b : b + 1, :, q_rows]
        if sink is not None or manual:
            k_t, mask = _score_operands(
                k[b : b + 1, :, :lkv], mask, causal, rows, rep_k
            )
            batches.append(
                _VarlenBatch(
                    b,
                    rows,
                    q[b : b + 1, :, q_rows].to(dtype=torch.float32),
                    k_t,
                    _fp32_at_query_heads(v[b : b + 1, :, :lkv], rep_v),
                    None,
                    mask,
                    causal,
                    o_rows,
                    stats_rows,
                    False,
                )
            )
            continue
        q_b = q_op[b : b + 1, :, q_rows]
        k_b, v_b, gqa_b = _kv_for_call(
            decided,
            (rows, lkv, mask is None, causal),
            tensors,
            q_b,
            k_op[b : b + 1, :, :lkv],
            v_op[b : b + 1, :, :lkv],
            mask,
            0.0,
            causal,
            scale,
            enable_gqa,
            rep_k,
            rep_v,
        )
        batches.append(
            _VarlenBatch(
                b,
                rows,
                q_b,
                k_b,
                v_b,
                k[b : b + 1, :, :lkv],
                mask,
                causal,
                o_rows,
                stats_rows,
                gqa_b,
            )
        )
    return _VarlenSdpa(batches, scale, rep_k, sink, o, stats)


def _is_computed(graph_json: Dict[str, Any], uid: int) -> bool:
    """Whether some node of the graph writes tensor ``uid``."""
    for node in graph_json.get("nodes", []):
        outputs = node.get("outputs")
        if not isinstance(outputs, dict):
            continue
        for value in outputs.values():
            if value == uid or (isinstance(value, list) and uid in value):
                return True
    return False


def _graph_tensor(
    graph_json: Dict[str, Any], uid: int, key: str
) -> Tuple[Tuple[int, ...], Optional[str]]:
    """``(dims, data_type)`` of tensor ``uid`` from the graph's tensor list."""
    for tensor_json in graph_json.get("tensors", []):
        if tensor_json.get("uid") == uid:
            dims = tuple(int(dim) for dim in tensor_json.get("dims", []))
            return dims, tensor_data_type(tensor_json, graph_json)
    raise ValueError(f"SDPA {key} {uid} is not in the graph's tensor list")


def _attention_dims(
    node: Dict[str, Any], graph_json: Dict[str, Any]
) -> Tuple[int, int, int, int]:
    """``(B, Hq, Sq, Skv)`` of an SDPA node from its Q and K tensors."""
    q, _ = _graph_tensor(
        graph_json, _required_input_uid(node, "q_tensor_uid"), "q_tensor_uid"
    )
    k, _ = _graph_tensor(
        graph_json, _required_input_uid(node, "k_tensor_uid"), "k_tensor_uid"
    )
    if len(q) != 4 or len(k) != 4:
        raise ValueError(
            f"SDPA dropout needs rank-4 Q and K, not {list(q)} and {list(k)}"
        )
    return q[0], q[1], q[2], k[2]


def _check_explicit_dropout(
    node: Dict[str, Any], graph_json: Dict[str, Any], dropout: SdpaDropout
) -> None:
    """Decline the dropout mask and scale tensors that hipDNN declines.

    The mask is FLOAT ``[B|1, Hq|1, Sq, Skv]``, indexed by the query head;
    the scale is one FLOAT element (PlanUtils.hpp, rocm-libraries #14358).
    """
    b, hq, sq, skv = _attention_dims(node, graph_json)
    dims, data_type = _graph_tensor(
        graph_json, dropout.mask_uid, "dropout_mask_tensor_uid"
    )
    if data_type != "float":
        raise ValueError(f"SDPA dropout mask must be FLOAT, not {data_type!r}")
    if (
        len(dims) != 4
        or dims[0] not in (b, 1)
        or dims[1] not in (hq, 1)
        or dims[2:] != (sq, skv)
    ):
        raise ValueError(
            f"SDPA dropout mask dims {list(dims)} are not [B|1, Hq|1, Sq, Skv] "
            f"= [{b}|1, {hq}|1, {sq}, {skv}]"
        )
    dims, data_type = _graph_tensor(
        graph_json, dropout.scale_uid, "dropout_scale_tensor_uid"
    )
    if data_type != "float" or _numel(dims) != 1:
        raise ValueError(
            f"SDPA dropout scale must be one FLOAT element, not {data_type!r} "
            f"with dims {list(dims)}"
        )


def _philox_dump(
    node: Dict[str, Any], graph_json: Dict[str, Any], dropout: SdpaDropout
) -> torch.Tensor:
    """The engine's ``rng_dump`` of a Philox forward, as its float32 mask.

    The graph's ``rng_dump`` is FLOAT ``[B, Hq, Sq, Skv]`` (PlanUtils.hpp,
    rocm-libraries #14358). The
    dump comes from the ``use_philox_dumps`` scope, never from the tensor map:
    a buffer manager puts a zeroed ``rng_dump`` buffer there. Outside a scope
    the graph is declined, so PyTorch rows of Philox graphs stay declined.
    """
    b, hq, sq, skv = _attention_dims(node, graph_json)
    uid = dropout.rng_dump_uid
    dims, data_type = _graph_tensor(graph_json, uid, "rng_dump_tensor_uid")
    if data_type != "float":
        raise ValueError(f"SDPA rng_dump must be FLOAT, not {data_type!r}")
    if dims != (b, hq, sq, skv):
        raise ValueError(
            f"SDPA rng_dump dims {list(dims)} are not [B, Hq, Sq, Skv] "
            f"= [{b}, {hq}, {sq}, {skv}]"
        )
    dump = current_philox_dumps().get(uid)
    if dump is None:
        raise ValueError(
            "SDPA Philox dropout can be validated only against the engine's "
            f"rng_dump (rng_dump_tensor_uid {uid}), and this PyTorch run has none"
        )
    if tuple(dump.shape) != dims:
        # A caller error, not an unsupported graph: fail, do not decline.
        raise RuntimeError(
            f"The rng_dump given for tensor {uid} has shape "
            f"{list(dump.shape)}, not the graph's {list(dims)}"
        )
    return dump.to(dtype=torch.float32)


def _philox_scale(probability: float) -> float:
    """``1 / (1 - p)`` evaluated in float32, as hipDNN evaluates it."""
    one = torch.tensor(1.0, dtype=torch.float32)
    return float(one / (one - torch.tensor(probability, dtype=torch.float32)))


# -----------------------------------------------------------------------------
# Operation Handlers
# -----------------------------------------------------------------------------


@register_handler("SdpaAttributes")
def compile_sdpa(
    node: Dict[str, Any],
    graph_json: Dict[str, Any],
) -> CompiledOp:
    """Plan scaled dot-product attention forward.

    Serves paged (KV-cache) graphs as well as dense ones. PyTorch has no paged
    SDPA API -- ``F.scaled_dot_product_attention`` takes no page table -- so a
    paged graph is gathered through its page table into dense per-sequence K/V
    and then run one sequence at a time. ``--validate pytorch`` walks these very
    handlers with CPU tensors, so there is no reference-side shortcut. On the
    benchmark path (``ReplayTensors``) the gather, K/V head expansion and masks
    are built once during priming, so the timed region holds only the op work.

    A non-paged varlen or ragged graph runs one SDPA call per batch on the
    batch's live rows and keys (``_plan_varlen_sdpa``). A paged Q/O with one
    batch row per sequence, padded or ragged (RFC 0014 limitation 9: ragged
    Q/O over a non-ragged paged K/V cache), runs the same per-sequence loop
    as a packed paged Q, addressed by batch instead of a running offset, and
    its output is scattered by batch into zeros instead of concatenated
    (``_plan_paged_sdpa``). Paged backward and paged stats stay unsupported
    either way.

    The ``stats`` output (log-sum-exp) comes from the fused kernel, as in a
    training forward: Q/K/V go in with ``requires_grad`` and the kernel's saved
    log-sum-exp is read back (``fused_logsumexp``). Only a backend that saves
    none (math) gets a separate score matmul. The kernel reads an ALiBi bias
    rounded to a bf16 or fp16 graph dtype, so the one-shot reference of such
    a graph computes the log-sum-exp from the float32 bias (``_alibi_stats``).

    PyTorch's SDPA has no attention-sink input, so a graph with sinks runs a
    manual fp32 attention (``_sink_attention``); its fp32 operands are built
    once too, and its softmax denominator is the stats output.

    PyTorch's SDPA takes no dropout mask either. A graph with dropout runs a
    manual fp32 attention (``_dropout_attention``) that applies the dropout
    mask and scale to the softmax; the stats are the log-sum-exp before
    dropout. An explicit mask builds its operands once. Philox dropout uses
    the engine's ``rng_dump`` as its mask (``_philox_dump``) with the scale
    ``1 / (1 - p)``, one query block at a time on every device. Dropout
    with paged, ragged or variable-length K/V is not implemented, so it is
    declined.
    """
    _sdpa_unsupported_if_present(node, ("max_tensor_uid", "sum_exp_tensor_uid"))
    q_uid = _required_input_uid(node, "q_tensor_uid")
    k_uid = _required_input_uid(node, "k_tensor_uid")
    v_uid = _required_input_uid(node, "v_tensor_uid")
    o_uid = _required_output_uid(node, "o_tensor_uid")
    operands = sdpa_operands(node)
    stats_uid = operands.stats
    tensors_json = tensors_by_uid(graph_json)
    fp8_inputs = {
        port: uid
        for port in FP8_SDPA_INPUTS
        if (uid := _optional_uid(node, f"{port}_tensor_uid")) is not None
    }
    amax_s_uid, amax_o_uid = (
        _optional_uid(node, f"{port}_tensor_uid") for port in FP8_SDPA_OUTPUTS
    )
    dtypes = {
        uid: tensor_data_type(tensors_json[uid], graph_json)
        for uid in (q_uid, k_uid, v_uid, o_uid)
        if uid in tensors_json
    }
    fp8 = (
        bool(fp8_inputs)
        or amax_s_uid is not None
        or amax_o_uid is not None
        or bool(set(dtypes.values()) & FP8_SDPA_DTYPES)
    )
    fp8_scaling = (
        bool({"scale_s", "descale_s", "scale_o"} & fp8_inputs.keys())
        or amax_s_uid is not None
        or amax_o_uid is not None
    )
    plan = _plan_sdpa_common(node, allow_paged=True, fp8_scaling=fp8_scaling)
    is_causal = plan.is_causal
    if fp8:
        output_name = dtypes.get(o_uid) or dtypes[q_uid]
        output_dtype = get_dtype(output_name).torch_dtype()
        probability_dtype = None
        if "scale_s" in fp8_inputs or "descale_s" in fp8_inputs:
            if dtypes.get(q_uid) not in FP8_SDPA_DTYPES:
                raise UnsupportedGraphError(
                    "FP8 SDPA probability scaling needs an FP8 query"
                )
            probability_dtype = get_dtype(dtypes[q_uid]).torch_dtype()

    is_paged = operands.is_paged
    is_varlen = not is_paged and has_varlen_source(node, tensors_json)
    if plan.dropout_form is not None and (is_paged or is_varlen):
        layout = [
            key
            for key, uid in (
                ("page_table_k_tensor_uid", operands.page_table_k_tensor_uid),
                ("page_table_v_tensor_uid", operands.page_table_v_tensor_uid),
                ("seq_len_q_tensor_uid", operands.seq_len_q_tensor_uid),
                ("seq_len_kv_tensor_uid", operands.seq_len_kv_tensor_uid),
                ("cu_seq_len_q_tensor_uid", operands.cu_seq_len_q_tensor_uid),
                ("cu_seq_len_kv_tensor_uid", operands.cu_seq_len_kv_tensor_uid),
            )
            if uid is not None
        ]
        if not layout:
            layout = ["a ragged Q/K/V offset table"]
        raise ValueError(
            "SDPA: the PyTorch reference does not implement dropout with "
            f"paged, ragged or variable-length K/V ({', '.join(layout)})"
        )
    if is_paged and plan.alibi:
        raise UnsupportedGraphError("SDPA ALiBi is not supported with paged attention")
    if is_paged:
        if (
            operands.page_table_k_tensor_uid is None
            or operands.page_table_v_tensor_uid is None
        ):
            raise ValueError("Paged SDPA needs both K and V page tables")
        if operands.seq_len_kv_tensor_uid is None:
            raise ValueError("Paged SDPA needs seq_len_kv to bound each sequence")
        if stats_uid is not None and not fp8:
            raise ValueError("Paged SDPA stats output is not supported")
        if any(
            ragged_fields(tensors_json.get(uid, {}))[0] is not None
            for uid in operands.kv_side
        ):
            raise ValueError("Paged SDPA K/V cache must stay non-ragged")
    if is_varlen:
        if (reason := sdpa_varlen_alibi_skip_reason(node, tensors_json)) is not None:
            raise UnsupportedGraphError(reason)
    if plan.dropout_form == _EXPLICIT_DROPOUT:
        _check_explicit_dropout(node, graph_json, plan.dropout)
    philox_dump = None
    if plan.dropout_form == _PHILOX_DROPOUT:
        philox_dump = _philox_dump(node, graph_json, plan.dropout)
        philox_scale = _philox_scale(plan.dropout.probability)

    # Setup is cached on the assumption that its inputs repeat unchanged every
    # replay. A tensor written by an earlier node breaks that assumption,
    # whether or not the graph marks it virtual.
    computed_inputs = [
        uid
        for uid in (
            q_uid,
            k_uid,
            v_uid,
            plan.mask_uid,
            plan.scale_uid,
            plan.sink_uid,
            plan.dropout.mask_uid,
            plan.dropout.scale_uid,
            operands.page_table_k_tensor_uid,
            operands.page_table_v_tensor_uid,
            operands.seq_len_q_tensor_uid,
            operands.seq_len_kv_tensor_uid,
            operands.cu_seq_len_q_tensor_uid,
            operands.cu_seq_len_kv_tensor_uid,
            *fp8_inputs.values(),
        )
        if uid is not None and _is_computed(graph_json, uid)
    ]

    def setup(
        tensors: Dict[int, torch.Tensor], part: str, build: Callable[[], Any]
    ) -> Any:
        if computed_inputs and isinstance(tensors, ReplayTensors):
            raise UnsupportedGraphError(
                f"SDPA inputs {computed_inputs} are computed inside the graph, so "
                "the PyTorch baseline cannot build their setup outside the timed "
                "region"
            )
        return _replay_constant(tensors, ("sdpa", o_uid, part), build)

    def resolve(tensors, q, k, v):
        attn_mask, scale, rep_k, rep_v = _sdpa_resolve(
            node,
            tensors,
            q,
            k,
            v,
            plan.mask_uid,
            plan.scale_uid,
            plan.attn_scale_value,
        )
        if (
            isinstance(tensors, ReplayTensors)
            and (
                plan.sink_uid is not None
                or fp8
                or philox_dump is not None
                or plan.dropout_form == _EXPLICIT_DROPOUT
            )
            and not reference_sdpa_call()
        ):
            tensors.note(MANUAL_FORWARD_NOTE)
        sink = None
        if plan.sink_uid is not None:
            sink = _sink_logits(_tensor(tensors, plan.sink_uid, node), q)
        return attn_mask, scale, rep_k, rep_v, sink

    def bounds(q, k, attn_mask, alibi_dtype):
        """``(attn_mask, is_causal)`` of the call; an ALiBi mask in ``alibi_dtype``."""
        if plan.alibi:
            slopes = _alibi_slopes(int(q.shape[-3]), q.device, torch.float64)
            return (
                _alibi_mask(
                    int(q.shape[-2]),
                    int(k.shape[-2]),
                    slopes,
                    attn_mask,
                    plan.window,
                    alibi_dtype,
                ),
                False,
            )
        return _attention_bounds(
            int(q.shape[-2]),
            int(k.shape[-2]),
            plan.window,
            plan.bottom_right,
            attn_mask,
            is_causal,
            q,
            right_bound=plan.right_bound,
        )

    def block_bounds(
        q: torch.Tensor, k: torch.Tensor, attn_mask: Optional[torch.Tensor]
    ) -> Callable[[int, int], Optional[torch.Tensor]]:
        """The float32 additive mask of query rows ``[start, end)``, built for
        one block at a time, so no full-size mask exists."""
        q_len, kv_len = int(q.shape[-2]), int(k.shape[-2])
        if plan.alibi:
            slopes = _alibi_slopes(int(q.shape[-3]), q.device, torch.float64)
            return lambda start, end: _alibi_mask_rows(
                start, end, q_len, kv_len, slopes, attn_mask, plan.window
            )
        banded = is_causal or plan.window is not None or plan.right_bound is not None

        def rows(start: int, end: int) -> Optional[torch.Tensor]:
            mask = _rows(attn_mask, start, end)
            if mask is not None:
                mask = mask.to(dtype=torch.float32)
            if not banded:
                return mask
            band = _diagonal_band_mask(
                q_len,
                kv_len,
                plan.window,
                bottom_right=plan.bottom_right,
                right_bound=plan.right_bound,
                device=q.device,
                dtype=torch.float32,
                rows=(start, end),
            )
            return band if mask is None else mask + band

        return rows

    def rounds_alibi(d: _DenseSdpa) -> bool:
        """Whether the call mask holds the ALiBi bias rounded below float32."""
        return plan.alibi and torch.finfo(d.attn_mask.dtype).bits < 32

    def prepare_manual(
        tensors: Dict[int, torch.Tensor],
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> _ManualSdpa:
        attn_mask, scale, rep_k, rep_v, sink = resolve(tensors, q, k, v)
        attn_mask, causal = bounds(q, k, attn_mask, torch.float32)
        k_t, mask = _score_operands(k, attn_mask, causal, int(q.shape[-2]), rep_k)
        return _ManualSdpa(
            scale,
            q.to(dtype=torch.float32),
            k_t,
            _fp32_at_query_heads(v, rep_v),
            mask,
            sink,
        )

    def prepare_explicit_dropout(
        tensors: Dict[int, torch.Tensor],
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> _ExplicitDropoutSdpa:
        mask = _tensor(tensors, plan.dropout.mask_uid, node)
        return _ExplicitDropoutSdpa(
            prepare_manual(tensors, q, k, v),
            mask.to(dtype=torch.float32),
            _scalar_value(tensors, plan.dropout.scale_uid, node),
        )

    def prepare_dense(
        tensors: Dict[int, torch.Tensor],
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> _DenseSdpa:
        attn_mask, scale, rep_k, rep_v, _ = resolve(tensors, q, k, v)
        # The kernel reads the ALiBi bias in the graph dtype. It is rounded
        # here, once, and never in a timed iteration.
        attn_mask, causal = bounds(q, k, attn_mask, q.dtype)
        k_op, v_op, enable_gqa = _sdpa_kv_operands(k, v, rep_k, rep_v)
        q_op = q
        if stats_uid is not None:
            # A forward that autograd records makes the fused kernel emit the
            # log-sum-exp, the way a training step gets it.
            q_op, k_op, v_op = (t.detach().requires_grad_() for t in (q_op, k_op, v_op))
        _require_fused_default_sdpa(
            tensors,
            q_op,
            k_op,
            v_op,
            attn_mask,
            causal,
            scale,
            enable_gqa,
        )
        return _DenseSdpa(attn_mask, causal, scale, rep_k, q_op, k_op, v_op, enable_gqa)

    def prepare_paged(
        tensors: Dict[int, torch.Tensor],
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        dequantize_kv: Optional[Callable] = None,
    ) -> _PagedSdpa:
        attn_mask, scale, rep_k, rep_v, sink = resolve(tensors, q, k, v)
        segments = _plan_paged_sdpa(
            node,
            tensors,
            q,
            k,
            v,
            operands.page_table_k_tensor_uid,
            operands.page_table_v_tensor_uid,
            tensors_json,
            attn_mask,
            is_causal,
            scale,
            rep_k,
            rep_v,
            plan.window,
            plan.bottom_right,
            plan.right_bound,
            sink,
            dequantize_kv,
        )
        q_float = None if sink is None else q.to(dtype=torch.float32)
        per_batch = any(s.batch is not None for s in segments)
        return _PagedSdpa(segments, scale, q_float, sink, per_batch)

    def prepare_varlen(
        tensors: Dict[int, torch.Tensor],
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        manual: bool = False,
    ) -> _VarlenSdpa:
        attn_mask, scale, rep_k, rep_v, sink = resolve(tensors, q, k, v)
        return _plan_varlen_sdpa(
            node,
            tensors_json,
            tensors,
            q,
            k,
            v,
            plan,
            attn_mask,
            scale,
            rep_k,
            rep_v,
            sink,
            stats_uid is not None,
            manual,
        )

    def varlen_stats_operands(
        tensors: Dict[int, torch.Tensor], s: _VarlenSdpa, batch: _VarlenBatch
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        _note_stats_fallback(tensors)
        return (
            batch.q.detach().to(dtype=torch.float32),
            *_score_operands(
                batch.k_raw.detach(), batch.mask, batch.is_causal, batch.rows, s.rep_k
            ),
        )

    def run_varlen(
        tensors: Dict[int, torch.Tensor],
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> None:
        s = setup(tensors, "varlen", lambda: prepare_varlen(tensors, q, k, v))
        if isinstance(tensors, ReplayTensors):
            tensors.timed_work_note("varlen_per_batch_copy")
        for batch in s.batches:
            if s.sink is not None:
                o, stats = _sink_attention(
                    batch.q, batch.k, batch.v, batch.mask, s.sink, s.scale
                )
            else:
                with torch.enable_grad():
                    o = execute_selected_sdpa(
                        batch.q,
                        batch.k,
                        batch.v,
                        attn_mask=batch.mask,
                        dropout_p=0.0,
                        is_causal=batch.is_causal,
                        scale=s.scale,
                        enable_gqa=batch.enable_gqa,
                    )
                stats = None
                if stats_uid is not None:
                    if isinstance(tensors, ReplayTensors) or q.device.type != "cpu":
                        stats = fused_logsumexp(o, batch.rows)
                    if stats is None:
                        stats = _sdpa_stats(
                            *setup(
                                tensors,
                                ("varlen_stats", batch.index),
                                lambda: varlen_stats_operands(tensors, s, batch),
                            ),
                            s.scale,
                        )
            with torch.no_grad():
                batch.o_rows.copy_(o)
                if stats_uid is not None:
                    batch.stats_rows.copy_(stats)
        _store_tensor(tensors, o_uid, s.o)
        if stats_uid is not None:
            _store_tensor(tensors, stats_uid, s.stats)

    def stats_operands(
        tensors: Dict[int, torch.Tensor],
        q: torch.Tensor,
        k: torch.Tensor,
        d: _DenseSdpa,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        _note_stats_fallback(tensors)
        attn_mask = d.attn_mask
        if rounds_alibi(d):
            attn_mask = bounds(q, k, mask_input(tensors), torch.float32)[0]
        return (
            q.to(dtype=torch.float32),
            *_score_operands(k, attn_mask, d.is_causal, int(q.shape[-2]), d.rep_k),
        )

    def mask_input(tensors: Dict[int, torch.Tensor]) -> Optional[torch.Tensor]:
        if plan.mask_uid is None:
            return None
        return _tensor(tensors, plan.mask_uid, node)

    def store_manual(
        tensors: Dict[int, torch.Tensor],
        q: torch.Tensor,
        o: torch.Tensor,
        stats: torch.Tensor,
    ) -> None:
        """Store the fp32 output of a manual attention and its stats."""
        _store_tensor(tensors, o_uid, o.to(dtype=q.dtype))
        if stats_uid is not None:
            _store_tensor(tensors, stats_uid, stats)

    def prepare_fp8(tensors, q, k, v):
        scales = {}
        for port in ("scale_s", "descale_s", "scale_o"):
            if port in fp8_inputs:
                factor = _tensor(tensors, fp8_inputs[port], node)
                if factor.numel() != 1:
                    raise UnsupportedGraphError(f"FP8 SDPA {port} must be scalar")
                scales[port] = float(factor.item())

        def descale(t, port, kv_heads=None):
            data = t.float()
            if port not in fp8_inputs:
                return data
            factor = _tensor(tensors, fp8_inputs[port], node).float()
            if factor.numel() == 1:
                factor = factor.reshape(())
            else:
                if is_paged and port != "descale_q":
                    raise UnsupportedGraphError(f"Paged FP8 SDPA {port} must be scalar")
                heads = t.shape[-3] if kv_heads is None else kv_heads
                if t.ndim != 4 or factor.shape != (t.shape[0], heads, 1, 1):
                    raise UnsupportedGraphError(
                        f"FP8 SDPA {port} needs a scalar or [B, Hkv, 1, 1]"
                    )
                repeat = _sdpa_head_repeat(t.shape[1], heads, port)
                if repeat != 1:
                    factor = factor.repeat_interleave(repeat, dim=1)
            return data * factor if data is t else data.mul_(factor)

        q = descale(q, "descale_q", k.shape[-3])
        if is_paged:
            attention = prepare_paged(
                tensors,
                q,
                k,
                v,
                lambda k_seq, v_seq: (
                    descale(k_seq, "descale_k"),
                    descale(v_seq, "descale_v"),
                ),
            )
        else:
            k, v = descale(k, "descale_k"), descale(v, "descale_v")
            if is_varlen:
                attention = prepare_varlen(tensors, q, k, v, manual=True)
            else:
                mask, scale, rep_k, rep_v, sink = resolve(tensors, q, k, v)
                attention = (
                    _fp32_at_query_heads(k, rep_k).transpose(-2, -1),
                    _fp32_at_query_heads(v, rep_v),
                    block_bounds(q, k, mask),
                    sink,
                    scale,
                )
        keep, keep_scale = None, 1.0
        if plan.dropout_form == _EXPLICIT_DROPOUT:
            keep = _tensor(tensors, plan.dropout.mask_uid, node).float()
            keep_scale = _scalar_value(tensors, plan.dropout.scale_uid, node)
        return q, attention, scales, keep, keep_scale

    def run_fp8(tensors, q, k, v):
        q, attention, scales, keep, keep_scale = setup(
            tensors, "fp8", lambda: prepare_fp8(tensors, q, k, v)
        )
        if philox_dump is not None:
            keep, keep_scale = philox_dump.to(device=q.device), philox_scale
        maxima = []

        def attend(q_rows, k_t, vals, mask_rows, sink, scale):
            if keep is not None:
                row_bytes = q_rows.shape[:-2].numel() * k_t.shape[-1] * 4
                return _dropout_attention(
                    q_rows,
                    k_t,
                    vals,
                    mask_rows,
                    sink,
                    scale,
                    keep,
                    keep_scale,
                    _row_blocks(int(q_rows.shape[-2]), row_bytes),
                )
            out, stats, amax = _fp8_attention(
                q_rows,
                k_t,
                vals,
                mask_rows,
                sink,
                scale,
                probability_dtype,
                scales.get("scale_s", 1.0),
                scales.get("descale_s", 1.0),
                amax_s_uid is not None,
            )
            maxima.extend(amax)
            return out, stats

        if is_varlen:
            o, stats = attention.o, attention.stats
            for batch in attention.batches:
                out, lse = attend(
                    batch.q,
                    batch.k,
                    batch.v,
                    lambda i, j: _rows(batch.mask, i, j),
                    attention.sink,
                    attention.scale,
                )
                batch.o_rows.copy_(out)
                if batch.stats_rows is not None:
                    batch.stats_rows.copy_(lse)
        elif is_paged:
            o = q.new_zeros((*q.shape[:-1], v.shape[-1]))
            stats = (
                q.new_full((*q.shape[:-1], 1), float("-inf"))
                if stats_uid is not None
                else None
            )
            for segment in attention.segments:
                start = segment.q_start if segment.batch is None else 0
                end = start + segment.q_len
                rows = (..., slice(start, end), slice(None))
                if segment.batch is not None:
                    rows = (slice(segment.batch, segment.batch + 1), *rows)
                out, lse = attend(
                    q[rows],
                    segment.k,
                    segment.v,
                    lambda i, j: _rows(segment.mask, i, j),
                    attention.sink,
                    attention.scale,
                )
                o[rows] = out
                if stats is not None:
                    stats[rows] = lse
        else:
            o, stats = attend(q, *attention)
        if amax_s_uid is not None:
            amax_s = torch.stack(maxima).amax() if maxima else q.new_zeros(())
            _store_tensor(
                tensors, amax_s_uid, amax_s.reshape(tensors_json[amax_s_uid]["dims"])
            )
        if amax_o_uid is not None:
            _store_tensor(
                tensors,
                amax_o_uid,
                o.abs().amax().reshape(tensors_json[amax_o_uid]["dims"]),
            )
        if "scale_o" in scales:
            o = o * scales["scale_o"]
        o = (
            _cast_fp8(o, output_dtype)
            if output_name in FP8_SDPA_DTYPES
            else o.to(output_dtype)
        )
        _store_tensor(tensors, o_uid, o)
        if stats_uid is not None:
            _store_tensor(tensors, stats_uid, stats)

    # Everything derived from the constant inputs is built once per replay
    # map, during priming. Timed iterations run only the SDPA call(s) and, for
    # paged graphs, the per-sequence loop and re-pack.
    def run(tensors: Dict[int, torch.Tensor]) -> None:
        q = _tensor(tensors, q_uid, node)
        k = _tensor(tensors, k_uid, node)
        v = _tensor(tensors, v_uid, node)
        if fp8:
            run_fp8(tensors, q, k, v)
            return
        if is_varlen:
            run_varlen(tensors, q, k, v)
            return

        if is_paged:
            paged = setup(tensors, "paged", lambda: prepare_paged(tensors, q, k, v))
            if isinstance(tensors, ReplayTensors):
                tensors.timed_work_note("paged_output_assembly")

            def q_slice(t: torch.Tensor, s: _PagedSegment) -> torch.Tensor:
                if s.batch is not None:
                    return t[s.batch : s.batch + 1, :, : s.q_len, :]
                return t[..., s.q_start : s.q_start + s.q_len, :]

            if paged.sink is not None:
                outputs = [
                    _sink_attention(
                        q_slice(paged.q_float, s),
                        s.k,
                        s.v,
                        s.mask,
                        paged.sink,
                        paged.scale,
                    )[0]
                    for s in paged.segments
                ]
            else:
                outputs = [
                    execute_selected_sdpa(
                        q_slice(q, s),
                        s.k,
                        s.v,
                        attn_mask=s.mask,
                        dropout_p=0.0,
                        is_causal=s.is_causal,
                        scale=paged.scale,
                        enable_gqa=s.enable_gqa,
                    )
                    for s in paged.segments
                ]
            if paged.per_batch:
                # A per-batch Q/O, padded or ragged: scatter each sequence's
                # output into its batch row and leave the rows past its
                # q_len at 0, as hipDNN defines them.
                o = torch.zeros(
                    (*q.shape[:-1], int(v.shape[-1])), dtype=q.dtype, device=q.device
                )
                for s, out in zip(paged.segments, outputs):
                    o[s.batch : s.batch + 1, :, : s.q_len, :] = out.to(dtype=o.dtype)
            else:
                # Re-packed along the query axis in the order the sequences
                # were laid out.
                o = torch.cat(outputs, dim=-2)
                if paged.sink is not None:
                    o = o.to(dtype=q.dtype)
            _store_tensor(tensors, o_uid, o)
            return

        if philox_dump is not None:
            attn_mask, scale, rep_k, rep_v, sink = resolve(tensors, q, k, v)
            q_len, kv_len = int(q.shape[-2]), int(k.shape[-2])
            o, stats = _dropout_attention(
                q.to(dtype=torch.float32),
                _fp32_at_query_heads(k, rep_k).transpose(-2, -1),
                _fp32_at_query_heads(v, rep_v),
                block_bounds(q, k, attn_mask),
                sink,
                scale,
                philox_dump.to(device=q.device),
                philox_scale,
                _row_blocks(q_len, q.shape[:-2].numel() * kv_len * 4),
            )
            store_manual(tensors, q, o, stats)
            return

        if plan.dropout_form == _EXPLICIT_DROPOUT:
            e = setup(
                tensors,
                "dropout",
                lambda: prepare_explicit_dropout(tensors, q, k, v),
            )
            a = e.attention
            o, stats = _dropout_attention(
                a.q_float,
                a.k_t,
                a.v_float,
                lambda start, end: _rows(a.mask, start, end),
                a.sink,
                a.scale,
                e.keep,
                e.keep_scale,
                _query_blocks(a.q_float, int(a.k_t.shape[-1])),
            )
            store_manual(tensors, q, o, stats)
            return

        if plan.sink_uid is not None:
            s = setup(tensors, "sink", lambda: prepare_manual(tensors, q, k, v))
            o, stats = _sink_attention(
                s.q_float, s.k_t, s.v_float, s.mask, s.sink, s.scale
            )
            store_manual(tensors, q, o, stats)
            return

        d = setup(tensors, "dense", lambda: prepare_dense(tensors, q, k, v))
        with torch.enable_grad():
            o = execute_selected_sdpa(
                d.q,
                d.k,
                d.v,
                attn_mask=d.attn_mask,
                dropout_p=0.0,
                is_causal=d.is_causal,
                scale=d.scale,
                enable_gqa=d.enable_gqa,
            )
        if stats_uid is None:
            _store_tensor(tensors, o_uid, o)
            return

        _store_tensor(tensors, o_uid, o.detach())
        if rounds_alibi(d) and not isinstance(tensors, ReplayTensors):
            # The one-shot reference. The kernel's log-sum-exp saw the bias
            # rounded to the graph dtype, so take it from the float32 bias.
            # A timed row keeps the kernel's own, as a training step would.
            _store_tensor(
                tensors,
                stats_uid,
                _alibi_stats(q, k, d.rep_k, d.scale, mask_input(tensors), plan.window),
            )
            return
        stats = (
            fused_logsumexp(o, int(q.shape[-2]))
            if isinstance(tensors, ReplayTensors) or q.device.type != "cpu"
            else None
        )
        if stats is None:
            stats = _sdpa_stats(
                *setup(tensors, "stats", lambda: stats_operands(tensors, q, k, d)),
                d.scale,
            )
        elif d.attn_mask is not None and not isinstance(tensors, ReplayTensors):
            empty = torch.isneginf(d.attn_mask).all(dim=-1, keepdim=True)
            stats = stats.masked_fill(empty, float("-inf"))
        _store_tensor(tensors, stats_uid, stats)

    return run


def _decline_backward_philox(dropout: SdpaDropout) -> None:
    """Decline Philox dropout in the backward, as hipDNN does (PlanUtils.hpp,
    rocm-libraries #14358): the backward graph API has no rng_dump output,
    so the reference cannot replay the Philox mask. FlyDSL's backward
    engines (rocm-libraries #15643) serve Philox backward dropout, but no
    reference can validate them.

    Probability 0 is not declined here. With no explicit mask, scale or
    scale_inv it is no dropout (PlanUtils.hpp's backward
    ``isSdpaZeroProbabilityDropout`` overload): seed and offset are not
    read, whether named or absent. Every other combination with a seed or
    offset is declined by the forward rules of ``_plan_sdpa_common`` or by
    ``_check_backward_dropout``.

    Runs before the forward dropout rules of ``_plan_sdpa_common``, whose
    messages name an ``rng_dump`` output that a backward node cannot have.
    """
    p = dropout.probability
    if p is not None and p != 0.0:
        raise ValueError(
            f"SDPA Philox backward dropout (dropout_probability={p}) is not "
            "supported: the hipDNN backward graph API has no rng_dump "
            "output, so the reference cannot replay the Philox mask. "
            "FlyDSL's backward engines (rocm-libraries #15643) serve Philox "
            "backward dropout, but no reference can validate them (see "
            "rocm-libraries #14358)"
        )


def _check_backward_dropout(
    node: Dict[str, Any], graph_json: Dict[str, Any], plan: _SdpaPlan
) -> None:
    """Decline the backward explicit-mask dropout that hipDNN declines.

    The backward takes an explicit mask with its scale and an optional
    one-FLOAT-element ``dropout_scale_inv`` (PlanUtils.hpp, rocm-libraries
    #14358).
    """
    dropout = plan.dropout
    if dropout.scale_inv_uid is not None:
        if plan.dropout_form != _EXPLICIT_DROPOUT:
            raise ValueError(
                "SDPA dropout_scale_inv_tensor_uid needs dropout_mask_tensor_uid"
            )
        dims, data_type = _graph_tensor(
            graph_json, dropout.scale_inv_uid, "dropout_scale_inv_tensor_uid"
        )
        if data_type != "float" or _numel(dims) != 1:
            raise ValueError(
                "SDPA dropout_scale_inv must be one FLOAT element, not "
                f"{data_type!r} with dims {list(dims)}"
            )
    if plan.dropout_form == _EXPLICIT_DROPOUT:
        _check_explicit_dropout(node, graph_json, dropout)


class _FusedBackward(NamedTuple):
    """A fused SDPA backward kernel call, built once from a forward probe.

    ``call()`` returns ``(dq, dk, dv)``, and the score-shaped bias gradient
    after them when it was bound with ``dbias``; dK and dV have ``rep_k`` and
    ``rep_v`` times the graph's K/V head count. The other arguments (Q, K/V
    as the kernel takes them, the graph's O and stats in the layouts of the
    forward's saved output and log-sum-exp, and the forward's saved scalars)
    are bound in ``call``.
    """

    call: Callable[[], Tuple[torch.Tensor, ...]]
    rep_k: int
    rep_v: int


def _saved(grad_fn: Any, *names: str) -> Any:
    """The first saved forward value of ``grad_fn`` among ``names``."""
    for name in names:
        if hasattr(grad_fn, name):
            return getattr(grad_fn, name)
    raise AttributeError(f"{grad_fn.name()} saved none of {names}")


def _prepare_fused_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    do: torch.Tensor,
    stats: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    is_causal: bool,
    scale: float,
    rep_k: int,
    rep_v: int,
    dbias: bool,
) -> Optional[_FusedBackward]:
    """Bind the fused backward kernel the selected forward dispatches to.

    A training step's forward chooses the kernel, and its backward replays the
    same kernel with the saved output and log-sum-exp. This runs that forward
    once (untimed) with the graph's Q, K and V, reads which fused kernel ran
    and its saved scalars from the autograd node, and binds the matching ATen
    backward. The timed call then passes the graph's own O and stats, as the
    hipDNN kernel reads them.

    GQA/MQA first probes PyTorch's ``enable_gqa`` path on the real-size K/V
    (``_sdpa_kv_operands``), as a training step does. On ROCm its Flash
    backward writes dK and dV at the K/V head count, so the timed call has no
    head-group sum. When that probe does not land on Flash (for example, a
    mask under default dispatch sends ``enable_gqa`` to math), K and V are
    expanded to the query head count here, untimed, and the timed call sums
    dK and dV back over each head group.

    The graph's O is copied once into the memory layout of the forward's
    output. The memory-efficient backward needs that layout ([B, S, H, D] in
    memory): with a [B, H, S, D] O, AOTriton on gfx90a returns wrong dK and dV
    (ALMIOPEN-3256), and CUDA can read out of bounds (pytorch/pytorch#138772).

    With ``dbias``, the call also returns the bias gradient, shaped like the
    scores ``[B, Hq, Sq, Skv]``. Only memory-efficient attention computes
    it; Flash takes no bias, so a graph with a bias never dispatches to it.

    Returns ``None`` when default dispatch chose neither Flash nor
    memory-efficient attention.
    """
    k_op, v_op, enable_gqa = _sdpa_kv_operands(k, v, rep_k, rep_v)
    out = _backward_probe(q, k_op, v_op, attn_mask, is_causal, scale, enable_gqa)
    grad_fn = _sdpa_grad_fn(out)
    name = grad_fn.name() if grad_fn is not None else ""
    if enable_gqa and "FlashAttentionBackward" not in name:
        k_op = k.repeat_interleave(rep_k, dim=-3)
        v_op = v.repeat_interleave(rep_v, dim=-3)
        enable_gqa = False
        out = _backward_probe(q, k_op, v_op, attn_mask, is_causal, scale, False)
        grad_fn = _sdpa_grad_fn(out)
        name = grad_fn.name() if grad_fn is not None else ""
    if enable_gqa:
        rep_k = rep_v = 1
    if "FlashAttentionBackward" in name:
        aten = torch.ops.aten._scaled_dot_product_flash_attention_backward
        lse_saved = _saved(grad_fn, "_saved_logsumexp")
        args = (
            _saved(grad_fn, "_saved_cum_seq_q"),
            _saved(grad_fn, "_saved_cum_seq_k"),
            _saved(grad_fn, "_saved_max_q"),
            _saved(grad_fn, "_saved_max_k"),
            0.0,
            _saved(grad_fn, "_saved_is_causal"),
            _saved(grad_fn, "_saved_rng_state", "_saved_philox_seed"),
            _saved(grad_fn, "_saved_unused", "_saved_philox_offset"),
        )

        q_saved = _saved(grad_fn, "_saved_query")
        d_qk, d_v = q.shape[-1], v_op.shape[-1]
        out = _saved(grad_fn, "_saved_output").detach()
        pad_qk = q_saved.shape[-1] - d_qk
        pad_v = out.shape[-1] - d_v
        pad_do = out.shape[-1] - o.shape[-1]
        if pad_do:
            do = torch.nn.functional.pad(do, (0, pad_do))
        if pad_qk or pad_v or pad_do:
            q_saved = q_saved.detach()
            k_saved = _saved(grad_fn, "_saved_key").detach()
            v_saved = _saved(grad_fn, "_saved_value").detach()

            def kernel(do, o, lse):
                dq, dk, dv = aten(
                    do, q_saved, k_saved, v_saved, o, lse, *args, scale=scale
                )
                if pad_qk:
                    dq, dk = dq[..., :d_qk], dk[..., :d_qk]
                if pad_v:
                    dv = dv[..., :d_v]
                return dq, dk, dv

        else:

            def kernel(do, o, lse):
                return aten(do, q, k_op, v_op, o, lse, *args, scale=scale)

    elif "EfficientAttentionBackward" in name:
        aten = torch.ops.aten._scaled_dot_product_efficient_attention_backward
        lse_saved = _saved(grad_fn, "_saved_log_sumexp", "_saved_logsumexp")
        bias = _saved(grad_fn, "_saved_attn_bias")
        seed = _saved(grad_fn, "_saved_philox_seed")
        offset = _saved(grad_fn, "_saved_philox_offset")
        causal = _saved(grad_fn, "_saved_is_causal")

        def kernel(do, o, lse):
            return aten(
                do,
                q,
                k_op,
                v_op,
                bias,
                o,
                lse,
                seed,
                offset,
                0.0,
                [True, True, True, dbias],
                causal,
                scale=scale,
            )[: 4 if dbias else 3]

    elif strict_sdpa_selection() is None:
        return None
    else:
        raise UnsupportedGraphError(
            f"PyTorch SDPA backward: the selected forward ran {name or 'no fused kernel'}, "
            "whose backward this tool does not bind"
        )

    # The kernel's log-sum-exp layout ([B, H, Sq], padded on some backends),
    # filled once with the graph's stats, and the forward's output layout,
    # filled once with the graph's O: both are constant inputs.
    lse = torch.zeros_like(lse_saved)
    lse[..., : int(stats.shape[-2])] = stats[..., 0]
    o_kernel = torch.empty_like(out)
    d_o = o.shape[-1]
    if o_kernel.shape[-1] != d_o:
        o_kernel[..., :d_o].copy_(o)
        o_kernel[..., d_o:].zero_()
    else:
        o_kernel.copy_(o)
    del out, grad_fn

    def call() -> Tuple[torch.Tensor, ...]:
        with native_sdpa_call():
            return kernel(do, o_kernel, lse)

    return _FusedBackward(call, rep_k, rep_v)


def _backward_probe(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    is_causal: bool,
    scale: float,
    enable_gqa: bool,
) -> torch.Tensor:
    """One untimed training forward; its ``grad_fn`` names the fused kernel."""
    probe = [t.detach().requires_grad_() for t in (q, k, v)]
    with torch.enable_grad():
        return execute_selected_sdpa(
            *probe,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )


def _sum_head_groups(grad: torch.Tensor, rep: int) -> torch.Tensor:
    """Sum a gradient at the query head count over each group of ``rep`` heads."""
    if rep == 1:
        return grad
    batch, heads, length, dim = grad.shape
    return grad.reshape(batch, heads // rep, rep, length, dim).sum(dim=2)


def _add_dbias_rows(
    dbias: torch.Tensor, d_scores: torch.Tensor, start: int, end: int
) -> None:
    """Add the bias gradient of query rows ``start:end`` to ``dbias``.

    ``d_scores`` is the unscaled dS of those rows, ``[B, Hq, rows, Skv]``. dS
    sums over each bias dim of 1 and each missing leading dim, as hipDNN's
    ``computeMaskIndex`` maps every broadcast index to 0.
    """
    rows = _rows(dbias, start, end)
    rows += _sum_to_shape(d_scores, rows.shape)


def _sdpa_gradients(
    q_f: torch.Tensor,
    k_f: torch.Tensor,
    v_f: torch.Tensor,
    o_f: torch.Tensor,
    do_f: torch.Tensor,
    stats: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    is_causal: bool,
    scale: float,
    alibi_slopes: Optional[torch.Tensor],
    dbias: Optional[torch.Tensor],
    keep: Optional[torch.Tensor] = None,
    keep_scale: float = 1.0,
    scale_inv: float = 1.0,
    *,
    sink_logits: Optional[torch.Tensor] = None,
    dsink: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """fp32 ``(dQ, dK, dV)`` of one backward, dK and dV at the query head count.

    ``k_f`` and ``v_f`` are float32 at the query head count. The saved
    ``stats`` are consumed directly (see ``compile_sdpa_backward``). The bias
    gradient is added to ``dbias`` when it is given.

    With an explicit dropout mask ``keep`` and scale ``keep_scale``
    (``dropout_scale``), and ``scale_inv`` (``dropout_scale_inv``, 1 when
    absent): ``D = rowsum(dO * O) * scale_inv``, ``dP = (dO V^T) * keep`` (no
    ``keep_scale``), ``dS = keep_scale * P * (dP - D)``,
    ``dV = (P * keep * keep_scale)^T dO`` (CpuFpReferenceSdpa.hpp,
    rocm-libraries #14358, #15066). The bias is added after the attention
    scale in the forward, so dBias takes dS before that scale (and after the
    dropout scale).
    """
    # One query block at a time: a block's probs, d_scores and ALiBi bias
    # are at most _SCORE_BLOCK_BYTES each, so memory does not grow with
    # q_len * kv_len. dQ rows are independent; dK and dV sum over every
    # query row.
    dq = torch.empty_like(q_f)
    dk = torch.zeros_like(k_f)
    dv = torch.zeros_like(v_f)
    for start, end in _query_blocks(q_f, int(k_f.shape[-2])):
        q_block = q_f[..., start:end, :]
        do_block = do_f[..., start:end, :]
        scores = _block_scores(
            q_block,
            k_f,
            _rows(attn_mask, start, end),
            is_causal,
            start,
            scale,
            alibi_slopes,
        )
        stats_block = _rows(stats, start, end)
        probs = scores.sub_(stats_block).exp_()
        row_dot = (do_block * o_f[..., start:end, :]).sum(dim=-1, keepdim=True)
        if dsink is not None:
            sink_grad = (sink_logits - stats_block).exp_().mul_(row_dot)
            dsink.sub_(sink_grad.sum(dim=(0, 2, 3)))
        d_scores = torch.matmul(do_block, v_f.transpose(-2, -1))
        keep_block = None
        if keep is not None:
            keep_block = _rows(keep, start, end)
            d_scores.mul_(keep_block)
            row_dot.mul_(scale_inv)
        d_scores.sub_(row_dot).mul_(probs).mul_(keep_scale)
        if dbias is not None:
            _add_dbias_rows(dbias, d_scores, start, end)
        d_scores.mul_(scale)
        dq[..., start:end, :] = torch.matmul(d_scores, k_f)
        if keep_block is not None:
            probs.mul_(keep_block).mul_(keep_scale)
        if end - start == 1:
            dk.addcmul_(d_scores.transpose(-2, -1), q_block)
            dv.addcmul_(probs.transpose(-2, -1), do_block)
        else:
            dk += torch.matmul(d_scores.transpose(-2, -1), q_block)
            dv += torch.matmul(probs.transpose(-2, -1), do_block)
        del scores, probs, d_scores
    return dq, dk, dv


@register_handler("SdpaBackwardAttributes")
def compile_sdpa_backward(
    node: Dict[str, Any],
    graph_json: Dict[str, Any],
) -> CompiledOp:
    """Plan scaled dot-product attention backward.

    Both paths read the graph's O and ``stats`` (forward log-sum-exp), as the
    hipDNN kernel does, and recompute ``P = exp(scores - stats)`` without
    renormalization.

    * The timed GPU row runs the fused Flash or memory-efficient backward
      kernel, the one a training step's forward dispatches to
      (``_prepare_fused_backward``). On ROCm this is AOTriton or CK. Its
      setup is built once, untimed.
    * A manual fp32 formula runs on the host (the CPU reference), in a
      ``--validate pytorch`` reference pass on any device
      (``reference_sdpa_call``), for ALiBi, for variable lengths, for an
      explicit dropout mask, and on a GPU when default dispatch picks math.
      It mirrors hipDNN's CPU reference (CpuFpReferenceSdpa::backward).

    A non-paged varlen node (``seq_len_q`` / ``seq_len_kv`` or ragged
    offsets) runs the formula per batch on the batch's live rows and keys;
    gradients past a length stay 0. Varlen with dropout is not supported.

    With an explicit dropout mask ``M``, scale ``s`` (``dropout_scale``) and
    ``dropout_scale_inv`` ``inv`` (1 when absent), ``P`` stays the softmax
    before dropout and ``D = rowsum(dO * O) * inv``, ``dP = (dO V^T) * M``,
    ``dS = s * P * (dP - D)``, ``dV = (P * M * s)^T dO`` (CpuFpReferenceSdpa.hpp,
    rocm-libraries #14358). Philox backward dropout is declined: the
    backward graph API has no rng_dump output (rocm-libraries #14358).

    dBias (``dbias_tensor_uid``) is the gradient of the ``attn_mask`` bias:
    the unscaled ``dS`` above (before the attention scale), summed over every
    dimension that the bias broadcasts. It has the dims and the data type of
    the bias, as hipDNN requires. The fused path takes it from the
    memory-efficient kernel, and sums it to the bias dims, as autograd does
    for a broadcast bias; the manual path (including with dropout) adds it
    block by block (``_add_dbias_rows``).
    """
    dbias_uid = _optional_uid(node, "dbias_tensor_uid")
    dsink_uid = _optional_uid(node, "dsink_token_tensor_uid")

    q_uid = _required_input_uid(node, "q_tensor_uid")
    k_uid = _required_input_uid(node, "k_tensor_uid")
    v_uid = _required_input_uid(node, "v_tensor_uid")
    o_uid = _required_input_uid(node, "o_tensor_uid")
    do_uid = _required_input_uid(node, "do_tensor_uid")
    stats_uid = _required_input_uid(node, "stats_tensor_uid")
    dq_uid = _required_output_uid(node, "dq_tensor_uid")
    dk_uid = _required_output_uid(node, "dk_tensor_uid")
    dv_uid = _required_output_uid(node, "dv_tensor_uid")
    _decline_backward_philox(read_dropout(node))
    plan = _plan_sdpa_common(node)
    tensors_json = tensors_by_uid(graph_json)
    if dsink_uid is not None and plan.sink_uid is None:
        raise ValueError("SDPA backward dSink_token needs a sink_token input")
    dsink_shape = None
    dsink_dtype = None
    if dsink_uid is not None:
        dsink_shape = _tensor_shape(graph_json, dsink_uid)
        dsink_dtype = tensor_data_type(tensors_json.get(dsink_uid, {}), graph_json)
    _check_backward_dropout(node, graph_json, plan)
    dropout = plan.dropout if plan.dropout_form == _EXPLICIT_DROPOUT else None
    operands = sdpa_operands(node)
    if any(
        uid in tensors_json
        and tensor_data_type(tensors_json[uid], graph_json) in FP8_SDPA_DTYPES
        for uid in (q_uid, k_uid, v_uid, o_uid, do_uid, dq_uid, dk_uid, dv_uid)
    ):
        raise UnsupportedGraphError("FP8 SDPA backward has no scale or descale ports")
    _sdpa_unsupported_if_present(
        node,
        tuple(f"{port}_tensor_uid" for port in (*FP8_SDPA_INPUTS, *FP8_SDPA_OUTPUTS)),
    )
    is_varlen = not operands.is_paged and has_varlen_source(node, tensors_json)
    if dropout is not None and is_varlen:
        raise ValueError(
            "SDPA: the PyTorch reference does not implement dropout with "
            "ragged or variable-length K/V"
        )
    if dbias_uid is not None:
        # hipDNN's dBias has the bias dims (isSupportedSdpaBwdNode).
        if plan.mask_uid is None:
            raise ValueError("SDPA backward dBias needs an attn_mask bias tensor")
        bias_dims = _tensor_shape(graph_json, plan.mask_uid)
        dbias_dims = _tensor_shape(graph_json, dbias_uid)
        if bias_dims is not None and dbias_dims not in (None, bias_dims):
            raise ValueError(
                f"SDPA backward dBias dims {dbias_dims} differ from the bias "
                f"dims {bias_dims}"
            )
    computed_inputs = [
        uid
        for uid in (
            q_uid,
            k_uid,
            v_uid,
            o_uid,
            do_uid,
            stats_uid,
            plan.mask_uid,
            plan.scale_uid,
            plan.sink_uid,
            plan.dropout.mask_uid,
            plan.dropout.scale_uid,
            plan.dropout.scale_inv_uid,
            operands.seq_len_q_tensor_uid,
            operands.seq_len_kv_tensor_uid,
        )
        if uid is not None and _is_computed(graph_json, uid)
    ]

    def resolve(tensors, q, k, v):
        attn_mask, scale, rep_k, rep_v = _sdpa_resolve(
            node,
            tensors,
            q,
            k,
            v,
            plan.mask_uid,
            plan.scale_uid,
            plan.attn_scale_value,
        )
        if is_varlen:
            return attn_mask, plan.is_causal, float(scale), rep_k, rep_v
        attn_mask, causal = _attention_bounds(
            int(q.shape[-2]),
            int(k.shape[-2]),
            plan.window,
            plan.bottom_right,
            attn_mask,
            plan.is_causal,
            q,
            right_bound=plan.right_bound,
        )
        return attn_mask, causal, float(scale), rep_k, rep_v

    def fused(tensors, q, k, v, o, do, stats) -> Optional[_FusedBackward]:
        if computed_inputs and isinstance(tensors, ReplayTensors):
            raise UnsupportedGraphError(
                f"SDPA backward inputs {computed_inputs} are computed inside the "
                "graph, so the PyTorch baseline cannot build their setup outside "
                "the timed region"
            )
        if plan.sink_uid is not None:
            if strict_sdpa_selection() is None:
                return None
            raise UnsupportedGraphError(
                "PyTorch SDPA backward: attention sinks have no fused backward "
                "kernel; use the default --pytorch-sdpa-backend"
            )
        if plan.alibi or is_varlen or dropout is not None:
            # The fused backward kernels take no ALiBi slopes, no lengths and
            # no dropout mask; the fp32 formula adds the bias block by block,
            # runs each batch on its live rows and keys, and applies the
            # dropout factors.
            if strict_sdpa_selection() is None:
                return None
            raise UnsupportedGraphError(
                "PyTorch SDPA backward: ALiBi, variable lengths and dropout "
                "have no fused backward kernel; use the default "
                "--pytorch-sdpa-backend"
            )
        attn_mask, causal, scale, rep_k, rep_v = resolve(tensors, q, k, v)
        kernel = _prepare_fused_backward(
            q,
            k,
            v,
            o,
            do,
            stats,
            attn_mask,
            causal,
            scale,
            rep_k,
            rep_v,
            dbias_uid is not None,
        )
        if kernel is not None and isinstance(tensors, ReplayTensors):
            if kernel.rep_k > 1 or kernel.rep_v > 1:
                tensors.timed_work_note("head_group_reduction")
        return kernel

    def run(tensors: Dict[int, torch.Tensor]) -> None:
        q = _tensor(tensors, q_uid, node)
        k = _tensor(tensors, k_uid, node)
        v = _tensor(tensors, v_uid, node)
        o = _tensor(tensors, o_uid, node)
        do = _tensor(tensors, do_uid, node)
        stats = _require_fp32_stat(
            _tensor(tensors, stats_uid, node), "SDPA stats (log-sum-exp)"
        )
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            raise ValueError("SDPA backward expects rank-4 q/k/v tensors [B, H, S, D]")
        bias = None if dbias_uid is None else _tensor(tensors, plan.mask_uid, node)

        # A reference pass grades the engines, so it uses the repeatable fp32
        # formula below instead of a fused kernel, whatever the row selected.
        if not reference_sdpa_call() and q.is_cuda:
            if strict_sdpa_selection() is PyTorchSdpaBackendName.MATH:
                raise UnsupportedGraphError(
                    "PyTorch's math SDPA backward recomputes the forward and "
                    "cannot read the graph's saved stats"
                )
            kernel = _replay_constant(
                tensors,
                ("sdpa_bwd", dq_uid),
                lambda: fused(tensors, q, k, v, o, do, stats),
            )
            if kernel is not None:
                dq, dk, dv, *dbias_full = kernel.call()
                _store_tensor(tensors, dq_uid, dq)
                _store_tensor(tensors, dk_uid, _sum_head_groups(dk, kernel.rep_k))
                _store_tensor(tensors, dv_uid, _sum_head_groups(dv, kernel.rep_v))
                if bias is not None:
                    _store_tensor(
                        tensors, dbias_uid, _sum_to_shape(dbias_full[0], bias.shape)
                    )
                return
            if isinstance(tensors, ReplayTensors):
                tensors.note(MATH_BACKWARD_NOTE)
                tensors.timed_work_note("manual_backward")

        attn_mask, is_causal, scale_value, rep_k, rep_v = _replay_constant(
            tensors, ("sdpa_bwd_bounds", dq_uid), lambda: resolve(tensors, q, k, v)
        )
        alibi_slopes = (
            _alibi_slopes(int(q.shape[1]), q.device, torch.float64)
            if plan.alibi
            else None
        )
        keep = None
        keep_scale = 1.0
        scale_inv = 1.0
        if dropout is not None:
            keep = _tensor(tensors, dropout.mask_uid, node).to(dtype=torch.float32)
            keep_scale = _scalar_value(tensors, dropout.scale_uid, node)
            if dropout.scale_inv_uid is not None:
                scale_inv = _scalar_value(tensors, dropout.scale_inv_uid, node)
        q_f = q.to(dtype=torch.float32)
        k_f = _fp32_at_query_heads(k, rep_k)
        v_f = _fp32_at_query_heads(v, rep_v)
        o_f = o.to(dtype=torch.float32)
        do_f = do.to(dtype=torch.float32)
        # hipDNN accumulates dBias in float32 over the bias dims.
        dbias = (
            None
            if bias is None
            else torch.zeros(bias.shape, device=q.device, dtype=torch.float32)
        )
        sink_logits = dsink = None
        if dsink_uid is not None:
            sink_logits = _sink_logits(_tensor(tensors, plan.sink_uid, node), q)
            dsink = torch.zeros(q.shape[1], device=q.device, dtype=torch.float32)

        if not is_varlen:
            dq, dk, dv = _sdpa_gradients(
                q_f,
                k_f,
                v_f,
                o_f,
                do_f,
                stats,
                attn_mask,
                is_causal,
                scale_value,
                alibi_slopes,
                dbias,
                keep,
                keep_scale,
                scale_inv,
                sink_logits=sink_logits,
                dsink=dsink,
            )
        else:
            q_lens, kv_lens = _sdpa_varlen_lengths(node, tensors_json, tensors, q, k)
            dq = torch.zeros_like(q_f)
            dk = torch.zeros_like(k_f)
            dv = torch.zeros_like(v_f)
            for b, (lq, lkv) in enumerate(zip(q_lens, kv_lens)):
                start, stop = live_rows(
                    lq,
                    lkv,
                    plan.is_causal,
                    plan.window,
                    plan.bottom_right,
                    right_bound=plan.right_bound,
                )
                if stop <= start:
                    continue
                mask, causal = _attention_bounds(
                    lq,
                    lkv,
                    plan.window,
                    plan.bottom_right,
                    _batch_attn_mask(attn_mask, b, 0, lq, lkv),
                    is_causal,
                    q_f,
                    right_bound=plan.right_bound,
                )
                if mask is not None and (start or stop < lq):
                    mask = _rows(mask, start, stop)
                one = slice(b, b + 1)
                rows = slice(start, stop)
                dq[one, :, rows], dk[one, :, :lkv], dv[one, :, :lkv] = _sdpa_gradients(
                    q_f[one, :, rows],
                    k_f[one, :, :lkv],
                    v_f[one, :, :lkv],
                    o_f[one, :, rows],
                    do_f[one, :, rows],
                    stats[one, :, rows],
                    mask,
                    causal,
                    scale_value,
                    alibi_slopes,
                    _batch_attn_mask(dbias, b, start, stop, lkv),
                    sink_logits=sink_logits,
                    dsink=dsink,
                )

        _store_tensor(tensors, dq_uid, dq.to(dtype=q.dtype))
        _store_tensor(tensors, dk_uid, _sum_head_groups(dk, rep_k).to(k.dtype))
        _store_tensor(tensors, dv_uid, _sum_head_groups(dv, rep_v).to(v.dtype))
        if dbias is not None:
            _store_tensor(tensors, dbias_uid, dbias.to(dtype=bias.dtype))
        if dsink is not None:
            if dsink_dtype is not None:
                dsink = dsink.to(get_dtype(dsink_dtype).torch_dtype())
            _store_tensor(
                tensors, dsink_uid, dsink.reshape(dsink_shape or sink_logits.shape)
            )

    return run

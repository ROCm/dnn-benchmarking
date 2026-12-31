# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Forward-consistent O and stats inputs for SDPA backward graphs.

An SDPA backward node reads the forward output O and the forward
log-sum-exp (``stats``) as inputs. Independent random values for them do not
describe any forward pass: ``P = exp(S - stats)`` is then not a softmax, the
gradients grow to 1e4-1e5, fp16 gradients overflow to infinity, and no
tolerance can tell a correct kernel from a wrong one. On gfx942 the kernel
times were the same for random and for consistent inputs (ALMIOPEN-2976).

This module computes O and stats with an exact float32 forward over the
generated Q, K and V, as a training step would produce them. A node with
per-batch lengths (``seq_len`` or ragged offsets) gets, for each batch, the
forward of its first ``lq`` query rows over its first ``lkv`` keys: the rows
engines and the reference read. Rows past ``lq`` keep the dense forward.
The forward costs as much as the attention itself, so it runs in PyTorch, on
the GPU when one is visible. torch is imported only for a graph with an SDPA
backward node. Without torch, a NumPy forward (single-threaded, much slower)
gives the same values to float32 rounding.

With U[0, 1) inputs and many keys per query (decode shapes), every dV and
dK element is below 1e-3, so the fixed ``atol`` accepts an engine that
never writes them. Every gradient is linear in dO, so the module scales dO
by a power of two until the largest dV element is near 1, as AMP loss
scaling does (:func:`_d_out_scale`).
"""

import math
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..common import torch_support
from ..graph.loader import tensors_by_uid
from ..graph.tensor_info import TensorInfo
from ..graph.varlen import read_input_ints, sdpa_lengths, sdpa_operands
from ..metrics.analytical._common import node_param
from ..metrics.analytical.sdpa import Band, alibi_slopes, sdpa_band

#: Float32 elements of one score block (256 MiB).
_SCORE_BLOCK_ELEMENTS = 1 << 26
#: Largest dO scale. dO stays below 2^14, inside the fp16 range (65504).
_MAX_D_OUT_SCALE = 1 << 14


def _uid(node: Dict[str, Any], key: str) -> Optional[int]:
    value = (node.get("inputs") or {}).get(key)
    return None if value is None else int(value)


def _scale(node: Dict[str, Any], input_data: Dict[int, np.ndarray]) -> float:
    """hipDNN reads an absent scale as 1.0, not 1/sqrt(d)."""
    uid = _uid(node, "scale_tensor_uid")
    if uid is not None and uid in input_data:
        return float(np.asarray(input_data[uid], dtype=np.float64).reshape(-1)[0])
    value = node_param(node, "attn_scale_value")
    return 1.0 if value is None else float(value)


def _torch() -> Any:
    """The torch module, or None when it cannot be imported.

    A broken install often fails with OSError or RuntimeError, not
    ImportError; the NumPy forward then gives the same values.
    """
    if not torch_support.module_available():
        return None
    import torch

    return torch


def attention_forward(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    d_out: np.ndarray,
    scale: float,
    mask: Optional[np.ndarray] = None,
    band: Band = (None, None, False),
    alibi: Optional[np.ndarray] = None,
    sink: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Exact float32 attention: ``(O [B, Hq, Sq, Dv], stats [B, Hq, Sq, 1],
    max |dV|)``, where ``dV = P^T dO`` summed over the query heads of each
    K/V head.

    K and V can have fewer heads than Q (grouped-query attention). ``mask``
    is an additive bias that broadcasts to ``[B, Hq, Sq, Skv]``. ``alibi``
    holds per-query-head slopes (:func:`alibi_slopes`); head ``h`` adds
    ``alibi[h] * (key - query)``. A row with no visible key gets O = 0 and
    stats = 0, so a backward reads P = 0 for it.
    """
    torch = _torch()
    if torch is None:
        return _numpy_forward(q, k, v, d_out, scale, mask, band, alibi, sink)
    return _torch_forward(torch, q, k, v, d_out, scale, mask, band, alibi, sink)


def _torch_forward(
    torch: Any,
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    d_out: np.ndarray,
    scale: float,
    mask: Optional[np.ndarray],
    band: Band,
    alibi: Optional[np.ndarray],
    sink: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, float]:
    """``attention_forward`` in PyTorch, all heads of one batch at a time."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch, heads, q_len, _ = q.shape
    kv_len = k.shape[2]
    rep_k, rep_v = heads // k.shape[1], heads // v.shape[1]
    out = np.empty((batch, heads, q_len, v.shape[3]), dtype=np.float32)
    stats = np.empty((batch, heads, q_len, 1), dtype=np.float32)
    dv_max = 0.0
    left, right, bottom_right = band
    offset = kv_len - q_len if bottom_right else 0
    block = (
        (_SCORE_BLOCK_ELEMENTS << 2) if device.type == "cuda" else _SCORE_BLOCK_ELEMENTS
    )
    rows = max(1, block // max(heads * kv_len, 1))
    full_mask = (
        None if mask is None else np.broadcast_to(mask, (batch, heads, q_len, kv_len))
    )
    slopes = (
        None
        if alibi is None
        else torch.from_numpy(alibi.astype(np.float32)).to(device)[:, None, None]
    )
    sink_logits = (
        None
        if sink is None
        else torch.as_tensor(sink, dtype=torch.float32, device=device).reshape(
            heads, 1, 1
        )
    )

    def on_device(array: np.ndarray, rep: int = 1) -> Any:
        tensor = torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))
        tensor = tensor.to(device)
        return tensor.repeat_interleave(rep, dim=0) if rep > 1 else tensor

    with torch.no_grad():
        keys = torch.arange(kv_len, device=device)
        key_f = keys.to(torch.float32)
        for b in range(batch):
            q_b = on_device(q[b])
            k_t = on_device(k[b], rep_k).transpose(-2, -1)
            v_b = on_device(v[b], rep_v)
            d_out_b = on_device(d_out[b])
            dv_b = torch.zeros(
                (heads, kv_len, v.shape[3]), dtype=torch.float32, device=device
            )
            for start in range(0, q_len, rows):
                end = min(start + rows, q_len)
                scores = torch.matmul(q_b[:, start:end], k_t).mul_(scale)
                if full_mask is not None:
                    scores += on_device(full_mask[b, :, start:end])
                diagonal = torch.arange(start, end, device=device)[:, None] + offset
                if slopes is not None:
                    rows_f = torch.arange(start, end, device=device)[:, None]
                    scores += slopes * (key_f - rows_f.to(torch.float32))
                if left is not None:
                    scores.masked_fill_(keys <= diagonal - left, float("-inf"))
                if right is not None:
                    scores.masked_fill_(keys > diagonal + right, float("-inf"))
                lse = torch.logsumexp(scores, dim=-1, keepdim=True)
                if sink_logits is not None:
                    lse = torch.logaddexp(lse, sink_logits)
                visible = torch.isfinite(lse)
                lse = torch.where(visible, lse, 0.0)
                probs = scores.masked_fill_(~visible, -torch.inf).sub_(lse).exp_()
                out[b, :, start:end] = torch.matmul(probs, v_b).cpu().numpy()
                stats[b, :, start:end] = lse.cpu().numpy()
                dv_b += torch.matmul(probs.transpose(-2, -1), d_out_b[:, start:end])
                del scores, probs
            dv_b = dv_b.view(v.shape[1], rep_v, kv_len, v.shape[3]).sum(dim=1)
            dv_max = max(dv_max, float(dv_b.abs().max()) if dv_b.numel() else 0.0)
            del dv_b
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out, stats, dv_max


def _numpy_forward(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    d_out: np.ndarray,
    scale: float,
    mask: Optional[np.ndarray],
    band: Band,
    alibi: Optional[np.ndarray],
    sink: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, float]:
    """``attention_forward`` in NumPy, one head at a time."""
    batch, heads, q_len, _ = q.shape
    kv_len = k.shape[2]
    rep_k, rep_v = heads // k.shape[1], heads // v.shape[1]
    out = np.empty((batch, heads, q_len, v.shape[3]), dtype=np.float32)
    stats = np.empty((batch, heads, q_len, 1), dtype=np.float32)
    dv_max = 0.0
    left, right, bottom_right = band
    offset = kv_len - q_len if bottom_right else 0
    keys = np.arange(kv_len)
    sink_logits = (
        None if sink is None else np.asarray(sink, dtype=np.float32).reshape(heads)
    )
    if kv_len == 0:
        stats.fill(0)
        if sink_logits is not None:
            stats[...] = sink_logits.reshape(1, heads, 1, 1)
        return np.zeros_like(out), stats, 0.0
    rows_per_block = max(1, _SCORE_BLOCK_ELEMENTS // max(kv_len, 1))
    full_mask = (
        None if mask is None else np.broadcast_to(mask, (batch, heads, q_len, kv_len))
    )

    for b in range(batch):
        dv_b = np.zeros((v.shape[1], kv_len, v.shape[3]), dtype=np.float32)
        for h in range(heads):
            q_bh = np.asarray(q[b, h], dtype=np.float32)
            k_t = np.asarray(k[b, h // rep_k], dtype=np.float32).T
            v_bh = np.asarray(v[b, h // rep_v], dtype=np.float32)
            d_out_bh = np.asarray(d_out[b, h], dtype=np.float32)
            for start in range(0, q_len, rows_per_block):
                end = min(start + rows_per_block, q_len)
                scores = q_bh[start:end] @ k_t
                scores *= np.float32(scale)
                if full_mask is not None:
                    scores += full_mask[b, h, start:end]
                if alibi is not None:
                    query = np.arange(start, end, dtype=np.float32)[:, None]
                    scores += np.float32(alibi[h]) * (keys[None, :] - query)
                diagonal = np.arange(start, end)[:, None] + offset
                if left is not None:
                    scores[keys[None, :] <= diagonal - left] = -np.inf
                if right is not None:
                    scores[keys[None, :] > diagonal + right] = -np.inf
                peak = scores.max(axis=-1, keepdims=True)
                if sink_logits is not None:
                    np.maximum(peak, sink_logits[h], out=peak)
                visible = np.isfinite(peak)
                scores[~visible[:, 0]] = -np.inf
                peak = np.where(visible, peak, np.float32(0))
                np.subtract(scores, peak, out=scores)
                np.exp(scores, out=scores)
                total = scores.sum(axis=-1, keepdims=True)
                if sink_logits is not None:
                    total += np.exp(sink_logits[h] - peak)
                safe = np.where(visible, total, np.float32(1))
                scores /= safe
                out[b, h, start:end] = scores @ v_bh
                stats[b, h, start:end] = np.where(
                    visible, peak + np.log(safe), np.float32(0)
                )
                dv_b[h // rep_v] += scores.T @ d_out_bh[start:end]
        dv_max = max(dv_max, float(np.abs(dv_b).max()) if dv_b.size else 0.0)
    return out, stats, dv_max


def _d_out_scale(dv_max: float) -> int:
    """Power of two that brings the largest dV element to [0.5, 1).

    Only small gradients are scaled up; a power of two keeps dO exact at
    its graph type. The scale is at most ``_MAX_D_OUT_SCALE``.
    """
    if not 0.0 < dv_max < 0.5:
        return 1
    return min(1 << int(math.floor(-math.log2(dv_max))), _MAX_D_OUT_SCALE)


def _batch_mask(
    mask: Optional[np.ndarray], batch: int, q_len: int, kv_len: int
) -> Optional[np.ndarray]:
    """Batch ``batch``, query rows ``:q_len`` and keys ``:kv_len`` of an
    additive mask, as the PyTorch reference slices it. Size-1 broadcast dims
    stay whole."""
    if mask is None:
        return None
    if mask.ndim == 4 and mask.shape[0] > 1:
        mask = mask[batch : batch + 1]
    if mask.ndim >= 2 and mask.shape[-2] > 1:
        mask = mask[..., :q_len, :]
    if mask.ndim >= 2 and mask.shape[-1] > 1:
        mask = mask[..., :kv_len]
    return mask


def _lengths(
    node: Dict[str, Any],
    graph_json: Dict[str, Any],
    input_data: Dict[int, np.ndarray],
) -> Optional[Tuple[List[int], List[int]]]:
    """Per-batch ``(q_lengths, kv_lengths)`` of a non-paged node, None when
    it is dense or another node computes its lengths."""
    if sdpa_operands(node).is_paged:
        return None
    try:
        return sdpa_lengths(
            node,
            tensors_by_uid(graph_json),
            lambda uid: read_input_ints(input_data, uid),
        )
    except KeyError:
        return None  # a computed length: its values are not known here


def set_sdpa_backward_inputs(
    graph_json: Optional[Dict[str, Any]],
    tensor_infos: List[TensorInfo],
    input_data: Dict[int, np.ndarray],
    round_to: Any,
    *,
    use_torch: bool = True,
) -> None:
    """Replace the O and stats inputs of each SDPA backward node in place,
    and scale its dO input by :func:`_d_out_scale`.

    ``round_to(values, tensor_info)`` rounds float32 values to the tensor's
    logical type. Nodes whose O, stats or dO another node computes are
    skipped. The forward applies the band, the attention bias and ALiBi.
    With per-batch lengths, the rows below each ``lq`` come from the forward
    over the batch's live rows and keys, and the dO scale comes from those
    forwards only. Dropout is not applied: with dropout, O differs from the
    dropped-out forward.
    """
    if not graph_json:
        return
    forward = attention_forward if use_torch else _numpy_forward
    infos = {info.uid: info for info in tensor_infos}
    for node, uids, sink_uid in backward_input_nodes(graph_json, input_data):
        sink = input_data.get(sink_uid)
        try:
            band = sdpa_band(node)
        except ValueError:
            continue  # hipDNN rejects the mask, so no engine reads O or stats
        mask_uid = _uid(node, "attn_mask_tensor_uid")
        q, k, v = (input_data[uids[name]] for name in ("q", "k", "v"))
        out_shape = (*q.shape[:3], v.shape[3])
        d_out = input_data[uids["do"]]
        if d_out.size != math.prod(out_shape):
            raise ValueError(
                f"SDPA backward dO tensor {uids['do']} has dims {list(d_out.shape)}; "
                f"the forward gives {list(out_shape)}"
            )
        d_out_4d = d_out.reshape(out_shape)
        scale = _scale(node, input_data)
        mask = None if mask_uid is None else input_data.get(mask_uid)
        alibi = alibi_slopes(q.shape[1]) if node_param(node, "alibi_mask") else None
        out, stats, dv_max = forward(q, k, v, d_out_4d, scale, mask, band, alibi, sink)
        lengths = _lengths(node, graph_json, input_data)
        if lengths is not None:
            # The live rows of each batch, sliced as the PyTorch reference
            # slices them. Bottom-right bands follow the live lengths.
            dv_max = 0.0
            for b, (lq, lkv) in enumerate(zip(*lengths)):
                if lq <= 0:
                    continue
                one = slice(b, b + 1)
                if lkv <= 0 and sink is None:
                    out[one, :, :lq] = 0
                    stats[one, :, :lq] = 0
                    continue
                out_b, stats_b, dv_b = forward(
                    q[one, :, :lq],
                    k[one, :, :lkv],
                    v[one, :, :lkv],
                    d_out_4d[one, :, :lq],
                    scale,
                    _batch_mask(mask, b, lq, lkv),
                    band,
                    alibi,
                    sink,
                )
                out[one, :, :lq] = out_b
                stats[one, :, :lq] = stats_b
                dv_max = max(dv_max, dv_b)
        for name, values in (("o", out), ("stats", stats)):
            info = infos[uids[name]]
            if math.prod(info.dims) != values.size:
                raise ValueError(
                    f"SDPA backward {name} tensor {info.uid} has dims {info.dims}; "
                    f"the forward gives {list(values.shape)}"
                )
            input_data[info.uid] = round_to(values.reshape(info.dims), info)
        d_out_scale = _d_out_scale(dv_max)
        if d_out_scale > 1:
            info = infos[uids["do"]]
            input_data[info.uid] = round_to(
                d_out.astype(np.float32) * np.float32(d_out_scale), info
            )


_FORWARD_INPUTS = ("q", "k", "v", "o", "do", "stats")


def backward_input_nodes(graph, uids):
    for node in (graph or {}).get("nodes") or ():
        if node.get("type") != "SdpaBackwardAttributes":
            continue
        operands = {name: _uid(node, f"{name}_tensor_uid") for name in _FORWARD_INPUTS}
        sink_uid = _uid(node, "sink_token_tensor_uid")
        if all(uid in uids for uid in operands.values()) and (
            sink_uid is None or sink_uid in uids
        ):
            yield node, operands, sink_uid


def set_sdpa_backward_device_inputs(graph, infos, spec, view):
    import torch

    by_uid = {t.uid: t for t in infos}
    uids = spec.controls.keys() | spec.draws.keys()
    for node, t, sink_uid in backward_input_nodes(graph, uids):
        try:
            band = sdpa_band(node)
        except ValueError:
            continue
        q_dims = by_uid[t["q"]].dims
        k_dims = by_uid[t["k"]].dims
        v_dims = by_uid[t["v"]].dims
        batch, heads, q_len, _ = q_dims
        kv_len, v_dim = k_dims[2], v_dims[3]
        for name, expected in (
            ("o", [batch, heads, q_len, v_dim]),
            ("do", [batch, heads, q_len, v_dim]),
            ("stats", [batch, heads, q_len, 1]),
        ):
            info = by_uid[t[name]]
            if info.dims != expected:
                raise ValueError(
                    f"SDPA backward {name} tensor {info.uid} has dims {info.dims}; the forward gives {expected}"
                )
        if not batch or not heads or not q_len:
            continue
        operands = {
            name: _DeviceOperand(torch, view(uid), by_uid[uid])
            for name, uid in t.items()
        }
        device = operands["q"].tensor.device
        lengths = _lengths(node, graph, spec.controls)
        if lengths is None:
            buckets = [(q_len, kv_len, torch.arange(batch, device=device))]
        else:
            grouped = defaultdict(list)
            for b, (lq, lkv) in enumerate(zip(*lengths)):
                if lq > 0:
                    grouped[lq, lkv].append(b)
            buckets = [
                (lq, lkv, torch.tensor(ids).to(device, non_blocking=True))
                for (lq, lkv), ids in grouped.items()
            ]
        scale = _scale(node, spec.controls)
        slopes = (
            torch.tensor(alibi_slopes(heads), dtype=torch.float32).to(
                device, non_blocking=True
            )
            if node_param(node, "alibi_mask")
            else None
        )
        mask_uid = _uid(node, "attn_mask_tensor_uid")
        mask = (
            view(mask_uid).broadcast_to((batch, heads, q_len, kv_len))
            if mask_uid in uids
            else None
        )
        sink = None if sink_uid is None else view(sink_uid).float().reshape(heads)
        with torch.no_grad():
            peak = torch.zeros((), dtype=torch.float32, device=device)
            for lq, lkv, batches in buckets:
                _device_bucket(
                    torch,
                    operands,
                    (lq, lkv),
                    batches,
                    scale,
                    mask,
                    band,
                    slopes,
                    sink,
                    peak,
                )
            loss_scale = _d_out_scale(peak.item())
            if loss_scale > 1:
                operands["do"].scale(torch, loss_scale, lengths is None, buckets)


class _DeviceOperand:
    def __init__(self, torch, tensor, info):
        self.tensor = tensor
        self.shape = info.dims
        self.bytewise = tensor.element_size() == 1 and tensor.is_floating_point()
        self.storage = tensor.view(torch.uint8) if self.bytewise else tensor
        self.starts = (
            torch.tensor(info.varlen.starts, dtype=torch.long).to(
                tensor.device, non_blocking=True
            )
            if tensor.ndim == 1
            else None
        )
        if self.starts is not None:
            self.strides = info.strides[1:]
            self.features = torch.arange(info.dims[-1], device=tensor.device)

    def _index(self, torch, batches, heads, start, end):
        if self.starts is None:
            return batches[:, None], heads, slice(start, end)
        hs, rs, ds = self.strides
        rows = torch.arange(start, end, device=self.tensor.device)
        base = self.starts[batches, None] + heads * hs
        offsets = base[..., None, None] + rows[:, None] * rs + self.features * ds
        return (offsets,)

    def read(self, torch, batches, heads, start, end):
        values = self.storage[self._index(torch, batches, heads, start, end)]
        return values.view(self.tensor.dtype) if self.bytewise else values

    def write(self, torch, batches, heads, start, end, values):
        if not isinstance(values, int):
            if self.bytewise:
                limit = torch.finfo(self.tensor.dtype).max
                values.clamp_(-limit, limit)
            values = values.to(self.tensor.dtype)
            if self.bytewise:
                values = values.view(torch.uint8)
        self.storage[self._index(torch, batches, heads, start, end)] = values

    def scale(self, torch, factor, dense, buckets):
        if dense and self.starts is None and not self.bytewise:
            self.tensor.mul_(factor)
            return
        device = self.tensor.device
        _, heads, _, dim = self.shape
        budget = 1 << 20
        for lq, _, ids in buckets:
            step = max(1, budget // max(1, lq * dim))
            for start in range(0, len(ids) * heads, step):
                end = min(start + step, len(ids) * heads)
                lanes = torch.arange(start, end, device=device)
                b, h = ids[lanes // heads], (lanes % heads)[:, None]
                rows = max(1, budget // max(1, len(lanes) * dim))
                for row in range(0, lq, rows):
                    stop = min(row + rows, lq)
                    values = self.read(torch, b, h, row, stop).float().mul_(factor)
                    self.write(torch, b, h, row, stop, values)


def _device_bucket(
    torch,
    operands,
    lengths,
    batches,
    scale,
    mask,
    band,
    slopes,
    sink,
    peak,
):
    q, k, v, out, d_out, stats = (operands[name] for name in _FORWARD_INPUTS)
    lq, lkv = lengths
    _, heads, _, q_dim = q.shape
    _, k_heads, _, _ = k.shape
    _, v_heads, _, v_dim = v.shape
    device = q.tensor.device
    q_per_k, q_per_v = heads // k_heads, heads // v_heads
    # A group shares V and accumulates one dV. It may also share a single K.
    shared_k = q_per_k % q_per_v == 0
    left, right, bottom_right = band
    offset = lkv - lq if bottom_right else 0
    keys = torch.arange(lkv, device=device)
    budget = _SCORE_BLOCK_ELEMENTS
    row_width = max(lkv, q_dim, v_dim, 1)
    head_step = min(q_per_v, max(1, budget // max(lq * row_width, 1)))
    per_group = max(
        head_step * lq * row_width,
        lkv * max(v_dim, q_dim * (1 if shared_k else head_step)),
    )
    group_step = max(1, budget // max(per_group, 1))
    for start in range(0, len(batches) * v_heads, group_step):
        end = min(start + group_step, len(batches) * v_heads)
        groups = torch.arange(start, end, device=device)
        b, vh = batches[groups // v_heads], (groups % v_heads)[:, None]
        if lkv:
            v_block = v.read(torch, b, vh, 0, lkv).float().squeeze(1)
            dv = torch.zeros_like(v_block)
        for h_start in range(0, q_per_v, head_step):
            h_stop = min(h_start + head_step, q_per_v)
            h = vh * q_per_v + torch.arange(h_start, h_stop, device=device)
            sink_logits = None if sink is None else sink[h, None, None]
            rows = max(1, budget // (h.numel() * row_width))
            if lkv:
                kh = h[:, :1] // q_per_k if shared_k else h // q_per_k
                kt = k.read(torch, b, kh, 0, lkv).float().transpose(-2, -1)
                kt = kt.squeeze(1) if shared_k else kt.flatten(0, 1)
            for row in range(0, lq, rows):
                stop = min(row + rows, lq)
                if not lkv:
                    out.write(torch, b, h, row, stop, 0)
                    stats.write(
                        torch,
                        b,
                        h,
                        row,
                        stop,
                        0 if sink_logits is None else sink_logits,
                    )
                    continue
                qb = q.read(torch, b, h, row, stop).float()
                lhs = qb.flatten(1, 2) if shared_k else qb.flatten(0, 1)
                scores = torch.bmm(lhs, kt).view(*h.shape, stop - row, lkv).mul_(scale)
                if mask is not None:
                    index = (b[:, None], h, slice(row, stop), slice(lkv))
                    bias = (
                        mask.view(torch.uint8)[index].view(mask.dtype)
                        if mask.element_size() == 1 and mask.is_floating_point()
                        else mask[index]
                    )
                    scores.add_(bias.float())
                if left is not None or right is not None or slopes is not None:
                    query = torch.arange(row, stop, device=device)[:, None]
                    if slopes is not None:
                        scores.add_(slopes[h, None, None] * (keys - query).float())
                    if left is not None:
                        scores.masked_fill_(keys <= query + offset - left, -torch.inf)
                    if right is not None:
                        scores.masked_fill_(keys > query + offset + right, -torch.inf)
                lse = scores.logsumexp(dim=-1, keepdim=True)
                if sink_logits is not None:
                    lse = torch.logaddexp(lse, sink_logits)
                visible = lse.isfinite()
                lse = torch.where(visible, lse, 0.0)
                probs = scores.masked_fill_(~visible, -torch.inf).sub_(lse).exp_()
                probs = probs.flatten(1, 2)
                ob = torch.bmm(probs, v_block).view(*h.shape, stop - row, v_dim)
                out.write(torch, b, h, row, stop, ob)
                stats.write(torch, b, h, row, stop, lse)
                grad = d_out.read(torch, b, h, row, stop).float().flatten(1, 2)
                dv.baddbmm_(probs.transpose(-2, -1), grad)
                del scores, probs
        if lkv and dv.numel():
            torch.maximum(peak, dv.abs().amax(), out=peak)

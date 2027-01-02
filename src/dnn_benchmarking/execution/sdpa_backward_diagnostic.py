# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Optional independent FP64 check of dense SDPA backward executor outputs."""

import os

from ..common.exceptions import ExecutionError, is_gpu_context_fault
from .sdpa_graph import dense_sdpa

_TILE = 1024


def _errors(torch, p, read):
    """Reduce errors on device. Keep one KV head and two score tiles at a time."""
    q, k, v = read(p.q_uid), read(p.k_uid), read(p.v_uid)
    o, do, lse = read(p.o_uid), read(p.do_uid), read(p.stats_uid)
    dq, dk, dv = read(p.dq_uid), read(p.dk_uid), read(p.dv_uid)
    group = p.num_query_heads // p.num_kv_heads
    causal = p.causal or p.bottom_right
    offset = p.seqlen_kv - p.seqlen_q if p.bottom_right else 0
    index = torch.arange(_TILE, device=q.device) if causal else None
    errors = torch.zeros((3, 3), dtype=torch.float64, device=q.device)

    def record(i, actual, expected):
        diff = actual - expected
        errors[i, 0] = torch.maximum(errors[i, 0], diff.abs().amax())
        errors[i, 1] += diff.square_().sum()
        errors[i, 2] += expected.square_().sum()

    for b in range(p.batch):
        for g in range(p.num_kv_heads):
            keys, values = k[b, g].double(), v[b, g].double()
            grad_k, grad_v = torch.zeros_like(keys), torch.zeros_like(values)
            for h in range(g * group, (g + 1) * group):
                for i in range(0, p.seqlen_q, _TILE):
                    rows = slice(i, i + _TILE)
                    query = q[b, h, rows].double()
                    grad = do[b, h, rows].double()
                    delta = (grad * o[b, h, rows].double()).sum(-1, keepdim=True)
                    stats = lse[b, h, rows].double()
                    grad_q = torch.zeros_like(query)
                    stop = p.seqlen_kv
                    if causal:
                        stop = min(stop, i + len(query) + offset)
                    for j in range(0, stop, _TILE):
                        cols = slice(j, min(j + _TILE, stop))
                        prob = (query @ keys[cols].T).mul_(p.scale).sub_(stats)
                        if causal and cols.stop > i + offset + 1:
                            prob.masked_fill_(
                                index[: prob.size(1)] + j
                                > index[: len(query), None] + i + offset,
                                -torch.inf,
                            )
                        prob.exp_()
                        grad_v[cols].addmm_(prob.T, grad)
                        ds = (
                            (grad @ values[cols].T).sub_(delta).mul_(prob).mul_(p.scale)
                        )
                        grad_q.addmm_(ds, keys[cols])
                        grad_k[cols].addmm_(ds.T, query)
                        del prob, ds
                    record(0, dq[b, h, rows], grad_q)
            record(1, dk[b, g], grad_k)
            record(2, dv[b, g], grad_v)
    return errors.tolist()


def diagnose_backward(row, ctx, buffers, execute_once=None, *, label="executor"):
    """Append informational measurements, never a validation verdict."""
    if os.getenv("DNN_BENCH_SDPA_BWD_FP64") != "1":
        return
    graph = ctx.graph_json
    nodes = graph.get("nodes") or ()
    if not any(n.get("type") == "SdpaBackwardAttributes" for n in nodes):
        return
    prefix = f"SDPA backward FP64 ({label})"
    try:
        problem = dense_sdpa(
            graph, ctx.tensor_infos, "FP64 diagnostic", allow_training=True
        )
        for section, roles in (
            ("inputs", ("q", "k", "v", "o", "do", "stats")),
            ("outputs", ("dq", "dk", "dv")),
        ):
            allowed = {f"{role}_tensor_uid" for role in roles}
            for key, value in nodes[0][section].items():
                if (
                    key.endswith("_tensor_uid")
                    and value is not None
                    and key not in allowed
                ):
                    raise ValueError(f"unsupported operand {key}")
        import torch

        def read(uid):
            tensor = buffers.get_output_tensor(uid)
            if tensor is not None:
                return tensor
            return torch.as_tensor(buffers.get_output_data(uid))

        if execute_once is not None:
            execute_once()
        with torch.no_grad():
            errors = _errors(torch, problem, read)
        notes = []
        for name, (peak, squared, norm) in zip(("dQ", "dK", "dV"), errors, strict=True):
            relative = (
                (squared / norm) ** 0.5 if norm else (float("inf") if squared else 0.0)
            )
            notes.append(f"{prefix} {name}: max_abs={peak:.8g} rel_l2={relative:.8g}")
    except (
        ExecutionError,
        ImportError,
        RuntimeError,
        ValueError,
        TypeError,
        MemoryError,
    ) as exc:
        if is_gpu_context_fault(str(exc)):
            raise
        notes = [f"{prefix} skipped: {exc}"]
    row.warnings = (row.warnings or []) + notes

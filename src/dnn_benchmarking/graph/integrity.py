# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Duplicate-graph and MIOpen database key injectivity checks.

Audits a set of hipDNN graph JSON objects for:

1. **Canonical graph duplicates** (matching hipDNN's ``GraphContentKey``):
   two distinct graph files/keys that are structurally identical once top-level
   ``name``/``metadata``, tensor/node names, raw tensor UID numbering, and
   unused single-node ``intermediate_data_type`` are normalized away.
2. **MIOpen FindDb / PerfDb key collisions** (matching MIOpen's
   ``ProblemDescription::Serialize()`` for convolutions and BatchNorm):
   two standalone graphs that map to the same MIOpen database entry, either
   because they are canonical duplicates or because they differ only in fields
   MIOpen omits from its key (a semantic collision).
3. **Standalone-vs-fusion conv overlaps** (informational by default):
   a standalone conv whose MIOpen conv key also appears inside a multi-node
   fused graph. hipDNN's MIOpen plugin uses a distinct fusion key, while eager
   PyTorch reuses the same OOTB conv record.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .loader import tensor_data_type
from .store import is_tombstone

_NON_TENSOR_UID_KEYS = frozenset({"axis_tensor_uid"})

_CONV_DIRECTIONS: Dict[str, str] = {
    "ConvolutionFwdAttributes": "F",
    "ConvolutionBwdAttributes": "B",
    "ConvolutionWrwAttributes": "W",
}

_BATCHNORM_NODE_TYPES = frozenset(
    {
        "BatchnormAttributes",
        "BatchnormBackwardAttributes",
        "BatchnormInferenceAttributes",
        "BatchnormInferenceAttributesVarianceExt",
    }
)

_MIOPEN_DTYPE_NAMES: Dict[str, str] = {
    "float": "FP32",
    "half": "FP16",
    "bfloat16": "BF16",
    "double": "FP64",
    "int8": "INT8",
    "uint8": "UINT8",
    "int32": "INT32",
    "int64": "INT64",
    "fp8_e4m3": "FP8",
    "fp8_e5m2": "BF8",
    "fp8_e4m3_fnuz": "FP8_FNUZ",
    "fp8_e5m2_fnuz": "BF8_FNUZ",
}


@dataclass(frozen=True)
class GraphEntry:
    """One audited graph with its source label and extracted keys."""

    source: str
    name: str
    canonical_key: str
    node_types: Tuple[str, ...]


@dataclass(frozen=True)
class ConvNodeKey:
    """MIOpen ``ProblemDescription::Serialize()`` key plus non-key metadata."""

    miopen_key: str
    direction: str
    post_padding: Tuple[int, ...]
    conv_mode: Optional[str]
    graph_compute_dtype: Optional[str]
    node_compute_dtype: Optional[str]
    intermediate_dtype: Optional[str]
    node_types: Tuple[str, ...]

    @property
    def is_standalone(self) -> bool:
        return len(self.node_types) == 1


@dataclass(frozen=True)
class DuplicateGroup:
    """Two or more distinct graphs sharing one canonical key."""

    canonical_key: str
    node_types: Tuple[str, ...]
    entries: Tuple[GraphEntry, ...]


@dataclass(frozen=True)
class MiopenCollision:
    """Two or more graphs mapping to the same MIOpen DB key."""

    miopen_key: str
    kind: str  # "canonical_duplicate" | "semantic_collision" | "standalone_vs_fused"
    reasons: Tuple[str, ...]
    entries: Tuple[GraphEntry, ...]


@dataclass(frozen=True)
class IntegrityReport:
    """Structured result of :func:`audit_graphs`."""

    total_graphs: int
    unique_canonical_keys: int
    standalone_conv_count: int
    unique_standalone_conv_keys: int
    all_conv_node_count: int
    unique_all_conv_keys: int
    batchnorm_count: int
    unique_batchnorm_keys: int
    canonical_duplicates: Tuple[DuplicateGroup, ...] = field(default_factory=tuple)
    miopen_conv_collisions: Tuple[MiopenCollision, ...] = field(default_factory=tuple)
    miopen_conv_fusion_overlaps: Tuple[MiopenCollision, ...] = field(
        default_factory=tuple
    )
    miopen_bn_collisions: Tuple[MiopenCollision, ...] = field(default_factory=tuple)

    def has_errors(self, *, strict_fusion_overlap: bool = False) -> bool:
        if (
            self.canonical_duplicates
            or self.miopen_conv_collisions
            or self.miopen_bn_collisions
        ):
            return True
        return bool(strict_fusion_overlap and self.miopen_conv_fusion_overlaps)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_graphs": self.total_graphs,
            "unique_canonical_keys": self.unique_canonical_keys,
            "standalone_conv_count": self.standalone_conv_count,
            "unique_standalone_conv_keys": self.unique_standalone_conv_keys,
            "all_conv_node_count": self.all_conv_node_count,
            "unique_all_conv_keys": self.unique_all_conv_keys,
            "batchnorm_count": self.batchnorm_count,
            "unique_batchnorm_keys": self.unique_batchnorm_keys,
            "canonical_duplicates": [
                {
                    "canonical_key": g.canonical_key,
                    "node_types": list(g.node_types),
                    "entries": [
                        {"source": e.source, "name": e.name} for e in g.entries
                    ],
                }
                for g in self.canonical_duplicates
            ],
            "miopen_conv_collisions": [
                {
                    "miopen_key": c.miopen_key,
                    "kind": c.kind,
                    "reasons": list(c.reasons),
                    "entries": [
                        {"source": e.source, "name": e.name} for e in c.entries
                    ],
                }
                for c in self.miopen_conv_collisions
            ],
            "miopen_conv_fusion_overlaps": [
                {
                    "miopen_key": c.miopen_key,
                    "kind": c.kind,
                    "reasons": list(c.reasons),
                    "entries": [
                        {"source": e.source, "name": e.name} for e in c.entries
                    ],
                }
                for c in self.miopen_conv_fusion_overlaps
            ],
            "miopen_bn_collisions": [
                {
                    "miopen_key": c.miopen_key,
                    "kind": c.kind,
                    "reasons": list(c.reasons),
                    "entries": [
                        {"source": e.source, "name": e.name} for e in c.entries
                    ],
                }
                for c in self.miopen_bn_collisions
            ],
        }

    def format_report(
        self, *, max_examples: int = 20, strict_fusion_overlap: bool = False
    ) -> str:
        lines = [
            f"Audited {self.total_graphs} graph(s):",
            f"  Canonical GraphContentKey: {self.unique_canonical_keys}/{self.total_graphs} unique "
            f"({len(self.canonical_duplicates)} duplicate group(s))",
            f"  Standalone Conv -> MIOpen FindDb: {self.unique_standalone_conv_keys}/{self.standalone_conv_count} unique "
            f"({len(self.miopen_conv_collisions)} collision group(s))",
            f"  All Conv (standalone + fused) -> MIOpen FindDb: {self.unique_all_conv_keys}/{self.all_conv_node_count} unique "
            f"({len(self.miopen_conv_fusion_overlaps)} standalone-vs-fusion overlap(s))",
            f"  BatchNorm -> MIOpen BN key: {self.unique_batchnorm_keys}/{self.batchnorm_count} unique "
            f"({len(self.miopen_bn_collisions)} collision group(s))",
        ]
        if self.canonical_duplicates:
            lines.append("\nFAIL: Canonical graph duplicates:")
            for g in self.canonical_duplicates[:max_examples]:
                members = ", ".join(f"{e.source} ({e.name!r})" for e in g.entries)
                lines.append(
                    f"  - [{g.canonical_key[:12]}] {' + '.join(g.node_types)}: {members}"
                )
            if len(self.canonical_duplicates) > max_examples:
                lines.append(
                    f"  ... and {len(self.canonical_duplicates) - max_examples} more group(s)"
                )
        if self.miopen_conv_collisions:
            lines.append("\nFAIL: Standalone Conv MIOpen FindDb collisions:")
            for c in self.miopen_conv_collisions[:max_examples]:
                members = ", ".join(f"{e.source} ({e.name!r})" for e in c.entries)
                lines.append(
                    f"  - [{c.kind}: {', '.join(c.reasons)}] {c.miopen_key}: {members}"
                )
            if len(self.miopen_conv_collisions) > max_examples:
                lines.append(
                    f"  ... and {len(self.miopen_conv_collisions) - max_examples} more group(s)"
                )
        if self.miopen_bn_collisions:
            lines.append("\nFAIL: BatchNorm MIOpen DB collisions:")
            for c in self.miopen_bn_collisions[:max_examples]:
                members = ", ".join(f"{e.source} ({e.name!r})" for e in c.entries)
                lines.append(
                    f"  - [{c.kind}: {', '.join(c.reasons)}] {c.miopen_key}: {members}"
                )
            if len(self.miopen_bn_collisions) > max_examples:
                lines.append(
                    f"  ... and {len(self.miopen_bn_collisions) - max_examples} more group(s)"
                )
        if self.miopen_conv_fusion_overlaps:
            level = "FAIL" if strict_fusion_overlap else "INFO"
            lines.append(f"\n{level}: Standalone conv vs fused graph MIOpen overlaps:")
            for c in self.miopen_conv_fusion_overlaps[:max_examples]:
                members = ", ".join(
                    f"{e.source} ({e.name!r}, {len(e.node_types)} node(s))"
                    for e in c.entries
                )
                lines.append(f"  - {c.miopen_key}: {members}")
        return "\n".join(lines)

    def format_markdown_summary(
        self, *, max_examples: int = 20, strict_fusion_overlap: bool = False
    ) -> str:
        status = (
            "FAILED"
            if self.has_errors(strict_fusion_overlap=strict_fusion_overlap)
            else "PASSED"
        )
        lines = [
            f"## Graph Integrity & MIOpen DB Mapping Audit ({status})",
            "",
            "| Check | Graphs | Unique keys | Collisions |",
            "|---|---:|---:|---:|",
            f"| Canonical `GraphContentKey` | {self.total_graphs} | {self.unique_canonical_keys} | {len(self.canonical_duplicates)} |",
            f"| Standalone Conv -> MIOpen FindDb | {self.standalone_conv_count} | {self.unique_standalone_conv_keys} | {len(self.miopen_conv_collisions)} |",
            f"| Standalone vs Fused Conv overlap | {self.all_conv_node_count} | {self.unique_all_conv_keys} | {len(self.miopen_conv_fusion_overlaps)} |",
            f"| BatchNorm -> MIOpen BN key | {self.batchnorm_count} | {self.unique_batchnorm_keys} | {len(self.miopen_bn_collisions)} |",
        ]
        if self.canonical_duplicates:
            lines.extend(["", "### Canonical duplicates", ""])
            for g in self.canonical_duplicates[:max_examples]:
                members = ", ".join(f"`{e.source}` (`{e.name}`)" for e in g.entries)
                lines.append(f"- `{' + '.join(g.node_types)}`: {members}")
            if len(self.canonical_duplicates) > max_examples:
                lines.append(
                    f"- ... and {len(self.canonical_duplicates) - max_examples} more"
                )
        if self.miopen_conv_collisions:
            lines.extend(["", "### Standalone Conv MIOpen FindDb collisions", ""])
            for c in self.miopen_conv_collisions[:max_examples]:
                members = ", ".join(f"`{e.source}` (`{e.name}`)" for e in c.entries)
                lines.append(
                    f"- `{c.miopen_key}` ({c.kind}: {', '.join(c.reasons)}): {members}"
                )
            if len(self.miopen_conv_collisions) > max_examples:
                lines.append(
                    f"- ... and {len(self.miopen_conv_collisions) - max_examples} more"
                )
        if self.miopen_bn_collisions:
            lines.extend(["", "### BatchNorm MIOpen DB collisions", ""])
            for c in self.miopen_bn_collisions[:max_examples]:
                members = ", ".join(f"`{e.source}` (`{e.name}`)" for e in c.entries)
                lines.append(
                    f"- `{c.miopen_key}` ({c.kind}: {', '.join(c.reasons)}): {members}"
                )
            if len(self.miopen_bn_collisions) > max_examples:
                lines.append(
                    f"- ... and {len(self.miopen_bn_collisions) - max_examples} more"
                )
        if self.miopen_conv_fusion_overlaps:
            tag = "FAILED" if strict_fusion_overlap else "informational"
            lines.extend(
                ["", f"### Standalone Conv vs Fused Graph overlaps ({tag})", ""]
            )
            for c in self.miopen_conv_fusion_overlaps[:max_examples]:
                members = ", ".join(
                    f"`{e.source}` (`{e.name}`, {len(e.node_types)} nodes)"
                    for e in c.entries
                )
                lines.append(f"- `{c.miopen_key}`: {members}")
            if len(self.miopen_conv_fusion_overlaps) > max_examples:
                lines.append(
                    f"- ... and {len(self.miopen_conv_fusion_overlaps) - max_examples} more"
                )
        return "\n".join(lines) + "\n"


_SUPPORTED_LAYOUTS_4D: Tuple[Tuple[str, Tuple[int, ...]], ...] = (
    ("NCHW", (0, 1, 2, 3)),
    ("NHWC", (0, 2, 3, 1)),
    ("CHWN", (1, 2, 3, 0)),
)
_SUPPORTED_LAYOUTS_5D: Tuple[Tuple[str, Tuple[int, ...]], ...] = (
    ("NCDHW", (0, 1, 2, 3, 4)),
    ("NDHWC", (0, 2, 3, 4, 1)),
)


def _supported_layouts(rank: int) -> Tuple[Tuple[str, Tuple[int, ...]], ...]:
    if rank == 4:
        return _SUPPORTED_LAYOUTS_4D
    if rank == 5:
        return _SUPPORTED_LAYOUTS_5D
    return ()


def _is_packed(dims: Sequence[int], strides: Sequence[int]) -> bool:
    """Match MIOpen's ``TensorDescriptor::IsPacked()`` (``GetElementSize() == GetElementSpace()``)."""
    if not strides or len(strides) != len(dims):
        return True
    elem_size = math.prod(int(d) for d in dims)
    if elem_size == 0:
        return True
    elem_space = 1 + sum((int(d) - 1) * int(s) for d, s in zip(dims, strides))
    return elem_size == elem_space


def _is_possible_layout(
    dims: Sequence[int],
    strides: Sequence[int],
    order: Sequence[int],
    *,
    ignore_degenerate: bool,
) -> bool:
    """Match MIOpen's ``TensorDescriptor::IsPossibleLayout4D5D()``."""
    if not strides or len(strides) != len(dims):
        return order == tuple(range(len(dims)))
    ordered = [
        int(strides[axis])
        for axis in order
        if not (ignore_degenerate and int(dims[axis]) == 1)
    ]
    return all(ordered[i] >= ordered[i + 1] for i in range(len(ordered) - 1))


def infer_miopen_layout(
    dims: Sequence[int], strides: Sequence[int]
) -> Tuple[str, bool]:
    """Classify a single tensor's layout and packedness as MIOpen's ``TensorDescriptor`` does.

    Returns ``(layout_name, is_packed)``.
    """
    rank = len(dims)
    candidates = _supported_layouts(rank)
    if not candidates:
        return (f"R{rank}", _is_packed(dims, strides))

    packed = _is_packed(dims, strides)
    if not strides or len(strides) != rank:
        return (candidates[0][0], True)

    # Match TensorDescriptor::GetLayout(base_storage_layout) via find_permutation:
    # stable sort axes by (stride, length) descending.
    base_names = "NCHW" if rank == 4 else "NCDHW"
    perm = sorted(
        range(rank),
        key=lambda i: (int(strides[i]), int(dims[i])),
        reverse=True,
    )
    return ("".join(base_names[i] for i in perm), packed)


def _heuristic_conv_layouts(
    in_dims: Sequence[int],
    in_strides: Sequence[int],
    wei_dims: Sequence[int],
    wei_strides: Sequence[int],
    out_dims: Sequence[int],
    out_strides: Sequence[int],
) -> Tuple[str, str, str]:
    """Match MIOpen's ``ProblemDescription::HeuristicUpdateLayouts()``."""
    li, _ = infer_miopen_layout(in_dims, in_strides)
    lw, _ = infer_miopen_layout(wei_dims, wei_strides)
    lo, _ = infer_miopen_layout(out_dims, out_strides)

    rank = len(in_dims)
    candidates = _supported_layouts(rank)
    if not candidates or len(wei_dims) != rank or len(out_dims) != rank:
        return (li, lw, lo)

    supported_names = {name for name, _ in candidates}
    if li == lw == lo and li in supported_names:
        order = dict(candidates)[li]
        if (
            _is_possible_layout(in_dims, in_strides, order, ignore_degenerate=False)
            and _is_possible_layout(
                out_dims, out_strides, order, ignore_degenerate=False
            )
            and _is_possible_layout(
                wei_dims, wei_strides, order, ignore_degenerate=False
            )
        ):
            return (li, lw, lo)

    for ignore_degenerate in (False, True):
        for name, order in candidates:
            if (
                _is_possible_layout(
                    in_dims, in_strides, order, ignore_degenerate=ignore_degenerate
                )
                and _is_possible_layout(
                    out_dims, out_strides, order, ignore_degenerate=ignore_degenerate
                )
                and _is_possible_layout(
                    wei_dims, wei_strides, order, ignore_degenerate=ignore_degenerate
                )
            ):
                return (name, name, name)

    return (li, lw, lo)


_GRAPH_CACHE_IGNORE_KEYS = frozenset(
    {
        "name",
        "metadata",
        "tensors",
        "nodes",
        "compute_data_type",
        "intermediate_data_type",
        "io_data_type",
        "preferred_engine_id",
        "is_override_shape_enabled",
        "min_required_engine_api_version",
        "id",
    }
)


def _is_unset_dtype(value: Any) -> bool:
    return value is None or str(value).lower() == "unset"


def canonical_graph_key(graph: Mapping[str, Any]) -> str:
    """Structural SHA-256 matching hipDNN's ``GraphContentKey`` field policy.

    Resolves unset per-tensor ``data_type`` (from ``intermediate_data_type`` for
    virtual tensors or ``io_data_type`` for physical tensors) and unset per-node
    ``compute_data_type`` (from graph ``compute_data_type``) — matching
    ``Attributes::fill_from_context()`` — then drops top-level ``(cache_ignore)``
    fields and ``metadata``. Tensor and node ``name`` fields are stripped, and
    tensor UIDs (including ``TensorAttributes.ragged_offset_tensor_uid``, while
    leaving non-UID index fields like ``axis_tensor_uid`` untouched) are remapped
    in deterministic node-traversal order.

    Note: this key is intentionally slightly stricter on duplicate detection than
    hipDNN's ``GraphContentKey`` in one respect — it normalizes tensor listing
    order via node-traversal renumbering, whereas hipDNN compares ``tensors`` in
    vector order.
    """
    tensors = [t for t in (graph.get("tensors") or []) if isinstance(t, Mapping)]
    tensors_by_uid = {t.get("uid"): t for t in tensors}
    nodes = [n for n in (graph.get("nodes") or []) if isinstance(n, Mapping)]

    graph_compute_dt = graph.get("compute_data_type")
    graph_interm_dt = graph.get("intermediate_data_type")
    graph_io_dt = graph.get("io_data_type")

    uid_map: Dict[Any, int] = {}

    def map_uid(value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, list):
            return [map_uid(item) for item in value]
        if value not in uid_map:
            uid_map[value] = len(uid_map) + 1
            tensor = tensors_by_uid.get(value)
            if tensor is not None:
                ragged_uid = tensor.get("ragged_offset_tensor_uid")
                if ragged_uid is not None:
                    map_uid(ragged_uid)
        return uid_map[value]

    norm_nodes = []
    for node in nodes:
        inputs = node.get("inputs") or {}
        outputs = node.get("outputs") or {}
        mapped_in = {
            k: map_uid(v) if ("uid" in k and k not in _NON_TENSOR_UID_KEYS) else v
            for k, v in sorted(inputs.items())
        }
        mapped_out = {
            k: map_uid(v) if ("uid" in k and k not in _NON_TENSOR_UID_KEYS) else v
            for k, v in sorted(outputs.items())
        }
        node_copy = {
            k: v for k, v in node.items() if k not in ("name", "inputs", "outputs")
        }
        if _is_unset_dtype(node_copy.get("compute_data_type")) and not _is_unset_dtype(
            graph_compute_dt
        ):
            node_copy["compute_data_type"] = graph_compute_dt
        node_copy["inputs"] = mapped_in
        node_copy["outputs"] = mapped_out
        norm_nodes.append(node_copy)

    # Include any unreferenced tensors deterministically after referenced ones.
    for tensor in sorted(
        (t for t in tensors if t.get("uid") not in uid_map),
        key=lambda t: (t.get("uid") is None, t.get("uid")),
    ):
        map_uid(tensor.get("uid"))

    norm_tensors = []
    for old_uid, new_uid in sorted(uid_map.items(), key=lambda kv: kv[1]):
        tensor = tensors_by_uid.get(old_uid, {})
        tensor_copy = {k: v for k, v in tensor.items() if k not in ("name", "uid")}
        tensor_copy["uid"] = new_uid
        if _is_unset_dtype(tensor_copy.get("data_type")):
            fallback_dt = (
                graph_interm_dt if bool(tensor_copy.get("virtual")) else graph_io_dt
            )
            if not _is_unset_dtype(fallback_dt):
                tensor_copy["data_type"] = fallback_dt
        if tensor_copy.get("ragged_offset_tensor_uid") is not None:
            tensor_copy["ragged_offset_tensor_uid"] = map_uid(
                tensor_copy["ragged_offset_tensor_uid"]
            )
        norm_tensors.append(tensor_copy)

    body: Dict[str, Any] = {
        k: v for k, v in graph.items() if k not in _GRAPH_CACHE_IGNORE_KEYS
    }
    body["nodes"] = norm_nodes
    body["tensors"] = norm_tensors
    canonical = json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _resolve_tensor_dtype(
    tensor: Optional[Mapping[str, Any]], graph: Mapping[str, Any]
) -> Optional[str]:
    if tensor is None:
        return None
    dtype = tensor_data_type(dict(tensor), dict(graph))
    if dtype is None:
        return graph.get("io_data_type")
    return dtype


def _miopen_dtype_tag(name: Optional[str]) -> str:
    if name is None:
        return "UNKNOWN"
    return _MIOPEN_DTYPE_NAMES.get(str(name).lower(), str(name).upper())


def _encode_dtypes(
    d_in: Optional[str], d_wei: Optional[str], d_out: Optional[str]
) -> str:
    """Match MIOpen's ``EncodeDataTypesForKey``."""
    ti, tw, to = (
        _miopen_dtype_tag(d_in),
        _miopen_dtype_tag(d_wei),
        _miopen_dtype_tag(d_out),
    )
    if ti == tw == to:
        return ti
    return f"{ti}{tw}{to}"


def _pad_1d_tensor(dims: List[int], strides: List[int]) -> Tuple[List[int], List[int]]:
    """Pad a 1D conv tensor ``[N, C, L]`` to 4D ``[N, C, L, 1]`` as MIOpen plugin does."""
    if len(dims) != 3:
        return dims, strides
    padded_dims = [*dims, 1]
    padded_strides = [*strides, 1] if len(strides) == 3 else strides
    return padded_dims, padded_strides


def miopen_conv_db_key(
    graph: Mapping[str, Any], node: Mapping[str, Any]
) -> Optional[ConvNodeKey]:
    """Return MIOpen's ``ProblemDescription::Serialize()`` key for one conv node."""
    node_type = str(node.get("type") or "")
    direction = _CONV_DIRECTIONS.get(node_type)
    if direction is None:
        return None

    tensors = {
        t.get("uid"): t for t in (graph.get("tensors") or []) if isinstance(t, Mapping)
    }
    inputs = node.get("inputs") or {}
    outputs = node.get("outputs") or {}
    params = node.get("parameters") or node.get("attributes") or {}

    # Match MIOpen's MakeFwd/MakeBwd/MakeWrWCtxAndProblem (convolution_api.cpp):
    #   F: in=x,  weights=w,  out=y
    #   B: in=dy, weights=w,  out=dx
    #   W: in=dy, weights=dw, out=x
    if direction == "F":
        in_t = tensors.get(inputs.get("x_tensor_uid"))
        wei_t = tensors.get(inputs.get("w_tensor_uid"))
        out_t = tensors.get(outputs.get("y_tensor_uid"))
    elif direction == "B":
        in_t = tensors.get(inputs.get("dy_tensor_uid"))
        wei_t = tensors.get(inputs.get("w_tensor_uid"))
        out_t = tensors.get(outputs.get("dx_tensor_uid"))
    else:  # "W"
        in_t = tensors.get(inputs.get("dy_tensor_uid"))
        wei_t = tensors.get(outputs.get("dw_tensor_uid"))
        out_t = tensors.get(inputs.get("x_tensor_uid"))

    if in_t is None or wei_t is None or out_t is None:
        return None

    in_dims = [int(d) for d in in_t.get("dims") or ()]
    wei_dims = [int(d) for d in wei_t.get("dims") or ()]
    out_dims = [int(d) for d in out_t.get("dims") or ()]
    if len(in_dims) < 3 or len(wei_dims) < 3 or len(out_dims) < 3:
        return None

    in_strides = [int(s) for s in in_t.get("strides") or ()]
    wei_strides = [int(s) for s in wei_t.get("strides") or ()]
    out_strides = [int(s) for s in out_t.get("strides") or ()]

    is_1d = len(in_dims) == 3 and len(wei_dims) == 3 and len(out_dims) == 3
    if is_1d:
        in_dims, in_strides = _pad_1d_tensor(in_dims, in_strides)
        wei_dims, wei_strides = _pad_1d_tensor(wei_dims, wei_strides)
        out_dims, out_strides = _pad_1d_tensor(out_dims, out_strides)
    elif len(in_dims) < 4 or len(wei_dims) < 4 or len(out_dims) < 4:
        return None

    n_batch, c_in = in_dims[0], in_dims[1]
    c_out = out_dims[1]
    # Group count uses activation (x/dx) channels divided by weights C-per-group.
    x_channels = in_dims[1] if direction == "F" else out_dims[1]
    c_per_group = wei_dims[1]
    groups = x_channels // c_per_group if c_per_group > 0 else 1

    pre_pad = tuple(int(v) for v in (params.get("pre_padding") or ()))
    post_pad = tuple(int(v) for v in (params.get("post_padding") or ()))
    stride = tuple(int(v) for v in (params.get("stride") or ()))
    dilation = tuple(int(v) for v in (params.get("dilation") or ()))
    if is_1d:
        if len(pre_pad) == 1:
            pre_pad = (*pre_pad, 0)
        if len(post_pad) == 1:
            post_pad = (*post_pad, 0)
        if len(stride) == 1:
            stride = (*stride, 1)
        if len(dilation) == 1:
            dilation = (*dilation, 1)

    li, lw, lo = _heuristic_conv_layouts(
        in_dims, in_strides, wei_dims, wei_strides, out_dims, out_strides
    )
    in_packed = _is_packed(in_dims, in_strides)
    wei_packed = _is_packed(wei_dims, wei_strides)
    out_packed = _is_packed(out_dims, out_strides)

    if (li == lw == lo == "NCHW") or (li == lw == lo == "NCDHW"):
        layout_part = li
    else:
        layout_part = f"{li}-{lw}-{lo}"

    dtype_part = _encode_dtypes(
        _resolve_tensor_dtype(in_t, graph),
        _resolve_tensor_dtype(wei_t, graph),
        _resolve_tensor_dtype(out_t, graph),
    )

    parts = [
        str(c_in),
        "-".join(str(d) for d in in_dims[2:]),
        "x".join(str(d) for d in wei_dims[2:]),
        str(c_out),
        "-".join(str(d) for d in out_dims[2:]),
        str(n_batch),
        "x".join(str(v) for v in pre_pad),
        "x".join(str(v) for v in stride),
        "x".join(str(v) for v in dilation),
        "0",
        layout_part,
        dtype_part,
        direction,
    ]
    key = "-".join(parts)

    optional = []
    if groups != 1:
        optional.append(f"_g{groups}")
    if not in_packed and in_strides:
        optional.append("_si_" + "-".join(str(s) for s in in_strides))
    if not out_packed and out_strides:
        optional.append("_so_" + "-".join(str(s) for s in out_strides))
    if not wei_packed and wei_strides:
        optional.append("_sw_" + "-".join(str(s) for s in wei_strides))
    if optional:
        key += "".join(optional)

    node_types = tuple(
        str(n.get("type") or "")
        for n in (graph.get("nodes") or [])
        if isinstance(n, Mapping)
    )
    return ConvNodeKey(
        miopen_key=key,
        direction=direction,
        post_padding=post_pad,
        conv_mode=params.get("conv_mode"),
        graph_compute_dtype=graph.get("compute_data_type"),
        node_compute_dtype=node.get("compute_data_type"),
        intermediate_dtype=graph.get("intermediate_data_type"),
        node_types=node_types,
    )


def _bn_tensor_layout_str(tensor: Optional[Mapping[str, Any]]) -> str:
    if tensor is None:
        return "NONE"
    dims = [int(d) for d in tensor.get("dims") or ()]
    strides = [int(s) for s in tensor.get("strides") or ()]
    layout, _ = infer_miopen_layout(dims, strides)
    return layout


def _bn_tensor_strides(
    graph: Mapping[str, Any], node: Mapping[str, Any]
) -> Tuple[Tuple[int, ...], ...]:
    """Return ``(x, y/dy, dx)`` stride tuples for BatchNorm collision diagnostics."""
    tensors = {
        t.get("uid"): t for t in (graph.get("tensors") or []) if isinstance(t, Mapping)
    }
    inputs = node.get("inputs") or {}
    outputs = node.get("outputs") or {}
    node_type = str(node.get("type") or "")
    if node_type == "BatchnormBackwardAttributes":
        selected = (
            tensors.get(inputs.get("x_tensor_uid")),
            tensors.get(inputs.get("dy_tensor_uid")),
            tensors.get(outputs.get("dx_tensor_uid")),
        )
    else:
        selected = (
            tensors.get(inputs.get("x_tensor_uid")),
            tensors.get(outputs.get("y_tensor_uid")),
        )
    return tuple(
        tuple(int(s) for s in (t.get("strides") or ())) if t is not None else ()
        for t in selected
    )


def miopen_batchnorm_db_key(
    graph: Mapping[str, Any], node: Mapping[str, Any]
) -> Optional[str]:
    """Return a MIOpen BatchNorm problem key matching ``MakeNetworkConfig()``."""
    node_type = str(node.get("type") or "")
    if node_type not in _BATCHNORM_NODE_TYPES:
        return None
    tensors = {
        t.get("uid"): t for t in (graph.get("tensors") or []) if isinstance(t, Mapping)
    }
    inputs = node.get("inputs") or {}
    outputs = node.get("outputs") or {}
    x = tensors.get(inputs.get("x_tensor_uid"))
    if x is None:
        return None
    dims = [int(d) for d in x.get("dims") or ()]
    scale = tensors.get(inputs.get("scale_tensor_uid"))
    x_layout = _bn_tensor_layout_str(x)
    x_dt = _miopen_dtype_tag(_resolve_tensor_dtype(x, graph))
    scale_dt = _miopen_dtype_tag(_resolve_tensor_dtype(scale, graph))

    if node_type == "BatchnormBackwardAttributes":
        dy = tensors.get(inputs.get("dy_tensor_uid"))
        dx = tensors.get(outputs.get("dx_tensor_uid"))
        dbias = tensors.get(outputs.get("dbias_tensor_uid"))
        smean = tensors.get(inputs.get("mean_tensor_uid"))
        svar = tensors.get(inputs.get("inv_variance_tensor_uid"))
        use_saved = int(
            inputs.get("mean_tensor_uid") is not None
            and inputs.get("inv_variance_tensor_uid") is not None
        )
        return ":".join(
            [
                node_type,
                "x".join(str(d) for d in dims),
                x_layout,
                _bn_tensor_layout_str(dy),
                _bn_tensor_layout_str(dx),
                x_dt,
                _miopen_dtype_tag(_resolve_tensor_dtype(dy, graph)),
                scale_dt,
                _miopen_dtype_tag(_resolve_tensor_dtype(dbias, graph)),
                _miopen_dtype_tag(_resolve_tensor_dtype(smean, graph)),
                _miopen_dtype_tag(_resolve_tensor_dtype(svar, graph)),
                _miopen_dtype_tag(_resolve_tensor_dtype(dx, graph)),
                f"saved={use_saved}",
            ]
        )

    y = tensors.get(outputs.get("y_tensor_uid"))
    bias = tensors.get(inputs.get("bias_tensor_uid"))
    if node_type == "BatchnormAttributes":
        smean = tensors.get(outputs.get("mean_tensor_uid")) or tensors.get(
            inputs.get("prev_running_mean_tensor_uid")
        )
        svar = tensors.get(outputs.get("inv_variance_tensor_uid")) or tensors.get(
            inputs.get("prev_running_variance_tensor_uid")
        )
        has_save = int(
            outputs.get("mean_tensor_uid") is not None
            and outputs.get("inv_variance_tensor_uid") is not None
        )
        has_running = int(
            any(
                d.get(k) is not None
                for d, k in (
                    (inputs, "prev_running_mean_tensor_uid"),
                    (inputs, "prev_running_variance_tensor_uid"),
                    (outputs, "next_running_mean_tensor_uid"),
                    (outputs, "next_running_variance_tensor_uid"),
                )
            )
        )
        extra = f"save={has_save}:running={has_running}"
    else:
        smean = tensors.get(inputs.get("mean_tensor_uid"))
        svar = tensors.get(
            inputs.get("inv_variance_tensor_uid")
            if node_type == "BatchnormInferenceAttributes"
            else inputs.get("variance_tensor_uid")
        )
        extra = "InvVar" if node_type == "BatchnormInferenceAttributes" else "Var"

    return ":".join(
        [
            node_type,
            "x".join(str(d) for d in dims),
            x_layout,
            _bn_tensor_layout_str(y),
            x_dt,
            _miopen_dtype_tag(_resolve_tensor_dtype(y, graph)),
            scale_dt,
            _miopen_dtype_tag(_resolve_tensor_dtype(bias, graph)),
            _miopen_dtype_tag(_resolve_tensor_dtype(smean, graph)),
            _miopen_dtype_tag(_resolve_tensor_dtype(svar, graph)),
            extra,
        ]
    )


def _classify_conv_collision(
    entries: Sequence[Tuple[GraphEntry, ConvNodeKey]],
) -> Tuple[str, Tuple[str, ...]]:
    canonical_keys = {e.canonical_key for e, _ in entries}
    node_type_sigs = {e.node_types for e, _ in entries}
    compute_dts = {
        (meta.graph_compute_dtype, meta.node_compute_dtype) for _, meta in entries
    }
    conv_modes = {meta.conv_mode for _, meta in entries}
    post_pads = {meta.post_padding for _, meta in entries}

    reasons: List[str] = []
    if len(canonical_keys) < len(entries):
        reasons.append("canonical_duplicate")
    if len(node_type_sigs) > 1:
        reasons.append("standalone_vs_fused")
    if len(compute_dts) > 1:
        reasons.append("different_compute_data_type")
    if len(conv_modes) > 1:
        reasons.append("different_conv_mode")
    if len(post_pads) > 1:
        reasons.append("different_post_padding")

    if len(canonical_keys) == 1:
        kind = "canonical_duplicate"
    elif "standalone_vs_fused" in reasons and all(
        r in {"standalone_vs_fused", "canonical_duplicate"} for r in reasons
    ):
        kind = "standalone_vs_fused"
    else:
        kind = "semantic_collision"
        if not any(
            r not in {"canonical_duplicate", "standalone_vs_fused"} for r in reasons
        ):
            reasons.append("different_graph_attributes")
    return kind, tuple(reasons)


def audit_graphs(
    graphs: Sequence[Tuple[str, Mapping[str, Any]]],
) -> IntegrityReport:
    """Audit ``(source_label, graph_dict)`` pairs for duplicates and MIOpen DB collisions."""
    canonical_groups: Dict[str, List[GraphEntry]] = defaultdict(list)
    standalone_conv_groups: Dict[str, List[Tuple[GraphEntry, ConvNodeKey]]] = (
        defaultdict(list)
    )
    all_conv_groups: Dict[str, List[Tuple[GraphEntry, ConvNodeKey]]] = defaultdict(list)
    bn_groups: Dict[str, List[Tuple[GraphEntry, Tuple[Tuple[int, ...], ...]]]] = (
        defaultdict(list)
    )
    audited = 0
    for source, graph in graphs:
        if is_tombstone(graph):
            continue
        audited += 1
        node_types = tuple(str(n.get("type") or "") for n in (graph.get("nodes") or []))
        entry = GraphEntry(
            source=source,
            name=str(graph.get("name") or ""),
            canonical_key=canonical_graph_key(graph),
            node_types=node_types,
        )
        canonical_groups[entry.canonical_key].append(entry)

        nodes = graph.get("nodes") or []
        for node in nodes:
            conv_key = miopen_conv_db_key(graph, node)
            if conv_key is not None:
                all_conv_groups[conv_key.miopen_key].append((entry, conv_key))
                if conv_key.is_standalone:
                    standalone_conv_groups[conv_key.miopen_key].append(
                        (entry, conv_key)
                    )
                continue
            bn_key = miopen_batchnorm_db_key(graph, node)
            if bn_key is not None and len(nodes) == 1:
                bn_groups[bn_key].append((entry, _bn_tensor_strides(graph, node)))
    canonical_dups = tuple(
        DuplicateGroup(
            canonical_key=key,
            node_types=group[0].node_types,
            entries=tuple(group),
        )
        for key, group in sorted(canonical_groups.items())
        if len(group) > 1
    )

    conv_collisions: List[MiopenCollision] = []
    for key, group in sorted(standalone_conv_groups.items()):
        if len(group) > 1:
            kind, reasons = _classify_conv_collision(group)
            conv_collisions.append(
                MiopenCollision(
                    miopen_key=key,
                    kind=kind,
                    reasons=reasons,
                    entries=tuple(e for e, _ in group),
                )
            )

    fusion_overlaps: List[MiopenCollision] = []
    for key, group in sorted(all_conv_groups.items()):
        if len(group) <= 1:
            continue
        has_standalone = any(meta.is_standalone for _, meta in group)
        has_fused = any(not meta.is_standalone for _, meta in group)
        if has_standalone and has_fused:
            _, reasons = _classify_conv_collision(group)
            fusion_overlaps.append(
                MiopenCollision(
                    miopen_key=key,
                    kind="standalone_vs_fused",
                    reasons=reasons,
                    entries=tuple(e for e, _ in group),
                )
            )

    bn_collisions: List[MiopenCollision] = []
    for key, group in sorted(bn_groups.items()):
        if len(group) > 1:
            canonical_keys = {e.canonical_key for e, _ in group}
            stride_sigs = {strides for _, strides in group}
            if len(canonical_keys) == 1:
                kind = "canonical_duplicate"
                reasons: Tuple[str, ...] = ("canonical_duplicate",)
            else:
                kind = "semantic_collision"
                bn_reasons: List[str] = []
                if len(canonical_keys) < len(group):
                    bn_reasons.append("canonical_duplicate")
                if len(stride_sigs) > 1:
                    bn_reasons.append("different_strides")
                if not any(r != "canonical_duplicate" for r in bn_reasons):
                    bn_reasons.append("different_graph_attributes")
                reasons = tuple(bn_reasons)
            bn_collisions.append(
                MiopenCollision(
                    miopen_key=key,
                    kind=kind,
                    reasons=reasons,
                    entries=tuple(e for e, _ in group),
                )
            )
    return IntegrityReport(
        total_graphs=audited,
        unique_canonical_keys=len(canonical_groups),
        standalone_conv_count=sum(len(v) for v in standalone_conv_groups.values()),
        unique_standalone_conv_keys=len(standalone_conv_groups),
        all_conv_node_count=sum(len(v) for v in all_conv_groups.values()),
        unique_all_conv_keys=len(all_conv_groups),
        batchnorm_count=sum(len(v) for v in bn_groups.values()),
        unique_batchnorm_keys=len(bn_groups),
        canonical_duplicates=canonical_dups,
        miopen_conv_collisions=tuple(conv_collisions),
        miopen_conv_fusion_overlaps=tuple(fusion_overlaps),
        miopen_bn_collisions=tuple(bn_collisions),
    )

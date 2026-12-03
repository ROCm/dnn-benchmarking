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
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .store import is_tombstone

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
        if self.miopen_conv_collisions:
            lines.extend(["", "### Standalone Conv MIOpen FindDb collisions", ""])
            for c in self.miopen_conv_collisions[:max_examples]:
                members = ", ".join(f"`{e.source}` (`{e.name}`)" for e in c.entries)
                lines.append(
                    f"- `{c.miopen_key}` ({c.kind}: {', '.join(c.reasons)}): {members}"
                )
        if self.miopen_bn_collisions:
            lines.extend(["", "### BatchNorm MIOpen DB collisions", ""])
            for c in self.miopen_bn_collisions[:max_examples]:
                members = ", ".join(f"`{e.source}` (`{e.name}`)" for e in c.entries)
                lines.append(f"- `{c.miopen_key}` ({c.kind}): {members}")
        if self.miopen_conv_fusion_overlaps:
            lines.extend(
                ["", "### Standalone Conv vs Fused Graph overlaps (informational)", ""]
            )
            for c in self.miopen_conv_fusion_overlaps[:max_examples]:
                members = ", ".join(
                    f"`{e.source}` (`{e.name}`, {len(e.node_types)} nodes)"
                    for e in c.entries
                )
                lines.append(f"- `{c.miopen_key}`: {members}")
        return "\n".join(lines) + "\n"


def _expected_packed_strides(dims: Sequence[int], order: Sequence[int]) -> List[int]:
    strides = [0] * len(dims)
    running = 1
    for axis in reversed(order):
        strides[axis] = running
        running *= int(dims[axis])
    return strides


def infer_miopen_layout(
    dims: Sequence[int], strides: Sequence[int]
) -> Tuple[str, bool]:
    """Classify a tensor's layout and packedness as MIOpen's ``HeuristicUpdateLayouts`` does.

    Returns ``(layout_name, is_packed)``.
    """
    rank = len(dims)
    if rank == 4:
        candidates = (
            ("NCHW", (0, 1, 2, 3)),
            ("NHWC", (0, 2, 3, 1)),
            ("CHWN", (1, 2, 3, 0)),
        )
    elif rank == 5:
        candidates = (
            ("NCDHW", (0, 1, 2, 3, 4)),
            ("NDHWC", (0, 2, 3, 4, 1)),
        )
    else:
        return (f"R{rank}", False)

    if not strides or len(strides) != rank:
        return (candidates[0][0], True)

    stride_list = [int(s) for s in strides]
    for name, order in candidates:
        if stride_list == _expected_packed_strides(dims, order):
            return (name, True)

    # Non-packed tensor: pick first layout with non-increasing strides in layout order.
    for name, order in candidates:
        ordered = [stride_list[axis] for axis in order]
        if all(ordered[i] >= ordered[i + 1] for i in range(rank - 1)):
            return (name, False)

    return ("CUSTOM", False)


def canonical_graph_key(graph: Mapping[str, Any]) -> str:
    """Structural SHA-256 matching hipDNN's ``GraphContentKey``.

    Strips top-level ``name`` and ``metadata``, strips tensor and node ``name``
    fields, remaps tensor UIDs positionally in deterministic node-traversal
    order, and ignores top-level ``intermediate_data_type`` on single-node
    graphs that have no virtual intermediate tensors.
    """
    uid_map: Dict[Any, int] = {}

    def map_uid(value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, list):
            return [map_uid(item) for item in value]
        if value not in uid_map:
            uid_map[value] = len(uid_map) + 1
        return uid_map[value]

    tensors = graph.get("tensors") or []
    tensors_by_uid = {t.get("uid"): t for t in tensors if isinstance(t, Mapping)}
    nodes = graph.get("nodes") or []

    norm_nodes = []
    for node in nodes:
        inputs = node.get("inputs") or {}
        outputs = node.get("outputs") or {}
        mapped_in = {
            k: map_uid(v) if "uid" in k else v for k, v in sorted(inputs.items())
        }
        mapped_out = {
            k: map_uid(v) if "uid" in k else v for k, v in sorted(outputs.items())
        }
        node_copy = {
            k: v for k, v in node.items() if k not in ("name", "inputs", "outputs")
        }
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
        norm_tensors.append(tensor_copy)

    has_virtual = any(bool(t.get("virtual")) for t in tensors if isinstance(t, Mapping))
    ignored_top = {"name", "metadata", "tensors", "nodes"}
    if len(nodes) <= 1 and not has_virtual:
        ignored_top.add("intermediate_data_type")

    body: Dict[str, Any] = {k: v for k, v in graph.items() if k not in ignored_top}
    body["nodes"] = norm_nodes
    body["tensors"] = norm_tensors
    canonical = json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _miopen_dtype_tag(name: Optional[str]) -> str:
    if name is None:
        return "UNKNOWN"
    return _MIOPEN_DTYPE_NAMES.get(str(name).lower(), str(name).upper())


def _encode_dtypes(dx: Optional[str], dw: Optional[str], dy: Optional[str]) -> str:
    tx, tw, ty = _miopen_dtype_tag(dx), _miopen_dtype_tag(dw), _miopen_dtype_tag(dy)
    if tx == tw == ty:
        return tx
    return f"{tx}_{tw}_{ty}"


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

    if direction == "F":
        x = tensors.get(inputs.get("x_tensor_uid"))
        w = tensors.get(inputs.get("w_tensor_uid"))
        y = tensors.get(outputs.get("y_tensor_uid"))
    elif direction == "B":
        y = tensors.get(inputs.get("dy_tensor_uid"))
        w = tensors.get(inputs.get("w_tensor_uid"))
        x = tensors.get(outputs.get("dx_tensor_uid"))
    else:  # "W"
        x = tensors.get(inputs.get("x_tensor_uid"))
        y = tensors.get(inputs.get("dy_tensor_uid"))
        w = tensors.get(outputs.get("dw_tensor_uid"))

    if x is None or w is None or y is None:
        return None

    x_dims = [int(d) for d in x.get("dims") or ()]
    w_dims = [int(d) for d in w.get("dims") or ()]
    y_dims = [int(d) for d in y.get("dims") or ()]
    if len(x_dims) < 4 or len(w_dims) < 4 or len(y_dims) < 4:
        return None

    x_strides = [int(s) for s in x.get("strides") or ()]
    w_strides = [int(s) for s in w.get("strides") or ()]
    y_strides = [int(s) for s in y.get("strides") or ()]

    n_batch, c_in = x_dims[0], x_dims[1]
    k_out, c_per_group = w_dims[0], w_dims[1]
    groups = c_in // c_per_group if c_per_group > 0 else 1

    pre_pad = tuple(int(v) for v in (params.get("pre_padding") or ()))
    post_pad = tuple(int(v) for v in (params.get("post_padding") or ()))
    stride = tuple(int(v) for v in (params.get("stride") or ()))
    dilation = tuple(int(v) for v in (params.get("dilation") or ()))

    lx, x_packed = infer_miopen_layout(x_dims, x_strides)
    lw, w_packed = infer_miopen_layout(w_dims, w_strides)
    ly, y_packed = infer_miopen_layout(y_dims, y_strides)

    if (lx == lw == ly == "NCHW") or (lx == lw == ly == "NCDHW"):
        layout_part = lx
    else:
        layout_part = f"{lx}-{lw}-{ly}"

    dtype_part = _encode_dtypes(
        x.get("data_type"), w.get("data_type"), y.get("data_type")
    )

    parts = [
        str(c_in),
        "-".join(str(d) for d in x_dims[2:]),
        "x".join(str(d) for d in w_dims[2:]),
        str(k_out),
        "-".join(str(d) for d in y_dims[2:]),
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
    if not x_packed and x_strides:
        optional.append("_si_" + "-".join(str(s) for s in x_strides))
    if not y_packed and y_strides:
        optional.append("_so_" + "-".join(str(s) for s in y_strides))
    if not w_packed and w_strides:
        optional.append("_sw_" + "-".join(str(s) for s in w_strides))
    if optional:
        key += "".join(optional)

    node_types = tuple(str(n.get("type") or "") for n in (graph.get("nodes") or []))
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


def miopen_batchnorm_db_key(
    graph: Mapping[str, Any], node: Mapping[str, Any]
) -> Optional[str]:
    """Return a MIOpen BatchNorm problem key for one BatchNorm node."""
    node_type = str(node.get("type") or "")
    if node_type not in _BATCHNORM_NODE_TYPES:
        return None
    tensors = {
        t.get("uid"): t for t in (graph.get("tensors") or []) if isinstance(t, Mapping)
    }
    inputs = node.get("inputs") or {}
    x = tensors.get(inputs.get("x_tensor_uid"))
    scale = tensors.get(inputs.get("scale_tensor_uid"))
    if x is None:
        return None
    dims = [int(d) for d in x.get("dims") or ()]
    strides = [int(s) for s in x.get("strides") or ()]
    layout, packed = infer_miopen_layout(dims, strides)
    layout_str = layout if packed else f"{layout}_s{'x'.join(str(s) for s in strides)}"
    x_dt = _miopen_dtype_tag(x.get("data_type"))
    scale_dt = _miopen_dtype_tag(scale.get("data_type") if scale is not None else None)
    return (
        f"{node_type}:{'x'.join(str(d) for d in dims)}:{layout_str}:{x_dt}:{scale_dt}"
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
    if not reasons:
        reasons.append("different_graph_attributes")

    if len(canonical_keys) == 1:
        kind = "canonical_duplicate"
    elif all(r in {"standalone_vs_fused", "canonical_duplicate"} for r in reasons):
        kind = "standalone_vs_fused"
    else:
        kind = "semantic_collision"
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
    bn_groups: Dict[str, List[GraphEntry]] = defaultdict(list)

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
                bn_groups[bn_key].append(entry)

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
            canonical_keys = {e.canonical_key for e in group}
            kind = (
                "canonical_duplicate"
                if len(canonical_keys) == 1
                else "semantic_collision"
            )
            reasons = (
                ("canonical_duplicate",)
                if kind == "canonical_duplicate"
                else ("different_graph_attributes",)
            )
            bn_collisions.append(
                MiopenCollision(
                    miopen_key=key,
                    kind=kind,
                    reasons=reasons,
                    entries=tuple(group),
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

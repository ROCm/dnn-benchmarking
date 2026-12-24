# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Read the dropout attributes of SDPA nodes without importing torch.

The suite runner, the tuned child and the buffer manager use this module, so
it must stay importable on the hipDNN path. The PyTorch handler reads dropout
through the same functions.
"""

from contextlib import contextmanager
from typing import Any, Dict, NamedTuple, Optional, Tuple

from ..common.exceptions import UnsupportedGraphError
from ..graph.loader import tensors_by_uid
from ..graph.tensor_info import TensorInfo
from ..graph.varlen import has_varlen_source, node_value, sdpa_operands


class SdpaDropout(NamedTuple):
    """The dropout attributes of one SDPA node.

    A field is None when its key is absent or JSON null. A probability of 0.0
    stays 0.0: hipDNN reads a non-null 0 as "no dropout", and a null as "not
    given".
    """

    probability: Optional[float]
    seed_uid: Optional[int]
    offset_uid: Optional[int]
    mask_uid: Optional[int]  # dropout_mask_tensor_uid
    scale_uid: Optional[int]  # dropout_scale_tensor_uid
    scale_inv_uid: Optional[int]  # dropout_scale_inv_tensor_uid (backward nodes)
    rng_dump_uid: Optional[int]  # rng_dump_tensor_uid (forward outputs)


class RngDump(NamedTuple):
    """The ``rng_dump`` output of a Philox dropout forward node."""

    uid: int
    probability: float


class RngDumpGraph(NamedTuple):
    graph: Dict[str, Any]
    outputs: Tuple[TensorInfo, ...]


_DUMP_PORT = "rng_dump_tensor_uid"
_FORWARD = "SdpaAttributes"

# The lookup order of pytorch_ops/_common.py (_node_param, _optional_uid). A
# null value counts as absent, and the search goes on to the next place.
# _optional_uid's own sections are ("inputs", "outputs"); its fallback
# (_node_uid) always also checks "attributes" then "parameters", so every
# optional uid lookup -- not just this one -- sees all four sections in this
# order.
_PARAM_SECTIONS = ("parameters", "attributes", "inputs", "outputs")
_UID_SECTIONS = ("inputs", "outputs", "attributes", "parameters")


def _uid(node: Dict[str, Any], key: str) -> Optional[int]:
    value = node_value(node, key, _UID_SECTIONS)
    return None if value is None else int(value)


def read_dropout(node: Dict[str, Any]) -> SdpaDropout:
    """Read the dropout attributes of one SDPA node."""
    probability = node_value(node, "dropout_probability", _PARAM_SECTIONS)
    return SdpaDropout(
        probability=None if probability is None else float(probability),
        seed_uid=_uid(node, "seed_tensor_uid"),
        offset_uid=_uid(node, "offset_tensor_uid"),
        mask_uid=_uid(node, "dropout_mask_tensor_uid"),
        scale_uid=_uid(node, "dropout_scale_tensor_uid"),
        scale_inv_uid=_uid(node, "dropout_scale_inv_tensor_uid"),
        rng_dump_uid=_uid(node, "rng_dump_tensor_uid"),
    )


def find_rng_dumps(graph_json: Dict[str, Any]) -> Tuple[RngDump, ...]:
    dumps = []
    for node in graph_json.get("nodes") or []:
        if node.get("type") == _FORWARD:
            dropout = read_dropout(node)
            if dropout.rng_dump_uid is not None and dropout.probability is not None:
                dumps.append(RngDump(dropout.rng_dump_uid, dropout.probability))
    return tuple(dumps)


def _dense_dump_dims(node, tensors):
    operands = sdpa_operands(node)
    if not operands.is_paged and not has_varlen_source(node, tensors):
        q = (tensors.get(operands.q) or {}).get("dims") or ()
        k = (tensors.get(operands.k) or {}).get("dims") or ()
        if (
            len(q) == len(k) == 4
            and all(type(dim) is int and dim > 0 for dim in (*q, *k))
            and q[0] == k[0]
            and q[1] % k[1] == 0
            and q[3] == k[3]
        ):
            return [q[0], q[1], q[2], k[2]]
    name = node.get("name") or _FORWARD
    raise UnsupportedGraphError(f"SDPA node '{name}' has no dense rng_dump layout")


def synthesize_rng_dumps(graph_json: Dict[str, Any]) -> Optional[RngDumpGraph]:
    nodes = graph_json.get("nodes") or []
    added = []
    for index, node in enumerate(nodes):
        if node.get("type") != _FORWARD:
            continue
        dropout = read_dropout(node)
        if not (
            dropout.probability is not None
            and 0 < dropout.probability < 1
            and dropout.seed_uid is not None
            and dropout.offset_uid is not None
            and dropout.mask_uid is None
            and dropout.scale_uid is None
            and dropout.rng_dump_uid is None
        ):
            continue
        if not added:
            tensors = tensors_by_uid(graph_json)
            used = set(_tensor_uids(graph_json.get("tensors", []))) | tensors.keys()
            used.update(_tensor_uids(nodes))
            new_nodes = list(nodes)
            uid = 1
        dims = _dense_dump_dims(node, tensors)
        while uid in used:
            uid += 1
        _, h, sq, skv = dims
        descriptor = {
            "uid": uid,
            "name": "rng_dump",
            "dims": dims,
            "strides": [h * sq * skv, sq * skv, skv, 1],
            "data_type": "float",
            "virtual": False,
        }
        info = TensorInfo.from_json(descriptor)
        info.is_output = True
        info.producer = _FORWARD
        added.append((descriptor, info))
        new_nodes[index] = {
            **node,
            "outputs": {**(node.get("outputs") or {}), _DUMP_PORT: uid},
        }
        uid += 1
    if not added:
        return None
    return RngDumpGraph(
        {
            **graph_json,
            "nodes": new_nodes,
            "tensors": [*graph_json["tensors"], *(spec for spec, _ in added)],
        },
        tuple(info for _, info in added),
    )


def _tensor_uids(entries):
    for entry in entries:
        for key, value in entry.items():
            if isinstance(value, dict):
                yield from _tensor_uids((value,))
            elif key.endswith(("_tensor_uid", "_tensor_uids")) and value is not None:
                yield from map(int, value if isinstance(value, list) else (value,))


@contextmanager
def rng_dump_pass(make_buffers, inputs, dump_uids, execute, *, prepare=None):
    with make_buffers() as buffers:
        buffers.allocate_all()
        buffers.load_input_data(inputs)
        if prepare is not None:
            prepare(buffers)
        buffers.zero_outputs(nan_uids=dump_uids)
        execute(buffers)
        yield buffers


def backward_philox_skip_reason(graph_json: Dict[str, Any]) -> Optional[str]:
    for node in graph_json.get("nodes") or []:
        if node.get("type") != "SdpaBackwardAttributes":
            continue
        dropout = read_dropout(node)
        if (
            dropout.probability is not None
            and 0.0 < dropout.probability < 1.0
            and dropout.mask_uid is None
            and dropout.scale_uid is None
            and dropout.scale_inv_uid is None
        ):
            return (
                "SDPA Philox backward dropout cannot be validated: "
                "the graph has no rng_dump output to replay the dropout mask."
            )
    return None

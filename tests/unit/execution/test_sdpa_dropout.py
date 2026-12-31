# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Tests for execution.sdpa_dropout (dropout attributes of SDPA nodes)."""

from copy import deepcopy

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from dnn_benchmarking.execution.sdpa_dropout import (
    RngDump,
    find_rng_dumps,
    read_dropout,
    synthesize_rng_dumps,
)
from dnn_benchmarking.graph.loader import GraphLoader
from tests.rocke_graphs import sdpa_graph

_DUMP_UID = 9


def _node(node_type="SdpaAttributes", **sections):
    node = {"name": "sdpa", "type": node_type}
    node.update(sections)
    return node


def _graph(*nodes):
    return {"nodes": list(nodes)}


def _philox(probability, **outputs):
    """A forward node with seed and offset inputs and ``probability``."""
    return _node(
        inputs={"q_tensor_uid": 1, "seed_tensor_uid": 5, "offset_tensor_uid": 6},
        outputs={"o_tensor_uid": 4, **outputs},
        attributes={"dropout_probability": probability},
    )


@pytest.mark.parametrize(
    "node, expected",
    [
        (_node(attributes={}), None),
        (_node(attributes={"dropout_probability": None}), None),
        (_node(attributes={"dropout_probability": 0.0}), 0.0),
        (_node(parameters={"dropout_probability": 0.3}), 0.3),
        (_node(attributes={"dropout_probability": 0.3}), 0.3),
        (_node(inputs={"dropout_probability": 0.3}), 0.3),
        (_node(outputs={"dropout_probability": 0.3}), 0.3),
        (_node(dropout_probability=0.3), 0.3),
        (
            _node(
                parameters={"dropout_probability": 0.2},
                attributes={"dropout_probability": None},
            ),
            0.2,
        ),
        (
            _node(
                parameters={"dropout_probability": None},
                attributes={"dropout_probability": 0.2},
            ),
            0.2,
        ),
    ],
    ids=[
        "absent",
        "null",
        "zero",
        "parameters",
        "attributes",
        "inputs",
        "outputs",
        "top_level",
        "parameters_over_null_attributes",
        "null_parameters_does_not_hide_attributes",
    ],
)
def test_null_or_absent_probability_is_not_present(node, expected):
    probability = read_dropout(node).probability

    if expected is None:
        assert probability is None
    else:
        assert probability == expected


@pytest.mark.parametrize(
    "graph, expected",
    [
        (_graph(_philox(None, rng_dump_tensor_uid=_DUMP_UID)), None),
        (_graph(_philox(0.3, rng_dump_tensor_uid=_DUMP_UID)), RngDump(_DUMP_UID, 0.3)),
        (
            _graph(
                _node(
                    inputs={"seed_tensor_uid": 5, "offset_tensor_uid": 6},
                    outputs={"rng_dump_tensor_uid": _DUMP_UID},
                    parameters={"dropout_probability": 0.3},
                )
            ),
            RngDump(_DUMP_UID, 0.3),
        ),
        (
            _graph(
                _node(
                    "SdpaBackwardAttributes",
                    inputs={"seed_tensor_uid": 5, "offset_tensor_uid": 6},
                    outputs={"rng_dump_tensor_uid": _DUMP_UID},
                    parameters={"dropout_probability": 0.3},
                )
            ),
            None,
        ),
    ],
    ids=["null_probability", "probability", "probability_in_parameters", "backward"],
)
def test_find_rng_dump_needs_a_non_null_probability(graph, expected):
    assert find_rng_dumps(graph) == (() if expected is None else (expected,))


def _dense_philox_graph(b, hq, hkv, sq, skv, d, layout):
    graph = sdpa_graph(b=b, hq=hq, hkv=hkv, s=sq, d=d, dropout_probability=0.5)
    for tensor in graph["tensors"]:
        b, h, s, d = tensor["dims"]
        s = skv if tensor["uid"] in (2, 3) else s
        tensor["dims"] = [b, h, s, d]
        tensor["strides"] = {
            "bshd": [s * h * d, d, h * d, 1],
            "bhsd": [h * s * d, s * d, d, 1],
            "padded": [h * s * (d + 3), s * (d + 3), d + 3, 1],
        }[layout]
    inputs = graph["nodes"][0]["inputs"]
    for uid, port in ((5, "seed"), (6, "offset")):
        inputs[f"{port}_tensor_uid"] = uid
        graph["tensors"].append(
            {"uid": uid, "dims": [1, 1, 1, 1], "data_type": "int64"}
        )
    return graph


@settings(derandomize=True)
@given(
    b=st.integers(1, 3),
    hkv=st.integers(1, 4),
    group=st.integers(1, 4),
    sq=st.integers(1, 11),
    skv=st.integers(1, 13),
    d=st.integers(1, 8),
    used=st.sets(st.integers(7, 25), max_size=12),
    layout=st.sampled_from(["bshd", "bhsd", "padded"]),
)
def test_synthetic_dump_has_unique_uid_and_packed_score_layout(
    b, hkv, group, sq, skv, d, used, layout
):
    hq = group * hkv
    graph = _dense_philox_graph(b, hq, hkv, sq, skv, d, layout)
    graph["tensors"] += [
        {"uid": uid, "dims": [1], "data_type": "float", "virtual": True}
        for uid in sorted(used)
    ]
    graph["nodes"] *= 2
    original = deepcopy(graph)

    synthesis = synthesize_rng_dumps(graph)

    expected = np.empty((b, hq, sq, skv), np.float32)
    outputs = GraphLoader().extract_tensor_info(synthesis.graph)
    uids = {dump.uid for dump in find_rng_dumps(synthesis.graph)}
    assert graph == original
    assert len(uids) == 2
    assert uids.isdisjoint(t["uid"] for t in graph["tensors"])
    for info in (t for t in outputs if t.uid in uids):
        assert info.is_output and info.dtype.name == "float"
        assert tuple(info.dims) == expected.shape
        assert tuple(info.strides) == tuple(
            s // expected.itemsize for s in expected.strides
        )


@pytest.mark.parametrize("probability", [None, 0.0, 0.5])
def test_synthesis_does_not_replace_an_existing_dump(probability):
    graph = _graph(_philox(probability, rng_dump_tensor_uid=_DUMP_UID))
    assert synthesize_rng_dumps(graph) is None


@pytest.mark.parametrize(
    "node",
    [
        _philox(None),
        _philox(0.0),
        _node(inputs={"seed_tensor_uid": 5}, attributes={"dropout_probability": 0.5}),
        _node(
            inputs={"dropout_mask_tensor_uid": 5, "dropout_scale_tensor_uid": 6},
            attributes={"dropout_probability": 0.5},
        ),
    ],
)
def test_synthesis_does_not_add_a_dump_for_other_dropout_forms(node):
    assert synthesize_rng_dumps(_graph(node)) is None

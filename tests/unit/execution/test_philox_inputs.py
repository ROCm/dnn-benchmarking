import hashlib
import json
import tracemalloc

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from dnn_benchmarking.config.benchmark_config import INPUT_RECIPE_CHOICES
from dnn_benchmarking.execution.buffer_manager import (
    _decode,
    _encode,
    input_fingerprint,
    make_input_spec,
)
from dnn_benchmarking.execution.philox import TABLE_SIZE, philox_word
from dnn_benchmarking.graph.tensor_info import TensorInfo, VarlenLayout


u64 = st.integers(0, 2**64 - 1)
dtypes = st.sampled_from(
    [
        "half",
        "bfloat16",
        "float",
        "double",
        "fp8_e4m3",
        "fp8_e5m2",
        "fp8_e8m0",
        "fp8_e4m3_fnuz",
        "fp8_e5m2_fnuz",
        "int8",
        "uint8",
        "int32",
        "int64",
        "boolean",
    ]
)
recipes = st.sampled_from(INPUT_RECIPE_CHOICES)


@pytest.mark.parametrize(
    "seed,uid,index,expected",
    [
        (0, 0, 0, 0x6627E8D5),
        (2**64 - 1, 2**64 - 1, 2**64 - 1, 0x408F276D),
        (0x299F31D0A4093822, 0x0370734413198A2E, 0x85A308D3243F6A88, 0xD16CFE09),
    ],
)
def test_philox_matches_random123_reference_vectors(seed, uid, index, expected):
    assert philox_word(seed, uid, np.array([index], np.uint64))[0] == expected


@settings(derandomize=True, deadline=None, max_examples=40)
@given(u64, u64, st.lists(u64, min_size=2, max_size=64))
def test_philox_word_does_not_depend_on_batch_order(seed, uid, positions):
    given_positions = np.array(positions, dtype=np.uint64)
    words = philox_word(seed, uid, given_positions)
    independent = np.concatenate(
        [philox_word(seed, uid, given_positions[i : i + 1]) for i in range(len(words))]
    )
    np.testing.assert_array_equal(words, independent)
    np.testing.assert_array_equal(
        words[::-1], philox_word(seed, uid, given_positions[::-1])
    )


@pytest.mark.parametrize("recipe", INPUT_RECIPE_CHOICES)
@settings(derandomize=True, deadline=None, max_examples=20)
@given(dtypes, u64)
def test_recipe_tables_hold_device_words(recipe, dtype, seed):
    info = TensorInfo(7, "data", [31], [], dtype, False)
    spec = make_input_spec([info], seed, recipe=recipe)
    table = spec.table(info)
    entries = 1 if recipe == "zeros" else TABLE_SIZE
    assert table.nbytes == info.element_size * entries
    assert table.size == entries
    assert np.isfinite(_decode(table, info.dtype)).all()
    assert _encode(_decode(table, info.dtype), info.dtype).tobytes() == table.tobytes()
    if dtype == "fp8_e8m0" and recipe == "zeros":
        assert table[0] == 127
    elif recipe == "zeros" or info.dtype.numpy.kind in "iub":
        assert not table.any()
    else:
        assert np.unique(table).size > 1


def _layout(kind, width, dtype):
    if kind == "ragged":
        info = TensorInfo(
            13,
            "q",
            [2, 2, width, 3],
            [0, 3, 6, 1],
            dtype,
            False,
            ragged_offset_tensor_uid=9,
        )
        info.varlen = VarlenLayout((width - 1, 1), (0, width * 6), (width + 2) * 6)
    elif kind == "strided":
        info = TensorInfo(13, "x", [2, width, 3], [3, 8, 1], dtype, False)
    elif kind == "broadcast":
        info = TensorInfo(13, "x", [2, width, 3], [0, 1, width + 1], dtype, False)
    else:
        info = TensorInfo(13, "x", [2, width, 3], [], dtype, False)
    return info


def _mask_graph(uid):
    return {
        "nodes": [
            {"type": "SdpaAttributes", "inputs": {"dropout_mask_tensor_uid": uid}}
        ]
    }


_layouts = st.sampled_from(["packed", "strided", "broadcast", "ragged"])


@settings(derandomize=True, deadline=None, max_examples=48)
@given(_layouts, st.integers(2, 17), dtypes, u64, st.booleans())
def test_layout_places_logical_values_at_engine_addresses(
    kind, width, dtype, seed, dropout
):
    info = _layout(kind, width, dtype)
    spec = make_input_spec([info], seed, _mask_graph(info.uid) if dropout else None)
    raw = _decode(spec.words(info), info.dtype)
    logical = spec.logical(info)
    for coord in np.ndindex(*info.dims):
        if info.varlen:
            batch, _, token, _ = coord
            if token >= info.varlen.lengths[batch]:
                continue
            address = info.varlen.starts[batch] + sum(
                a * b for a, b in zip(coord[1:], info.strides[1:])
            )
        elif info.strides:
            address = sum(a * b for a, b in zip(coord, info.strides))
        else:
            address = np.ravel_multi_index(coord, info.dims)
        assert raw[address] == logical[coord]
    if dropout and dtype != "fp8_e8m0":
        assert np.isin(logical, [0, 1]).all()


@settings(derandomize=True, deadline=None, max_examples=16)
@given(u64, st.integers(2**32, 2**40), recipes)
def test_fingerprint_has_constant_scratch_space_for_large_inputs(seed, length, recipe):
    data = TensorInfo(13, "data", [length], [], "bfloat16", False)
    scale = TensorInfo(14, "scale", [1], [], "float", False, value=2.0)
    infos = [scale, data]
    spec = make_input_spec(infos, seed, recipe=recipe)
    spec.table(data)
    tracemalloc.start()
    try:
        fingerprint = input_fingerprint(spec, infos)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 2**21
    assert len(fingerprint) == 12
    payload = json.loads(json.dumps(spec.payload()))
    assert len(json.dumps(payload)) < 512
    restored = make_input_spec(infos, seed, recipe=recipe, payload=payload)
    assert input_fingerprint(restored, infos[::-1]) == fingerprint
    restored.controls[14][0] = 4.0
    assert input_fingerprint(restored, infos) != fingerprint
    bigger = TensorInfo(13, "data", [length + 1], [], "bfloat16", False)
    assert input_fingerprint(spec, [scale, bigger]) != fingerprint


def test_fingerprint_uses_first_strided_and_last_encoded_bytes():
    info = TensorInfo(13, "data", [10001], [], "half", False)
    spec = make_input_spec([info], 92, recipe="legacy")
    raw = spec.words(info).tobytes()
    digest = hashlib.sha256(b"v2:legacy:92|13:[10001]:[]:half:")
    digest.update(raw[:4096])
    digest.update(raw[:: len(raw) // 4096][:4096])
    digest.update(raw[-4096:])
    assert input_fingerprint(spec, [info]) == digest.hexdigest()[:12]

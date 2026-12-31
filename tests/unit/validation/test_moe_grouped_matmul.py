import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from dnn_benchmarking.common.exceptions import UnsupportedGraphError
from dnn_benchmarking.execution.buffer_manager import make_input_spec
from dnn_benchmarking.graph.loader import GraphLoader
from dnn_benchmarking.validation import ReferenceProviderRegistry

pytest.importorskip("torch")


def _graph(
    token,
    rhs,
    offsets,
    output_shape,
    *,
    mode=None,
    index=None,
    slots=None,
    dtype="float",
):
    backward = mode is None
    node = {
        "type": (
            "MoeGroupedMatmulBwdAttributes"
            if backward
            else "MoeGroupedMatmulAttributes"
        ),
        "inputs": {
            "token_tensor_uid": 1,
            "doutput_tensor_uid" if backward else "weight_tensor_uid": 2,
            "first_token_offset_tensor_uid": 3,
        },
        "outputs": {"dweight_tensor_uid" if backward else "output_tensor_uid": 4},
    }
    if not backward:
        node["mode"] = mode
    data = {1: token, 2: rhs, 3: np.asarray(offsets, dtype=np.int32).reshape(-1, 1, 1)}
    if index is not None:
        node["inputs"]["token_index_tensor_uid"] = 5
        data[5] = np.asarray(index, dtype=np.int32).reshape(1, -1, 1)
    if slots is not None:
        node["inputs"]["token_ks_tensor_uid"] = 6
        node["inputs"]["top_k"] = 2
        data[6] = np.asarray(slots, dtype=np.int32).reshape(1, -1, 1)
    specs = [
        {
            "uid": uid,
            "dims": list(values.shape),
            "strides": [stride // values.itemsize for stride in values.strides],
            "data_type": "int32" if values.dtype == np.int32 else dtype,
        }
        for uid, values in data.items()
    ]
    specs.append({"uid": 4, "dims": list(output_shape), "data_type": dtype})
    return {"nodes": [node], "tensors": specs}, data


def _reference(graph, data):
    provider = ReferenceProviderRegistry.get_provider("pytorch")
    assert provider.supports_graph(graph)
    return provider.compute_reference(graph, data)[4].data


def test_data_gradient_uses_transposed_expert_weights():
    dy = np.array([[[1, 2], [3, -1], [-2, 4]]], dtype=np.float32)
    weights = np.array(
        [[[1, 0], [0, 1], [2, 3]], [[2, -1], [0, 4], [1, 1]]], dtype=np.float32
    )
    graph, data = _graph(
        dy, weights.transpose(0, 2, 1), [0, 2], (1, 3, 3), mode="NONE", dtype="bfloat16"
    )
    np.testing.assert_array_equal(
        _reference(graph, data), [[[1, 2, 8], [3, -1, 3], [-8, 16, 2]]]
    )


def test_single_expert_routes_both_groups_through_the_last_row():
    token = np.array([[[1], [2], [3], [4]]], dtype=np.float32)
    weight = np.array([[[2]]], dtype=np.float32)
    graph, data = _graph(token, weight, [0, 2], (1, 4, 1), mode="NONE")

    np.testing.assert_array_equal(_reference(graph, data), [[[2], [4], [6], [8]]])


@pytest.mark.parametrize("offset_count", [2, 3])
def test_generated_data_gradient_routes_rows_across_experts(offset_count):
    dy = np.empty((1, 5, 2), dtype=np.float32)
    weights = np.empty((2, 3, 2), dtype=np.float32).transpose(0, 2, 1)
    graph, _ = _graph(dy, weights, [0] * offset_count, (1, 5, 3), mode="NONE")
    infos = GraphLoader().extract_tensor_info(graph)
    spec = make_input_spec(infos, 42, graph)
    data = spec.host_data(infos, graph)
    expected = np.concatenate(
        (data[1][0, :2] @ data[2][0], data[1][0, 2:] @ data[2][1]), axis=0
    )
    np.testing.assert_allclose(_reference(graph, spec)[0], expected, atol=1e-6)


@pytest.mark.parametrize(
    "mode,index,slots,expected",
    [
        (1, [2, 0, 1, 1, -1], None, [[[60], [20], [-10], [-10], [0]]]),
        (
            "SCATTER",
            [1, 0, 1, 0, -1],
            [1, 0, 0, 1, -1],
            [[[40], [-20], [-15], [20], [0]]],
        ),
    ],
)
def test_routing_ignores_inactive_indices(mode, index, slots, expected):
    token = np.array(
        [[[10], [20], [30]] if slots is None else [[10], [20], [30], [40], [99]]],
        dtype=np.float32,
    )
    weight = np.array([[[2]], [[-0.5]]], dtype=np.float32)
    graph, data = _graph(
        token, weight, [0, 2, 4], (1, 5, 1), mode=mode, index=index, slots=slots
    )
    np.testing.assert_array_equal(_reference(graph, data), expected)


def test_weight_gradient_accumulates_groups_before_rounding_to_bfloat16():
    token = np.array([[[1], [1], [1], [1]]], dtype=np.float32)
    dy = np.array([[[256, 256], [1, 1], [-256, 0], [8, 9]]], dtype=np.float32)
    graph, data = _graph(token, dy, [0, 1, 1, 2, 2, 3, 3], (2, 1, 2), dtype="bfloat16")
    np.testing.assert_array_equal(_reference(graph, data), [[[1, 256]], [[0, 0]]])


@settings(derandomize=True)
@given(
    experts=st.integers(1, 4),
    capacity=st.integers(1, 10),
    hidden=st.integers(1, 4),
    width=st.integers(1, 4),
    explicit=st.booleans(),
    cases=st.data(),
)
def test_weight_gradient_sums_token_outer_products(
    experts, capacity, hidden, width, explicit, cases
):
    explicit = explicit and experts > 1
    group_count = experts * cases.draw(st.integers(1, 3))
    active_rows = cases.draw(st.integers(0, capacity)) if explicit else capacity
    owners = sorted(
        cases.draw(
            st.lists(
                st.integers(0, group_count - 1),
                min_size=active_rows,
                max_size=active_rows,
            )
        )
    )
    offsets = [owners.count(group) for group in range(group_count)]
    offsets = np.cumsum([0, *offsets])
    token = (
        np.arange(capacity * hidden, dtype=np.float32).reshape(1, hidden, capacity) % 7
        - 3
    ).transpose(0, 2, 1)
    dy = (
        np.arange(capacity * width, dtype=np.float32).reshape(1, capacity, width) % 5
        - 2
    )
    graph, data = _graph(
        token, dy, offsets if explicit else offsets[:-1], (experts, hidden, width)
    )
    expected = np.zeros((experts, hidden, width), dtype=np.float32)
    for row, owner in enumerate(owners):
        expected[owner % experts] += np.outer(token[0, row], dy[0, row])
    np.testing.assert_array_equal(_reference(graph, data), expected)


@pytest.mark.parametrize("offsets", [[1, 2], [0, 3, 2], [0, 1, 5]])
def test_weight_gradient_declines_invalid_offsets(offsets):
    token = np.ones((1, 4, 1), dtype=np.float32)
    graph, data = _graph(token, token, offsets, (2, 1, 1))
    with pytest.raises(UnsupportedGraphError):
        _reference(graph, data)


def test_generated_scatter_routes_each_row_to_a_unique_slot():
    token = np.empty((1, 5, 1), dtype=np.float32)
    weight = np.empty((2, 1, 1), dtype=np.float32)
    graph, _ = _graph(
        token,
        weight,
        [0, 0, 0],
        (1, 5, 1),
        mode="SCATTER",
        index=[0] * 5,
        slots=[0] * 5,
    )
    infos = GraphLoader().extract_tensor_info(graph)
    spec = make_input_spec(infos, 49, graph)
    data = spec.host_data(infos, graph)
    np.testing.assert_array_equal(data[3].ravel(), [0, 2, 5])
    destinations = (data[5] * 2 + data[6]).ravel()
    np.testing.assert_array_equal(np.sort(destinations), np.arange(5))
    expert = np.array([0, 0, 1, 1, 1])
    np.testing.assert_array_equal(
        _reference(graph, spec)[0, destinations, 0],
        data[1][0, :, 0] * data[2][expert, 0, 0],
    )

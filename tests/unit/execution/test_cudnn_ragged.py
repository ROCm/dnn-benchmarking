from dataclasses import replace
from itertools import accumulate, product

import numpy as np
import pytest
from hypothesis import given, strategies as st

from dnn_benchmarking.common.exceptions import UnsupportedGraphError
from dnn_benchmarking.config import SuiteConfig, ValidationConfig
from dnn_benchmarking.execution.correctness import check_correctness
from dnn_benchmarking.execution.cudnn_graph import translate
from dnn_benchmarking.graph.loader import GraphLoader
from dnn_benchmarking.graph.tensor_info import TensorInfo, VarlenLayout
from dnn_benchmarking.graph.varlen import resolve_varlen_layouts
from dnn_benchmarking.validation import ReferenceOutput


def _graph(multiplier=8, stats_strides=(32, 16, 1, 1)):
    def tensor(uid, dims, strides, dtype, **attrs):
        return dict(uid=uid, dims=dims, strides=list(strides), data_type=dtype, **attrs)

    data = [
        tensor(
            uid,
            [2, 2, 8, 4],
            (64, 4, 8, 1),
            "half",
            ragged_offset_tensor_uid=6,
            ragged_offset_multiplier=multiplier,
        )
        for uid in range(1, 5)
    ]
    stats = tensor(
        5,
        [2, 2, 8, 1],
        stats_strides,
        "float",
        ragged_offset_tensor_uid=7,
    )
    control = [
        tensor(uid, [3 if uid < 8 else 2, 1, 1, 1], (1, 1, 1, 1), "int32")
        for uid in range(6, 10)
    ]
    return {
        "tensors": [*data, stats, *control],
        "nodes": [
            {
                "type": "SdpaAttributes",
                "inputs": {
                    "q_tensor_uid": 1,
                    "k_tensor_uid": 2,
                    "v_tensor_uid": 3,
                    "seq_len_q_tensor_uid": 8,
                    "seq_len_kv_tensor_uid": 9,
                },
                "outputs": {"o_tensor_uid": 4, "stats_tensor_uid": 5},
                "attributes": {"padding_mask": True},
            }
        ],
    }


@given(multiplier=st.sampled_from([1, 2, 4, 8, 16]), head_major=st.booleans())
def test_translate_keeps_exact_ragged_descriptors(multiplier, head_major):
    pytest.importorskip("torch")
    fe = pytest.importorskip("cudnn")
    stats_strides = (32, 16, 1, 1) if head_major else (16, 1, 2, 1)
    graph = _graph(multiplier, stats_strides)
    data = {
        6: [0, 32 // multiplier, 80 // multiplier],
        7: [0, 4 * stats_strides[2], 10 * stats_strides[2]],
        8: [2, 3],
        9: [2, 3],
    }
    infos = resolve_varlen_layouts(
        GraphLoader().extract_tensor_info(graph), graph, data
    )
    op = translate(graph, fe, tensor_infos=infos).nodes[0]
    for descriptor in (*op.inputs.values(), *op.outputs.values()):
        uid = descriptor.uid
        if 1 <= uid <= 4:
            assert descriptor.ragged_offset.uid == 6
            assert descriptor.ragged_offset_multiplier == multiplier
            assert descriptor.stride == [64, 4, 8, 1]
        if uid == 5:
            assert descriptor.ragged_offset.uid == 7
            assert descriptor.ragged_offset_multiplier == 1
            assert descriptor.stride == list(stats_strides)
    assert op.params["max_total_seq_len_q"] == op.params["max_total_seq_len_kv"] == 10


@pytest.mark.parametrize("strides", [(32, 4, 3, 1), (32, 8, 1, 1)])
def test_translate_declines_incompatible_stats_layout(strides):
    pytest.importorskip("torch")
    fe = pytest.importorskip("cudnn")
    graph = _graph(stats_strides=strides)
    infos = GraphLoader().extract_tensor_info(graph)
    infos = [
        (
            replace(info, varlen=VarlenLayout((2, 3), (0, 32), 80))
            if info.uid == 1
            else info
        )
        for info in infos
    ]
    with pytest.raises(UnsupportedGraphError, match="stats tensor 5"):
        translate(graph, fe, tensor_infos=infos)


@given(
    lengths=st.lists(st.integers(0, 4), min_size=2, max_size=5),
    gap=st.integers(0, 2),
    heads=st.integers(2, 4),
    width=st.integers(1, 4),
    head_major=st.booleans(),
)
def test_packed_valid_rows_round_trip(lengths, gap, heads, width, head_major):
    torch = pytest.importorskip("torch")
    from dnn_benchmarking.execution.cudnn_buffer_manager import CudnnPackedBufferManager

    offsets = tuple(accumulate((n + gap for n in lengths), initial=0))
    pitch = max(offsets[-1], 4) * width + 3
    hs, ts = (pitch, width) if head_major else (width + 1, heads * (width + 1))
    strides = [777, hs, ts, 1]
    dims = [len(lengths), heads, 4, width]
    varlen = VarlenLayout(
        tuple(lengths), tuple(off * ts for off in offsets[:-1]), offsets[-1] * ts
    )
    inp = TensorInfo(
        1,
        "input",
        dims,
        strides,
        "float",
        False,
        ragged_offset_tensor_uid=3,
        varlen=varlen,
    )
    out = replace(inp, uid=2, name="output", is_output=True)
    logical = np.arange(1, np.prod(dims) + 1, dtype=np.float32).reshape(dims)
    expected = np.zeros_like(logical)
    with CudnnPackedBufferManager([inp, out], device="cpu") as buffers:
        buffers.allocate_all()
        buffers.load_input_data({1: logical})
        buffers.zero_outputs()
        packed = buffers.get_tensors()
        assert list(packed[1].shape) == dims
        assert packed[1].stride()[1:] == tuple(strides[1:])
        raw = {
            uid: buf.as_strided((buf.untyped_storage().nbytes() // 4,), (1,))
            for uid, buf in packed.items()
        }
        for batch, length in enumerate(lengths):
            for head, row, feature in product(
                range(heads), range(length), range(width)
            ):
                address = (offsets[batch] + row) * ts + head * hs + feature
                value = logical[batch, head, row, feature]
                assert raw[1][address].item() == value
                raw[2][address] = float(-value)
                expected[batch, head, row, feature] = -value
        assert torch.equal(buffers.get_output_tensor(2), torch.from_numpy(expected))
        np.testing.assert_array_equal(buffers.get_output_data(2), expected)


@pytest.mark.parametrize("batches", [1, 2])
def test_bound_head_major_stats_include_the_full_head_pitch(batches):
    pytest.importorskip("torch")
    from dnn_benchmarking.execution.cudnn_buffer_manager import CudnnPackedBufferManager

    pitch = 16
    starts = tuple(range(0, batches * 2, 2))
    info = TensorInfo(
        1,
        "stats",
        [batches, 2, 4, 1],
        [32, pitch, 1, 1],
        "float",
        False,
        ragged_offset_tensor_uid=2,
        varlen=VarlenLayout((2,) * batches, starts, batches * 2),
    )
    with CudnnPackedBufferManager([info], device="cpu") as buffers:
        buffers.allocate_all()
        bound = buffers.get_tensors()[1]
        span = 1 + sum((n - 1) * s for n, s in zip(bound.shape, bound.stride()))
        assert span >= 2 * pitch
        assert bound.stride()[1:] == (pitch, 1, 1)


def test_packed_validation_counts_only_live_outputs():
    pytest.importorskip("torch")
    from dnn_benchmarking.execution.cudnn_buffer_manager import CudnnPackedBufferManager

    info = TensorInfo(
        1,
        "out",
        [2, 1, 3, 2],
        [6, 2, 2, 1],
        "float",
        False,
        is_output=True,
        ragged_offset_tensor_uid=2,
        varlen=VarlenLayout((1, 2), (0, 4), 8),
    )
    expected = np.full(info.dims, np.nan, dtype=np.float32)
    expected[0, 0, 0] = [10, 11]
    expected[1, 0, :2] = [[12, 13], [14, 15]]
    refs = {1: ReferenceOutput(data=expected, tensor_uid=1)}
    config = SuiteConfig(validation=ValidationConfig(provider="pytorch"))
    with CudnnPackedBufferManager([info], device="cpu") as buffers:
        buffers.allocate_all()
        data = buffers.get_tensors()[1].as_strided((8,), (1,))
        data[0:2] = 10
        data[1] = 11
        for address, value in enumerate(range(12, 16), 4):
            data[address] = value
        data[2:4] = float("nan")
        result = check_correctness(buffers, [info], refs, "pytorch", config)
        assert result.passed and result.n_total == 6
        data[6] = -1
        result = check_correctness(buffers, [info], refs, "pytorch", config)
        assert not result.passed and result.n_mismatch == 1

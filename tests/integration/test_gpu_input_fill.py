from contextlib import ExitStack

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from dnn_benchmarking.execution.buffer_manager import (
    BufferManager,
    initialize_buffer_ring,
    make_input_spec,
)
from dnn_benchmarking.execution.gpu_input_fill import GpuInputFill
from dnn_benchmarking.execution.philox import philox_word
from dnn_benchmarking.graph.tensor_info import TensorInfo, VarlenLayout


@pytest.mark.gpu
def test_hip_device_buffer_ring_copies_strided_inputs():
    hipdnn = pytest.importorskip("hipdnn_frontend")
    if hipdnn.hip_get_device_count() <= 0:
        pytest.skip("No HIP device")
    x = TensorInfo(1, "x", [2, 3], [5, 1], "bfloat16", False)
    y = TensorInfo(2, "y", [2, 3], [4, 1], "float", False, is_output=True)
    expected = np.arange(6, dtype=np.float32).reshape(2, 3)
    with ExitStack() as stack:
        ring = [stack.enter_context(BufferManager([x, y])) for _ in range(3)]
        initialize_buffer_ring(ring, {x.uid: expected})
        assert len({bm.create_variant_pack()[x.uid] for bm in ring}) == len(ring)
        for bm in ring:
            np.testing.assert_array_equal(bm.get_output_data(x.uid), expected)
            np.testing.assert_array_equal(bm.get_output_data(y.uid), np.zeros(y.dims))


@pytest.mark.gpu
@settings(
    derandomize=True,
    deadline=None,
    max_examples=12,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    seed=st.integers(0, 2**64 - 1),
    length=st.integers(3, 31),
    dtype=st.sampled_from(["fp8_e4m3", "half", "bfloat16", "float", "double", "int32"]),
)
@pytest.mark.parametrize("logical", [False, True])
@pytest.mark.parametrize("gapped", [False, True])
def test_native_fill_matches_cpu_bytes(torch_gpu, seed, length, dtype, logical, gapped):
    torch = torch_gpu
    q = TensorInfo(
        1,
        "Q",
        [2, 2, length, 4],
        [0, 4, 9 if gapped else 8, 1],
        dtype,
        False,
        ragged_offset_tensor_uid=9,
    )
    token_stride = q.strides[2]
    q.varlen = VarlenLayout(
        (length - 2, 1), (0, length * token_stride), (length + 2) * token_stride
    )
    k = TensorInfo(2, "K", [7, length], [1, 11], dtype, False)
    v = TensorInfo(3, "V", [4, length], [], dtype, False)
    mask = TensorInfo(4, "mask", [2, 4, length], [0, length, 1], "boolean", False)
    infos = [q, k, v, mask]
    graph = {
        "nodes": [{"type": "SdpaAttributes", "inputs": {"dropout_mask_tensor_uid": 4}}]
    }
    spec = make_input_spec(infos, seed, graph)
    expected = [spec.words(info, logical=logical).tobytes() for info in infos]
    buffers = [
        torch.empty(len(data), device="cuda", dtype=torch.uint8) for data in expected
    ]
    stream = torch.cuda.current_stream().cuda_stream
    with ExitStack() as stack:
        native = GpuInputFill.open(
            stack, "hiprtc" if torch.version.hip else "nvrtc", stream=stream
        )
        if native is None:
            pytest.skip("This GPU does not have a runtime compiler")
        native.fill_many(
            [
                (info, buffer.data_ptr(), spec.table(info))
                for info, buffer in zip(infos, buffers)
            ],
            seed,
            logical=logical,
        )
        for buffer, data in zip(buffers, expected):
            assert buffer.cpu().numpy().tobytes() == data


def _assert_sampled_fill(torch, info, indices, offsets):
    seed = 0x0123456789ABCDEF
    table = make_input_spec([info], seed).table(info)
    buffer = torch.full((info.size_bytes,), 0xFF, device="cuda", dtype=torch.uint8)
    with ExitStack() as stack:
        native = GpuInputFill.open(
            stack,
            "hiprtc" if torch.version.hip else "nvrtc",
            stream=torch.cuda.current_stream().cuda_stream,
        )
        if native is None:
            pytest.skip("This GPU does not have a runtime compiler")
        native.fill_many([(info, buffer.data_ptr(), table)], seed)
    actual = buffer[torch.tensor(offsets, device="cuda")].cpu().numpy()
    expected = table[philox_word(seed, info.uid, indices) & (table.size - 1)]
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.gpu
def test_native_fill_uses_high_index_word(torch_gpu):
    base = 2**32
    info = TensorInfo(
        19,
        "K",
        [2, 1, base, 1],
        [base, 1, 1, 1],
        "fp8_e4m3",
        False,
        ragged_offset_tensor_uid=9,
    )
    info.varlen = VarlenLayout((8, 8), (0, 8), 16)
    indices = np.array([*range(8), *range(base, base + 8)], dtype=np.uint64)
    _assert_sampled_fill(torch_gpu, info, indices, list(range(16)))


@pytest.mark.gpu
def test_native_fill_uses_grid_stride_after_grid_limit(torch_gpu):
    limit = 65535 * 256
    count = limit + 509
    info = TensorInfo(19, "K", [count], [], "fp8_e4m3", False)
    offsets = [0, limit - 1, *range(limit, count)]
    _assert_sampled_fill(torch_gpu, info, np.array(offsets, dtype=np.uint64), offsets)


@pytest.mark.gpu
def test_sdpa_backward_inputs_come_from_device_operands(torch_gpu):
    from dnn_benchmarking.execution.pytorch_buffer_manager import (
        PyTorchCudaBufferManager,
    )

    torch = torch_gpu
    mapping = {
        f"{name}_tensor_uid": uid
        for uid, name in enumerate(("q", "k", "v", "o", "do", "stats"), 1)
    }
    graph = {"nodes": [{"type": "SdpaBackwardAttributes", "inputs": mapping}]}
    shapes = [
        [1, 2, 3, 8],
        [1, 1, 11, 8],
        [1, 1, 11, 8],
        [1, 2, 3, 8],
        [1, 2, 3, 8],
        [1, 2, 3, 1],
    ]
    infos = [
        TensorInfo(uid, str(uid), dims, [], "bfloat16" if uid != 6 else "float", False)
        for uid, dims in enumerate(shapes, 1)
    ]
    spec = make_input_spec(infos, 31, graph)
    with PyTorchCudaBufferManager(infos) as buffers:
        buffers.allocate_all()
        buffers.load_input_data(spec)
        q, k, v, o, do, stats = (
            buffers.get_tensors()[uid].float() for uid in range(1, 7)
        )
        scores = q @ k.transpose(-2, -1)
        torch.testing.assert_close(o, (scores.softmax(-1) @ v).bfloat16().float())
        torch.testing.assert_close(stats, scores.logsumexp(-1, keepdim=True))
        original = spec.logical(infos[4])
        ratios = do.cpu().numpy()[original != 0] / original[original != 0]
        assert np.unique(ratios).size == 1
        assert ratios[0] >= 1

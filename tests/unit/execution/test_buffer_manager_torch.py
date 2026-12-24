# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Tests for the torch storage backend of BufferManager (CPU torch is enough)."""

import ctypes
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from dnn_benchmarking.common.exceptions import ExecutionError
from dnn_benchmarking.config.benchmark_config import MetricsConfig, SuiteConfig
from dnn_benchmarking.execution import buffer_manager, suite_runner
from dnn_benchmarking.execution.buffer_manager import (
    BufferManager,
    _encode_to_storage,
    initialize_buffer_ring,
)
from dnn_benchmarking.execution.pytorch_buffer_manager import PyTorchCudaBufferManager
from dnn_benchmarking.execution.timing import Measurement
from dnn_benchmarking.graph.tensor_info import TensorInfo, VarlenLayout
from dnn_benchmarking.metrics import gpu_smi
from dnn_benchmarking.reporting.reporter import Reporter

torch = pytest.importorskip("torch")


def _strided(uid: int, data_type: str, is_output: bool) -> TensorInfo:
    # Row stride 4 over 3 columns leaves one padding element per row.
    return TensorInfo(
        uid=uid,
        name=f"t{uid}",
        dims=[2, 3],
        strides=[4, 1],
        data_type=data_type,
        is_virtual=False,
        is_output=is_output,
    )


def _dump(uid: int, data_type: str = "float") -> TensorInfo:
    # A packed [B, Hq, Sq, Skv] rng_dump output.
    return TensorInfo(
        uid=uid,
        name=f"t{uid}",
        dims=[1, 2, 2, 3],
        strides=[12, 6, 3, 1],
        data_type=data_type,
        is_virtual=False,
        is_output=True,
    )


class TestTorchBackend:
    def test_typed_views_match_host_decoding(self) -> None:
        x = _strided(1, "float", is_output=False)
        y = _strided(2, "bfloat16", is_output=True)
        bm = BufferManager([x, y], device="cpu")
        bm.allocate_all()
        x_data = np.arange(6, dtype=np.float32).reshape(2, 3)
        bm.load_input_data({x.uid: x_data})
        out = np.array([[1.0, -2.5, 3.25], [0.5, 4.0, -6.0]], dtype=np.float32)
        bm._write_storage(bm._buffers[y.uid], _encode_to_storage(out, y))

        x_view = bm.get_output_tensor(x.uid)
        y_view = bm.get_output_tensor(y.uid)

        assert x_view.dtype == torch.float32
        assert y_view.dtype == torch.bfloat16
        assert torch.equal(x_view, torch.from_numpy(x_data))
        assert torch.equal(y_view.float(), torch.from_numpy(bm.get_output_data(y.uid)))
        assert torch.equal(y_view.float(), torch.from_numpy(out))

    def test_variant_pack_holds_torch_pointers(self) -> None:
        x = _strided(1, "float", is_output=False)
        bm = BufferManager([x], device="cpu")
        bm.allocate_all()

        pack = bm.create_variant_pack()

        assert pack == {x.uid: bm._buffers[x.uid].data_ptr()}

    def test_zero_outputs_clears_torch_storage(self) -> None:
        y = _strided(2, "float", is_output=True)
        bm = BufferManager([y], device="cpu")
        bm.allocate_all()
        bm._buffers[y.uid].fill_(7)

        bm.zero_outputs()

        assert not bm._buffers[y.uid].any()

    def test_zero_outputs_syncs_torch_before_hipdnn_runs(self, monkeypatch) -> None:
        """zero_() runs on torch's stream and hipDNN on the handle stream; the
        device sync is the only ordering between them."""
        y = _strided(2, "float", is_output=True)
        bm = BufferManager([y], device="cuda")
        calls = []
        bm._buffers[y.uid] = MagicMock(zero_=lambda: calls.append("zero_"))
        monkeypatch.setattr(torch.cuda, "synchronize", lambda: calls.append("sync"))

        bm.zero_outputs()

        assert calls == ["zero_", "sync"]

    def test_zero_outputs_fills_listed_outputs_with_nan(self) -> None:
        x = _strided(1, "float", is_output=False)
        dump = _dump(2)
        y = _strided(3, "float", is_output=True)
        bm = BufferManager([x, dump, y], device="cpu")
        bm.allocate_all()
        x_data = np.arange(6, dtype=np.float32).reshape(2, 3)
        bm.load_input_data({x.uid: x_data})
        bm._buffers[dump.uid].fill_(7)
        bm._buffers[y.uid].fill_(7)

        bm.zero_outputs(nan_uids={dump.uid})

        assert np.isnan(bm.get_output_data(dump.uid)).all()
        assert not bm.get_output_data(y.uid).any()
        np.testing.assert_array_equal(bm.get_output_data(x.uid), x_data)


class TestDeviceBufferBackend:
    def test_get_output_tensor_is_none(self) -> None:
        y = _strided(2, "float", is_output=True)
        bm = BufferManager([y])
        buffer = MagicMock()
        buffer.ptr.return_value = 1234
        bm._buffers[y.uid] = buffer

        assert bm.get_output_tensor(y.uid) is None
        assert bm.create_variant_pack() == {y.uid: 1234}

    @pytest.mark.parametrize(
        "call",
        [
            lambda bm: bm.create_variant_pack(),
            lambda bm: bm.load_input_data({}),
            lambda bm: bm.zero_outputs(),
        ],
        ids=["create_variant_pack", "load_input_data", "zero_outputs"],
    )
    def test_use_before_allocate_all_raises(self, call) -> None:
        bm = BufferManager([_strided(1, "float", is_output=True)])

        with pytest.raises(ExecutionError, match="Buffers not allocated"):
            call(bm)

    def test_zero_outputs_sends_one_nan_bytes_to_each_listed_buffer(self) -> None:
        """DeviceBuffer takes only ``bytes``: the listed buffer gets one NaN
        pattern of its full size, and every other output is zeroed."""
        dump = _dump(2)
        y = _dump(3)
        bm = BufferManager([dump, y])
        dump_buffer, y_buffer = MagicMock(), MagicMock()
        bm._buffers.update({dump.uid: dump_buffer, y.uid: y_buffer})

        bm.zero_outputs(nan_uids={dump.uid})

        dump_buffer.copy_from_host.assert_called_once()
        (data,), _ = dump_buffer.copy_from_host.call_args
        assert isinstance(data, bytes) and len(data) == dump.size_bytes
        assert np.isnan(np.frombuffer(data, dtype="<f4")).all()
        y_buffer.copy_from_host.assert_not_called()
        y_buffer.zeros.assert_called_once()


@pytest.mark.parametrize("device", [None, "cpu"], ids=["device_buffer", "torch"])
def test_zero_outputs_nan_fill_covers_strided_padding(device) -> None:
    """A dump with non-packed strides is filled over its whole storage
    (7 words: 6 elements and 1 padding word), not over its 6 elements."""
    dump = _strided(2, "float", is_output=True)
    bm = BufferManager([dump], device=device)
    written = []
    if device is None:
        bm._buffers[dump.uid] = MagicMock(copy_from_host=written.append)
    else:
        bm.allocate_all()
        bm._buffers[dump.uid].fill_(7)

    bm.zero_outputs(nan_uids={dump.uid})

    if device is None:
        assert len(written) == 1
        words = np.frombuffer(written[0], dtype="<f4")
    else:
        words = bm._buffers[dump.uid].view(torch.float32).numpy()
    assert words.size * 4 == dump.size_bytes
    assert np.isnan(words).all()


def test_zero_outputs_rejects_a_listed_output_that_is_not_float() -> None:
    dump = _dump(2, "bfloat16")
    bm = BufferManager([dump], device="cpu")
    bm.allocate_all()

    with pytest.raises(ValueError):
        bm.zero_outputs(nan_uids={dump.uid})


@pytest.fixture
def hip_copy_cache():
    buffer_manager._hip_device_copy.cache_clear()
    yield
    buffer_manager._hip_device_copy.cache_clear()


@pytest.mark.parametrize(
    "backend", ["hip", "hip-no-runtime", "raw-torch", "logical-torch"]
)
@pytest.mark.parametrize("size", [1, 3])
@pytest.mark.parametrize("reuse_first", [False, True])
def test_ring_populates_bit_identical_inputs(
    backend, size, reuse_first, monkeypatch, hip_copy_cache
):
    class DeviceBuffer:
        def __init__(self, nbytes):
            self.data = ctypes.create_string_buffer(bytes([0xFF]) * nbytes, nbytes)

        def ptr(self):
            return ctypes.addressof(self.data)

        def copy_from_host(self, data):
            ctypes.memmove(self.ptr(), data, len(data))

        def zeros(self):
            ctypes.memset(self.ptr(), 0, len(self.data))

    def device_copy(dst, src, nbytes, kind):
        assert nbytes and kind == 3
        ctypes.memmove(dst, src, nbytes)
        return 0

    monkeypatch.setitem(
        sys.modules, "hipdnn_frontend", SimpleNamespace(DeviceBuffer=DeviceBuffer)
    )
    copy = MagicMock(side_effect=device_copy)
    runtime = None if backend == "hip-no-runtime" else SimpleNamespace(hipMemcpy=copy)
    monkeypatch.setattr(gpu_smi, "_loaded_hip_runtime", lambda: runtime)
    logical = backend == "logical-torch"
    manager = PyTorchCudaBufferManager if logical else BufferManager
    load = manager.load_input_data
    loaded = []

    def counted_load(self, data):
        loaded.append(self)
        return load(self, data)

    monkeypatch.setattr(manager, "load_input_data", counted_load)
    x = _strided(1, "bfloat16", False)
    y = _strided(2, "float", True)
    empty = TensorInfo(3, "empty", [0], [1], "float", False)
    scalar = TensorInfo(4, "scalar", [1], [1], "float", False, value=1.0)
    virtual = TensorInfo(5, "virtual", [1], [1], "float", True)
    ragged = TensorInfo(
        6,
        "ragged",
        [2, 2, 3, 2],
        [0, 2, 4, 1],
        "half",
        False,
        ragged_offset_tensor_uid=7,
        varlen=VarlenLayout((1, 2), (0, 8), 16),
    )
    infos = [x, y, empty, scalar, virtual, ragged]
    inputs = {
        1: np.arange(x.num_elements, dtype=np.float32).reshape(x.dims),
        3: np.empty(0, dtype=np.float32),
        4: np.array([2.0], dtype=np.float32),
        6: np.arange(ragged.num_elements, dtype=np.float16).reshape(ragged.dims),
    }
    device = None if backend.startswith("hip") else "cpu"
    ring = [manager(infos, device=device) for _ in range(size)]
    if reuse_first:
        ring[0].allocate_all()
        ring[0].load_input_data(inputs)
    initialize_buffer_ring(ring, inputs, reuse_first=reuse_first)
    assert loaded == (ring if backend == "hip-no-runtime" else ring[:1])
    assert copy.call_count == (2 * (size - 1) if backend == "hip" else 0)
    for bm in ring:
        if logical:
            values = bm.get_tensors()
            for uid in (1, 3, 4, 6):
                t = values[uid]
                assert torch.equal(t.float(), torch.as_tensor(inputs[uid]).float())
                if t.numel() and bm is not ring[0]:
                    assert t.data_ptr() != ring[0].get_tensors()[uid].data_ptr()
            assert not values[2].any()
            assert 5 not in values
        else:
            pack = bm.create_variant_pack()
            assert set(pack) == {1, 2, 3, 6}
            for info in (x, ragged):
                ptr = pack[info.uid]
                assert (
                    ctypes.string_at(ptr, info.size_bytes)
                    == _encode_to_storage(inputs[info.uid], info).tobytes()
                )
                if bm is not ring[0]:
                    assert ptr != ring[0].create_variant_pack()[info.uid]
            assert ctypes.string_at(pack[2], y.size_bytes) == bytes(y.size_bytes)
    for bm in ring:
        bm.cleanup()


@pytest.mark.parametrize("prepare_needs_memory", [False, True])
def test_multiple_hipdnn_engines_share_filled_backward_inputs(
    prepare_needs_memory, monkeypatch
):
    shapes = [[1, 2, 3, 4]] * 5 + [[1, 2, 3, 1]] + [[1, 2, 3, 4]]
    infos = [
        TensorInfo(uid, str(uid), dims, [], "float", False, uid == 7)
        for uid, dims in enumerate(shapes, 1)
    ]
    node = {
        "type": "SdpaBackwardAttributes",
        "inputs": {
            f"{name}_tensor_uid": uid
            for uid, name in enumerate(("q", "k", "v", "o", "do", "stats"), 1)
        },
        "outputs": {"dq_tensor_uid": 7},
    }
    graph = {
        "nodes": [node],
        "tensors": [
            {"uid": t.uid, "dims": t.dims, "data_type": t.data_type} for t in infos
        ],
    }
    loads, launches, allocations = [], [], []
    inputs = []

    class Buffers(BufferManager):
        def allocate_all(self):
            super().allocate_all()
            allocations.extend(
                weakref.ref(storage) for storage in self._buffers.values()
            )

        def load_input_data(self, data):
            loads.append(1)
            super().load_input_data(data)
            inputs.append(weakref.ref(self._buffers[1]))

    class Engine:
        build_time_ms = 0.0

        def __init__(self, *args):
            pass

        def prepare(self, handle, *, engine_id):
            self.engine = engine_id
            if prepare_needs_memory and engine_id == 2 and inputs[0]() is not None:
                raise RuntimeError("HIP out of memory")

        def benchmark(self, handle, pack, *, variant_packs, rotated_bytes):
            assert len(variant_packs) == 2
            snapshot = [
                tuple(ctypes.string_at(p[t.uid], t.size_bytes) for t in infos[:-1])
                for p in variant_packs
            ]
            assert snapshot[0] == snapshot[1]
            for p in variant_packs:
                size = infos[-1].size_bytes
                assert ctypes.string_at(p[7], size) == bytes(size)
                ctypes.memset(p[7], 0xCD, size)
            launches.append((self.engine, snapshot[0]))
            return Measurement([1.0], [0.1], "events", "hip", "rotate", 1, 1.0)

    def plan(*_):
        return suite_runner.RuntimePlan(
            "hipdnn",
            engine_ids=[1, 2],
            rows=lambda ctx: [
                suite_runner.run_single_provider_engine(
                    ctx, object(), primer, i, str(i), "test", None
                )
                for i in (1, 2)
            ],
            needs_inputs=True,
        )

    primer = SimpleNamespace(prime=lambda *args: None)
    monkeypatch.setattr(suite_runner, "BufferManager", Buffers)
    monkeypatch.setattr(suite_runner, "Executor", Engine)
    monkeypatch.setattr(suite_runner, "hipdnn_input_device", lambda _: "cpu")
    cfg = SuiteConfig(
        cache_mode="rotate", rotate_buffers=2, metrics=MetricsConfig(basic=False)
    )
    result = suite_runner.run_graph(
        Path("bwd.json"), graph, infos, cfg, Reporter(quiet=True), [plan]
    )
    assert [row.status for row in result.results] == ["success", "success"]
    assert len(loads) == (2 if prepare_needs_memory else 1)
    assert [engine for engine, _ in launches] == [1, 2]
    assert launches[0][1] == launches[1][1]
    assert all(storage() is None for storage in allocations)

# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import ctypes
import sys
from enum import IntEnum
from types import SimpleNamespace

import pytest

from dnn_benchmarking.execution.cuda_stall_gate import CudaStallGate
from dnn_benchmarking.execution.timing import _GatedRegionTimer, StallFallbackError


class Status(IntEnum):
    SUCCESS = 0
    LAUNCH_FAILED = 1


@pytest.fixture
def gpu(monkeypatch):
    words = (ctypes.c_uint32 * 2)()
    state = SimpleNamespace(
        words=words,
        complete=False,
        timeout=False,
        failed_arm=False,
        pending=False,
        freed=False,
        unloaded=False,
    )
    ok = Status.SUCCESS

    def launch(*args):
        assert words[0] == words[1] == 0 and not state.pending
        state.pending = True
        return (Status.LAUNCH_FAILED if state.failed_arm else ok,)

    def sync():
        assert words[0] == 1, "a pending CUDA launch must see release before drain"
        if state.timeout:
            words[1] = 1
        state.pending = False
        state.complete = True

    def free(address):
        assert address == ctypes.addressof(words) and not state.pending
        state.freed = True
        return (ok,)

    def unload(module):
        assert not state.pending
        state.unloaded = True
        return (ok,)

    driver = SimpleNamespace(
        CUstream=int,
        cuCtxGetDevice=lambda: (ok, 0),
        CUdevice_attribute=SimpleNamespace(CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY=19),
        cuDeviceGetAttribute=lambda attr, device: (ok, 1),
        cuModuleLoadData=lambda ptx: (ok, 20),
        cuModuleGetFunction=lambda module, key: (ok, 21),
        CU_MEMHOSTALLOC_DEVICEMAP=2,
        cuMemHostAlloc=lambda n, flags: (ok, ctypes.addressof(words)),
        cuMemHostGetDevicePointer=lambda a, f: (ok, a),
        cuLaunchKernel=launch,
        cuMemFreeHost=free,
        cuModuleUnload=unload,
    )
    monkeypatch.setitem(
        sys.modules, "cuda", SimpleNamespace(bindings=SimpleNamespace(driver=driver))
    )
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(driver=driver))
    monkeypatch.setattr(CudaStallGate, "_capability", lambda self: (10, 0))
    stream = SimpleNamespace(cuda_stream=242, synchronize=sync)

    def elapsed():
        sync()
        return 0.125

    def record():
        assert state.pending and words[0] == 0

    events = SimpleNamespace(start=record, stop=record, elapsed_ms=elapsed)
    return state, _GatedRegionTimer(events, CudaStallGate(stream), "CUDA")


def test_staging_releases_before_wait_and_reuses_signal(gpu):
    state, region = gpu
    for _ in range(2):
        _, kernel = region.measure(lambda: None)
        assert kernel == 0.125
    region.close()
    assert state.complete and state.freed and state.unloaded


def test_watchdog_sample_is_rejected(gpu):
    state, region = gpu
    state.timeout = True
    with pytest.raises(StallFallbackError, match="watchdog"):
        region.measure(lambda: None)
    region.close()
    assert state.freed and state.unloaded


@pytest.mark.parametrize("arm", [True, False])
def test_failed_arm_or_enqueue_releases_and_drains(gpu, arm):
    state, region = gpu
    state.failed_arm = arm

    def fail_enqueue():
        raise ValueError("enqueue failed")

    with pytest.raises(StallFallbackError if arm else ValueError):
        try:
            region.measure(fail_enqueue)
        finally:
            region.close()
    assert state.complete and state.freed and state.unloaded

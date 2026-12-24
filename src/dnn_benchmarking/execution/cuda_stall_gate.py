# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CUDA timing gate with a device-side deadline independent of the GIL."""

import ctypes
import warnings

# A stream wait-value packet has no device-side timeout. A Python watchdog
# cannot release one if a native enqueue blocks while holding the GIL. Use
# one GPU thread instead. %globaltimer is the NVIDIA nanosecond timebase;
# 250 ms leaves headroom below common display-driver watchdog limits.
# Acquire/release system-scope accesses pair with the host's aligned store
# to cacheable, device-mapped pinned memory. Timeout is read after stream sync.
_GATE_PTX = b"""\
.version 6.3
.target sm_70
.address_size 64
.visible .entry benchmark_gate(.param .u64 signal_ptr) {
    .reg .u64 %ptr, %start, %now, %elapsed;
    .reg .u32 %signal;
    .reg .pred %ready, %expired;
    ld.param.u64 %ptr, [signal_ptr];
    mov.u64 %start, %globaltimer;
loop:
    mov.u64 %now, %globaltimer;
    sub.u64 %elapsed, %now, %start;
    setp.ge.u64 %expired, %elapsed, 250000000;
    @%expired bra timeout;
    ld.acquire.sys.global.u32 %signal, [%ptr];
    setp.ne.u32 %ready, %signal, 0;
    @%ready bra finish;
    nanosleep.u32 1000;
    bra loop;
timeout:
    st.release.sys.global.u32 [%ptr+4], 1;
finish:
    ret;
}
\0"""


def _checked(result, operation):
    status, *values = result
    if int(status) != 0:
        raise RuntimeError(f"{operation}: {status.name}")
    return values[0] if values else None


class CudaStallGate:
    """One mapped signal and one stream. Do not arm twice without a drain."""

    def __init__(self, torch_stream):
        from cuda.bindings import driver as cu

        self._cu = cu
        self._torch_stream = torch_stream
        self._stream = cu.CUstream(torch_stream.cuda_stream)
        self._pending = False
        self._module = None
        self._host = None
        self._words = None
        major, _ = self._capability()
        if major < 7:
            raise RuntimeError("CUDA staging requires compute capability 7.0 or later")
        device = _checked(cu.cuCtxGetDevice(), "cuCtxGetDevice")
        attr = cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY
        if not _checked(cu.cuDeviceGetAttribute(attr, device), "cuDeviceGetAttribute"):
            raise RuntimeError("CUDA device cannot map host memory")
        try:
            self._module = _checked(cu.cuModuleLoadData(_GATE_PTX), "cuModuleLoadData")
            self._kernel = _checked(
                cu.cuModuleGetFunction(self._module, b"benchmark_gate"),
                "cuModuleGetFunction",
            )
            self._host = _checked(
                cu.cuMemHostAlloc(8, cu.CU_MEMHOSTALLOC_DEVICEMAP), "cuMemHostAlloc"
            )
            self._words = (ctypes.c_uint32 * 2).from_address(int(self._host))
            device_ptr = _checked(
                cu.cuMemHostGetDevicePointer(self._host, 0), "cuMemHostGetDevicePointer"
            )
            self._device_ptr = ctypes.c_uint64(int(device_ptr))
            self._params = (ctypes.c_void_p * 1)(ctypes.addressof(self._device_ptr))
        except BaseException:
            self.close()
            raise

    def _capability(self):
        import torch

        return torch.cuda.get_device_capability(self._torch_stream.device)

    def arm(self):
        if self._pending:
            raise RuntimeError("previous CUDA gate has not drained")
        self._words[1] = 0
        self._words[0] = 0
        # Set pending before launch: even an exception must release and drain.
        self._pending = True
        _checked(
            self._cu.cuLaunchKernel(
                self._kernel,
                1,
                1,
                1,
                1,
                1,
                1,
                0,
                self._stream,
                ctypes.addressof(self._params),
                0,
            ),
            "cuLaunchKernel (timing gate)",
        )

    def release(self):
        if self._pending:
            self._words[0] = 1

    def complete(self):
        """A synchronized stop event proves the gate no longer uses its signal."""
        self._pending = False
        return bool(self._words[1])

    def close(self):
        self.release()
        if self._pending:
            try:
                self._torch_stream.synchronize()
            except Exception as e:
                # Do not free mapped memory or unload code that might still be
                # in use if the driver cannot prove the stream drained.
                warnings.warn(f"CUDA gate could not drain: {e}", RuntimeWarning)
                return
            self._pending = False
        cu = self._cu
        try:
            if self._host is not None:
                _checked(cu.cuMemFreeHost(self._host), "cuMemFreeHost")
                self._host = self._words = None
        finally:
            if self._module is not None:
                _checked(cu.cuModuleUnload(self._module), "cuModuleUnload")
                self._module = None

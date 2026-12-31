# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Share dedicated device allocations between benchmark processes."""

import ctypes as ct
import math
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache


class IpcUnavailable(RuntimeError):
    pass


_DTYPE_BYTES = {
    "bool": 1,
    "uint8": 1,
    "int8": 1,
    "int16": 2,
    "int32": 4,
    "int64": 8,
    "float16": 2,
    "bfloat16": 2,
    "float32": 4,
    "float64": 8,
}


class _Handle(ct.Structure):
    _fields_ = [("data", ct.c_ubyte * 64)]


@dataclass(frozen=True)
class IpcDescriptor:
    backend: str
    device: int
    handle: str
    dtype: str
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    offset: int
    nbytes: int

    def __post_init__(self):
        object.__setattr__(self, "shape", tuple(self.shape))
        object.__setattr__(self, "strides", tuple(self.strides))
        if (
            self.backend not in ("hip", "cuda")
            or len(self.handle) != 2 * ct.sizeof(_Handle)
            or len(bytes.fromhex(self.handle)) != ct.sizeof(_Handle)
            or self.dtype not in _DTYPE_BYTES
            or len(self.shape) != len(self.strides)
            or any(
                type(n) is not int or not 0 <= n <= sys.maxsize
                for n in (
                    self.device,
                    self.offset,
                    self.nbytes,
                    *self.shape,
                    *self.strides,
                )
            )
            or any(size == 0 for size in self.shape)
        ):
            raise ValueError("Invalid GPU IPC descriptor")
        last_element = self.offset + sum(
            (size - 1) * stride for size, stride in zip(self.shape, self.strides)
        )
        if (last_element + 1) * _DTYPE_BYTES[self.dtype] > self.nbytes:
            raise ValueError("GPU IPC view exceeds its allocation")


def ipc_enabled() -> bool:
    return sys.platform == "linux" and os.getenv("DNN_BENCH_DISABLE_GPU_IPC") != "1"


class _Runtime:
    def __init__(self, backend, path):
        lib = ct.CDLL(path)
        ptr = ct.c_void_p
        self.alloc = self._function(
            lib, backend + "Malloc", ct.POINTER(ptr), ct.c_size_t
        )
        self.free = self._function(lib, backend + "Free", ptr)
        self.share = self._function(
            lib, backend + "IpcGetMemHandle", ct.POINTER(_Handle), ptr
        )
        self.open = self._function(
            lib, backend + "IpcOpenMemHandle", ct.POINTER(ptr), _Handle, ct.c_uint
        )
        self.close = self._function(lib, backend + "IpcCloseMemHandle", ptr)

    @staticmethod
    def _function(lib, name, *argtypes):
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = ct.c_int

        def call(*args):
            status = fn(*args)
            if status:
                raise IpcUnavailable(f"{name} failed with status {status}")

        return call


@cache
def _runtime(backend, path):
    return _Runtime(backend, path)


def _torch_runtime():
    if not ipc_enabled():
        raise IpcUnavailable("GPU IPC is disabled")
    try:
        import torch

        backend = "hip" if torch.version.hip else "cuda" if torch.version.cuda else None
        if backend is None or not torch.cuda.is_available():
            raise IpcUnavailable("No GPU runtime for IPC")
        wrap = torch._C._construct_storage_from_data_pointer
        return torch, backend, _runtime(backend, torch._C.__file__), wrap
    except (ImportError, OSError, AttributeError, RuntimeError) as exc:
        raise IpcUnavailable(str(exc)) from exc


def _view(torch, wrap, pointer, device, descriptor):
    storage = wrap(pointer.value, device, descriptor.nbytes)
    return torch.empty(0, dtype=getattr(torch, descriptor.dtype), device=device).set_(
        storage, descriptor.offset, descriptor.shape, descriptor.strides
    )


@contextmanager
def export_tensor(tensor):
    torch, backend, runtime, wrap = _torch_runtime()
    dtype = str(tensor.dtype).removeprefix("torch.")
    if (
        tensor.device.type != "cuda"
        or tensor.device.index != torch.cuda.current_device()
        or tensor.layout != torch.strided
        or dtype not in _DTYPE_BYTES
        or not tensor.numel()
    ):
        raise IpcUnavailable("GPU tensor cannot be shared")
    device = tensor.device
    shape = tuple(tensor.shape)
    strides = tuple(math.prod(shape[i + 1 :]) for i in range(len(shape)))
    nbytes = tensor.numel() * tensor.element_size()
    pointer, handle = ct.c_void_p(), _Handle()
    runtime.alloc(ct.byref(pointer), nbytes)
    try:
        try:
            runtime.share(ct.byref(handle), pointer)
            descriptor = IpcDescriptor(
                backend,
                device.index,
                bytes(handle).hex(),
                dtype,
                shape,
                strides,
                0,
                nbytes,
            )
            shared = _view(torch, wrap, pointer, device, descriptor)
            with torch.no_grad():
                shared.copy_(tensor)
            torch.cuda.current_stream(device).synchronize()
        except RuntimeError as exc:
            shared = None
            raise IpcUnavailable(str(exc)) from exc
        del tensor
        yield descriptor, shared
    finally:
        shared = None
        with torch.cuda.device(device):
            runtime.free(pointer)


@contextmanager
def open_tensor(descriptor):
    torch, backend, runtime, wrap = _torch_runtime()
    try:
        if (
            descriptor.backend != backend
            or descriptor.device != torch.cuda.current_device()
        ):
            raise IpcUnavailable("GPU IPC device does not match the current device")
        device = torch.device("cuda", descriptor.device)
        pointer = ct.c_void_p()
        handle = _Handle.from_buffer_copy(bytes.fromhex(descriptor.handle))
        runtime.open(ct.byref(pointer), handle, 1)
    except IpcUnavailable:
        raise
    except RuntimeError as exc:
        raise IpcUnavailable(str(exc)) from exc
    try:
        try:
            shared = _view(torch, wrap, pointer, device, descriptor)
        except RuntimeError as exc:
            raise IpcUnavailable(str(exc)) from exc
        yield shared
    finally:
        shared = None
        with torch.cuda.device(device):
            try:
                torch.cuda.synchronize(device)
            finally:
                runtime.close(pointer)

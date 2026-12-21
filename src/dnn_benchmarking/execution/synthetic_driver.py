# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import ctypes as ct
from ctypes.util import find_library
from functools import partial
from importlib.util import find_spec
import os
from pathlib import Path
import re

from ..common.exceptions import ExecutionError
from .cuda_stall_gate import _GATE_PTX


_P = ct.c_void_p
_I = ct.c_int
_U = ct.c_uint
_Z = ct.c_size_t
_PP = ct.POINTER(_P)
_PI = ct.POINTER(_I)
_PZ = ct.POINTER(_Z)
_PS = ct.POINTER(ct.c_char_p)
_HIP_WALL_CLOCK_RATE = 10017
_HIP_HOST_MAPPED_COHERENT = 0x40000002
_CUDA_HOST_MAPPED = 2


class _HipDevicePropertiesR0600(ct.Structure):
    _fields_ = [
        ("name", ct.c_char * 256),
        ("uuid", ct.c_char * 16),
        ("luid", ct.c_char * 8),
        ("luidDeviceNodeMask", _U),
        ("totalGlobalMem", _Z),
        ("sharedMemPerBlock", _Z),
        ("regsPerBlock", _I),
        ("warpSize", _I),
        ("memPitch", _Z),
        ("threadGridAndClockLimits", _I * 8),
        ("totalConstMem", _Z),
        ("major", _I),
        ("minor", _I),
        ("textureAlignment", _Z),
        ("texturePitchAlignment", _Z),
        ("deviceOverlap", _I),
        ("multiProcessorCount", _I),
        ("kernelExecTimeoutEnabled", _I),
        ("integrated", _I),
        ("canMapHostMemory", _I),
        ("computeMode", _I),
        ("textureLimits", _I * 26),
        ("surfaceLimits", _I * 14),
        ("surfaceAlignment", _Z),
        ("hardwareProperties", _I * 10),
        ("l2CacheSize", _I),
        ("cacheAndThreadLimits", _I * 5),
        ("sharedMemPerMultiprocessor", _Z),
        ("multiprocessorAndMemoryFeatures", _I * 12),
        ("sharedMemPerBlockOptin", _Z),
        ("blockAndPageLimits", _I * 4),
        ("reservedSharedMemPerBlock", _Z),
        ("runtimeFeaturesAndReserved", _I * (13 + 63 + 32)),
        ("gcnArchName", ct.c_char * 256),
        ("maxSharedMemoryPerMultiProcessor", _Z),
        ("clockInstructionRate", _I),
        ("arch", _U),
        ("hdpMemFlushCntl", _P),
        ("hdpRegFlushCntl", _P),
        ("cooperativeLaunchAndAsic", _I * 6),
    ]


def _load(stem, *paths):
    candidates = (*paths, f"lib{stem}.so", find_library(stem))
    errors = []
    for path in dict.fromkeys(filter(None, candidates)):
        try:
            return ct.CDLL(str(path))
        except OSError as exc:
            errors.append(str(exc))
    raise OSError("; ".join(errors))


def _rocm_paths(stem):
    root = os.environ.get("ROCM_PATH")
    if root:
        yield from sorted((Path(root) / "lib").glob(f"lib{stem}.so*"))
    sdk = find_spec("_rocm_sdk_core")
    if sdk is not None:
        for path in sdk.submodule_search_locations or ():
            yield from sorted((Path(path) / "lib").glob(f"lib{stem}.so*"))
    if not root:
        yield from sorted(Path("/opt/rocm/lib").glob(f"lib{stem}.so*"))
    yield f"lib{stem}.so.7"
    yield f"lib{stem}.so.6"


def _nvrtc_paths():
    cuda = Path(os.environ.get("CUDA_PATH", "/usr/local/cuda"))
    yield from sorted((cuda / "lib64").glob("libnvrtc.so*"))
    nvidia = find_spec("nvidia")
    if nvidia is not None:
        for root in nvidia.submodule_search_locations or ():
            for pattern in ("cuda_nvrtc/lib/libnvrtc.so*", "cu*/lib/libnvrtc.so*"):
                yield from sorted(Path(root).glob(pattern), reverse=True)
    yield "libnvrtc.so.13"
    yield "libnvrtc.so.12"
    yield "libnvrtc.so.11.2"


def _load_nvrtc_builtins(lib, major, minor):
    name = getattr(lib, "_name", None)
    if not isinstance(name, (str, os.PathLike)) or not Path(name).is_absolute():
        return None
    directory = Path(name).parent
    candidates = sorted(directory.glob("libnvrtc-builtins.so*"))
    if not candidates:
        candidates = sorted(Path(name).resolve().parent.glob("libnvrtc-builtins.so*"))
    prefix = f"libnvrtc-builtins.so.{major}.{minor}"
    matching = [
        path
        for path in candidates
        if path.name == prefix or path.name.startswith(prefix + ".")
    ]
    if not matching and len(candidates) == 1:
        matching = candidates
    for path in matching:
        try:
            return ct.CDLL(str(path))
        except OSError:
            pass
    return None


def _function(lib, name, *args):
    fn = getattr(lib, name)
    fn.restype = _I
    fn.argtypes = args
    return fn


def _check(status, operation):
    if status:
        raise ExecutionError(f"{operation} failed (status {status})")


def _call(fn, *args):
    _check(fn(*args), fn.__name__)


def _output(fn, typ, *args):
    value = typ()
    _call(fn, ct.byref(value), *args)
    return value.value


class RtcCompiler:
    def __init__(self, backend, lib):
        self.name = backend
        self.lib = lib
        self.version = self._bind("Version", _PI, _PI)
        self.create = self._bind(
            "CreateProgram", _PP, ct.c_char_p, ct.c_char_p, _I, _PS, _PS
        )
        self.compile_program = self._bind("CompileProgram", _P, _I, _PS)
        self.destroy = self._bind("DestroyProgram", _PP)
        self.log_size = self._bind("GetProgramLogSize", _P, _PZ)
        self.log = self._bind("GetProgramLog", _P, _P)
        binary = "Code" if backend == "hiprtc" else "PTX"
        self.image_size = self._bind(f"Get{binary}Size", _P, _PZ)
        self.image = self._bind(f"Get{binary}", _P, _P)
        major, minor = _I(), _I()
        _call(self.version, ct.byref(major), ct.byref(minor))
        self._builtins = (
            _load_nvrtc_builtins(lib, major.value, minor.value)
            if backend == "nvrtc"
            else None
        )
        self.release = f"{major.value}.{minor.value}"
        self.cache_name = f"{backend}{self.release}"

    def _bind(self, name, *args):
        return _function(self.lib, self.name + name, *args)

    def _bytes(self, program, size_fn, read_fn):
        size = _Z()
        _call(size_fn, program, ct.byref(size))
        data = ct.create_string_buffer(size.value)
        _call(read_fn, program, data)
        return data.raw

    def compile(self, source, arch):
        options = (ct.c_char_p * 2)(
            b"--std=c++14", f"--gpu-architecture={arch}".encode()
        )
        program = _P()
        _call(self.create, ct.byref(program), source, b"kernel.cu", 0, None, None)
        try:
            status = self.compile_program(program, len(options), options)
            if status:
                log = self._bytes(program, self.log_size, self.log)
                raise ExecutionError(
                    f"{self.name} compilation failed for {arch} (status {status}): "
                    f"{log.rstrip(bytes(1)).decode(errors='replace').strip()}"
                )
            return self._bytes(program, self.image_size, self.image)
        finally:
            _call(self.destroy, ct.byref(program))


class NativeDriver:
    def __init__(self, lib, compiler, stack, stream=None):
        self.compiler = compiler
        self.is_hip = compiler.name == "hiprtc"
        self.timer = "hip" if self.is_hip else "cuda"
        self.pointer = _P if self.is_hip else ct.c_uint64
        self._lib = lib
        self._prefix = "hip" if self.is_hip else "cu"
        if self.is_hip:
            self._init_hip()
        else:
            self._init_cuda(stack, use_current=stream is not None)
        p = self.pointer
        self._stream_sync = self._bind("StreamSynchronize", _P)
        self.stream = stream
        if stream is None:
            stream_destroy = self._bind(
                "StreamDestroy" if self.is_hip else "StreamDestroy_v2", _P
            )
            stream_create = "StreamCreateWithFlags" if self.is_hip else "StreamCreate"
            self.stream = _output(self._bind(stream_create, _PP, _U), _P, 1)
            stack.callback(_call, stream_destroy, self.stream)
        self._module_load = (
            self._bind("ModuleLoadData", _PP, _P)
            if self.is_hip
            else self._bind("ModuleLoadDataEx", _PP, _P, _U, _P, _PP)
        )
        self._module_unload = self._bind("ModuleUnload", _P)
        self._function = self._bind("ModuleGetFunction", _PP, _P, ct.c_char_p)
        self._launch = self._bind(
            "ModuleLaunchKernel" if self.is_hip else "LaunchKernel",
            _P,
            *([_U] * 7),
            _P,
            _PP,
            _PP,
        )
        self._malloc = self._bind(
            "Malloc" if self.is_hip else "MemAlloc_v2", ct.POINTER(p), _Z
        )
        self._free = self._bind("Free" if self.is_hip else "MemFree_v2", p)
        self._memset = self._bind(
            "MemsetAsync" if self.is_hip else "MemsetD32Async", p, _U, _Z, _P
        )
        self._upload = self._bind(
            "Memcpy" if self.is_hip else "MemcpyHtoD_v2",
            p,
            _P,
            _Z,
            *([_I] if self.is_hip else []),
        )
        self._copy = (
            self._bind("MemcpyAsync", p, p, _Z, _I, _P)
            if self.is_hip
            else self._bind("MemcpyDtoDAsync_v2", p, p, _Z, _P)
        )
        self._zero_bytes = (
            self._memset
            if self.is_hip
            else self._bind("MemsetD8Async", p, ct.c_ubyte, _Z, _P)
        )
        self._mem_info = self._bind(
            "MemGetInfo" if self.is_hip else "MemGetInfo_v2", _PZ, _PZ
        )
        self._event_create = self._bind(
            "EventCreateWithFlags" if self.is_hip else "EventCreate", _PP, _U
        )
        self._event_destroy = self._bind(
            "EventDestroy" if self.is_hip else "EventDestroy_v2", _P
        )
        self._event_record = self._bind("EventRecord", _P, _P)
        self._event_sync = self._bind("EventSynchronize", _P)
        self._event_elapsed = self._bind(
            "EventElapsedTime", ct.POINTER(ct.c_float), _P, _P
        )

    def _bind(self, name, *args):
        return _function(self._lib, self._prefix + name, *args)

    def _init_hip(self):
        _call(self._bind("Init", _U), 0)
        device = _output(self._bind("GetDevice", _PI), _I)
        properties = _HipDevicePropertiesR0600()
        _call(
            self._bind(
                "GetDevicePropertiesR0600", ct.POINTER(_HipDevicePropertiesR0600), _I
            ),
            ct.byref(properties),
            device,
        )
        self.arch = properties.gcnArchName.decode()
        if not re.fullmatch(r"gfx[0-9a-f]+(?::[a-z]+[+-])*", self.arch):
            raise ExecutionError(f"unsupported HIP architecture {self.arch!r}")
        self.model = properties.name.decode(errors="replace")
        self.l2_bytes = properties.l2CacheSize
        self.can_gate = bool(properties.canMapHostMemory)
        clock = _I()
        attribute = self._bind("DeviceGetAttribute", _PI, _I, _I)
        if (
            self.can_gate
            and attribute(ct.byref(clock), _HIP_WALL_CLOCK_RATE, device) == 0
        ):
            self.gate_ticks = clock.value * 250
        else:
            self.gate_ticks = 0
        self.can_gate = self.gate_ticks > 0

    def _init_cuda(self, stack, *, use_current):
        _call(self._bind("Init", _U), 0)
        current = _output(self._bind("CtxGetCurrent", _PP), _P) if use_current else None
        if current:
            device = _output(self._bind("CtxGetDevice", _PI), _I)
        else:
            device = _output(self._bind("DeviceGet", _PI, _I), _I, 0)
        name = ct.create_string_buffer(256)
        _call(self._bind("DeviceGetName", _P, _I, _I), name, len(name), device)
        self.model = name.value.decode(errors="replace")
        get = self._bind("DeviceGetAttribute", _PI, _I, _I)
        major, minor, self.l2_bytes, mapped = (
            _output(get, _I, key, device) for key in (75, 76, 38, 19)
        )
        self.arch = f"compute_{major}{minor}"
        self.can_gate = major >= 7 and bool(mapped)
        if current:
            return
        ctx = _output(self._bind("DevicePrimaryCtxRetain", _PP, _I), _P, device)
        stack.callback(_call, self._bind("DevicePrimaryCtxRelease_v2", _I), device)
        _call(self._bind("CtxPushCurrent_v2", _P), ctx)
        stack.callback(_output, self._bind("CtxPopCurrent_v2", _PP), _P)

    def load(self, image, stack):
        extra = () if self.is_hip else (0, None, None)
        module = _output(self._module_load, _P, image, *extra)
        stack.callback(_call, self._module_unload, module)
        return module

    def function(self, module, name):
        return _output(self._function, _P, module, name.encode())

    def command(self, function, grid, block, args):
        params = (_P * len(args))(*(ct.addressof(arg) for arg in args))
        launch = partial(
            _call, self._launch, function, *grid, *block, 0, self.stream, params, None
        )

        def enqueue(_args=args):
            launch()

        return enqueue

    def alloc(self, size, stack):
        address = _output(self._malloc, self.pointer, size)
        stack.callback(_call, self._free, address)
        return address

    def upload(self, array, stack):
        address = self.alloc(array.nbytes, stack)
        _call(
            self._upload,
            address,
            array.ctypes.data,
            array.nbytes,
            *((1,) if self.is_hip else ()),
        )
        return address

    def copy_device(self, dst, src, size):
        _call(self._copy, dst, src, size, *((3,) if self.is_hip else ()), self.stream)

    def memset_zero(self, address, size):
        _call(self._memset, address, 0, size if self.is_hip else size // 4, self.stream)

    def clear(self, address, size):
        _call(self._zero_bytes, address, 0, size, self.stream)

    def free_bytes(self):
        free, total = _Z(), _Z()
        _call(self._mem_info, ct.byref(free), ct.byref(total))
        return free.value

    def synchronize(self):
        _call(self._stream_sync, self.stream)

    def event_pair(self, stack):
        events = []
        for _ in range(2):
            event = _output(self._event_create, _P, 0)
            stack.callback(_call, self._event_destroy, event)
            events.append(event)
        return _NativeEvents(self, *events)

    def gate(self, module, stack):
        if not self.can_gate:
            raise ExecutionError(
                f"{self.timer.upper()} device cannot use the timing gate"
            )
        if self.is_hip:
            kernel = self.function(module, "synthetic_gate")
            flags = _HIP_HOST_MAPPED_COHERENT
        else:
            kernel = self.function(self.load(_GATE_PTX, stack), "benchmark_gate")
            flags = _CUDA_HOST_MAPPED
        alloc = self._bind("HostMalloc" if self.is_hip else "MemHostAlloc", _PP, _Z, _U)
        free = self._bind("HostFree" if self.is_hip else "MemFreeHost", _P)
        host = _output(alloc, _P, 8, flags)
        stack.callback(_call, free, host)
        get = self._bind(
            "HostGetDevicePointer" if self.is_hip else "MemHostGetDevicePointer_v2",
            ct.POINTER(self.pointer),
            _P,
            _U,
        )
        device = _output(get, self.pointer, host, 0)
        args = (self.pointer(device),)
        if self.is_hip:
            args += (ct.c_uint64(self.gate_ticks),)
        cmd = self.command(kernel, (1, 1, 1), (1, 1, 1), args)
        return _NativeGate(self, cmd, (ct.c_uint32 * 2).from_address(host))


class _NativeEvents:
    def __init__(self, driver, first, last):
        self._driver = driver
        self._first = first
        self._last = last

    def start(self):
        _call(self._driver._event_record, self._first, self._driver.stream)

    def stop(self):
        _call(self._driver._event_record, self._last, self._driver.stream)

    def elapsed_ms(self):
        _call(self._driver._event_sync, self._last)
        return _output(self._driver._event_elapsed, ct.c_float, self._first, self._last)


class _NativeGate:
    def __init__(self, driver, command, words):
        self._driver = driver
        self._command = command
        self._words = words
        self._pending = False

    def arm(self):
        if self._pending:
            raise ExecutionError("previous timing gate has not drained")
        self._words[1] = 0
        self._words[0] = 0
        self._pending = True
        self._command()

    def release(self):
        if self._pending:
            self._words[0] = 1

    def complete(self):
        self._pending = False
        return bool(self._words[1])

    def close(self):
        if self._pending:
            self.release()
            self._driver.synchronize()
            self._pending = False


class DriverUnavailable(ExecutionError):
    pass


def open_driver(resources, *, backend=None, stream=None):
    from contextlib import ExitStack

    errors = []
    for rtc, driver, paths, rtc_paths in (
        ("hiprtc", "amdhip64", _rocm_paths("amdhip64"), _rocm_paths("hiprtc")),
        ("nvrtc", "cuda", ("libcuda.so.1",), _nvrtc_paths()),
    ):
        if backend is not None and rtc != backend:
            continue
        library_name = driver
        with ExitStack() as stack:
            try:
                lib = _load(driver, *paths)
                library_name = getattr(lib, "_name", driver)
                compiler = RtcCompiler(rtc, _load(rtc, *rtc_paths))
                session = NativeDriver(lib, compiler, stack, stream)
            except (OSError, AttributeError, ExecutionError) as exc:
                errors.append(f"{rtc} ({library_name}): {exc}")
            else:
                resources.enter_context(stack.pop_all())
                return session
    raise DriverUnavailable("needs HIPRTC or NVRTC: " + "; ".join(errors))

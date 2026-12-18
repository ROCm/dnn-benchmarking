# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Engine identifiers used by hipDNN."""

import ctypes
import sys
from typing import Any


def engine_name_id(name: str) -> int:
    """Hash a name with FNV-1a and return the signed 64-bit hipDNN ID."""
    value = 0xCBF29CE484222325
    for byte in name.encode():
        value = ((value ^ byte) * 0x100000001B3) % (1 << 64)
    return value - (1 << 64) if value >= 1 << 63 else value


def loaded_engine_names(handle: Any) -> list[tuple[str, int]]:
    """Read the loaded engine catalog through the frontend's backend library."""
    if sys.platform == "win32":
        kernel32 = ctypes.WinDLL("kernel32")
        module_handle = kernel32.GetModuleHandleW
        module_handle.argtypes = [ctypes.c_wchar_p]
        module_handle.restype = ctypes.c_void_p
        backend_handle = module_handle("hipdnn_backend.dll")
        if not backend_handle:
            raise RuntimeError("hipdnn_backend.dll is not loaded")
        backend = ctypes.CDLL(None, handle=backend_handle)
    else:
        extension = sys.modules[type(handle).__module__]
        backend = ctypes.CDLL(extension.__file__)

    size_ptr = ctypes.POINTER(ctypes.c_size_t)
    get_count = backend.hipdnnGetEngineCount_ext
    get_count.argtypes = [ctypes.c_void_p, size_ptr]
    get_count.restype = ctypes.c_int
    get_info = backend.hipdnnGetEngineInfo_ext
    get_info.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int64),
        *([ctypes.c_void_p, size_ptr] * 4),
    ]
    get_info.restype = ctypes.c_int

    ptr = handle.get()
    count = ctypes.c_size_t()
    status = get_count(ptr, ctypes.byref(count))
    if status:
        raise RuntimeError(f"hipdnnGetEngineCount_ext returned status {status}")
    catalog = []
    engine_id = ctypes.c_int64()
    sizes = [(None, ctypes.byref(ctypes.c_size_t())) for _ in range(4)]
    string_args = [arg for pair in sizes for arg in pair]
    for index in range(count.value):
        status = get_info(ptr, index, ctypes.byref(engine_id), *string_args)
        if status:
            raise RuntimeError(f"hipdnnGetEngineInfo_ext returned status {status}")
        catalog.append((handle.engine_id_to_name(engine_id.value), engine_id.value))
    return catalog

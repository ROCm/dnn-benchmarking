# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Dispatch data from one untimed launch of a prepared plan.

PyTorch records the SDPA backend and GPU kernels. hipDNN and cuDNN record
only GPU kernels. See docs/results-schema.md.

This module imports torch only when kernel capture needs it.
"""

import json
import os
import tempfile
import warnings
from functools import cache
from importlib import import_module
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

#: The ATen ops that name the SDPA backend of a call, forward and backward.
#: The outer ``scaled_dot_product_attention`` op calls one of them.
SDPA_BACKEND_OPS: Dict[str, str] = {
    **dict.fromkeys(
        (
            "aten::_scaled_dot_product_flash_attention",
            "aten::_scaled_dot_product_flash_attention_backward",
            "aten::_scaled_dot_product_flash_attention_for_cpu",
            "aten::_scaled_dot_product_flash_attention_for_cpu_backward",
            "aten::_flash_attention_forward",
            "aten::_flash_attention_backward",
        ),
        "flash",
    ),
    **dict.fromkeys(
        (
            "aten::_scaled_dot_product_efficient_attention",
            "aten::_scaled_dot_product_efficient_attention_backward",
            "aten::_efficient_attention_forward",
            "aten::_efficient_attention_backward",
        ),
        "efficient",
    ),
    **dict.fromkeys(
        (
            "aten::_scaled_dot_product_cudnn_attention",
            "aten::_scaled_dot_product_cudnn_attention_backward",
            "aten::_cudnn_attention_forward",
            "aten::_cudnn_attention_backward",
        ),
        "cudnn",
    ),
    **dict.fromkeys(
        (
            "aten::_scaled_dot_product_fused_attention_overrideable",
            "aten::_scaled_dot_product_fused_attention_overrideable_backward",
        ),
        "overrideable",
    ),
    "aten::_scaled_dot_product_attention_math": "math",
}

#: Start of the row warning when a launch gives no dispatch record or no
#: kernel list. The oracle pass copies such warnings from the tuned child.
DISPATCH_NOT_RECORDED = "dispatch not recorded"
DISPATCH_NOTICE = f"{DISPATCH_NOT_RECORDED}; see row warnings for details"

MATH_FORWARD_NOTE = "PyTorch SDPA: default dispatch fell back to math"
MANUAL_FORWARD_NOTE = "PyTorch SDPA: the forward runs as a manual fp32 formula"
MATH_BACKWARD_NOTE = (
    "PyTorch SDPA: no fused backward kernel applies (default dispatch chose "
    "neither the Flash nor the memory-efficient kernel, or the graph uses "
    "ALiBi, variable lengths or dropout), so the backward runs as a manual "
    "fp32 flash-attention formula"
)

#: Kineto level above all of its messages. Kineto prints its own lines on
#: stderr at each profiler start and stop, which the console reserves for
#: progress, warnings and errors. A failed capture gets a row warning instead.
_KINETO_SILENT = "6"


def _in_order(events: Iterable[Mapping[str, Any]], category: str) -> List[str]:
    """Names of the trace events of ``category``, in start-time order."""
    matched = [e for e in events if str(e.get("cat", "")).lower() == category]
    matched.sort(key=lambda e: float(e.get("ts", 0.0)))
    return [str(e["name"]) for e in matched]


def kernel_names(events: Iterable[Mapping[str, Any]]) -> List[str]:
    """Distinct GPU kernel names of a Chrome trace, in order of first launch.

    Only ``kernel`` events count: copies, fills, runtime API calls and CPU
    ops have other categories.
    """
    return list(dict.fromkeys(_in_order(events, "kernel")))


def sdpa_backend(events: Iterable[Mapping[str, Any]]) -> Optional[str]:
    """The SDPA backend that the traced CPU ops called, or None.

    Several distinct backends are joined with ``,`` in order of first call.
    None when no SDPA backend op ran, also when a handler computes the
    attention with its own formula.
    """
    backends = (SDPA_BACKEND_OPS.get(name) for name in _in_order(events, "cpu_op"))
    return ",".join(dict.fromkeys(b for b in backends if b is not None)) or None


def uses_rocm_fa_library(backend: Optional[str]) -> bool:
    return bool(backend) and any(
        name in ("flash", "efficient") for name in backend.split(",")
    )


def is_fused_sdpa(backend: str) -> bool:
    return all(
        name in ("flash", "efficient", "cudnn", "overrideable")
        for name in backend.split(",")
    )


def _require_inactive_profiler(torch: Any) -> None:
    if torch._C._autograd._profiler_enabled() or getattr(
        torch.autograd.profiler, "_is_profiler_enabled", False
    ):
        raise RuntimeError("a torch.profiler session is already active")


def _prime_rocm_profiler(torch: Any) -> None:
    _require_inactive_profiler(torch)
    os.environ.setdefault("KINETO_LOG_LEVEL", _KINETO_SILENT)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]):
            pass


@cache
def _preload_torch() -> Optional[str]:
    try:
        torch = import_module("torch")
    except (ImportError, OSError) as e:
        return f"{type(e).__name__}: {e}"
    if not torch.cuda.is_available():
        return "PyTorch sees no GPU"
    if torch.version.hip:
        _prime_rocm_profiler(torch)
    torch.cuda.init()
    return None


def preload_torch() -> Optional[str]:
    try:
        return _preload_torch()
    except (OSError, RuntimeError) as e:
        return f"{type(e).__name__}: {e}"


def capture_plan_kernels(
    enqueue: Callable[[], None], synchronize: Callable[[], None]
) -> Dict[str, Any]:
    error = preload_torch()
    if error is not None:
        raise RuntimeError(f"cannot initialize torch ({error})")
    synchronize()

    def launch() -> None:
        try:
            enqueue()
        finally:
            synchronize()

    events = profile_launch(launch)
    if events and all(event.get("cat") in (None, "Trace") for event in events):
        raise RuntimeError(
            "Kineto recorded no activity; the profiler context may be inactive"
        )
    return {
        "sdpa_backend": None,
        "fa_library": None,
        "kernels": kernel_names(events),
    }


def try_capture_dispatch(
    capture: Callable[[], Dict[str, Any]],
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    try:
        dispatch = capture()
    except Exception as e:
        return None, f"{DISPATCH_NOT_RECORDED}: {type(e).__name__}: {e}"
    if dispatch["kernels"]:
        return dispatch, None
    dispatch["kernels"] = None
    return dispatch, f"{DISPATCH_NOT_RECORDED}: the profiler saw no GPU kernel"


def profile_launch(launch: Callable[[], None]) -> List[Dict[str, Any]]:
    """Chrome trace events of one ``launch()``: CPU ops and GPU kernels.

    ``launch`` must synchronize the GPU work it submits, so every kernel it
    starts ends inside the profiled span.

    Kineto runs one session per process, and a second one cancels the first.
    The check below sees a session of this thread, and a Python
    ``torch.profiler`` session of any thread on the PyTorch versions that keep
    the private ``torch.autograd.profiler._is_profiler_enabled`` flag. PyTorch
    has no public process-wide check.

    Raises:
        RuntimeError: A profiler session is already active in this process.
            Kineto runs one session at a time, so a second one would stop the
            caller's session.
    """
    import torch
    from torch.profiler import ProfilerActivity, profile

    _require_inactive_profiler(torch)

    os.environ.setdefault("KINETO_LOG_LEVEL", _KINETO_SILENT)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            launch()
        with tempfile.TemporaryDirectory(prefix="dnn-bench-dispatch-") as tmp:
            path = os.path.join(tmp, "trace.json")
            prof.export_chrome_trace(path)
            with open(path) as f:
                return json.load(f)["traceEvents"]

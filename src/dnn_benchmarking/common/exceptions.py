# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Custom exceptions for dnn-benchmarking."""

import re

_GPU_CONTEXT_CODES = (214, 700, 702, 710, 714, 715, 716, 717, 718, 719)
_GPU_CONTEXT_STATUS = re.compile(
    r"\b(?:CUDA|HIP|cuDNN)\b[^\n]{0,100}?\b(?:status|error(?:\s+code)?)\s*[:=]?\s*"
    rf"(?:{'|'.join(map(str, _GPU_CONTEXT_CODES))})\b",
    re.IGNORECASE,
)
_GPU_CONTEXT_MESSAGE = re.compile(
    r"\b(?:CUDA_ERROR_(?:MISALIGNED_ADDRESS|ILLEGAL_ADDRESS|ILLEGAL_INSTRUCTION|"
    r"LAUNCH_FAILED|HARDWARE_STACK_ERROR|ASSERT|ECC_UNCORRECTABLE|LAUNCH_TIMEOUT|"
    r"INVALID_ADDRESS_SPACE|INVALID_PC)|"
    r"hipError(?:IllegalAddress|MisalignedAddress|IllegalInstruction|LaunchFailure|"
    r"LaunchTimeOut|HardwareStackError|Assert|ECCNotCorrectable|InvalidAddressSpace|"
    r"InvalidPC)|sticky error detected|illegal[ _-]address|illegal memory access|"
    r"misaligned[ _-]address|device-side assert(?:ion)?|uncorrectable ECC|"
    r"unspecified launch failure|illegal instruction was encountered|"
    r"hardware stack error|launch timed out and was terminated)\b",
    re.IGNORECASE,
)


def is_gpu_context_fault(error: str | int | None) -> bool:
    if isinstance(error, int):
        return error in _GPU_CONTEXT_CODES
    if not error:
        return False
    return bool(_GPU_CONTEXT_MESSAGE.search(error) or _GPU_CONTEXT_STATUS.search(error))


class GraphLoadError(Exception):
    """Raised when a graph fails to load or validate."""

    pass


class ExecutionError(Exception):
    """Raised when graph execution fails."""

    pass


class ReferenceDeviceFault(ExecutionError):
    pass


class InputGenerationError(ExecutionError):
    pass


class UnsupportedGraphError(ExecutionError):
    """Raised when a graph/engine combination is unsupported rather than broken.

    Distinct from a generic failure: callers (e.g. the suite runner) catch this
    to *skip* a graph the provider/engine cannot handle, while letting genuine
    errors surface. The PyTorch reference normalizes every unsupported condition
    to this type.
    """

    pass


class InvalidKnobError(ExecutionError):
    """Raised when a requested hipDNN knob ID or value type is invalid for an engine."""

    pass


class KnobConstraintError(InvalidKnobError):
    """Raised when a hipDNN knob value violates a per-graph domain or range constraint."""

    pass

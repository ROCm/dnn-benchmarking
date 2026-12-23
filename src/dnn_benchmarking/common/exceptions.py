# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Custom exceptions for dnn-benchmarking."""

import re
from typing import Optional


STICKY_DEVICE_CODES = frozenset({214, 700, 702, 710, 714, 715, 716, 717, 718, 719})
_STICKY_FAULT = re.compile(
    r"\b(?:CUDA_ERROR_(?:MISALIGNED_ADDRESS|ILLEGAL_ADDRESS|ILLEGAL_INSTRUCTION|"
    r"LAUNCH_FAILED|HARDWARE_STACK_ERROR|ASSERT|ECC_UNCORRECTABLE|LAUNCH_TIMEOUT|"
    r"INVALID_ADDRESS_SPACE|INVALID_PC)|"
    r"hipError(?:IllegalAddress|MisalignedAddress|IllegalInstruction|LaunchFailure|"
    r"LaunchTimeOut|HardwareStackError|Assert|ECCNotCorrectable|InvalidAddressSpace|"
    r"InvalidPC)|sticky error detected|illegal memory access|"
    r"misaligned address|device-side assert(?:ion)?|uncorrectable ECC)\b",
    re.IGNORECASE,
)
_STICKY_STATUS = re.compile(
    r"\b(?:CUDA|HIP|cuDNN)\b[^\n]{0,100}?\b(?:status|error(?:\s+code)?)\s*[:=]?\s*"
    r"(?:214|700|702|710|714|715|716|717|718|719)\b",
    re.IGNORECASE,
)


def sticky_device_message(message: Optional[str]) -> bool:
    return bool(
        message and (_STICKY_FAULT.search(message) or _STICKY_STATUS.search(message))
    )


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

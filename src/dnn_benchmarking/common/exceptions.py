# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Custom exceptions for dnn-benchmarking."""


class GraphLoadError(Exception):
    """Raised when a graph fails to load or validate."""

    pass


class ExecutionError(Exception):
    """Raised when graph execution fails."""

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

# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""PyTorch operation implementations for graph execution.

These handlers execute on the device of the input tensors (CPU or CUDA).
Used by both PyTorchReferenceProvider (CPU) and PyTorchCudaExecutor (CUDA).
"""

import torch

from ...common.torch_support import _disable_affected_bmm_override

from ._registry import (
    CompiledGraph,
    CompiledOp,
    OpHandler,
    compile_graph,
    execute_graph,
    float64_reference_supported,
    get_handler,
    get_supported_operations,
    get_unsupported_operations,
    register_handler,
    supports_graph,
)
from ._common import ReplayTensors
from ._sdpa_backend import (
    PyTorchSdpaBackendState,
    PyTorchSdpaBackendUnavailableError,
    current_philox_dumps,
    execute_selected_sdpa,
    reference_sdpa_pass,
    rocm_fa_library,
    use_philox_dumps,
    use_pytorch_sdpa_backend,
)
from ._warnings import get_reference_warnings

# Import handler submodules so their @register_handler decorators run.
from .handlers import (  # noqa: F401
    batchnorm,
    conv,
    matmul,
    moe_grouped_matmul,
    norm,
    pointwise,
    reduction,
    resample,
    sdpa,
)

_disable_affected_bmm_override(torch)

__all__ = [
    "OpHandler",
    "CompiledOp",
    "CompiledGraph",
    "ReplayTensors",
    "PyTorchSdpaBackendUnavailableError",
    "PyTorchSdpaBackendState",
    "use_pytorch_sdpa_backend",
    "reference_sdpa_pass",
    "rocm_fa_library",
    "execute_selected_sdpa",
    "use_philox_dumps",
    "current_philox_dumps",
    "register_handler",
    "get_handler",
    "get_supported_operations",
    "supports_graph",
    "get_unsupported_operations",
    "compile_graph",
    "execute_graph",
    "float64_reference_supported",
    "get_reference_warnings",
]

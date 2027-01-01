# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Kernel-selection settings for the PyTorch path.

OOTB PyTorch runs in the benchmark process with layout and backend fixes only
(:func:`apply_pytorch_environment`). Tuned PyTorch runs in a child process
(:func:`tuned_subprocess_env`, ``cli.pytorch_tuned_child``) because PyTorch
keeps conv algorithm choices in a process-wide cache whose key ignores
``cudnn.benchmark``, and MIOpen persists search results in its user database.
Running both in one process would let either measurement inherit the other's
selection.

``MIOPEN_FIND_MODE`` and ``MIOPEN_FIND_ENFORCE`` are deliberately NOT set: the
hipDNN MIOpen plugin reads them too, so they would also change hipDNN rows.
"""

import os
from typing import Dict, Tuple

from .rocm_runtime import profiler_child_env
from .work_dir import SelectionState

# Always on for both OOTB and tuned PyTorch.
_BASE_ENV = {
    # PyTorch's MIOpen conv path ignores channels-last strides unless this is
    # set, and instead transposes to NCHW inside the timed region.
    "PYTORCH_MIOPEN_SUGGEST_NHWC": "1",
    # AOTriton refuses architectures it flags experimental without this, which
    # drops SDPA to a slower backend.
    "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL": "1",
}

# Explicitly disable TunableOp on the OOTB path so inherited shell flags
# cannot silently tune the OOTB baseline. Tuned children preserve the
# TunableOp=1 variables set by tuned_subprocess_env().
_OOTB_ONLY_ENV = {
    "PYTORCH_TUNABLEOP_ENABLED": "0",
    "PYTORCH_TUNABLEOP_TUNING": "0",
}

_DEFAULT_ENV = {**_BASE_ENV, **_OOTB_ONLY_ENV}

ENV_NAMES = tuple(_DEFAULT_ENV)


def apply_pytorch_environment(
    *, tuned: bool = False, stock: bool = False
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Set the always-on PyTorch ROCm controls.

    Forced, not defaulted: the CLI is the only control, so a value inherited
    from the shell cannot change what PyTorch rows measure. When ``tuned`` is
    True (inside ``cli.pytorch_tuned_child``), TunableOp variables set by
    :func:`tuned_subprocess_env` are preserved rather than forced to ``0``.
    When ``stock`` is True, only TunableOp is forced off, and the layout and
    AOTriton switches stay unset.
    Must run before the first conv or SDPA call, because PyTorch caches these.

    Returns:
        The settings in effect, and the inherited value of each setting
        whose inherited value was different and is now replaced.

    Raises:
        ValueError: ``stock`` is True and the environment sets one of the
            layout and AOTriton switches.
    """
    if stock:
        for name in _BASE_ENV:
            if name in os.environ:
                raise ValueError(f"unset {name} before using --pytorch-stock-env")
        target = _OOTB_ONLY_ENV
    else:
        target = _BASE_ENV if tuned else _DEFAULT_ENV
    replaced = {
        name: os.environ[name]
        for name, value in target.items()
        if os.environ.get(name, value) != value
    }
    os.environ.update(target)
    return dict(target), replaced


def tuned_subprocess_env(
    state_dir: str, tuned: SelectionState, *, env: Dict[str, str] | None = None
) -> Dict[str, str]:
    """Return the environment for the isolated tuned-PyTorch child process.

    TunableOp tunes GEMMs on first use, into a results file in ``state_dir``
    that is deleted with it. MIOpen's exhaustive conv search uses the tuned
    selection state for PyTorch. Set the state before the child imports torch.
    These settings override inherited values.
    """
    env = profiler_child_env() if env is None else dict(env)
    env.update(
        {
            "PYTORCH_TUNABLEOP_ENABLED": "1",
            "PYTORCH_TUNABLEOP_TUNING": "1",
            "PYTORCH_TUNABLEOP_FILENAME": os.path.join(
                state_dir, "tunableop_results.csv"
            ),
            **tuned.env(),
        }
    )
    return env

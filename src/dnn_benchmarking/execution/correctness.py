# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Compare one engine's outputs against the cached reference outputs."""

import math
from typing import Any, Collection, Dict, List, Optional, Tuple

import numpy as np

from ..common.exceptions import ExecutionError
from ..config.benchmark_config import SuiteConfig
from ..graph.tensor_info import TensorInfo
from ..reporting.suite_results import CorrectnessResult
from ..validation import ComparisonResult, ReferenceOutput, compare

DEFAULT_TOLERANCE = (1e-5, 1e-6)
# (rtol, atol) by output dtype; anything else uses DEFAULT_TOLERANCE.
# bf16 has a 7-bit mantissa: 1 ULP ~= 2^-7 = 0.78% relative. Backward
# convolutions (wgrad/dgrad) accumulate over large reductions, and the MIOpen
# kernels hipDNN and PyTorch select round 2-3 ULP apart even when they pick the
# same solver. A 1% (~1.3 ULP) rtol flags that legitimate bf16 drift as a
# failure; 3% (~3.8 ULP) keeps validation meaningful while tolerating it.
# That drift applies to a native reference only: convolution graphs compare
# against a float64 reference by default (--reference-precision).
# fp8 outputs: hipDNN and the reference round slightly different fp32
# accumulators to the same fp8 grid, so one element rounding the other way is
# a full ULP apart. compare() passes |a - e| <= atol + rtol * |e|. rtol is one
# ULP at the bottom of |e|'s binade (2^-mantissa_bits: e4m3 2^-3, e5m2 2^-2),
# so one ULP of |e|'s binade always passes and two never do above the smallest
# normal, except stepping down across a power of two, where the lower binade's
# ULP is half (e4m3 1.0 -> 0.875). atol is the smallest subnormal (e4m3 2^-9,
# e5m2 2^-16; the fnuz bias is one higher, halving it), so a zero reference
# accepts only the neighbouring subnormal. e8m0 holds only powers of two and
# has no zero: a value bound loose enough for one step up (2x) accepts every
# value below the reference. e8m0 therefore compares log2 values, whose
# difference is the code distance, and its (rtol, atol) = (0, 1) allows one
# code step either way (2x or 0.5x): the same one-element-rounds-the-other-way
# allowance as the other formats. --rtol/--atol also apply in log2 for e8m0.
TOLERANCES = {
    "bfloat16": (3e-2, 1e-3),
    "half": (1e-3, 1e-3),
    "fp8_e4m3": (2**-3, 2**-9),
    "fp8_e4m3_fnuz": (2**-3, 2**-10),
    "fp8_e5m2": (2**-2, 2**-16),
    "fp8_e5m2_fnuz": (2**-2, 2**-17),
    "fp8_e8m0": (0.0, 1.0),
}

# (rtol, atol) by (producing node type, output dtype); these win over
# TOLERANCES. SDPA backward dQ/dK/dV sum over every key or query row in fp32
# and round to fp16 once. The fp16 rtol was measured on gfx942 against the
# earlier AOTriton reference: the ASM SDPA engine and AOTriton landed 2 ULP
# apart (relative 2^-9) on 1 in 10,000 to 1 in 50,000 elements, so 1e-3
# (1 ULP) failed two correct kernels. 4e-3 (~4 ULP at the bottom of the
# binade) tolerates that. It is not yet measured again against the current
# fp32 reference.
# bf16: the gfx950 FlyDSL engines round dS to bf16 before the dQ product, so
# dQ carries about 2x the rounding error of the fp32 reference (relative L2
# 3.7e-3 against 1.7e-3, both measured against float64). Near zero, an element
# lands up to 1.22e-3 from the reference, more than the bf16 atol of 1e-3: two
# of 1,800 bf16 corpus graphs failed on one or two dQ elements. atol 2e-3
# tolerates that; rtol keeps the bf16 default.
OP_TOLERANCES = {
    ("SdpaBackwardAttributes", "half"): (4e-3, 1e-3),
    ("SdpaBackwardAttributes", "bfloat16"): (3e-2, 2e-3),
}


def _compared(data: Any, tensor_info: TensorInfo) -> Any:
    """The values compare() sees: log2 for e8m0 (see TOLERANCES), else ``data``."""
    if tensor_info.dtype.name != "fp8_e8m0":
        return data
    if hasattr(data, "detach"):
        return data.detach().float().log2()
    return np.log2(np.asarray(data, dtype=np.float32))


def tolerance_for(config: SuiteConfig, tensor_info: TensorInfo) -> Tuple[float, float]:
    """``--rtol/--atol`` when given, else the op and dtype default for this
    output (``OP_TOLERANCES``, then ``TOLERANCES``)."""
    name = tensor_info.dtype.name
    return (
        config.validation.tolerance_override
        or OP_TOLERANCES.get((tensor_info.producer, name))
        or TOLERANCES.get(name, DEFAULT_TOLERANCE)
    )


def mismatch(config: SuiteConfig, message: str) -> CorrectnessResult:
    """A negative verdict with no comparison (validation is a hard gate)."""
    rtol, atol = config.validation.tolerance_override or DEFAULT_TOLERANCE
    return CorrectnessResult(
        tolerance_match=False,
        rtol=rtol,
        atol=atol,
        error_message=message,
    )


def unchecked(config: SuiteConfig, message: str) -> CorrectnessResult:
    """No verdict: validation was skipped on purpose, with ``message`` as reason."""
    rtol, atol = config.validation.tolerance_override or DEFAULT_TOLERANCE
    return CorrectnessResult(
        tolerance_match=None,
        rtol=rtol,
        atol=atol,
        error_message=message,
    )


# Elements per chunk of the rng_dump value check (16 MiB of float32).
_RNG_DUMP_CHUNK = 1 << 22


def check_rng_dump(
    values: np.ndarray, p: float, config: SuiteConfig
) -> Optional[CorrectnessResult]:
    """Check an engine's ``rng_dump``.

    Returns None when the dump is acceptable, else a mismatch. First, ``p``
    must be in [0, 1), the range the reference accepts. Then every value
    must be 0.0 or 1.0 (-0.0 is 0; NaN fails). Then the count of ones must
    be within ``6 * sqrt(keep * (1 - keep) * n) + 1`` of ``keep * n``, with
    ``keep = 1 - p`` (``p`` rounded to float32) and the bound in double.
    In exact arithmetic this count form is the hipDNN integration harness's
    rate form (``|rate - keep| <= 6 * sqrt(keep * (1 - keep) / n) + 1 / n``)
    multiplied through by ``n``; the two diverge only at floating-point
    rounding edges. The harness's rate form can reject a dump with exactly
    one off-keep element that this count form accepts (e.g. ``p = 0``, one
    zero in an all-ones dump): dividing the bound by ``n`` to compare rates
    can round it one ULP past the bound. An empty dump passes.
    """
    if not 0.0 <= p < 1.0:  # NaN fails too.
        return mismatch(
            config,
            f"rng_dump check failed: dropout_probability {p} is not in [0, 1)",
        )
    flat = np.asarray(values).reshape(-1)
    n = flat.size
    ones = 0
    # Check in chunks so that the temporary masks stay small for a large dump.
    for start in range(0, n, _RNG_DUMP_CHUNK):
        chunk = flat[start : start + _RNG_DUMP_CHUNK]
        bad = (chunk != 0.0) & (chunk != 1.0)  # NaN is not equal to either.
        if bad.any():
            index = start + int(np.argmax(bad))
            return mismatch(
                config,
                f"rng_dump value check failed: element {index} is "
                f"{float(flat[index])}. Every value must be 0 or 1.",
            )
        ones += int(np.count_nonzero(chunk == 1.0))
    if n == 0:
        return None

    keep = 1.0 - float(np.float32(p))
    rate = ones / n
    # Compare counts, not rates: dividing the bound by n to compare rates
    # can round a dump with exactly one off-keep element one ULP past the
    # bound (e.g. p = 0, one zero in an all-ones dump).
    bound = 6.0 * math.sqrt(keep * (1.0 - keep) * n) + 1.0
    if abs(ones - keep * n) > bound:
        return mismatch(
            config,
            f"rng_dump keep rate check failed: {ones} of {n} elements are 1 "
            f"(rate {rate:.6g}). The rate must be within {bound / n:.6g} of "
            f"the keep rate {keep:.6g} (dropout_probability {p}).",
        )
    return None


def _compare_output(
    buffer_manager: Any,
    tensor_info: TensorInfo,
    ref: ReferenceOutput,
    rtol: float,
    atol: float,
) -> Optional[ComparisonResult]:
    """Compare on the GPU when both sides are device tensors, else on the host.

    A ragged output compares only the valid positions of each batch: its
    storage holds nothing else. A padded (non-ragged) output compares every
    position, since hipDNN defines its padding (O = 0 and stats = -inf past
    ``seq_len_q``, zero gradients past a length). A ``matching_infinities``
    output accepts infinities equal in both.
    """
    varlen = tensor_info.varlen
    lengths = (
        varlen.lengths if varlen is not None and varlen.starts is not None else None
    )
    matching_infinities = tensor_info.matching_infinities
    if ref.device_data is not None:
        actual = buffer_manager.get_output_tensor(tensor_info.uid)
        if actual is not None:
            import torch

            try:
                return compare(
                    _compared(actual, tensor_info),
                    _compared(ref.device_data, tensor_info),
                    rtol=rtol,
                    atol=atol,
                    lengths=lengths,
                    matching_infinities=matching_infinities,
                )
            except torch.cuda.OutOfMemoryError:
                pass  # Fall back to the host comparison.
    actual = buffer_manager.get_output_data(tensor_info.uid)
    if actual is None:
        return None
    return compare(
        _compared(actual, tensor_info),
        _compared(ref.host_data(), tensor_info),
        rtol=rtol,
        atol=atol,
        lengths=lengths,
        matching_infinities=matching_infinities,
    )


def check_correctness(
    buffer_manager: Any,
    tensor_infos: List[TensorInfo],
    ref_outputs: Dict[int, ReferenceOutput],
    reference_provider_name: str,
    config: SuiteConfig,
    ignore_uids: Collection[int] = (),
) -> CorrectnessResult:
    """Compare every graph output against the precomputed reference outputs.

    Diffs and counts aggregate over outputs; ``worst_output_uid`` and the
    message come from the output with the largest absolute difference (a
    failing output wins over a passing one). Outputs in ``ignore_uids`` are
    not compared.
    """
    try:
        compared: List[Tuple[int, float, float, ComparisonResult]] = []
        for ti in tensor_infos:
            if not ti.is_output or ti.uid in ignore_uids:
                continue
            ref = ref_outputs.get(ti.uid)
            if ref is None:
                return mismatch(
                    config,
                    f"Reference provider '{reference_provider_name}' did not "
                    f"produce output tensor UID {ti.uid}",
                )
            rtol, atol = tolerance_for(config, ti)
            result = _compare_output(buffer_manager, ti, ref, rtol, atol)
            if result is None:
                return mismatch(
                    config,
                    f"Engine did not produce output tensor UID {ti.uid}",
                )
            compared.append((ti.uid, rtol, atol, result))
    except (ValueError, RuntimeError, ExecutionError) as e:
        return mismatch(config, str(e))

    if not compared:
        return mismatch(config, "No output tensors to compare")

    uid, _, _, worst = max(compared, key=lambda c: (not c[3].passed, c[3].max_abs_diff))
    passed = all(c[3].passed for c in compared)
    return CorrectnessResult(
        tolerance_match=passed,
        rtol=max(c[1] for c in compared),
        atol=max(c[2] for c in compared),
        max_abs_diff=max(c[3].max_abs_diff for c in compared),
        max_rel_diff=max(c[3].max_rel_diff for c in compared),
        n_mismatch=sum(c[3].n_mismatch for c in compared),
        n_total=sum(c[3].n_total for c in compared),
        worst_output_uid=uid,
        reference_precision=ref_outputs[uid].precision,
        error_message=None if passed else f"output {uid}: {worst.message}",
    )

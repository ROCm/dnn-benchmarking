# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Benchmark statistics calculation."""

import math
import os
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


@dataclass
class BenchmarkStats:
    """Summary statistics of one timing sample set (milliseconds).

    All summary fields are required. Raw samples are opt-in.

    Attributes:
        n: Number of samples.
        mean_ms: Arithmetic mean.
        std_ms: Sample standard deviation (ddof=1; 0 for n == 1).
        min_ms: Minimum.
        p25_ms: 25th percentile.
        median_ms: Upper median ``sorted(timings)[n // 2]`` (rocKE / Solera
            definition; always an observed sample); the headline number.
        p75_ms: 75th percentile.
        p95_ms: 95th percentile (console only; meaningful for n >= 20).
        max_ms: Maximum.
        samples_ms: Original measurement order, one value per timed sample
            (per-launch averages in block mode). Treat as read-only.
    """

    n: int
    mean_ms: float
    std_ms: float
    min_ms: float
    p25_ms: float
    median_ms: float
    p75_ms: float
    p95_ms: float
    max_ms: float
    samples_ms: Optional[Sequence[float]] = None

    @classmethod
    def from_timings(cls, timings: Sequence[float]) -> "BenchmarkStats":
        """Summarize a non-empty list of timings in milliseconds.

        Raises:
            ValueError: If ``timings`` is empty.
        """
        if len(timings) == 0:
            raise ValueError("timings list cannot be empty")
        arr = np.asarray(timings, dtype=np.float64)
        mean = float(arr.mean())
        std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
        p25, p75, p95 = (float(v) for v in np.percentile(arr, [25, 75, 95]))
        median = float(np.sort(arr)[arr.size // 2])
        return cls(
            n=int(arr.size),
            mean_ms=mean,
            std_ms=std,
            min_ms=float(arr.min()),
            p25_ms=p25,
            median_ms=median,
            p75_ms=p75,
            p95_ms=p95,
            max_ms=float(arr.max()),
            samples_ms=timings if os.getenv("DNN_BENCH_RAW_SAMPLES") == "1" else None,
        )

    @property
    def iqr_ms(self) -> float:
        """Interquartile range (not serialized)."""
        return self.p75_ms - self.p25_ms

    #: The serialized subset: the median is the headline number, and the
    #: quartiles give ``compare`` its noise band. The sample count is the
    #: plan's ``timing.samples``; the others are for the console and
    #: in-process warnings only.
    SERIALIZED = ("p25_ms", "median_ms", "p75_ms")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the quartiles and any retained samples."""
        result = {k: getattr(self, k) for k in self.SERIALIZED}
        if self.samples_ms is not None:
            result["samples_ms"] = self.samples_ms
        return result


# Heuristic thresholds. NOISY_IQR: quiet MI210 runs show IQR 1-2 % of the
# median, so 5 % marks a disturbed run, not normal spread. OUTLIER_RATIO:
# launch jitter and clock ramp on a quiet GPU stay well under 2x (the slowest
# sample of a quiet MI210 matmul run is 1.3x).
NOISY_IQR = 0.05
OUTLIER_RATIO = 2.0
# HOST_BOUND: a block or events span cannot be shorter than the host's submit
# time for the same launches. When the median submit reaches 90 % of the
# median span, the span measures the host (MI210: a 12 us AITER kernel reads
# 24 us in block mode with a 23.7 us submit), not the kernel.
HOST_BOUND = 0.9


def noise_warnings(stats: BenchmarkStats) -> List[str]:
    """Flag dispersion and resolution hazards; samples are never trimmed.

    Noise uses the robust spread IQR/median, so a few slow samples (reported
    by the outlier flag) do not mark an otherwise tight distribution noisy.
    """
    warnings: List[str] = []
    if not math.isfinite(stats.median_ms):
        warnings.append("non-finite median timing")
        return warnings
    if math.isfinite(stats.min_ms) and stats.min_ms <= 0:
        warnings.append("timer resolution: zero or nonpositive sample(s)")
    if (
        stats.n >= 10
        and stats.median_ms > 0
        and math.isfinite(stats.p25_ms)
        and math.isfinite(stats.p75_ms)
    ):
        spread = stats.iqr_ms / stats.median_ms
        if spread > NOISY_IQR:
            warnings.append(f"noisy: IQR {spread:.1%} of median")
    if (
        stats.median_ms > 0
        and math.isfinite(stats.max_ms)
        and stats.max_ms > OUTLIER_RATIO * stats.median_ms
    ):
        warnings.append(f"outlier: max {stats.max_ms / stats.median_ms:.1f}x median")
    return warnings


def host_bound_warnings(
    kernel: BenchmarkStats, host: BenchmarkStats, mode: str
) -> List[str]:
    """Flag a kernel event span that the host submit time sets.

    Block and events spans include the host's launch gaps. The staged span
    starts after the host has enqueued the work, so it is never host-bound.
    """
    if (
        mode == "staged"
        or not math.isfinite(kernel.median_ms)
        or not math.isfinite(host.median_ms)
        or kernel.median_ms <= 0
    ):
        return []
    ratio = host.median_ms / kernel.median_ms
    if ratio < HOST_BOUND:
        return []
    return [
        f"host-bound: submit is {ratio:.0%} of kernel_med in {mode} timing; "
        "the span likely reflects host launch overhead rather than pure device time"
    ]


@dataclass
class TimingInfo:
    """How a plan's timings were measured (serialized as the plan's ``timing``).

    Attributes mirror ``execution.timing.Measurement`` minus the samples and
    the run-wide ``cache_mode`` and ``timing_block`` (see ``run.config``).
    ``samples`` is the number of timed samples, shared by the kernel and host
    stats; it exceeds ``--iters`` when ``--min-time-ms`` extends the loop.
    """

    mode: str
    timer: str
    warmup_iters: int
    samples: int
    first_call_ms: float
    capped: bool = False
    fallback_reason: Optional[str] = None
    launch_mode: str = "raw"
    requested_warmup_iters: Optional[int] = None
    flush_method: Optional[str] = None
    flush_bytes: Optional[int] = None
    rotated_buffers: int = 1
    timed_work_notes: Optional[List[str]] = None
    sample_window_ns: Optional[List[int]] = None

    @classmethod
    def from_measurement(cls, m: Any) -> "TimingInfo":
        """Copy the provenance fields of an ``execution.timing.Measurement``."""
        notes = getattr(m, "timed_work_notes", None)
        return cls(
            mode=m.mode,
            timer=m.timer,
            warmup_iters=m.warmup_iters,
            samples=len(m.kernel_ms),
            first_call_ms=m.first_call_ms,
            capped=m.capped,
            fallback_reason=m.fallback_reason,
            launch_mode=getattr(m, "launch_mode", "raw"),
            requested_warmup_iters=getattr(m, "requested_warmup_iters", None),
            flush_method=getattr(m, "flush_method", None),
            flush_bytes=getattr(m, "flush_bytes", None),
            rotated_buffers=getattr(m, "rotated_buffers", 1),
            timed_work_notes=list(notes) if notes else None,
            sample_window_ns=getattr(m, "sample_window_ns", None),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a JSON-ready dict."""
        result = asdict(self)
        if self.sample_window_ns is None:
            del result["sample_window_ns"]
        return result

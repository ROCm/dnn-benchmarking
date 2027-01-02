# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Benchmark configuration dataclasses."""

import argparse
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Generic, List, Optional, Tuple, TypeVar


class ReferenceProviderName(str, Enum):
    """Supported reference provider names."""

    NONE = "none"
    PYTORCH = "pytorch"


class ReferencePrecision(str, Enum):
    """Arithmetic of the reference outputs.

    ``float64`` computes convolution graphs in float64 from the same inputs.
    ``native`` computes every graph in its own data types, with the same
    library kernels as the engines under test.
    """

    FLOAT64 = "float64"
    NATIVE = "native"


class RuntimeName(str, Enum):
    """Runtimes that execute the graph, in the order a run executes them."""

    HIPDNN = "hipdnn"
    PYTORCH = "pytorch"
    CUDNN = "cudnn"
    ROCKE = "rocke"
    AITER = "aiter"
    SYNTHETIC = "synthetic"


#: Options that only some runtimes honour. An option is accepted when at least
#: one selected runtime honours it, and it applies to that runtime's rows only.
#: A new runtime adds one entry here.
RUNTIME_OPTIONS: Dict[RuntimeName, frozenset] = {
    RuntimeName.HIPDNN: frozenset(
        {
            "--hipdnn-default",
            "--engine",
            "--exclude-engine",
            "--knob",
            "--sweep-knobs",
            "--knob-candidates",
            "--pmc",
            "--trace",
            "--perf",
            "--roofline",
            "--autotune",
            "--oracle",
            "--plugin-path",
            "--validate pytorch",
        }
    ),
    RuntimeName.PYTORCH: frozenset({"--oracle"}),
    RuntimeName.CUDNN: frozenset({"--oracle", "--validate pytorch"}),
    # --plugin-path locates the shipped rocKE descriptors.
    RuntimeName.ROCKE: frozenset({"--plugin-path", "--validate pytorch"}),
    RuntimeName.AITER: frozenset({"--validate pytorch"}),
    RuntimeName.SYNTHETIC: frozenset({"--synthetic-op", "--synthetic-size"}),
}


class AiterRows(str, Enum):
    """The AITER rows of each graph."""

    #: ``--runtime aiter``: ``aiter:auto`` and every AITER backend that runs
    #: the graph.
    ALL = "all"
    #: ``--runtime aiter:auto``: ``aiter:auto`` only, AITER's own backend
    #: selection (out of the box).
    AUTO = "auto"


#: ``--runtime`` names that select one runtime with fewer rows.
RUNTIME_VARIANTS: Dict[str, Tuple[RuntimeName, AiterRows]] = {
    "aiter:auto": (RuntimeName.AITER, AiterRows.AUTO),
}


def parse_runtime_selection(value: Any) -> Tuple[Tuple[RuntimeName, ...], AiterRows]:
    """Parse ``--runtime`` (one name or a comma list): runtimes and AITER rows.

    The runtimes are in :class:`RuntimeName` order, not the typed order:
    hipDNN loads its HIP runtime before torch does, and its rows exist before
    a later runtime can fault the process. ``aiter:auto`` selects the AITER
    runtime with only its ``aiter:auto`` row.
    """
    text = value.value if isinstance(value, RuntimeName) else str(value)
    names = [part.strip() for part in text.split(",")]
    selected = set()
    aiter_rows = AiterRows.ALL
    for name in names:
        if name in RUNTIME_VARIANTS:
            runtime, aiter_rows = RUNTIME_VARIANTS[name]
        else:
            try:
                runtime = RuntimeName(name)
            except ValueError as e:
                choices = ", ".join(
                    [*(r.value for r in RuntimeName), *RUNTIME_VARIANTS]
                )
                raise ValueError(
                    f"must be one of: {choices}, or a comma list of them; got {text!r}"
                ) from e
        if runtime in selected:
            raise ValueError(f"lists a runtime twice: {text!r}")
        selected.add(runtime)
    return tuple(name for name in RuntimeName if name in selected), aiter_rows


def parse_runtimes(value: Any) -> Tuple[RuntimeName, ...]:
    """The runtimes of ``--runtime``, in run order (see
    :func:`parse_runtime_selection`)."""
    return parse_runtime_selection(value)[0]


class PyTorchSdpaBackendName(str, Enum):
    """Supported PyTorch scaled-dot-product-attention backend selections."""

    DEFAULT = "default"
    FLASH = "flash"
    MATH = "math"
    EFFICIENT = "efficient"
    CUDNN = "cudnn"
    OVERRIDEABLE = "overrideable"


def _one_of(flag: str, enum_cls: type[Enum]) -> str:
    return f"{flag} must be one of: " + ", ".join(e.value for e in enum_cls)


def _normalize_pytorch_sdpa_settings(
    selection: PyTorchSdpaBackendName | str,
    rocm_fa_library: Optional[str],
) -> tuple[PyTorchSdpaBackendName, Optional[str]]:
    """Normalize and validate the strict SDPA category and ROCm preference."""
    try:
        selection = PyTorchSdpaBackendName(selection)
    except ValueError as e:
        raise ValueError(
            _one_of("--pytorch-sdpa-backend", PyTorchSdpaBackendName)
        ) from e

    if rocm_fa_library is not None and (
        not isinstance(rocm_fa_library, str) or not rocm_fa_library.strip()
    ):
        raise ValueError("--pytorch-rocm-fa-library must be a nonblank string when set")
    if rocm_fa_library is not None and selection not in (
        PyTorchSdpaBackendName.DEFAULT,
        PyTorchSdpaBackendName.FLASH,
        PyTorchSdpaBackendName.EFFICIENT,
    ):
        raise ValueError(
            "--pytorch-rocm-fa-library requires --pytorch-sdpa-backend "
            "default, flash, or efficient"
        )
    return selection, rocm_fa_library


CACHE_MODE_CHOICES = ("warm", "cold", "rotate")

INPUT_RECIPE_CHOICES = ("centered", "llm", "heavy_tail", "legacy", "zeros")
INPUT_RECIPE_VERSION = 2

PMC_SET_CHOICES = ("basic", "memory", "flops", "all")


@dataclass(frozen=True)
class TimingPolicy:
    """How one timed loop runs; shared by the hipDNN and PyTorch executors.

    Attributes:
        warmup_iters: Untimed enqueues before the loop. The loop always runs
            at least one untimed enqueue (priming) even when this is 0.
        iters: Minimum timed count unless the iteration budget shortens it.
        iteration_budget_ms: Soft device-time limit per phase (0 disables it).
        min_time_ms: Keep sampling until the summed device time reaches this
            minimum (0 disables the minimum).
        max_iters: Hard cap on timed iterations.
        cache_mode: ``warm`` reuses caches between iterations; ``cold``
            flushes L2/MALL before every timed iteration.
        timing_block: Executions per timed sample. ``1`` times each
            execution on its own (stall-gated when available). ``N > 1``
            follows rocKE's block timing: before every sample run
            ``warmup_iters`` untimed executions and drain, then time ``N``
            back-to-back executions in one event pair and record
            ``elapsed / N``; the first sample is discarded.
        stall_gate: Allow stall-gated timing. The suite runner clears it to
            remeasure a whole graph after the stall gate failed, so all rows
            of one graph use the same mode. Not a CLI option.
    """

    warmup_iters: int = 10
    iters: int = 100
    min_time_ms: float = 0.0
    max_iters: int = 10_000
    cache_mode: str = "warm"
    timing_block: int = 1
    stall_gate: bool = True
    stall_fallback_reason: Optional[str] = None
    rotate_buffers: int = 0
    iteration_budget_ms: int = 0

    def __post_init__(self) -> None:
        """Validate loop bounds and the cache mode; messages name CLI flags."""
        if self.warmup_iters < 0:
            raise ValueError("--warmup must be >= 0")
        if self.iters <= 0:
            raise ValueError("--iters must be >= 1")
        if self.min_time_ms < 0:
            raise ValueError("--min-time-ms must be >= 0")
        if self.iteration_budget_ms < 0:
            raise ValueError("--iteration-budget-ms must be >= 0")
        if self.iteration_budget_ms and self.timing_block != 1:
            raise ValueError("--iteration-budget-ms requires --timing-block 1")
        if self.max_iters < self.iters:
            raise ValueError("max_iters must be >= iters")
        if self.cache_mode not in CACHE_MODE_CHOICES:
            raise ValueError(
                "--cache-mode must be one of: " + ", ".join(CACHE_MODE_CHOICES)
            )
        if self.timing_block <= 0:
            raise ValueError("--timing-block must be >= 1")
        if self.timing_block > 1 and self.cache_mode == "cold":
            # A flush before a block of N leaves only the first execution cold;
            # use --cache-mode rotate for cold block timing.
            raise ValueError(
                "--cache-mode cold requires --timing-block 1 "
                "(use --cache-mode rotate for cold block timing)"
            )
        if self.rotate_buffers < 0 or self.rotate_buffers == 1:
            raise ValueError("--rotate-buffers must be 0 (auto) or >= 2")
        if self.rotate_buffers > 0 and self.cache_mode != "rotate":
            raise ValueError("--rotate-buffers requires --cache-mode rotate")


@dataclass
class ValidationConfig:
    """Configuration for reference validation.

    Attributes:
        provider: Reference provider for correctness checking.
        rtol: Optional relative tolerance override. If only one of rtol/atol
            is set, it is used for both; if neither is set, validation uses
            dtype-aware defaults.
        atol: Optional absolute tolerance override.
        precision: Arithmetic of the reference for graphs that support
            float64 (see ``pytorch_ops.float64_reference_supported``).
    """

    provider: ReferenceProviderName = ReferenceProviderName.NONE
    rtol: Optional[float] = None
    atol: Optional[float] = None
    precision: ReferencePrecision = ReferencePrecision.FLOAT64

    def __post_init__(self) -> None:
        """Validate and normalize configuration values."""
        try:
            self.provider = ReferenceProviderName(self.provider)
        except ValueError as e:
            raise ValueError(_one_of("--validate", ReferenceProviderName)) from e
        try:
            self.precision = ReferencePrecision(self.precision)
        except ValueError as e:
            raise ValueError(
                _one_of("--reference-precision", ReferencePrecision)
            ) from e
        if self.rtol is not None and self.rtol < 0:
            raise ValueError("--rtol must be >= 0")
        if self.atol is not None and self.atol < 0:
            raise ValueError("--atol must be >= 0")

    @property
    def enabled(self) -> bool:
        """True when a non-`none` reference provider is selected."""
        return self.provider is not ReferenceProviderName.NONE

    @property
    def tolerance_override(self) -> Optional[tuple[float, float]]:
        """Return explicit validation tolerances, or None for dtype-aware defaults."""
        if self.rtol is None and self.atol is None:
            return None
        value = self.rtol if self.rtol is not None else self.atol
        return (
            self.rtol if self.rtol is not None else value,
            self.atol if self.atol is not None else value,
        )


@dataclass
class MetricsConfig:
    """Controls which metric sources are collected during benchmarking.

    Two collection modes:

    * Always-on (``basic``) — zero-overhead probes wrapped around the
      timed loop: analytical FLOPs/IO, workspace, host rusage + RAM,
      amdsmi GPU snapshot, machine metadata.
    * Opt-in profiling pass (``pmc_set``, ``trace``, ``perf``,
      ``roofline``) — each runs the workload again under an external
      profiling tool. Kept separate from the timed pass so PMC sampling
      and roofline replay don't pollute the headline timing.

    Attributes:
        basic: Run the always-on probes. False disables all metric
            collection — useful for clean engine-comparison timing.
        trace: Re-run the benchmark under
            ``rocprofv3 --kernel-trace --memory-copy-trace`` and write a
            Perfetto (``pftrace``) trace file.
        pmc_set: ``basic`` | ``memory`` | ``flops`` | ``all`` — re-run
            under ``rocprofv3 --pmc <set>`` and fold per-kernel counter
            aggregates into ``extra_metrics["pmc"]``. ``all`` requires
            ``pmc_allow_multipass`` because the union of sets crosses the
            single-pass replay budget on most arches.
        perf: Re-run wrapped in ``perf stat -x,`` to collect CPU cycles
            and instructions. Kernel-space events are dropped silently
            when ``/proc/sys/kernel/perf_event_paranoid > 1``.
        roofline: Re-run under ``rocprof-compute profile --roof-only``
            to capture empirical HBM/compute ceilings at rocprof-
            compute's default datatype (FP32). The CSV outputs
            (``roofline.csv``, ``sysinfo.csv``) and the workload
            directory land in ``extra_metrics["roofline"]`` as
            ``roofline_csv`` / ``sysinfo_csv`` / ``workload_path``. The
            PDF/HTML plot is rendered post-hoc by the user via
            ``rocprof-compute analyze --path <workload_path>
            [--roofline-data-type FP16]``; we don't expose a profile-
            time datatype knob because rocprof-compute's ``profile``
            mode doesn't accept one.
        pmc_allow_multipass: Required for ``--pmc all``. Without it,
            ``all`` is rejected at config-build time because the rocprofv3
            multi-pass replay budget is easy to exceed and the resulting
            multi-pass replay has been observed to hang for minutes on
            sub-second workloads.
        profiling_output_dir: Root directory for profiling artefacts.
            ``None`` until the orchestrator resolves a default
            (``./profiling-output/<utc-timestamp>/``) at suite start.
        profiling_timeout_s: Wall-clock budget (seconds) for each external
            profiler subprocess. Default 600 s; ``0`` disables. Sized to
            absorb a heavy graph under multi-pass PMC replay on a slow
            host while still bounding a wedged child so the suite doesn't
            block indefinitely.
    """

    basic: bool = True
    trace: bool = False
    pmc_set: Optional[str] = None
    perf: bool = False
    roofline: bool = False
    pmc_allow_multipass: bool = False
    profiling_output_dir: Optional[Path] = None
    profiling_timeout_s: int = 600

    def __post_init__(self) -> None:
        """Validate choices, the multipass opt-in, and the timeout."""
        if self.pmc_set is not None and self.pmc_set not in PMC_SET_CHOICES:
            raise ValueError("--pmc must be one of: " + ", ".join(PMC_SET_CHOICES))
        # The 'all' PMC set unions every counter group; rocprofv3 falls
        # back to multi-pass replay, which has been observed to hang for
        # minutes on what should be a sub-second run. Require the explicit
        # opt-in so users discover the cost.
        if self.pmc_set == "all" and not self.pmc_allow_multipass:
            raise ValueError(
                "--pmc all requires --pmc-allow-multipass: rocprofv3 "
                "falls back to multi-pass replay for the unioned counter "
                "set, which can hang on small workloads. Pick "
                "--pmc basic|memory|flops for a single-pass run."
            )
        if isinstance(self.profiling_output_dir, str):
            self.profiling_output_dir = Path(self.profiling_output_dir)
        if self.profiling_timeout_s < 0:
            raise ValueError(
                f"--profiling-timeout must be >= 0 (0 disables); "
                f"got {self.profiling_timeout_s}"
            )

    @property
    def opt_in_pass_requested(self) -> bool:
        """True when any opt-in profiling source was requested."""
        return bool(self.trace or self.pmc_set or self.perf or self.roofline)

    @property
    def extra_runs_per_engine(self) -> int:
        """How many additional workload runs each opt-in source contributes.

        Each opt-in profiling source re-runs the workload once under its
        external tool. The always-on probes wrap the timed pass and
        does not add a run. Used by the reporter to give the user an
        upfront cost estimate.
        """
        return (
            int(self.pmc_set is not None)
            + int(self.trace)
            + int(self.perf)
            + int(self.roofline)
        )


_EngineKey = TypeVar("_EngineKey", bound=int | str)


@dataclass(frozen=True)
class EngineSelection(Generic[_EngineKey]):
    """One ordered engine execution selection.

    The plugin path is attached to the selection row rather than looked up by
    engine ID so repeated engine IDs can be benchmarked against different
    plugin builds.
    """

    engine_id: _EngineKey
    plugin_path: Optional[Path] = None
    knobs: Optional[Dict[str, Any]] = None


@dataclass
class SuiteConfig:
    """Configuration for suite execution mode.

    Controls how the suite runner iterates providers/engines and validates
    correctness for each graph.

    Attributes:
        warmup_iters: Number of warmup iterations per provider/engine.
        benchmark_iters: Number of benchmark iterations for timing.
        seed: Random seed for reproducible inputs.
        engine_filter: If set, ordered engine selections to run.
        excluded_engines: Engine IDs or globs excluded from hipDNN execution.
        validation: Reference validation configuration (provider + tolerances).
        verbose: If True, print rich per-engine block per graph instead of summary.
        oracle: Build and time a second plan per engine with
            ``global.benchmarking=1``, so providers sample their candidate
            kernels, against the OOTB plan. PyTorch rows get a tuned run in
            an isolated subprocess. Cannot be combined with ``autotune``.
        metrics: Metric collection configuration. Defaults to the always-on
            probes and no extra runs.
        runtime: Runtime, or comma list of runtimes, that executes each graph
            (``hipdnn`` runs discovered engine plugins, ``pytorch`` runs the
            graph through the PyTorch executor as a single engine row,
            ``rocke`` launches rocKE kernels directly (SDPA forward today),
            one row per kernel; ``aiter`` launches AITER SDPA kernels
            directly, one row per backend, and ``aiter:auto`` only
            AITER's own selection). Several runtimes add
            their rows to the same graph. After ``__post_init__`` it holds
            the first runtime and ``runtimes`` holds all of them.
        pytorch_sdpa_backend: Strict PyTorch SDPA category selection for
            PyTorch timing or reference execution.
        pytorch_rocm_fa_library: Optional ROCm Flash Attention library
            preference for default, Flash, or efficient SDPA.
    """

    warmup_iters: int = 10
    benchmark_iters: int = 100
    seed: int = 0
    engine_filter: Optional[List[int | str]] = None
    excluded_engines: Optional[List[int | str]] = None
    verbose: bool = False
    oracle: bool = False
    metrics: MetricsConfig = field(default_factory=MetricsConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    plugin_paths: Optional[List[Path]] = None
    #: One runtime name or a comma list (``hipdnn,rocke``). ``__post_init__``
    #: sets ``runtimes`` from it and keeps the first of them here.
    runtime: RuntimeName = RuntimeName.HIPDNN
    pytorch_sdpa_backend: PyTorchSdpaBackendName = PyTorchSdpaBackendName.DEFAULT
    pytorch_rocm_fa_library: Optional[str] = None
    #: Sample every knob-filtered candidate on first execute and cache the
    #: winner (HIPDNN_FORCE_BENCHMARKING=1). Off, an engine serves its cold
    #: heuristic's rank-0 pick, so the table measures the heuristic rather than
    #: what the shipped kernel set can deliver.
    autotune: bool = False
    #: ``--benchmark-work-dir``: compile caches and the kept OOTB and tuned
    #: selection states (``common.work_dir``). ``None``: the default work dir.
    benchmark_work_dir: Optional[str] = None
    #: Run this command on a new, empty selection state in the system
    #: temporary directory instead of a kept one (``common.work_dir``).
    fresh_state: bool = False
    raw_samples: bool = False
    pytorch_stock_env: bool = False
    #: Wall-clock limit per tuned child or OOTB PyTorch request. Zero disables it.
    oracle_timeout_s: int = 1800
    #: Benchmark one engine on a warm handle. Needs one ``--engine`` and a
    #: ``--plugin-path`` that names its plugin library.
    fast: bool = False
    #: Summed device-time budget per timed loop (0 = fixed iteration count).
    min_time_ms: float = 0.0
    #: ``warm``, ``cold`` (read-only capacity sweep), or ``rotate`` (I/O ring).
    cache_mode: str = "warm"
    #: Rotating buffer ring size when ``cache_mode == "rotate"`` (0 = auto).
    rotate_buffers: int = 0
    #: Executions per timed sample (rocKE block timing when > 1).
    timing_block: int = 1
    #: Named input-value generation recipe (see INPUT_RECIPE_CHOICES).
    input_recipe: str = "centered"
    #: Explicit hipDNN knob pins (``knob_id -> int|float|str``).
    knobs: Optional[Dict[str, Any]] = None
    engine_knobs: Optional[List[Optional[Dict[str, Any]]]] = None
    resolved_engine_selections: Optional[List[EngineSelection[int]]] = field(
        default=None, init=False, repr=False
    )
    #: Sweep exact candidate knob tuples for explicit hipDNN engines.
    sweep_knobs: bool = False
    #: Optional JSON file supplying exact candidate knob tuples for ``--sweep-knobs``.
    knob_candidates: Optional[Path] = None
    #: Preloaded candidates from ``knob_candidates``, populated at CLI startup.
    parsed_knob_candidates: Optional[Tuple[Any, ...]] = field(
        default=None, init=False, repr=False
    )
    #: Suppress progress output; tables and the summary still print.
    quiet: bool = False
    #: Write the JSON result without whitespace (default: one-space indent).
    compact_json: bool = False
    #: Allow stall-gated timing (``TimingPolicy.stall_gate``). Not a public
    #: option: the tuned-PyTorch child gets the parent's value through the
    #: hidden ``--no-stall-gate`` flag, so both plans use one timing mode.
    stall_gate: bool = True
    iteration_budget_ms: int = 0
    tuned_child_input_spec: Optional[Path] = field(default=None, init=False, repr=False)
    tuned_worker: bool = field(default=False, init=False, repr=False)
    #: Timing loop policy built from the fields above in ``__post_init__``.
    timing_policy: TimingPolicy = field(init=False, repr=False)
    #: Every selected runtime, in run order (see :func:`parse_runtimes`).
    runtimes: Tuple[RuntimeName, ...] = field(init=False)
    #: The AITER rows of each graph; ``aiter:auto`` in ``--runtime`` selects
    #: :attr:`AiterRows.AUTO`.
    aiter_rows: AiterRows = field(init=False)
    synthetic_op: Tuple[str, ...] = ()
    synthetic_size: Tuple[str, ...] = ()
    hipdnn_default: bool = False

    @classmethod
    def from_namespace(cls, args: argparse.Namespace) -> "SuiteConfig":
        """Build a suite config from merged CLI/config-file arguments.

        ``args`` must hold every public option (``apply_config_file`` merges
        the defaults). hipDNN and rocKE runs without ``--plugin-path`` fall
        back to the ROCm install's plugin directory; rocKE reads the
        hip-kernel-provider descriptors there.
        """
        plugin_paths = args.plugin_path
        if plugin_paths is None and {RuntimeName.HIPDNN, RuntimeName.ROCKE} & set(
            parse_runtimes(args.runtime)
        ):
            from ..common.rocm_runtime import default_hipdnn_plugin_paths

            plugin_paths = default_hipdnn_plugin_paths()
        return cls(
            warmup_iters=args.warmup,
            benchmark_iters=args.iters,
            min_time_ms=args.min_time_ms,
            iteration_budget_ms=getattr(args, "iteration_budget_ms", 0),
            cache_mode=args.cache_mode,
            rotate_buffers=getattr(args, "rotate_buffers", 0),
            timing_block=args.timing_block,
            seed=args.seed,
            input_recipe=getattr(args, "input_recipe", "centered"),
            hipdnn_default=getattr(args, "hipdnn_default", False),
            engine_filter=args.engine,
            excluded_engines=getattr(args, "exclude_engine", None),
            knobs=getattr(args, "knob", None),
            engine_knobs=getattr(args, "engine_knobs", None),
            sweep_knobs=bool(getattr(args, "sweep_knobs", False)),
            knob_candidates=getattr(args, "knob_candidates", None),
            verbose=args.verbose,
            quiet=args.quiet,
            compact_json=args.compact_json,
            oracle=args.oracle,
            metrics=MetricsConfig(
                basic=args.metrics,
                trace=args.trace,
                pmc_set=args.pmc,
                perf=args.perf,
                roofline=args.roofline,
                pmc_allow_multipass=args.pmc_allow_multipass,
                profiling_output_dir=args.profiling_output_dir,
                profiling_timeout_s=args.profiling_timeout,
            ),
            validation=ValidationConfig(
                provider=args.validate,
                rtol=args.rtol,
                atol=args.atol,
                precision=args.reference_precision,
            ),
            plugin_paths=plugin_paths,
            runtime=args.runtime,
            pytorch_sdpa_backend=args.pytorch_sdpa_backend,
            pytorch_rocm_fa_library=args.pytorch_rocm_fa_library,
            autotune=args.autotune,
            benchmark_work_dir=(
                str(args.benchmark_work_dir) if args.benchmark_work_dir else None
            ),
            fresh_state=args.fresh_state,
            raw_samples=args.raw_samples,
            pytorch_stock_env=args.pytorch_stock_env,
            oracle_timeout_s=args.oracle_timeout,
            fast=args.fast,
            stall_gate=args.stall_gate,
            synthetic_op=tuple(getattr(args, "synthetic_op", None) or ()),
            synthetic_size=tuple(getattr(args, "synthetic_size", None) or ()),
        )

    def __post_init__(self) -> None:
        """Validate values and cross-field constraints; messages name CLI flags."""
        if self.input_recipe not in INPUT_RECIPE_CHOICES:
            raise ValueError(
                "--input-recipe must be one of: " + ", ".join(INPUT_RECIPE_CHOICES)
            )
        if isinstance(self.knob_candidates, str):
            self.knob_candidates = Path(self.knob_candidates)
        self.timing_policy = TimingPolicy(
            warmup_iters=self.warmup_iters,
            iters=self.benchmark_iters,
            min_time_ms=self.min_time_ms,
            iteration_budget_ms=self.iteration_budget_ms,
            max_iters=max(TimingPolicy.max_iters, self.benchmark_iters),
            cache_mode=self.cache_mode,
            timing_block=self.timing_block,
            stall_gate=self.stall_gate,
            rotate_buffers=self.rotate_buffers,
        )
        if self.hipdnn_default:
            for flag, active in (
                ("--engine", self.engine_filter is not None),
                ("--exclude-engine", self.excluded_engines),
                ("--knob", self.knobs or self.engine_knobs),
                ("--sweep-knobs", self.sweep_knobs),
                ("--knob-candidates", self.knob_candidates),
                ("--autotune", self.autotune),
                ("--oracle", self.oracle),
                ("--fast", self.fast),
            ):
                if active:
                    raise ValueError(f"--hipdnn-default cannot be combined with {flag}")
        if self.engine_filter is not None and len(self.engine_filter) == 0:
            raise ValueError("--engine must list at least one engine")
        if self.excluded_engines is not None:
            self.excluded_engines = list(dict.fromkeys(self.excluded_engines))
        if any(
            isinstance(engine_id, int)
            for engine_id in set(self.engine_filter or ()).intersection(
                self.excluded_engines or ()
            )
        ):
            raise ValueError(
                "--engine and --exclude-engine cannot select the same engine"
            )
        if self.plugin_paths is not None:
            if len(self.plugin_paths) == 0:
                raise ValueError("--plugin-path must list at least one path")
            self.plugin_paths = [Path(p) for p in self.plugin_paths]

            if len(self.plugin_paths) > 1:
                if self.engine_filter is None:
                    raise ValueError(
                        "--plugin-path with multiple entries requires --engine"
                    )
                if len(self.plugin_paths) != len(self.engine_filter):
                    raise ValueError(
                        "--plugin-path entry count must be 1 or match --engine count"
                    )
        try:
            self.runtimes, self.aiter_rows = parse_runtime_selection(self.runtime)
        except ValueError as e:
            raise ValueError(f"--runtime {e}") from e
        self.runtime = self.runtimes[0]
        if self.pytorch_stock_env and (
            self.pytorch_rocm_fa_library is not None
            or self.pytorch_sdpa_backend != PyTorchSdpaBackendName.DEFAULT
            or self.oracle
            or RuntimeName.PYTORCH not in self.runtimes
        ):
            raise ValueError(
                "--pytorch-stock-env requires the pytorch runtime with default "
                "dispatch, no FA library override and no --oracle"
            )
        if RuntimeName.SYNTHETIC in self.runtimes:
            if len(self.runtimes) != 1:
                raise ValueError(
                    "--runtime synthetic cannot be combined with other runtimes"
                )
            unsupported = [
                ("--fresh-state", self.fresh_state),
                (
                    "--pytorch-sdpa-backend",
                    self.pytorch_sdpa_backend != PyTorchSdpaBackendName.DEFAULT,
                ),
                ("--pytorch-rocm-fa-library", self.pytorch_rocm_fa_library is not None),
                ("--input-recipe", self.input_recipe != "centered"),
            ]
            flags = [flag for flag, present in unsupported if present]
            if flags:
                raise ValueError(
                    f"{', '.join(flags)} not supported with --runtime synthetic"
                )
        if self.oracle and self.autotune:
            # --autotune sets HIPDNN_FORCE_BENCHMARKING=1, which providers apply
            # over the knob, so the OOTB plan would be tuned too.
            raise ValueError(
                "--oracle and --autotune cannot be combined: --autotune tunes "
                "the OOTB plan too, so the comparison would measure nothing"
            )
        if self.oracle_timeout_s < 0:
            raise ValueError(
                f"--oracle-timeout must be >= 0 (0 disables); "
                f"got {self.oracle_timeout_s}"
            )
        (
            self.pytorch_sdpa_backend,
            self.pytorch_rocm_fa_library,
        ) = _normalize_pytorch_sdpa_settings(
            self.pytorch_sdpa_backend,
            self.pytorch_rocm_fa_library,
        )
        if self.knobs and self.engine_filter is None:
            raise ValueError("--knob requires --engine")
        if self.knobs and self.sweep_knobs:
            raise ValueError("--knob cannot be combined with --sweep-knobs")
        if self.engine_knobs is not None and (
            self.engine_filter is None
            or len(self.engine_knobs) != len(self.engine_filter)
        ):
            raise ValueError("Config engine knob entry count must match --engine count")
        if self.engine_knobs and self.sweep_knobs:
            raise ValueError(
                "Config engine knobs cannot be combined with --sweep-knobs"
            )
        if self.sweep_knobs:
            if self.engine_filter is None:
                raise ValueError("--sweep-knobs requires --engine")
            if self.autotune or self.oracle:
                raise ValueError(
                    "--sweep-knobs cannot be combined with --autotune or --oracle"
                )
        if self.knob_candidates is not None and not self.sweep_knobs:
            raise ValueError("--knob-candidates requires --sweep-knobs")
        runtime_options = [
            ("--hipdnn-default", self.hipdnn_default),
            ("--engine", self.engine_filter is not None),
            ("--exclude-engine", bool(self.excluded_engines)),
            ("--knob", bool(self.knobs)),
            ("--sweep-knobs", self.sweep_knobs),
            ("--knob-candidates", self.knob_candidates is not None),
            ("--pmc", self.metrics.pmc_set is not None),
            ("--trace", self.metrics.trace),
            ("--perf", self.metrics.perf),
            ("--roofline", self.metrics.roofline),
            ("--autotune", self.autotune),
            ("--oracle", self.oracle),
            ("--plugin-path", self.plugin_paths is not None),
            ("--synthetic-op", bool(self.synthetic_op)),
            ("--synthetic-size", bool(self.synthetic_size)),
            (
                "--validate pytorch",
                self.validation.provider is ReferenceProviderName.PYTORCH,
            ),
        ]
        honoured = frozenset().union(*(RUNTIME_OPTIONS[r] for r in self.runtimes))
        flags = [f for f, present in runtime_options if present and f not in honoured]
        if (
            RuntimeName.PYTORCH in self.runtimes
            and self.validation.provider is ReferenceProviderName.PYTORCH
        ):
            # The reference row would time the same PyTorch graph again.
            flags.append("--validate pytorch")
        if flags:
            names = ",".join(r.value for r in self.runtimes)
            raise ValueError(
                f"{', '.join(dict.fromkeys(flags))} not supported with "
                f"--runtime {names}"
            )
        if self.fast:
            self._check_fast()

    def _check_fast(self) -> None:
        """Keep fast mode limited to timing one hipDNN engine."""
        rejected = [
            ("--validate", self.validation.enabled),
            ("--exclude-engine", bool(self.excluded_engines)),
            ("--oracle", self.oracle),
            ("--sweep-knobs", self.sweep_knobs),
            ("--pmc", self.metrics.pmc_set is not None),
            ("--trace", self.metrics.trace),
            ("--perf", self.metrics.perf),
            ("--roofline", self.metrics.roofline),
            ("--runtime other than hipdnn", self.runtimes != (RuntimeName.HIPDNN,)),
        ]
        flags = [flag for flag, present in rejected if present]
        if flags:
            raise ValueError(f"{', '.join(flags)} not supported with --fast")
        if self.engine_filter is None or len(self.engine_filter) != 1:
            raise ValueError("--fast requires exactly one --engine")
        if self.plugin_paths is None or len(self.plugin_paths) != 1:
            raise ValueError(
                "--fast requires --plugin-path to name one plugin library file"
            )

    @property
    def plugin_path(self) -> Optional[Path]:
        """Return the shared plugin path when exactly one path is configured."""
        if self.plugin_paths is None or len(self.plugin_paths) != 1:
            return None
        return self.plugin_paths[0]

    def engine_selections_for(
        self, engine_ids: List[_EngineKey]
    ) -> List[EngineSelection[_EngineKey]]:
        """Return ordered engine selections for the provided engine IDs.

        ``engine_ids`` is either the explicit ``--engine`` list, where duplicate
        IDs are meaningful selections, or the backend-discovered engine list.
        Multiple plugin paths are only valid with an explicit engine list and
        are associated positionally with that list.
        """
        paths = self.plugin_paths or ()
        if len(paths) > 1 and len(engine_ids) != len(paths):
            raise ValueError(
                "--plugin-path entry count must be 1 or match --engine count"
            )
        shared_path = self.plugin_path
        return [
            EngineSelection(
                engine_id,
                paths[i] if len(paths) > 1 else shared_path,
                self.engine_knobs[i] if self.engine_knobs else None,
            )
            for i, engine_id in enumerate(engine_ids)
        ]

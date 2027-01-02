# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Per-graph row iteration: every selected runtime adds its rows to the graph.

Each runtime turns a graph into a :class:`RuntimePlan` (its engines, or why
none applies) before inputs exist. :func:`run_graph` then generates inputs and
the ``--validate`` reference once, and appends each runtime's rows in run
order. Every row is timed by ``timing.measure`` (through the executors).
"""

import copy
import gc
import json
import re
import sys
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from ..common import torch_support
from ..common.exceptions import (
    ExecutionError,
    InputGenerationError,
    InvalidKnobError,
    KnobConstraintError,
    ReferenceDeviceFault,
    UnsupportedGraphError,
    is_gpu_context_fault,
)
from ..common.work_dir import benchmarks_kernels
from ..config.benchmark_config import (
    AiterRows,
    EngineSelection,
    PyTorchSdpaBackendName,
    ReferencePrecision,
    RuntimeName,
    SuiteConfig,
    TimingPolicy,
)
from ..execution.buffer_manager import (
    BufferManager,
    InputSpec,
    buffer_set_bytes,
    hipdnn_input_device,
    initialize_buffer_ring,
    input_fingerprint,
    make_input_spec,
)
from ..execution.executor import (
    Executor,
    hipdnn_rng_dump_pass,
    is_graph_capture_opt_out,
)
from ..execution.knob_sweep import enumerate_candidates
from ..execution.timing import (
    MIXED_MODE_RERUN_REASON,
    STALL_RERUN_REASON,
    Measurement,
    MixedModeFallbackError,
    StallFallbackError,
    Timer,
    _detect_flush_bytes,
    is_cuda_torch,
    query_free_vram_bytes,
)
from ..graph.loader import tensors_by_uid
from ..graph.tensor_info import TensorInfo
from ..graph.varlen import resolve_varlen_layouts, sdpa_varlen_alibi_skip_reason
from ..metrics import GpuSmiProbe, compute_flops, compute_io_bytes, derive_throughputs
from ..metrics._diagnostic import warn_once
from ..metrics.analytical import ANALYTICAL_FORMULA_VERSION
from ..reporting.reporter import Reporter
from ..reporting.statistics import (
    BenchmarkStats,
    TimingInfo,
    host_bound_warnings,
    noise_warnings,
)
from ..reporting.suite_results import (
    CorrectnessResult,
    GraphResult,
    ProviderEngineResult,
    engine_id_hex,
    graph_id_for,
)
from ..validation import ReferenceOutput, ReferenceProvider, ReferenceProviderRegistry
from .aiter_sdpa import AiterBackend, AiterDevice, aiter_problem, backend_rows
from .correctness import check_correctness, check_rng_dump, mismatch, unchecked
from .oracle import (
    BENCHMARKING_KNOB,
    TunedWorkerPool,
    run_cudnn_tuned,
    run_hipdnn_tuned,
    run_pytorch_tuned,
)
from .pytorch_dispatch import DISPATCH_NOTICE, preload_torch, try_capture_dispatch
from .pytorch_worker import PyTorchWorker
from .rocke_sdpa import (
    Catalog,
    RockeKernel,
    SdpaProblem,
    auto_kernel,
    catalog_kernels,
    sdpa_problem,
)
from .sdpa_dropout import (
    RngDump,
    RngDumpGraph,
    backward_philox_skip_reason,
    find_rng_dumps,
    synthesize_rng_dumps,
)
from .sdpa_backward_diagnostic import diagnose_backward
from .sdpa_graph import DenseSdpa
from .worker_process import WorkerError


@dataclass
class _GraphContext:
    """Per-graph state shared by every row of one graph."""

    graph_path: Path
    graph_json: Dict[str, Any]
    graph_name: str
    tensor_infos: List[TensorInfo]
    config: SuiteConfig
    reporter: Reporter
    input_data: Dict[int, Any] | InputSpec
    input_fingerprint: Optional[str] = None
    flops: Optional[int] = None
    io_bytes: Optional[int] = None
    reference_outputs: Optional[Dict[int, ReferenceOutput]] = None
    reference_error: Optional[str] = None
    reference_fault: Optional[str] = None
    # Set when validation was skipped on purpose (rows stay unchecked).
    validation_skip_reason: Optional[str] = None
    # The rng_dump output of a Philox dropout graph: each engine row is graded
    # against a reference built from its own dump.
    philox: Tuple[RngDump, ...] = ()
    rng_dump_graph: Optional[RngDumpGraph] = None
    graph_json_str: str = ""  # hipDNN runs only
    resources: ExitStack = field(default_factory=ExitStack)
    pytorch_worker: Optional[PyTorchWorker] = None
    tuned_workers: Optional[TunedWorkerPool] = None
    input_spec_path: Optional[Path] = None
    reference_row: Optional[ProviderEngineResult] = None
    reference_pending: bool = False
    _input_buffer: Any = field(default=None, init=False)
    _input_buffer_key: Optional[tuple] = field(default=None, init=False)

    def release_inputs(self) -> None:
        buffer, self._input_buffer = self._input_buffer, None
        self._input_buffer_key = None
        if buffer is not None:
            buffer.cleanup()

    def prepare_with_input_cache(self, prepare):
        try:
            return prepare()
        except Exception as error:
            if self._input_buffer is None or not _OUT_OF_MEMORY.search(str(error)):
                raise
            self.release_inputs()
        return prepare()

    def buffer_ring(
        self,
        stack,
        manager,
        device,
        count=None,
        *,
        timer="hip",
        warnings=None,
        storage_bytes=None,
    ):
        keep_inputs = (
            not self.config.fast
            and isinstance(self.input_data, InputSpec)
            and self.input_data.backward
        )
        device_key = str(device)
        if keep_inputs and device_key == "cuda":
            device_key = f"cuda:{sys.modules['torch'].cuda.current_device()}"
        key = (manager, device_key)
        if self._input_buffer_key != key:
            self.release_inputs()
        if count is None:
            retained = 0
            if self._input_buffer is not None:
                retained = buffer_set_bytes(
                    [info for info in self.tensor_infos if not info.is_output],
                    storage_bytes,
                )
            count = _rotate_count(
                self,
                timer=timer,
                retained_bytes=retained,
                warnings=warnings,
                storage_bytes=storage_bytes,
            )
        first = self._input_buffer
        reuse_first = first is not None
        if not reuse_first:
            first = manager(self.tensor_infos, device=device)
        ring = [first]
        if keep_inputs:

            def release_first():
                first.cleanup(keep_inputs=self._input_buffer is first)

            stack.callback(release_first)
        else:
            stack.enter_context(first)
        ring.extend(
            stack.enter_context(manager(self.tensor_infos, device=device))
            for _ in range(count - 1)
        )
        try:
            initialize_buffer_ring(ring, self.input_data, reuse_first=reuse_first)
        except BaseException:
            self.release_inputs()
            raise
        if keep_inputs and not reuse_first:
            self.resources.callback(self.release_inputs)
            self._input_buffer = first
            self._input_buffer_key = key
        return ring

    @property
    def validation_graph(self) -> Dict[str, Any]:
        return self.rng_dump_graph.graph if self.rng_dump_graph else self.graph_json

    @property
    def validation_infos(self) -> List[TensorInfo]:
        if self.rng_dump_graph is not None:
            return [*self.tensor_infos, *self.rng_dump_graph.outputs]
        return self.tensor_infos

    @property
    def dump_uids(self) -> Set[int]:
        return {dump.uid for dump in self.philox}

    def prepare_references(self) -> None:
        if self.reference_pending:
            self.reference_pending = False
            self.reference_row = (
                _prepare_worker_references(self)
                if self.pytorch_worker is not None
                else _prepare_references(self)
            )
            if self.reference_fault is not None:
                raise ReferenceDeviceFault(
                    f"PyTorch reference caused a GPU context fault: {self.reference_fault}"
                )

    def child_input_spec(self) -> Optional[Path]:
        if self.input_spec_path is None and isinstance(self.input_data, InputSpec):
            root = Path(
                self.resources.enter_context(
                    tempfile.TemporaryDirectory(prefix="dnn-bench-inputs-")
                )
            )
            self.input_spec_path = root / "inputs.json"
            self.input_spec_path.write_text(
                json.dumps(self.input_data.payload()), encoding="utf-8"
            )
        return self.input_spec_path


#: Fraction of currently free GPU VRAM the rotating buffer ring may occupy.
#: Leaves headroom for workspaces, allocator fragmentation and kernel scratch.
_ROTATE_VRAM_FRACTION = 0.6
_ROTATE_MAX_SETS = 256


def _rotate_count(
    ctx: _GraphContext,
    timer: str = "hip",
    *,
    reserve_bytes: int = 0,
    retained_bytes: int = 0,
    warnings: Optional[List[str]] = None,
    storage_bytes=None,
) -> int:
    """Number of independent I/O buffer sets for ``--cache-mode rotate``.

    Auto-sized rings target the active GPU's calibrated cache-eviction size
    (``_detect_flush_bytes``) and clamp to stay within ``_ROTATE_VRAM_FRACTION``
    of currently free VRAM. Raises :class:`ExecutionError` when the requested
    or minimum 2-set ring would exceed the safe VRAM budget.
    """
    if ctx.config.cache_mode != "rotate":
        return 1
    per_set = buffer_set_bytes(ctx.tensor_infos, storage_bytes)
    free_vram = query_free_vram_bytes(timer)
    if free_vram is not None:
        free_vram += retained_bytes
    budget: Optional[int] = None
    if free_vram is not None:
        budget = max(
            0, int((free_vram - max(0, reserve_bytes)) * _ROTATE_VRAM_FRACTION)
        )
    mib = float(1 << 20)

    if ctx.config.rotate_buffers >= 2:
        requested = ctx.config.rotate_buffers
        if budget is not None and per_set > 0:
            max_fit = budget // per_set
            if requested > max_fit:
                hint = (
                    f"use --rotate-buffers {max_fit} or --cache-mode cold"
                    if max_fit >= 2
                    else "rerun with --cache-mode cold or --cache-mode warm"
                )
                raise ExecutionError(
                    f"--rotate-buffers {requested} needs {(requested * per_set) / mib:.1f} MiB, "
                    f"exceeding the safe VRAM budget ({budget / mib:.1f} MiB of "
                    f"{free_vram / mib:.1f} MiB free); {hint}"
                )
        return requested

    target = _detect_flush_bytes(timer)
    desired = (
        2 if per_set <= 0 else max(2, min(_ROTATE_MAX_SETS, (target // per_set) + 1))
    )
    if budget is not None and per_set > 0:
        max_fit = budget // per_set
        if max_fit < 2:
            raise ExecutionError(
                f"--cache-mode rotate needs at least 2 buffer sets ({(2 * per_set) / mib:.1f} MiB), "
                f"exceeding the safe VRAM budget ({budget / mib:.1f} MiB of "
                f"{free_vram / mib:.1f} MiB free); rerun with --cache-mode cold or --cache-mode warm"
            )
        if desired > max_fit:
            if warnings is not None:
                warnings.append(
                    f"rotate buffer count clamped from {desired} to {max_fit} to stay within "
                    f"safe VRAM budget ({budget / mib:.1f} MiB of {free_vram / mib:.1f} MiB free); "
                    f"ring size ({(max_fit * per_set) / mib:.1f} MiB) is below cache eviction "
                    f"target ({target / mib:.1f} MiB)"
                )
            desired = max_fit
    return desired


def set_plugin_path(hipdnn: Any, plugin_path: Optional[Path]) -> None:
    """Set the process-wide hipDNN plugin search path for the next handle."""
    if plugin_path is not None:
        hipdnn.set_engine_plugin_paths(
            [str(plugin_path)], hipdnn.PluginLoadingMode.ABSOLUTE
        )


def _engine_identity(handle: Any, engine_id: int) -> Tuple[str, str]:
    """(display name, plugin version) of a loaded engine.

    The name comes from the handle's engine info, else the handle's name
    lookup (it asks the loaded plugins, so it also names plugin-supplied
    ``hipkernel:*`` engines), else the built-in hipDNN registry, else the
    hex ID, so a row always has a printable label.
    """
    name: Optional[str] = None
    version = "unavailable"
    try:
        info = handle.get_engine_info(engine_id)
        name = str(info.engine_name or "") or None
        version = str(info.version or "") or version
    except Exception as e:
        warn_once("suite_runner", f"engine info lookup failed for {engine_id:#x}: {e}")
    if name is None:
        try:
            name = handle.engine_id_to_name(engine_id) or None
        except IndexError:
            pass  # the handle does not carry this ID
        except Exception as e:
            warn_once(
                "suite_runner", f"handle name lookup failed for {engine_id:#x}: {e}"
            )
    if name is None:
        try:
            import hipdnn_frontend as hipdnn

            name = hipdnn.engine_id_to_name(engine_id) or None
        except Exception:
            pass
    return name or engine_id_hex(engine_id) or "", version


def _hipdnn_buffer_device(
    reference_outputs: Optional[Dict[int, ReferenceOutput]],
) -> Optional[str]:
    """Torch device for hipDNN I/O buffers, or None for hipdnn.DeviceBuffer.

    Torch storage is used only when a device reference exists, so the
    outputs can be compared on the GPU. Timing-only runs, and runs whose
    reference is host-only, keep the DeviceBuffer baseline. ``"cuda"`` is
    torch's current device, which torch reads with ``hipGetDevice``. The
    hipDNN handle uses the same in-process HIP device, so the pointers
    belong to the handle's device.
    """
    if reference_outputs and any(
        ref.device_data is not None for ref in reference_outputs.values()
    ):
        return "cuda"
    return None


def _report_row(
    reporter: Reporter,
    label: str,
    run: Callable[[], ProviderEngineResult],
) -> ProviderEngineResult:
    """Run one row between progress events, stamping its start and wall time."""
    reporter.engine_start(label)
    started_at = datetime.now(timezone.utc).isoformat()
    with Timer() as t:
        row = run()
    row.started_at = started_at
    row.elapsed_time_ms = t.elapsed_ms
    reporter.engine_done(row)
    return row


def _throttled(after: Optional[Dict[str, Any]]) -> bool:
    # Only the SMU's throttle status counts: sclk alone moves with DPM demand
    # (1700 -> 1430 MHz over a 3-iteration loop on an idle MI210), so a lower
    # after-sample is not evidence of throttling. Check both the post-loop
    # status and any in-run sample.
    return bool(after and (after.get("throttle_status") or after.get("throttle_any")))


def _measure_row(
    row: ProviderEngineResult,
    ctx: _GraphContext,
    benchmark: Callable[[], Measurement],
) -> None:
    """Run the timed loop and record stats, provenance, clocks and warnings."""
    basic = ctx.config.metrics.basic
    probe = GpuSmiProbe() if basic else None
    if probe is not None and hasattr(probe, "sample_during"):
        with probe.sample_during() as telemetry:
            m = benchmark()
        row.clocks_after = telemetry or None
    else:
        m = benchmark()
        if probe is not None:
            row.clocks_after = probe.clocks()

    kernel = BenchmarkStats.from_timings(m.kernel_ms)
    host = BenchmarkStats.from_timings(m.host_ms)
    row.ootb.gpu_kernel_stats = kernel
    row.ootb.host_stats = host
    row.ootb.timing = TimingInfo.from_measurement(m)
    warnings = (
        list(row.warnings or [])
        + noise_warnings(kernel)
        + host_bound_warnings(kernel, host, m.mode)
    )
    if m.capped:
        warnings.append("capped at max_iters")
    if m.fallback_reason:
        # events mode: why staged timing was not used; block mode: a host
        # sync inside the timed span.
        text = f"{m.mode} timing: {m.fallback_reason}"
        warn_once("timing", text)
        warnings.insert(0, text)
    if _throttled(row.clocks_after):
        warnings.append("throttled")
    row.warnings = warnings

    if probe is not None:
        row.analytical_flops = ctx.flops
        row.flops_formula_version = (
            ANALYTICAL_FORMULA_VERSION if ctx.flops is not None else None
        )
        row.analytical_io_bytes = ctx.io_bytes
        row.ootb.derived_tflops_per_s, row.ootb.derived_gbytes_per_s = (
            derive_throughputs(ctx.flops, ctx.io_bytes, kernel.median_ms)
        )


def _reference_provider(
    config: SuiteConfig, graph_json: Dict[str, Any]
) -> Tuple[Optional[ReferenceProvider], Optional[str]]:
    """The requested reference provider for this graph, or why there is none."""
    name = config.validation.provider.value
    try:
        provider = ReferenceProviderRegistry.get_provider(name)
    except ValueError:
        return None, f"Reference provider '{name}' not registered"
    if not provider.is_available():
        return None, f"Reference provider '{name}' not available"
    if not provider.supports_graph(graph_json):
        return None, f"Reference provider '{name}' does not support this graph"
    return provider, None


def _compute_reference_outputs_once(
    ref_provider: ReferenceProvider,
    graph_json: Dict[str, Any],
    input_data: Dict[int, Any],
    config: SuiteConfig,
    precision: ReferencePrecision = ReferencePrecision.NATIVE,
    device: Optional[str] = None,
) -> Tuple[Optional[Dict[int, ReferenceOutput]], Optional[str]]:
    try:
        from .pytorch_ops import PyTorchSdpaBackendState, use_pytorch_sdpa_backend

        state = PyTorchSdpaBackendState(
            config.pytorch_sdpa_backend, config.pytorch_rocm_fa_library
        )
        with use_pytorch_sdpa_backend(state):
            outputs = ref_provider.compute_reference(
                graph_json, input_data, precision=precision, device=device
            )
            return outputs, None
    except Exception as e:
        return None, str(e)


def _pytorch_reference_outputs_from_buffer(
    buffer_manager: Any,
    keep_device: bool = True,
) -> Dict[int, ReferenceOutput]:
    """Collect reference outputs from a PyTorch buffer manager.

    With ``keep_device``, a GPU output stays on the device only: each engine
    compares on the GPU, and the rare host fallback copies it to the host for
    one comparison (``ReferenceOutput.host_data``). Otherwise ``data`` is a
    host copy.
    """
    outputs: Dict[int, ReferenceOutput] = {}
    tensors = buffer_manager.get_tensors()
    for tensor_info in buffer_manager.get_output_tensors():
        uid = tensor_info.uid
        tensor = tensors.get(uid)
        if tensor is None:
            continue
        if keep_device and tensor.is_cuda:
            outputs[uid] = ReferenceOutput(
                data=None, tensor_uid=uid, device_data=_owned(tensor.detach())
            )
        else:
            outputs[uid] = ReferenceOutput(
                data=buffer_manager.get_output_data(uid), tensor_uid=uid
            )
    return outputs


def _owned(tensor: Any) -> Any:
    """``tensor`` itself, or a compact copy when it is a view of a larger storage.

    The buffer manager only drops its references on exit, so a kept tensor
    stays valid without a copy. A view would keep its whole base allocation
    alive, which can be larger than a copy of the view.
    """
    if tensor.untyped_storage().nbytes() > tensor.numel() * tensor.element_size():
        return tensor.clone()
    return tensor


def _graph_context(
    graph_path: Path,
    graph_json: Dict[str, Any],
    tensor_infos: List[TensorInfo],
    config: SuiteConfig,
    reporter: Reporter,
    *,
    input_payload: Optional[Dict[str, Any]] = None,
) -> _GraphContext:
    graph_name = graph_json.get("name", graph_path.stem)
    input_data = make_input_spec(
        tensor_infos,
        config.seed,
        graph_json,
        recipe=config.input_recipe,
        payload=input_payload,
    )
    tensor_infos = resolve_varlen_layouts(tensor_infos, graph_json, input_data.controls)
    fp = input_fingerprint(input_data, tensor_infos)
    ctx = _GraphContext(
        graph_path=graph_path,
        graph_json=graph_json,
        graph_name=graph_name,
        tensor_infos=tensor_infos,
        config=config,
        reporter=reporter,
        input_data=input_data,
        philox=find_rng_dumps(graph_json) if config.validation.enabled else (),
        input_fingerprint=fp,
    )
    if config.validation.enabled:
        try:
            ctx.rng_dump_graph = synthesize_rng_dumps(graph_json)
        except UnsupportedGraphError as e:
            ctx.validation_skip_reason = f"validation skipped: {e}"
            warn_once("validation", f"{graph_name}: {ctx.validation_skip_reason}")
        if ctx.rng_dump_graph is not None:
            ctx.philox = find_rng_dumps(ctx.validation_graph)
    if config.metrics.basic:
        try:
            ctx.flops = compute_flops(graph_json, input_data.controls)
        except Exception as e:
            warn_once("analytical", f"compute_flops failed for {graph_name}: {e}")
        try:
            ctx.io_bytes = compute_io_bytes(tensor_infos)
        except Exception as e:
            warn_once("analytical", f"compute_io_bytes failed for {graph_name}: {e}")
    return ctx


def _package_version(distribution: str) -> str:
    try:
        from importlib.metadata import version

        return version(distribution)
    except Exception:
        return "unavailable"


def _run_pytorch_row(
    ctx: _GraphContext, role: Literal["engine", "reference"]
) -> Tuple[ProviderEngineResult, Optional[Dict[int, ReferenceOutput]]]:
    """Time the graph through PyTorch as one row (``_time_pytorch_row``).

    Then return PyTorch's cached VRAM to the device. The buffer manager
    empties the cache on exit, but the row's locals (and, after a failure,
    the exception's frames) still hold the executor and its intermediates at
    that point. They reach the cache only once the row returns. Without this
    release, hipDNN's own allocations (``hipMalloc``) for the same graph can
    fail although the device has room.
    """
    if ctx.pytorch_worker is not None:
        ctx.release_inputs()
        try:
            row = _pytorch_request(ctx, "engine")["row"]
            if row.status == "success":
                ctx.prepare_references()
        except (InputGenerationError, WorkerError) as e:
            return (
                ProviderEngineResult.error_row(
                    "pytorch", None, str(e), engine_name="pytorch"
                ),
                None,
            )
        _add_pytorch_oracle(ctx, row)
        return row, None
    try:
        return _time_pytorch_row(ctx, role)
    finally:
        _release_torch_cache()


def _release_torch_cache() -> None:
    """Free the tensors no longer referenced, then return PyTorch's cached VRAM.

    ``gc.collect()`` frees tensors held only by reference cycles, which
    ``empty_cache()`` alone cannot release.
    """
    torch = sys.modules.get("torch")
    try:
        if torch is None or not torch.cuda.is_initialized():
            return
        gc.collect()
        torch.cuda.empty_cache()
    except Exception:
        pass


_OUT_OF_MEMORY = re.compile(r"out ?of ?memory", re.IGNORECASE)


def _gpu_memory_at_row_start() -> Optional[str]:
    """Device memory as a row starts, reported if the row runs out of memory.

    Read only when torch has already initialized the GPU: initializing it
    here would itself take VRAM in a run that has no PyTorch rows. The
    device-free figure counts every process on the GPU; the PyTorch cache
    figure counts only this process.
    """
    torch = sys.modules.get("torch")
    try:
        if torch is None or not torch.cuda.is_initialized():
            return None
        free, total = torch.cuda.mem_get_info()
        cached = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    except Exception:
        return None
    gib = float(1 << 30)
    return (
        f"at row start the GPU had {free / gib:.1f} of {total / gib:.1f} GiB free "
        f"(all processes) and this process's PyTorch cache held "
        f"{cached / gib:.1f} GiB unused"
    )


def _failure_message(error: Exception, memory_at_start: Optional[str]) -> str:
    """``Type: message``, plus the row-start memory for out-of-memory errors."""
    message = f"{type(error).__name__}: {error}"
    if memory_at_start is not None and _OUT_OF_MEMORY.search(message):
        message = f"{message} [{memory_at_start}]"
    return message


def _row_step(stage: str, fatal: bool) -> Optional[str]:
    """What a reference row was doing when it failed, or None after both steps.

    The row has two steps, and naming the timed loop is the wrong thing to say
    about a failure of the second one. A failure after both (``post``: the
    tuned run, the reference warnings) is neither step.
    """
    if stage == "timing":
        return "Timing failed" if fatal else "Timing skipped"
    if stage == "reference":
        return "Reference output pass failed"
    return None


def _failed_pytorch_row(
    row: ProviderEngineResult,
    fatal: bool,
    message: str,
    role: Literal["engine", "reference"],
    stage: str,
) -> ProviderEngineResult:
    """The failed PyTorch row: which step failed, and its timings if it has any.

    A reference row has two steps. Once the timed loop is through, its numbers
    are real, so a later failure leaves them on the row instead of replacing
    it with a reason-only row.
    """
    step = _row_step(stage, fatal) if role == "reference" else None
    if step is not None:
        message = f"{step} ({message})."
    if stage == "timing":
        return _failed_row(_error_or_skip(fatal), row, message)
    row.status = "error" if fatal else "skipped"
    if fatal:
        row.error_message = message
    else:
        row.skip_reason = message
    return row


def _time_pytorch_row(
    ctx: _GraphContext, role: Literal["engine", "reference"]
) -> Tuple[ProviderEngineResult, Optional[Dict[int, ReferenceOutput]]]:
    """Time the graph through PyTorch as one row.

    ``role="reference"`` additionally extracts reference outputs for the
    engine comparison. Unsupported graphs are skipped unless the SDPA
    selection is strict. Any other failure of a default-dispatch reference
    is skipped (the CPU reference may still serve); any other failure of a
    strict SDPA selection or of the ``--runtime pytorch`` engine row is an
    error. A reference row that timed cleanly and then failed its output
    pass keeps the timings it measured.
    """
    config = ctx.config
    strict = config.pytorch_sdpa_backend is not PyTorchSdpaBackendName.DEFAULT
    row = ProviderEngineResult(
        runtime="pytorch",
        engine_id=None,
        engine_name="pytorch",
        status="success",
        role=role,
        engine_version=_package_version("torch"),
    )
    outputs: Optional[Dict[int, ReferenceOutput]] = None
    # "timing" until the timed loop is done, then "reference" while the
    # reference output pass runs. Whichever one raises is what the row has to
    # name, and a "reference" failure leaves real timings on the row.
    stage = "timing"
    memory_at_start = _gpu_memory_at_row_start()
    try:
        from . import pytorch_ops
        from .pytorch_buffer_manager import PyTorchCudaBufferManager
        from .pytorch_executor import PyTorchCudaExecutor

        executor = PyTorchCudaExecutor(
            ctx.graph_json,
            config.timing_policy,
            pytorch_sdpa_backend=config.pytorch_sdpa_backend,
            pytorch_rocm_fa_library=config.pytorch_rocm_fa_library,
        )
        executor.prepare()
        if role == "engine":
            ctx.prepare_references()
        # The executor's device, not the buffer manager's cuda:0 default.
        rot_warnings: List[str] = []
        with ExitStack() as stack:
            bms = ctx.buffer_ring(
                stack,
                PyTorchCudaBufferManager,
                executor.device,
                timer="torch",
                warnings=rot_warnings,
            )
            if rot_warnings:
                row.warnings = (row.warnings or []) + rot_warnings
            n_rot = len(bms)
            bm = bms[0]
            tensors = bm.get_tensors()
            if n_rot > 1:
                ring = [m.get_tensors() for m in bms]
                rot_bytes = n_rot * buffer_set_bytes(ctx.tensor_infos)
                _measure_row(
                    row,
                    ctx,
                    lambda: executor.benchmark(
                        tensors, tensors_ring=ring, rotated_bytes=rot_bytes
                    ),
                )
            else:
                _measure_row(row, ctx, lambda: executor.benchmark(tensors))
            row.warnings = (row.warnings or []) + executor.notes
            _record_dispatch(row, executor.capture_dispatch)
            # Timed PyTorch runs replace entries in a private ReplayTensors map.
            # Collect the selected backend separately from the grading formula.
            diagnose_backward(row, ctx, bm, lambda: executor.execute_once(tensors))
            if role == "reference":
                stage = "reference"
                bm.zero_outputs()
                # Timing above used the selected backend; the outputs the
                # engine rows are graded against come from repeatable SDPA.
                with pytorch_ops.reference_sdpa_pass():
                    executor.execute_once(tensors)
                # Keep GPU reference outputs on the device during OOTB timing
                # so profiling flags do not change the parent buffer backend.
                # Device references are freed before any profiling child runs.
                outputs = _pytorch_reference_outputs_from_buffer(bm, keep_device=True)
                stage = "post"
                diagnose_backward(row, ctx, bm, label="reference")
        if role == "reference":
            row.warnings = (row.warnings or []) + pytorch_ops.get_reference_warnings(
                ctx.graph_json
            )
        _add_pytorch_oracle(ctx, row)
    except ReferenceDeviceFault:
        raise
    except StallFallbackError:
        raise  # run_graph remeasures the whole graph unstalled.
    except InputGenerationError as e:
        return _failed_pytorch_row(row, True, str(e), role, stage), None
    except UnsupportedGraphError as e:
        return _failed_pytorch_row(row, strict, str(e), role, stage), None
    except Exception as e:
        fatal = role == "engine" or strict or is_gpu_context_fault(str(e))
        message = _failure_message(e, memory_at_start)
        return _failed_pytorch_row(row, fatal, message, role, stage), None
    return row, outputs


def _add_pytorch_oracle(ctx: _GraphContext, row: ProviderEngineResult) -> None:
    if not ctx.config.oracle or row.status != "success" or row.ootb.timing is None:
        return
    ctx.release_inputs()
    extra: Dict[str, Any] = {}
    if ctx.tuned_workers is not None:
        extra["pool"] = ctx.tuned_workers
    if row.ootb.timing.rotated_buffers > 1:
        extra["rotate_count"] = row.ootb.timing.rotated_buffers
    if (path := ctx.child_input_spec()) is not None:
        extra["input_spec_path"] = path
    run_pytorch_tuned(
        row=row,
        graph_path=ctx.graph_path,
        graph_json=ctx.graph_json,
        graph_name=ctx.graph_name,
        config=ctx.config,
        **extra,
    )


def _pytorch_request(ctx: _GraphContext, op: str, **kwargs: Any) -> Dict[str, Any]:
    return ctx.pytorch_worker.run(
        op,
        ctx.graph_path,
        ctx.config,
        expected_fingerprint=ctx.input_fingerprint,
        input_spec_path=ctx.child_input_spec(),
        **kwargs,
    )


def _prepare_worker_references(ctx: _GraphContext) -> Optional[ProviderEngineResult]:
    started_at = datetime.now(timezone.utc).isoformat()
    with Timer() as timer:
        row = _receive_worker_references(ctx)
    if row is not None:
        row.started_at = started_at
        row.elapsed_time_ms = timer.elapsed_ms
        ctx.reporter.engine_done(row)
    return row


def _receive_worker_references(ctx: _GraphContext) -> Optional[ProviderEngineResult]:
    try:
        reply = _pytorch_request(ctx, "reference")
    except (InputGenerationError, WorkerError) as e:
        ctx.reference_error = str(e)
        ctx.reporter.engine_start("pytorch reference")
        return ProviderEngineResult.error_row(
            "pytorch", None, str(e), engine_name="pytorch", role="reference"
        )
    ctx.reference_outputs = reply.get("outputs")
    ctx.reference_error = reply.get("reference_error")
    ctx.reference_fault = reply.get("reference_fault")
    ctx.validation_skip_reason = reply.get("validation_skip_reason")
    row = reply.get("row")
    if row is not None:
        ctx.reporter.engine_start("pytorch reference")
        _add_pytorch_oracle(ctx, row)
    return row


def _record_dispatch(
    row: ProviderEngineResult, capture: Callable[[], Dict[str, Any]]
) -> None:
    row.ootb.dispatch, warning = try_capture_dispatch(capture)
    if warning is not None:
        warn_once("dispatch", DISPATCH_NOTICE)
        row.warnings = (row.warnings or []) + [warning]


class EnginePrimer:
    """Primes an engine before its timed build.

    Priming absorbs the engine's one-time build costs (provider setup, cold
    plugin and kernel file reads), so the timed build starts warm. By default
    every row primes. With ``once`` (``--fast``: one handle for the whole
    run) only the first successful prime of each engine runs; later graphs
    find the engine already warm.
    """

    def __init__(self, once: bool = False) -> None:
        self._once = once
        self._primed: Set[Optional[int]] = set()

    def prime(
        self,
        handle: Any,
        graph_json_str: str,
        policy: TimingPolicy,
        engine_id: Optional[int],
    ) -> None:
        if self._once and engine_id in self._primed:
            return
        Executor(graph_json_str, policy).prime(handle, engine_id)
        self._primed.add(engine_id)


def run_single_provider_engine(
    ctx: _GraphContext,
    handle: Any,
    primer: EnginePrimer,
    engine_id: Optional[int],
    engine_name: str,
    engine_version: str,
    plugin_path: Optional[Path],
    *,
    knobs: Optional[Dict[str, Any]] = None,
    strict_knobs: bool = False,
    knob_errors_fatal: bool = False,
) -> ProviderEngineResult:
    """Build and time one engine plan, then validate its outputs."""
    config = ctx.config
    plugin = str(plugin_path) if plugin_path is not None else None
    row = ProviderEngineResult(
        runtime="hipdnn",
        engine_id=engine_id,
        engine_name=engine_name,
        status="success",
        engine_version=engine_version,
        plugin_path=plugin,
        knobs=dict(knobs) if knobs else None,
    )
    memory_at_start = _gpu_memory_at_row_start()
    try:
        effective_knobs = dict(knobs) if knobs else None
        if effective_knobs and strict_knobs and knob_errors_fatal:
            assert engine_id is not None
            validator = Executor(ctx.graph_json_str, config.timing_policy)
            effective_knobs = validator.validate_knobs(
                handle, engine_id, effective_knobs
            )
            row.knobs = dict(effective_knobs)

        def prepare():
            primer.prime(handle, ctx.graph_json_str, config.timing_policy, engine_id)
            executor = Executor(ctx.graph_json_str, config.timing_policy)
            if effective_knobs:
                executor.prepare(
                    handle,
                    engine_id=engine_id,
                    knobs=effective_knobs,
                    strict_knobs=strict_knobs,
                )
                validated = getattr(executor, "validated_knobs", None)
                if validated:
                    row.knobs = dict(validated)
            else:
                executor.prepare(handle, engine_id=engine_id)
            return executor

        executor = ctx.prepare_with_input_cache(prepare)
        row.plan_name = getattr(executor, "plan_name", None)
        row.ootb.cpu_build_time_ms = executor.build_time_ms
        if config.metrics.basic:
            row.ootb.workspace_bytes = executor.workspace_size

        ctx.prepare_references()
        buf_dev = _hipdnn_buffer_device(ctx.reference_outputs) or hipdnn_input_device(
            ctx.input_data
        )
        rot_warnings: List[str] = []
        with ExitStack() as stack:
            bms = ctx.buffer_ring(stack, BufferManager, buf_dev, warnings=rot_warnings)
            if rot_warnings:
                row.warnings = (row.warnings or []) + rot_warnings
            n_rot = len(bms)
            bm = bms[0]
            variant_pack = bm.create_variant_pack()
            if n_rot > 1:
                vps = [m.create_variant_pack() for m in bms]
                rot_bytes = n_rot * buffer_set_bytes(ctx.tensor_infos)
                _measure_row(
                    row,
                    ctx,
                    lambda: executor.benchmark(
                        handle,
                        variant_pack,
                        variant_packs=vps,
                        rotated_bytes=rot_bytes,
                    ),
                )
            else:
                _measure_row(row, ctx, lambda: executor.benchmark(handle, variant_pack))

            if engine_id is None:
                # Query after execution in case the backend fell back on first use.
                row.engine_id = executor.active_engine_id
                row.engine_name, row.engine_version = _engine_identity(
                    handle, row.engine_id
                )
            if not config.fast:
                _record_dispatch(
                    row, lambda: executor.capture_dispatch(handle, variant_pack)
                )

            if ctx.rng_dump_graph is None:
                _validate_row(
                    row, ctx, bm, lambda: executor.execute_once(handle, variant_pack)
                )
        if ctx.rng_dump_graph is not None:
            del executor
            expected_kernels = None
            knob_benchmarking = (row.knobs or {}).get(BENCHMARKING_KNOB) == 1
            if knob_benchmarking or benchmarks_kernels(config.autotune):
                expected_kernels = (row.ootb.dispatch or {}).get("kernels") or ()
            _validate_row(
                row,
                ctx,
                None,
                validation_pass=lambda: hipdnn_rng_dump_pass(
                    ctx.validation_graph,
                    ctx.validation_infos,
                    ctx.input_data,
                    ctx.dump_uids,
                    config.timing_policy,
                    handle,
                    # The engine that was timed; the default mode forces none.
                    row.engine_id,
                    row.knobs,
                    buf_dev,
                    expected_kernels=expected_kernels,
                ),
            )
    except ReferenceDeviceFault:
        raise
    except StallFallbackError:
        raise  # run_graph remeasures the whole graph unstalled.
    except KnobConstraintError as e:
        return _failed_row(ProviderEngineResult.skipped_row, row, str(e))
    except InvalidKnobError as e:
        if knob_errors_fatal:
            raise
        return _failed_row(ProviderEngineResult.skipped_row, row, str(e))
    except UnsupportedGraphError as e:
        return _failed_row(ProviderEngineResult.skipped_row, row, str(e))
    except Exception as e:
        return _failed_row(
            ProviderEngineResult.error_row,
            row,
            _failure_message(e, memory_at_start),
        )

    return row


def _add_hipdnn_oracle(
    row: ProviderEngineResult,
    ctx: _GraphContext,
    engine_id: int,
    plugin_path: Optional[Path],
) -> ProviderEngineResult:
    if ctx.config.oracle and row.status == "success":
        ctx.release_inputs()
        oracle_kwargs: Dict[str, Any] = {}
        if row.ootb.timing is not None and row.ootb.timing.rotated_buffers > 1:
            oracle_kwargs["rotate_count"] = row.ootb.timing.rotated_buffers
        if (path := ctx.child_input_spec()) is not None:
            oracle_kwargs["input_spec_path"] = path
        run_hipdnn_tuned(
            row=row,
            graph_path=ctx.graph_path,
            graph_name=ctx.graph_name,
            engine_id=engine_id,
            plugin_path=plugin_path,
            config=ctx.config,
            validate_philox=_tuned_philox_validator(ctx, row.runtime),
            reference_outputs=ctx.reference_outputs,
            host_uids={info.uid for info in ctx.tensor_infos if info.is_ragged},
            **oracle_kwargs,
        )
    return row


def _validate_row(
    row: ProviderEngineResult,
    ctx: _GraphContext,
    bm: Any,
    execute_once: Optional[Callable[[], None]] = None,
    *,
    validation_pass: Optional[Callable] = None,
) -> None:
    """Set ``row.ootb.correctness`` for one engine row.

    With reference outputs, run the engine once more on zeroed outputs and
    compare. When the reference was skipped on purpose (it does not fit in
    host memory), the row is unchecked. When ``--validate`` has no usable
    reference for another reason, the row fails, so ``--validate`` stays a
    hard gate.

    A Philox dropout graph runs the engine once more with its ``rng_dump``
    buffer filled with NaN and the other outputs zeroed. The row is then
    graded against its own dump (:func:`_check_philox_outputs`). When the
    host copies of the dump do not fit in host memory, the engine does not
    run again and the row is unchecked.
    """
    config = ctx.config
    if ctx.validation_skip_reason is not None:
        row.ootb.correctness = unchecked(config, ctx.validation_skip_reason)
    elif ctx.philox and config.validation.enabled and ctx.reference_error is None:
        skip_reason = _rng_dump_skip_reason(ctx)
        if skip_reason is not None:
            row.ootb.correctness = unchecked(config, skip_reason)
            return
        if ctx.rng_dump_graph is not None:
            try:
                if validation_pass is None:
                    raise UnsupportedGraphError(f"{row.runtime} cannot add rng_dump")
                with validation_pass() as outputs:
                    row.ootb.correctness = _check_philox_outputs(
                        ctx, outputs, row.runtime
                    )
            except UnsupportedGraphError as e:
                row.ootb.correctness = unchecked(config, f"validation skipped: {e}")
            except Exception as e:
                row.ootb.correctness = mismatch(config, f"rng_dump validation: {e}")
            return
        if execute_once is not None:
            bm.zero_outputs(nan_uids=ctx.dump_uids)
            execute_once()
        row.ootb.correctness = _check_philox_outputs(ctx, bm, row.runtime)
    elif ctx.reference_outputs is not None:
        if execute_once is not None:
            bm.zero_outputs()
            execute_once()
        row.ootb.correctness = check_correctness(
            bm,
            ctx.tensor_infos,
            ctx.reference_outputs,
            config.validation.provider.value,
            config,
        )
    elif config.validation.enabled:
        row.ootb.correctness = mismatch(
            config, ctx.reference_error or "Reference outputs unavailable"
        )
    if bm is not None:
        validated = (
            ctx.reference_outputs is not None and ctx.validation_skip_reason is None
        )
        diagnose_backward(row, ctx, bm, None if validated else execute_once)


def _tuned_philox_validator(
    ctx: _GraphContext, runtime: str
) -> Optional[Callable[[Any], CorrectnessResult]]:
    config = ctx.config
    if (
        ctx.philox
        and config.validation.enabled
        and ctx.reference_error is None
        and ctx.validation_skip_reason is None
        and _rng_dump_skip_reason(ctx) is None
    ):
        return lambda outputs: _check_philox_outputs(ctx, outputs, runtime)
    return None


def _rng_dump_skip_reason(ctx: _GraphContext) -> Optional[str]:
    """Why the ``rng_dump`` of ``ctx.philox`` is not checked, or None.

    The NaN fill writes one ``bytes`` object of the buffer size. The read
    holds the copied bytes, a vector and the decoded array at once. The peak
    is thus 3 x ``size_bytes``; the fill is freed before the read.
    """
    dump_uids = ctx.dump_uids
    dump_bytes = sum(t.size_bytes for t in ctx.validation_infos if t.uid in dump_uids)
    shortfall = _host_bytes_shortfall(3 * dump_bytes, "the rng_dump check")
    if shortfall is None:
        return None
    reason = f"validation skipped: {shortfall}"
    warn_once("validation", f"{ctx.graph_name}: {reason}")
    return reason


def _check_philox_outputs(
    ctx: _GraphContext, outputs: Any, runtime: str
) -> CorrectnessResult:
    """Grade the outputs of one plan of a Philox graph against its own dump.

    ``outputs`` has ``get_output_data`` and ``get_output_tensor``: the row's
    buffer manager, or the tuned child's saved outputs. The dump check runs
    first. Then the reference applies this dump as its dropout mask, and
    every output except the dump is compared.
    """
    config = ctx.config
    dumps = {}
    for spec in ctx.philox:
        dump = outputs.get_output_data(spec.uid)
        if dump is None:
            return mismatch(
                config, f"rng_dump output (tensor UID {spec.uid}) is missing"
            )
        bad_dump = check_rng_dump(dump, spec.probability, config, runtime=runtime)
        if bad_dump is not None:
            return bad_dump
        dumps[spec.uid] = dump
    reference = None
    try:
        if ctx.pytorch_worker is not None:
            try:
                reply = _pytorch_request(ctx, "philox", dumps=dumps)
            except WorkerError as e:
                return mismatch(config, str(e))
            reference, failure = reply.get("outputs"), reply.get("failure")
        else:
            provider, error = _reference_provider(config, ctx.validation_graph)
            if provider is None:
                return mismatch(config, error or "Reference outputs unavailable")
            reference, failure = _philox_reference(ctx, provider, dumps)
        if failure is not None:
            return failure
        return check_correctness(
            outputs,
            ctx.validation_infos,
            reference,
            config.validation.provider.value,
            config,
            ignore_uids=ctx.dump_uids,
        )
    finally:
        # Drop the reference before the release, so its VRAM is returned.
        reference = None
        _release_torch_cache()


def _philox_reference(
    ctx: _GraphContext, provider: ReferenceProvider, dumps: Dict[int, Any]
) -> Tuple[Optional[Dict[int, ReferenceOutput]], Optional[CorrectnessResult]]:
    """The reference outputs for ``dump``, or the verdict when there are none.

    The reference runs on the GPU when PyTorch has one. After a GPU
    out-of-memory error, or without a GPU, it runs on the host when it fits
    in host memory. No SDPA backend scope is entered: the Philox path makes
    no native SDPA call, so a strict scope would raise.
    """
    config = ctx.config

    def compute(device: Optional[str]) -> Dict[int, ReferenceOutput]:
        return provider.compute_reference(
            ctx.validation_graph,
            ctx.input_data,
            precision=ReferencePrecision.NATIVE,
            device=device,
            philox_dumps=dumps,
        )

    if torch_support.gpu_available():
        try:
            return compute("cuda"), None
        except Exception as e:
            import torch

            if not isinstance(e, torch.cuda.OutOfMemoryError):
                return None, mismatch(config, str(e))
        # Outside the except block: its traceback holds the failed attempt.
        _release_torch_cache()
    shortfall = _host_memory_shortfall(provider, ctx.validation_graph)
    if shortfall is not None:
        reason = f"validation skipped: {shortfall}"
        warn_once("validation", f"{ctx.graph_name}: {reason}")
        return None, unchecked(config, reason)
    try:
        return compute(None), None
    except Exception as e:
        return None, mismatch(config, str(e))


def _error_or_skip(fatal: bool) -> Callable[..., ProviderEngineResult]:
    return ProviderEngineResult.error_row if fatal else ProviderEngineResult.skipped_row


def _failed_row(
    make: Callable[..., ProviderEngineResult],
    row: ProviderEngineResult,
    message: str,
) -> ProviderEngineResult:
    """Replace a partially filled row with a reason-only error/skipped row."""
    failed = make(
        row.runtime,
        row.engine_id,
        message,
        engine_name=row.engine_name,
        role=row.role,
        plugin_path=row.plugin_path,
    )
    failed.engine_version = row.engine_version
    return failed


def _run_profiling(
    row: ProviderEngineResult,
    ctx: _GraphContext,
    engine_id: int,
    engine_name: str,
    plugin_path: Optional[Path],
) -> None:
    """Run the opt-in profiler passes; a failure annotates the timed row."""
    from ..metrics.profiling_orchestrator import run_profiling_passes

    extra = None
    ctx.reporter.profiling_start(engine_name)
    with Timer() as t:
        try:
            prof_extra: Dict[str, Any] = {}
            if ctx.config.input_recipe != "centered":
                prof_extra["input_recipe"] = ctx.config.input_recipe
            if (
                row.ootb is not None
                and row.ootb.timing is not None
                and row.ootb.timing.rotated_buffers > 1
            ):
                prof_extra["rotate_buffers"] = row.ootb.timing.rotated_buffers
            if (path := ctx.child_input_spec()) is not None:
                prof_extra["input_spec_path"] = path
            if row.knobs:
                prof_extra["knobs"] = row.knobs
            extra = run_profiling_passes(
                graph_path=ctx.graph_path,
                engine_id=engine_id,
                engine_name=engine_name,
                seed=ctx.config.seed,
                warmup_iters=ctx.config.warmup_iters,
                metrics_config=ctx.config.metrics,
                plugin_path=plugin_path,
                **prof_extra,
            )
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            warn_once("profiling", f"profiling pass failed: {msg}")
            row.warnings = (row.warnings or []) + [f"profiling failed: {msg}"]
    ctx.reporter.profiling_done(engine_name, t.elapsed_ms / 1000.0)
    row.extra_metrics = extra or None


def _prepare_references(
    ctx: _GraphContext,
) -> Optional[ProviderEngineResult]:
    """Compute reference outputs once per graph; return the timed PyTorch row.

    Sets ``ctx.reference_outputs`` or ``ctx.reference_error``. A strict
    PyTorch SDPA selection never falls back to the CPU reference after the
    timed native path fails. The CPU reference is skipped when its estimated
    host memory does not fit (``ctx.validation_skip_reason``): the engine rows
    are then unchecked, not failed. Each Philox engine row builds its own
    reference from its dump. A dump that is not FLOAT fails validation.

    With ``--reference-precision float64`` (the default), a graph the provider
    can compute in float64 gets a float64 reference: on the GPU after the
    timed row, else on the host. If the float64 reference fails or does not
    fit, the native reference serves and the reference row gets a note.
    """
    config = ctx.config
    if ctx.validation_skip_reason is not None:
        return None
    provider, ctx.reference_error = _reference_provider(config, ctx.validation_graph)
    if provider is None:
        warn_once("validation", f"{ctx.graph_name}: {ctx.reference_error}")
        return None
    if ctx.philox:
        ctx.reference_error = _rng_dump_type_error(ctx)
        if ctx.reference_error is not None:
            warn_once("validation", f"{ctx.graph_name}: {ctx.reference_error}")
            return None
    tensors = tensors_by_uid(ctx.graph_json)
    skip = backward_philox_skip_reason(ctx.graph_json)
    if skip is None:
        for node in ctx.graph_json.get("nodes", []):
            skip = sdpa_varlen_alibi_skip_reason(node, tensors)
            if skip is not None:
                break
    if skip is not None:
        ctx.validation_skip_reason = ctx.reference_error = skip
        warn_once("validation", f"{ctx.graph_name}: {skip}")
        return None
    if ctx.philox:
        return None

    outputs: Optional[Dict[int, ReferenceOutput]] = None

    def run() -> ProviderEngineResult:
        nonlocal outputs
        row, outputs = _run_pytorch_row(ctx, "reference")
        return row

    row = _report_row(ctx.reporter, "pytorch reference", run)
    reason = row.error_message or row.skip_reason
    if is_gpu_context_fault(reason):
        ctx.reference_fault = reason
        return row
    float64 = (
        config.validation.precision is ReferencePrecision.FLOAT64
        and provider.supports_float64(ctx.graph_json)
    )
    if outputs is not None:
        # Drop the local name: ctx.reference_outputs then holds the only
        # reference to the native outputs, so the float64 pass can free them.
        ctx.reference_outputs, outputs = outputs, None
        if float64:
            # The timed row ran, so PyTorch has a GPU. The native outputs stay
            # the reference if the float64 one fails.
            _use_float64_reference(ctx, provider, row, device="cuda")
    elif config.pytorch_sdpa_backend is not PyTorchSdpaBackendName.DEFAULT:
        ctx.reference_error = (
            row.error_message
            or row.skip_reason
            or (
                f"Requested PyTorch SDPA backend '{config.pytorch_sdpa_backend.value}' "
                "is unavailable; no fallback is used."
            )
        )
    else:
        if float64:
            shortfall = _host_memory_shortfall(
                provider, ctx.graph_json, ReferencePrecision.FLOAT64
            )
            if shortfall is not None:
                _note_native_reference(ctx, row, shortfall)
            elif _use_float64_reference(ctx, provider, row, device=None):
                return row
        shortfall = _host_memory_shortfall(provider, ctx.graph_json)
        if shortfall is not None:
            ctx.validation_skip_reason = f"validation skipped: {shortfall}"
            ctx.reference_error = ctx.validation_skip_reason
            warn_once("validation", f"{ctx.graph_name}: {ctx.validation_skip_reason}")
        else:
            with Timer() as cpu_timer:
                cpu_outputs, cpu_error = _compute_reference_outputs_once(
                    provider, ctx.graph_json, ctx.input_data, config
                )
            ctx.reference_outputs, ctx.reference_error = cpu_outputs, cpu_error
            # The timed row produced no outputs. Its reason already names the
            # step that failed; add that engines are still graded and what the
            # CPU fallback cost, since no row times it.
            if row.status == "skipped" and ctx.reference_outputs is not None:
                row.skip_reason = (
                    f"{row.skip_reason} "
                    "Engine outputs are still validated against reference "
                    "outputs computed on the CPU, which took "
                    f"{cpu_timer.elapsed_ms / 1000:.1f} s."
                )
    return row


def _rng_dump_type_error(ctx: _GraphContext) -> Optional[str]:
    """Why the ``rng_dump`` of ``ctx.philox`` cannot be checked, or None.

    The NaN fill before the validation run and the 0/1 check need a FLOAT
    graph tensor.
    """
    infos = {t.uid: t for t in ctx.validation_infos}
    for spec in ctx.philox:
        dump = infos.get(spec.uid)
        if dump is None or dump.dtype.name != "float":
            found = "no graph tensor" if dump is None else f"data type {dump.data_type}"
            return (
                f"rng_dump output (tensor UID {spec.uid}) has {found}; validation "
                "needs a FLOAT rng_dump"
            )
    return None


def _use_float64_reference(
    ctx: _GraphContext,
    provider: ReferenceProvider,
    row: ProviderEngineResult,
    device: Optional[str],
) -> bool:
    """Make a float64 reference ``ctx.reference_outputs``; False if it failed.

    A failure (for example a GPU out-of-memory error) keeps the current
    reference and adds a note to ``row``. Profiled runs keep host-only
    references, as the timed row does.
    """
    outputs, error = _compute_reference_outputs_once(
        provider,
        ctx.graph_json,
        ctx.input_data,
        ctx.config,
        ReferencePrecision.FLOAT64,
        device,
    )
    if outputs is None:
        if device is not None and is_gpu_context_fault(error):
            ctx.reference_fault = error
            ctx.reference_outputs = None
            row.status = "error"
            row.error_message = error
            return False
        _release_torch_cache()
        _note_native_reference(ctx, row, error or "no outputs")
        return False
    for ref in outputs.values():
        if ref.device_data is None:
            continue
        ref.device_data = _owned(ref.device_data)
    ctx.reference_outputs = outputs
    # Return the float64 temporaries and the replaced native outputs to the
    # device before the engine rows allocate.
    _release_torch_cache()
    return True


def _note_native_reference(
    ctx: _GraphContext, row: ProviderEngineResult, reason: str
) -> None:
    """Record on the reference row why the float64 reference is not used."""
    note = f"float64 reference not used ({reason}); using the graph data types"
    row.warnings = (row.warnings or []) + [note]
    warn_once("validation", f"{ctx.graph_name}: {note}")


#: Share of the available host memory the CPU reference (or the host copies
#: of an rng_dump) may use; the rest is left for the engine rows of the same
#: graph and for the estimate's error.
_REFERENCE_HOST_FRACTION = 0.8


def _host_memory_shortfall(
    provider: ReferenceProvider,
    graph_json: Dict[str, Any],
    precision: ReferencePrecision = ReferencePrecision.NATIVE,
) -> Optional[str]:
    """Why the CPU reference would not fit in host memory, or None."""
    kind = "float64 " if precision is ReferencePrecision.FLOAT64 else ""
    return _host_bytes_shortfall(
        provider.estimate_host_bytes(graph_json, precision),
        f"the {kind}CPU reference",
    )


def _host_bytes_shortfall(needed: Optional[int], what: str) -> Optional[str]:
    """Why ``what`` (``needed`` bytes) would not fit in host memory, or None.

    Without an estimate or a reading of the available memory, the work
    runs as before.
    """
    if needed is None:
        return None
    try:
        import psutil

        available = psutil.virtual_memory().available
    except Exception as e:
        warn_once("validation", f"host memory reading failed: {e}")
        return None
    if needed <= available * _REFERENCE_HOST_FRACTION:
        return None
    gib = float(1 << 30)
    return (
        f"{what} needs about {needed / gib:.1f} GiB "
        f"of host memory and {available / gib:.1f} GiB is available"
    )


def _with_stall_fallback(
    run: Callable[[SuiteConfig], GraphResult],
    config: SuiteConfig,
    reporter: Reporter,
) -> GraphResult:
    """Run one graph; if stall-gated timing fails, rerun every row unstalled.

    Unexpected fallback discards the partial graph. Engines that do not
    advertise graph capture opt out of staging before it starts; their
    events rows can coexist with staged rows without forcing a rerun.
    """
    mixed_mode = False
    try:
        return run(config)
    except StallFallbackError as e:
        reason = str(e)
        mixed_mode = isinstance(e, MixedModeFallbackError)
    # Rerun outside the except block: the caught exception's traceback holds
    # every frame of the first attempt, with its inputs, references, device
    # buffers and workspaces, until the block exits.
    reporter.warning(f"{reason}; remeasuring every row of this graph without stalling")
    unstalled = copy.copy(config)
    unstalled.timing_policy = replace(
        config.timing_policy,
        stall_gate=False,
        stall_fallback_reason=(
            MIXED_MODE_RERUN_REASON if mixed_mode else STALL_RERUN_REASON
        ),
    )
    result = run(unstalled)
    if mixed_mode:
        for row in result.results:
            for plan in (row.ootb, row.oracle):
                if (
                    plan is not None
                    and plan.timing is not None
                    and plan.timing.fallback_reason == STALL_RERUN_REASON
                ):
                    plan.timing.fallback_reason = MIXED_MODE_RERUN_REASON
            if row.warnings:
                row.warnings = [
                    w.replace(STALL_RERUN_REASON, MIXED_MODE_RERUN_REASON)
                    for w in row.warnings
                ]
    return result


@dataclass
class RuntimePlan:
    """What one runtime runs for one graph, decided before inputs exist.

    Attributes:
        runtime: Runtime name; it prefixes ``message`` and ``error`` when a
            run selects several runtimes.
        engine_ids: Engines that apply (0 for each non-hipDNN row); empty
            means none.
        rows: Builds the rows. It gets the shared graph context, or None when
            no plan of the graph needs inputs.
        message: Why no engine applies.
        error: Why selection failed; the runtime then adds no rows.
        needs_inputs: The rows, or the reference row this runtime promises
            for a graph without engines, need generated inputs.
    """

    runtime: str
    engine_ids: List[int] = field(default_factory=list)
    rows: Callable[[Optional[_GraphContext]], List[ProviderEngineResult]] = (
        lambda ctx: []
    )
    message: Optional[str] = None
    error: Optional[str] = None
    needs_inputs: bool = False


#: ``plan(graph_path, graph_json, tensor_infos, config, reporter)``. A new
#: runtime adds one planner; :func:`run_graph` composes any of them.
GraphPlanner = Callable[
    [Path, Dict[str, Any], list, SuiteConfig, Reporter], RuntimePlan
]


def run_graph(
    graph_path: Path,
    graph_json: Dict[str, Any],
    tensor_infos: list,
    config: SuiteConfig,
    reporter: Reporter,
    planners: Sequence[GraphPlanner],
    *,
    pytorch_worker: Optional[PyTorchWorker] = None,
    cuda_worker: bool = False,
    tuned_workers: Optional[TunedWorkerPool] = None,
) -> GraphResult:
    """Run one graph through every planner's runtime, in order.

    Inputs and the ``--validate`` reference row are computed once and shared
    by every runtime. A runtime that does not apply adds no rows; its reason
    becomes ``GraphResult.message`` only when no runtime applies. A selection
    failure sets ``GraphResult.error`` and the other runtimes still run. A
    stall-gate failure reruns the whole graph without stalling
    (``_with_stall_fallback``), so all rows share one timing mode.
    """
    if not config.fast and (
        RuntimeName.HIPDNN in config.runtimes or RuntimeName.CUDNN in config.runtimes
    ):
        preload_torch()

    def attempt(cfg: SuiteConfig) -> GraphResult:
        with ExitStack() as resources:
            return _run_graph(
                graph_path,
                graph_json,
                tensor_infos,
                cfg,
                reporter,
                planners,
                resources,
                pytorch_worker,
                cuda_worker,
                tuned_workers,
            )

    if config.tuned_worker:
        return attempt(config)

    return _with_stall_fallback(
        attempt,
        config,
        reporter,
    )


def _run_graph(
    graph_path: Path,
    graph_json: Dict[str, Any],
    tensor_infos: list,
    config: SuiteConfig,
    reporter: Reporter,
    planners: Sequence[GraphPlanner],
    resources: ExitStack,
    pytorch_worker: Optional[PyTorchWorker],
    cuda_worker: bool,
    tuned_workers: Optional[TunedWorkerPool],
) -> GraphResult:
    """One attempt of :func:`run_graph` with ``config``'s policy."""
    graph = GraphResult(
        graph_name=graph_json.get("name", graph_path.stem),
        graph_path=str(graph_path),
        results=[],
        graph_id=graph_id_for(graph_json),
    )
    plans = [
        plan(graph_path, graph_json, tensor_infos, config, reporter)
        for plan in planners
    ]

    def labelled(plan: RuntimePlan, text: str) -> str:
        return f"{plan.runtime}: {text}" if len(plans) > 1 else text

    def plan_messages() -> Optional[str]:
        if graph.engine_ids:
            return None
        return "; ".join(labelled(p, p.message) for p in plans if p.message) or None

    errors = [labelled(p, p.error) for p in plans if p.error is not None]
    graph.error = "; ".join(errors) or None
    graph.engine_ids = [e for p in plans for e in p.engine_ids]
    graph.message = plan_messages()
    ctx: Optional[_GraphContext] = None
    if config.validation.enabled or any(p.needs_inputs for p in plans):
        try:
            path = config.tuned_child_input_spec
            payload = (
                json.loads(path.read_text(encoding="utf-8"))
                if path is not None
                else None
            )
            ctx = _graph_context(
                graph_path,
                graph_json,
                tensor_infos,
                config,
                reporter,
                input_payload=payload,
            )
        except UnsupportedGraphError as e:
            graph.engine_ids = []
            graph.message = str(e)
            return graph
        except Exception as e:
            errors.append(f"Input data generation failed: {type(e).__name__}: {e}")
            graph.error = "; ".join(errors)
            return graph
        ctx.graph_json_str = json.dumps(graph_json)
        ctx.resources = resources
        ctx.pytorch_worker = pytorch_worker
        ctx.tuned_workers = tuned_workers
        ctx.input_spec_path = path
        graph.input_fingerprint = ctx.input_fingerprint
        ctx.reference_pending = config.validation.enabled
        if ctx.reference_pending and pytorch_worker is not None:
            resources.callback(pytorch_worker.release_references)
    try:
        for plan in plans:
            rows = plan.rows(ctx)
            graph.results.extend(rows)
            if config.hipdnn_default and plan.runtime == "hipdnn":
                # The backend can fall back during build. Only the executed plan
                # identifies this row; no ranked candidate is a safe placeholder.
                (row,) = rows
                if isinstance(row.engine_id, int):
                    graph.engine_ids.append(row.engine_id)
                elif row.error_message:
                    errors.append(labelled(plan, row.error_message))
                    graph.error = "; ".join(errors)
                else:
                    plan.message = row.skip_reason
                graph.message = plan_messages()
        if ctx is not None:
            ctx.release_inputs()
            ctx.prepare_references()
    except ReferenceDeviceFault as e:
        graph.error = "; ".join([*errors, str(e)])
        if ctx.reference_row is not None:
            graph.results.insert(0, ctx.reference_row)
        return graph
    if ctx is not None:
        if ctx.reference_row is not None:
            graph.results.insert(0, ctx.reference_row)
        if pytorch_worker is not None:
            ctx.reference_outputs = None
            pytorch_worker.release_references()
    if config.timing_policy.stall_gate and config.timing_policy.timing_block == 1:
        modes = {
            plan.timing.mode
            for r in graph.results
            for plan in (r.ootb, r.oracle if cuda_worker or is_cuda_torch() else None)
            if r.status == "success"
            and plan is not None
            and plan.timing is not None
            and not (
                r.runtime == "hipdnn"
                and plan.timing.mode == "events"
                and is_graph_capture_opt_out(plan.timing.fallback_reason)
            )
        }
        if "staged" in modes and "events" in modes:
            raise MixedModeFallbackError(
                "mixed staged and events timing within this graph"
            )
    if ctx is not None and config.metrics.opt_in_pass_requested:
        # Free GPU reference tensors before launching external profiler
        # children so profiling never shifts parent buffer allocation during
        # OOTB timing and children still get full VRAM.
        ctx.reference_outputs = None
        _release_torch_cache()
        for row in graph.results:
            if (
                row.runtime == "hipdnn"
                and row.role == "engine"
                and row.status == "success"
                and isinstance(row.engine_id, int)
            ):
                plugin = Path(row.plugin_path) if row.plugin_path else None
                _run_profiling(row, ctx, row.engine_id, row.engine_name or "", plugin)
    return graph


def hipdnn_planner(handle: Any, prime_once: bool = False) -> GraphPlanner:
    """Plan every selected or discovered hipDNN engine.

    ``--hipdnn-default`` leaves selection to the backend. Explicit ``--engine``
    IDs run in the caller's order; otherwise discover the ranked engines.

    Args:
        handle: hipdnn.Handle, or None to create one per engine (per-engine
            plugin paths).
        prime_once: Prime each engine only before its first build of the run
            (``--fast``), not before every graph.
    """
    primer = EnginePrimer(once=prime_once)

    def plan(
        graph_path: Path,
        graph_json: Dict[str, Any],
        tensor_infos: list,
        config: SuiteConfig,
        reporter: Reporter,
    ) -> RuntimePlan:
        if config.hipdnn_default:
            label = "hipDNN default"

            def run_default(ctx):
                return run_single_provider_engine(
                    ctx, handle, primer, None, label, "unavailable", config.plugin_path
                )

            return RuntimePlan(
                "hipdnn",
                rows=lambda ctx: [
                    _report_row(reporter, label, lambda: run_default(ctx))
                ],
                needs_inputs=True,
            )

        message = None
        if config.resolved_engine_selections is not None:
            selections = config.resolved_engine_selections
        elif config.engine_filter is not None:
            selections = config.engine_selections_for(config.engine_filter)
        else:
            try:
                # SuiteConfig requires --engine with several plugin paths, so
                # the shared handle exists whenever discovery runs. The
                # discovery graph is a temporary: it is not kept alive for the
                # engine rows.
                engine_ids = Executor(
                    json.dumps(graph_json), config.timing_policy
                ).discover_engines(handle)
            except UnsupportedGraphError as e:
                engine_ids, message = [], str(e)
            except Exception as e:
                return RuntimePlan(
                    "hipdnn", error=f"Engine discovery failed: {type(e).__name__}: {e}"
                )
            selections = config.engine_selections_for(engine_ids)
        excluded = set(config.excluded_engines or ())
        included = [s for s in selections if s.engine_id not in excluded]
        if selections and not included:
            message = "all applicable engines excluded by --exclude-engine"
        engine_ids = [s.engine_id for s in included]
        return RuntimePlan(
            "hipdnn",
            engine_ids=engine_ids,
            rows=lambda ctx: [
                row
                for selection in included
                for row in _run_engine_selection(ctx, handle, primer, selection)
            ],
            message=message,
            needs_inputs=bool(engine_ids),
        )

    return plan


def _run_engine_selection(
    ctx: _GraphContext,
    handle: Any,
    primer: EnginePrimer,
    selection: EngineSelection[int],
) -> List[ProviderEngineResult]:
    """Run an engine selection and release any plugin-scoped handle."""
    engine_id, plugin_path = selection.engine_id, selection.plugin_path
    owned_handle = handle is None
    hipdnn = None
    if owned_handle:
        try:
            import hipdnn_frontend as hipdnn

            set_plugin_path(hipdnn, plugin_path)
            handle = hipdnn.Handle()
        except Exception as e:
            label = engine_id_hex(engine_id) or ""
            error = f"{type(e).__name__}: {e}"
            return [
                _report_row(
                    ctx.reporter,
                    label,
                    lambda: ProviderEngineResult.error_row(
                        "hipdnn",
                        engine_id,
                        error,
                        engine_name=label,
                        plugin_path=str(plugin_path) if plugin_path else None,
                    ),
                )
            ]
    try:
        return _measure_engine_selection(ctx, handle, primer, selection)
    finally:
        if owned_handle:
            hipdnn.destroy_handle(handle)


def _measure_engine_selection(
    ctx: _GraphContext,
    handle: Any,
    primer: EnginePrimer,
    selection: EngineSelection[int],
) -> List[ProviderEngineResult]:
    engine_id, plugin_path = selection.engine_id, selection.plugin_path
    name, version = _engine_identity(handle, engine_id)

    def run(label: str = name, **kwargs: Any) -> ProviderEngineResult:
        row = run_single_provider_engine(
            ctx, handle, primer, engine_id, label, version, plugin_path, **kwargs
        )
        return _add_hipdnn_oracle(row, ctx, engine_id, plugin_path)

    if not ctx.config.sweep_knobs:
        knobs = ctx.config.knobs
        if selection.knobs:
            knobs = selection.knobs | (knobs or {})
        return [
            _report_row(
                ctx.reporter,
                name,
                lambda: run(
                    knobs=knobs, strict_knobs=bool(knobs), knob_errors_fatal=bool(knobs)
                ),
            )
        ]

    # --sweep-knobs: measure the unpinned baseline first, then each exact
    # candidate tuple discovered for this engine on this graph.
    rows: List[ProviderEngineResult] = [
        _report_row(
            ctx.reporter,
            name,
            run,
        )
    ]
    try:
        candidates = enumerate_candidates(
            graph_path=ctx.graph_path,
            engine_name=name,
            plugin_path=plugin_path,
            engine_id=engine_id,
            candidates_file=ctx.config.knob_candidates,
            preloaded_candidates=ctx.config.parsed_knob_candidates,
        )
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        rows.append(
            _report_row(
                ctx.reporter,
                f"{name}[sweep]",
                lambda: ProviderEngineResult.error_row(
                    "hipdnn",
                    engine_id,
                    error,
                    engine_name=f"{name}[sweep]",
                    plugin_path=str(plugin_path) if plugin_path else None,
                ),
            )
        )
        return rows

    for cand in candidates:
        label = f"{name}[{cand.candidate_id}]"
        rows.append(
            _report_row(
                ctx.reporter,
                label,
                lambda c=cand, lbl=label: run(lbl, knobs=c.knobs, strict_knobs=True),
            )
        )
    return rows


def pytorch_plan(
    graph_path: Path,
    graph_json: Dict[str, Any],
    tensor_infos: list,
    config: SuiteConfig,
    reporter: Reporter,
) -> RuntimePlan:
    """Plan the graph through the PyTorch executor as one engine row.

    An unsupported operation gives an error or skipped row without inputs
    (a static inspection).
    """
    from . import pytorch_ops

    unsupported = sorted(pytorch_ops.get_unsupported_operations(graph_json))
    if unsupported:
        msg = f"Graph contains unsupported operations: {unsupported}"
        make = _error_or_skip(
            config.pytorch_sdpa_backend is not PyTorchSdpaBackendName.DEFAULT
        )
        return RuntimePlan(
            "pytorch",
            engine_ids=[0],
            rows=lambda ctx: [
                _report_row(
                    reporter,
                    "pytorch",
                    lambda: make("pytorch", None, msg, engine_name="pytorch"),
                )
            ],
        )
    return RuntimePlan(
        "pytorch",
        engine_ids=[0],
        rows=lambda ctx: [
            _report_row(reporter, "pytorch", lambda: _run_pytorch_row(ctx, "engine")[0])
        ],
        needs_inputs=True,
    )


def isolated_pytorch_plan(
    graph_path, graph_json, tensor_infos, config, reporter
) -> RuntimePlan:
    """Check PyTorch operation support in the worker, not by importing torch here."""
    return RuntimePlan(
        "pytorch",
        engine_ids=[0],
        needs_inputs=True,
        rows=lambda ctx: [
            _report_row(reporter, "pytorch", lambda: _run_pytorch_row(ctx, "engine")[0])
        ],
    )


def cudnn_planner(frontend: Any, handle: Any) -> GraphPlanner:
    """Emit one row containing the cuDNN heuristic and optional tuned plans."""

    def plan(graph_path, graph_json, tensor_infos, config, reporter):
        from .cudnn_executor import CudnnExecutor

        def run(ctx):
            def make_executor():
                executor = CudnnExecutor(
                    graph_json, config.timing_policy, frontend, handle, ctx.tensor_infos
                )
                executor.build()
                return executor

            row = _run_executor_row(
                ctx,
                "cudnn",
                "cudnn",
                frontend.__version__,
                make_executor,
                lambda executor: executor.rng_dump_pass(
                    ctx.validation_graph,
                    ctx.validation_infos,
                    ctx.input_data,
                    ctx.dump_uids,
                ),
            )
            if row.status == "success" and config.oracle:
                ctx.release_inputs()
                _release_torch_cache()
                run_cudnn_tuned(
                    row=row,
                    graph_path=ctx.graph_path,
                    config=config,
                    validate_philox=_tuned_philox_validator(ctx, row.runtime),
                    rotate_count=row.ootb.timing.rotated_buffers,
                    reference_outputs=ctx.reference_outputs,
                    input_spec_path=ctx.child_input_spec(),
                    host_uids={info.uid for info in ctx.tensor_infos if info.is_ragged},
                    pool=ctx.tuned_workers,
                )
            return row

        return RuntimePlan(
            "cudnn",
            engine_ids=[0],
            needs_inputs=True,
            rows=lambda ctx: [_report_row(reporter, "cudnn", lambda: run(ctx))],
        )

    return plan


@dataclass(frozen=True)
class RockeSession:
    """Per-suite rocKE state: the shipped-kernel catalog and the device.

    Attributes:
        catalog: hipDNN-shipped rocKE variants for ``arch``.
        arch: GPU architecture name (``gfx950``).
        num_cus: Compute-unit count for rocKE's dispatcher.
        version: Installed ``rocke`` package version.
        loaded: Code objects loaded so far, by ``(library, toc_key)``. A
            variant loads once per suite, and every row that runs it reuses
            the module.
    """

    catalog: Catalog
    arch: str
    num_cus: int
    version: str
    loaded: Dict[Tuple[Path, str], Any] = field(default_factory=dict)


def rocke_session(config: SuiteConfig, reporter: Reporter) -> RockeSession:
    """Read the device and the shipped rocKE catalog once per suite.

    Raises:
        OSError, ValueError, KeyError: A descriptor file is unreadable or
            malformed.
    """
    import torch

    from ..common.torch_support import device_arch, device_num_cus
    from .rocke_sdpa import load_catalog

    device = torch.device("cuda")
    arch = device_arch(device)
    catalog = load_catalog(config.plugin_paths or [], arch)
    if not catalog:
        reporter.warning(
            f"no hipDNN-shipped rocKE kernels for {arch} under the plugin path; "
            "only the rocKE auto kernel runs"
        )
    return RockeSession(
        catalog=catalog,
        arch=arch,
        num_cus=device_num_cus(device),
        version=_package_version("rocke"),
    )


def rocke_planner(session: RockeSession) -> GraphPlanner:
    """Plan every rocKE kernel that runs an SDPA graph.

    One row for each hipDNN-shipped variant that runs the graph, then one row
    for rocKE's auto kernel. A graph that no rocKE kernel runs gets no rows
    and no inputs; alone, its status is ``no_engines``.
    """

    def plan(
        graph_path: Path,
        graph_json: Dict[str, Any],
        tensor_infos: list,
        config: SuiteConfig,
        reporter: Reporter,
    ) -> RuntimePlan:
        try:
            problem = sdpa_problem(graph_json, tensor_infos)
            kernels: List[RockeKernel] = list(catalog_kernels(session.catalog, problem))
            reasons = [] if kernels else ["no hipDNN-shipped rocKE variant matches"]
            try:
                kernels.append(auto_kernel(problem, session.arch, session.num_cus))
            except UnsupportedGraphError as e:
                reasons.append(str(e))
        except UnsupportedGraphError as e:
            return RuntimePlan("rocke", message=str(e))
        except Exception as e:
            return RuntimePlan(
                "rocke",
                error=f"rocKE kernel selection failed: {type(e).__name__}: {e}",
            )
        if not kernels:
            return RuntimePlan("rocke", message="; ".join(reasons))

        def rows(ctx: Optional[_GraphContext]) -> List[ProviderEngineResult]:
            return [
                _report_row(
                    reporter,
                    kernel.name,
                    lambda k=kernel: _run_rocke_row(ctx, k, problem, session),
                )
                for kernel in kernels
            ]

        # No hipDNN engine IDs: one 0 sentinel per row, as for PyTorch.
        return RuntimePlan(
            "rocke", engine_ids=[0] * len(kernels), rows=rows, needs_inputs=True
        )

    return plan


def _run_rocke_row(
    ctx: _GraphContext,
    kernel: RockeKernel,
    problem: SdpaProblem,
    session: RockeSession,
) -> ProviderEngineResult:
    """Load, time and validate one rocKE kernel."""

    def executor() -> Any:
        from .rocke_executor import RockeExecutor

        return RockeExecutor(
            kernel, problem, ctx.config.timing_policy, loaded=session.loaded
        )

    return _run_executor_row(ctx, "rocke", kernel.name, session.version, executor)


def _run_executor_row(
    ctx: _GraphContext,
    runtime: str,
    name: str,
    version: str,
    make_executor: Callable[[], Any],
    make_validation_pass: Optional[Callable] = None,
) -> ProviderEngineResult:
    """Prepare, time and validate one row of a runtime that launches on torch tensors.

    The executor (rocKE or AITER) provides ``device``, ``prepare``,
    ``build_time_ms``, ``benchmark`` and ``execute_once``.
    """
    row = ProviderEngineResult(
        runtime=runtime,
        # The row name is stable across runs, so it is the engine ID.
        engine_id=name,
        engine_name=name,
        status="success",
        engine_version=version,
    )
    try:
        from .pytorch_buffer_manager import PyTorchCudaBufferManager

        rot_warnings: List[str] = []
        executor = ctx.prepare_with_input_cache(make_executor)
        storage_bytes = None
        if runtime == "cudnn":
            row.ootb.selection = executor.selection
            if ctx.config.metrics.basic:
                row.ootb.workspace_bytes = executor.workspace_size
            if any(info.is_ragged for info in ctx.tensor_infos):
                from .cudnn_buffer_manager import packed_storage_bytes

                storage_bytes = packed_storage_bytes
        ctx.prepare_references()
        with ExitStack() as stack:
            bms = ctx.buffer_ring(
                stack,
                (
                    executor.buffer_manager
                    if runtime == "cudnn"
                    else PyTorchCudaBufferManager
                ),
                executor.device,
                timer="torch",
                warnings=rot_warnings,
                storage_bytes=storage_bytes,
            )
            if rot_warnings:
                row.warnings = (row.warnings or []) + rot_warnings
            n_rot = len(bms)
            bm = bms[0]
            executor.prepare(bm.get_tensors())
            row.ootb.cpu_build_time_ms = executor.build_time_ms
            if n_rot > 1:
                ring = [m.get_tensors() for m in bms]
                rot_bytes = n_rot * buffer_set_bytes(ctx.tensor_infos, storage_bytes)
                _measure_row(
                    row,
                    ctx,
                    lambda: executor.benchmark(
                        tensors_ring=ring, rotated_bytes=rot_bytes
                    ),
                )
            else:
                _measure_row(row, ctx, executor.benchmark)
            if runtime in ("cudnn", "aiter"):
                _record_dispatch(row, executor.capture_dispatch)
            if ctx.rng_dump_graph is None:
                _validate_row(row, ctx, bm, executor.execute_once)
        if ctx.rng_dump_graph is not None:
            _validate_row(
                row,
                ctx,
                None,
                validation_pass=(
                    (lambda: make_validation_pass(executor))
                    if make_validation_pass is not None
                    else None
                ),
            )
    except ReferenceDeviceFault:
        raise
    except StallFallbackError:
        raise  # run_graph remeasures the whole graph unstalled.
    except UnsupportedGraphError as e:
        return _failed_row(ProviderEngineResult.skipped_row, row, str(e))
    except Exception as e:
        return _failed_row(
            ProviderEngineResult.error_row, row, f"{type(e).__name__}: {e}"
        )
    return row


@dataclass(frozen=True)
class AiterSession:
    """Per-suite AITER state.

    Attributes:
        device: The device facts that AITER's backend checks read.
        version: Installed ``amd-aiter`` package version.
    """

    device: AiterDevice
    version: str


def aiter_session() -> AiterSession:
    """Read the device once per suite.

    Raises:
        Exception: AITER's Triton MHA module does not import.
    """
    import torch

    from .aiter_executor import aiter_device

    return AiterSession(
        device=aiter_device(torch.device("cuda")),
        version=_package_version("amd-aiter"),
    )


def aiter_planner(session: AiterSession) -> GraphPlanner:
    """Plan ``aiter:auto`` and every AITER backend that runs an SDPA graph.

    With ``--runtime aiter:auto`` only ``aiter:auto`` runs. A graph that AITER
    cannot run gets no rows and no inputs; alone, its status is
    ``no_engines``.
    """

    def plan(
        graph_path: Path,
        graph_json: Dict[str, Any],
        tensor_infos: list,
        config: SuiteConfig,
        reporter: Reporter,
    ) -> RuntimePlan:
        try:
            problem = aiter_problem(graph_json, tensor_infos)
            backends = backend_rows(
                problem, session.device, auto_only=config.aiter_rows is AiterRows.AUTO
            )
        except UnsupportedGraphError as e:
            return RuntimePlan("aiter", message=str(e))
        except Exception as e:
            return RuntimePlan(
                "aiter",
                error=f"AITER backend selection failed: {type(e).__name__}: {e}",
            )

        def rows(ctx: Optional[_GraphContext]) -> List[ProviderEngineResult]:
            return [
                _report_row(
                    reporter,
                    backend.row_name,
                    lambda b=backend: _run_aiter_row(ctx, b, problem, session),
                )
                for backend in backends
            ]

        # No hipDNN engine IDs: one 0 sentinel per row, as for PyTorch.
        return RuntimePlan(
            "aiter", engine_ids=[0] * len(backends), rows=rows, needs_inputs=True
        )

    return plan


def _run_aiter_row(
    ctx: _GraphContext,
    backend: AiterBackend,
    problem: DenseSdpa,
    session: AiterSession,
) -> ProviderEngineResult:
    """Compile or load, time and validate one AITER backend."""

    def executor() -> Any:
        from .aiter_executor import AiterExecutor

        return AiterExecutor(backend, problem, ctx.config.timing_policy)

    return _run_executor_row(ctx, "aiter", backend.row_name, session.version, executor)

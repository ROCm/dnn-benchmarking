# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Oracle pass: time a tuned run next to a row's OOTB run.

Every tuned row gets a fresh child process. hipDNN and PyTorch use separate
tuned selection states and never write the OOTB state. A fresh process also
avoids MIOpen tuning deadlocks and reuse of PyTorch's in-memory results.
A failed tuned run sets ``row.oracle_error`` without failing the OOTB row.
"""

import json
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Callable, Collection, Dict, List, Optional

import numpy as np

from ..common.rocm_runtime import profiler_child_env
from ..common.work_dir import SelectionRuntime, SelectionState, kept_state, work_dir
from ..config.benchmark_config import SuiteConfig
from ..metrics._diagnostic import warn_once
from ..metrics._subprocess import run_capped
from ..metrics.analytical import derive_throughputs
from ..reporting.statistics import BenchmarkStats, TimingInfo
from ..reporting.suite_results import (
    CorrectnessResult,
    OracleResult,
    ProviderEngineResult,
)
from ..validation import ReferenceOutput
from .pytorch_dispatch import DISPATCH_NOT_RECORDED, DISPATCH_NOTICE
from .timing import (
    STALL_RERUN_REASON,
    Measurement,
    MixedModeFallbackError,
    StallFallbackError,
    release_flush_buffers,
)
from .tuned_validation import IPC_FAILURE, ReferenceIpcUnavailable, run_with_references

#: hipDNN knob that makes a provider sample its candidate kernels on the first
#: execute() and keep the fastest (kernel ingestor, MIOpen).
BENCHMARKING_KNOB = "global.benchmarking"

#: Files that ``cli/hipdnn_tuned_child.py`` writes in its directory.
RESULT_FILE = "result.json"
FAILURE_FILE = "failure.json"

#: Node types whose PyTorch kernel the tuned child searches: MIOpen
#: exhaustive conv search (cudnn.benchmark) and TunableOp GEMMs.
_PYTORCH_TUNABLE_OPS = frozenset(
    {
        "ConvolutionFwdAttributes",
        "ConvolutionBwdAttributes",
        "ConvolutionWrwAttributes",
        "MatmulAttributes",
    }
)


def output_file(out_dir: Path, uid: int) -> Path:
    """Path of a child's saved output tensor ``uid``."""
    return out_dir / f"output_{uid}.npy"


@dataclass(frozen=True)
class _SavedOutputs:
    """A child's saved outputs, exposed through the validation interface."""

    out_dir: Path

    def get_output_tensor(self, uid: int) -> None:
        return None  # Host arrays only: compare on the host.

    def get_output_data(self, uid: int) -> Optional[np.ndarray]:
        path = output_file(self.out_dir, uid)
        return np.load(path) if path.is_file() else None


def _record_error(row: ProviderEngineResult, what: str, e: Exception) -> None:
    row.oracle_error = f"{type(e).__name__}: {e}"
    warn_once("oracle", f"tuned run failed for {what}: {row.oracle_error}")


def _set_throughputs(oracle: OracleResult, row: ProviderEngineResult) -> None:
    """Same FLOPs, bytes and median denominator as the row's throughputs."""
    median = oracle.gpu_kernel_stats.median_ms if oracle.gpu_kernel_stats else None
    oracle.derived_tflops_per_s, oracle.derived_gbytes_per_s = derive_throughputs(
        row.analytical_flops, row.analytical_io_bytes, median
    )


def _tuned_state(
    config: SuiteConfig, runtime: SelectionRuntime, fresh_root: Path
) -> SelectionState:
    """The tuned selection state, created.

    Fresh runs use the child's temporary directory. Other runs keep state
    across commands for that runtime and Find policy.
    """
    if config.fresh_state:
        return SelectionState.under(fresh_root / "tuned-state").create()
    return kept_state(work_dir(config.benchmark_work_dir), runtime, tuned=True).create()


def _child_failure(
    proc: subprocess.CompletedProcess[str] | subprocess.TimeoutExpired,
) -> str:
    """The child's last error line, or its last line, for an error message."""
    lines = [
        line.strip()
        for line in f"{proc.stdout or ''}\n{proc.stderr or ''}".splitlines()
        if line.strip()
    ]
    errors = [line for line in lines if "error" in line.lower()]
    return (errors or lines or ["no output"])[-1]


def _hipdnn_tuned_argv(
    graph_path: Path,
    engine_id: int,
    plugin_path: Optional[Path],
    config: SuiteConfig,
    out_dir: Path,
    save_outputs: bool,
    *,
    rotate_count: int = 1,
    knobs: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Argv of ``cli/hipdnn_tuned_child.py``, with the full timing policy."""
    argv = [
        sys.executable,
        "-m",
        "dnn_benchmarking.cli.hipdnn_tuned_child",
        "--graph",
        str(graph_path),
        "--engine",
        str(engine_id),
        "--seed",
        str(config.seed),
        "--input-recipe",
        config.input_recipe,
        "--timing-policy",
        json.dumps(asdict(config.timing_policy)),
        "--out-dir",
        str(out_dir),
    ]
    if plugin_path is not None:
        argv += ["--plugin-path", str(plugin_path)]
    if save_outputs:
        argv.append("--save-outputs")
    if rotate_count > 1:
        argv += ["--rotate-count", str(rotate_count)]
    if knobs:
        argv += ["--knobs", json.dumps(knobs)]
    return argv


#: Selection variable that the tuned hipDNN child must run with. Forced, not
#: defaulted: providers apply ``HIPDNN_FORCE_BENCHMARKING`` over the knob, so
#: an inherited ``0`` would make the tuned run untuned.
TUNED_CHILD_ENV = {"HIPDNN_FORCE_BENCHMARKING": "1"}


def _hipdnn_tuned_env(config: SuiteConfig, fresh_root: Path) -> Dict[str, str]:
    """The tuned child's environment: :data:`TUNED_CHILD_ENV` and the tuned
    selection state (``HIPDNN_CACHE_DIR``, ``MIOPEN_USER_DB_PATH``). An
    inherited ``HIPDNN_DISABLE_CACHE`` stays as it is."""
    env = profiler_child_env()
    env.update(TUNED_CHILD_ENV)
    env.update(_tuned_state(config, "hipdnn", fresh_root).env())
    return env


def run_hipdnn_tuned(
    *,
    row: ProviderEngineResult,
    graph_path: Path,
    graph_name: str,
    engine_id: int,
    plugin_path: Optional[Path],
    config: SuiteConfig,
    validate_philox: Optional[Callable[[Any], CorrectnessResult]],
    rotate_count: int = 1,
    input_spec_path: Optional[Path] = None,
    reference_outputs: Optional[Dict[int, ReferenceOutput]] = None,
    host_uids: Collection[int] = (),
) -> None:
    """Time the engine's tuned plan in a child; attach it as ``row.oracle``.

    Do not overlap this measurement with other GPU timing or retain OOTB
    buffers during it. The child validates against the supplied references.
    For Philox dropout, the parent validates the child's outputs against
    its own RNG dump. On a cache miss, the search contributes to
    ``timing.first_call_ms``.

    Raises:
        StallFallbackError: The stall gate failed in the child; the suite
            runner then remeasures the whole graph without it. Any other
            failure only sets ``row.oracle_error``.
    """
    what = f"{graph_name} engine {engine_id}"
    with tempfile.TemporaryDirectory(prefix="dnn-bench-hipdnn-tuned-") as state:
        out_dir = Path(state)
        try:
            child_extra: Dict[str, Any] = {}
            if rotate_count > 1:
                child_extra["rotate_count"] = rotate_count
            if input_spec_path is not None:
                child_extra["input_spec_path"] = input_spec_path
            if row.knobs:
                child_extra["knobs"] = row.knobs
            result = run_with_references(
                lambda: _run_hipdnn_tuned_child(
                    graph_path,
                    engine_id,
                    plugin_path,
                    config,
                    out_dir,
                    save_outputs=validate_philox is not None,
                    **child_extra,
                ),
                out_dir,
                config.validation,
                reference_outputs,
                host_uids,
                FAILURE_FILE,
            )
            m = Measurement(**result["measurement"])
            oracle = OracleResult(
                tuning_available=result["tuning_available"],
                cpu_build_time_ms=result["build_ms"],
                timing=TimingInfo.from_measurement(m),
                gpu_kernel_stats=BenchmarkStats.from_timings(m.kernel_ms),
                host_stats=BenchmarkStats.from_timings(m.host_ms),
                workspace_bytes=(
                    result["workspace_bytes"] if config.metrics.basic else None
                ),
                dispatch=result.get("dispatch"),
            )
            _set_throughputs(oracle, row)
            _set_tuned_correctness(
                oracle, result, reference_outputs, validate_philox, out_dir
            )
            if oracle.correctness is not None and oracle.correctness.explicitly_failed:
                warn_once(
                    "oracle_correctness",
                    f"tuned plan for {what} failed validation; no speedup "
                    "is reported",
                )
        except StallFallbackError:
            raise  # The suite runner remeasures the whole graph unstalled.
        except Exception as e:
            _record_error(row, what, e)
            return
    row.oracle = oracle
    _record_tuned_dispatch_warning(row, result)


def _set_tuned_correctness(oracle, result, reference_outputs, validate_philox, out_dir):
    if result.get("correctness") is not None:
        oracle.correctness = CorrectnessResult(**result["correctness"])
    elif reference_outputs is not None:
        raise RuntimeError("tuned child returned no verdict")
    elif validate_philox is not None:
        oracle.correctness = validate_philox(_SavedOutputs(out_dir))


def _record_tuned_dispatch_warning(
    row: ProviderEngineResult, result: Dict[str, Any]
) -> None:
    warning = result.get("dispatch_warning")
    if warning is not None:
        warn_once("dispatch", DISPATCH_NOTICE)
        row.warnings = (row.warnings or []) + [f"tuned run: {warning}"]


def _run_hipdnn_tuned_child(
    graph_path: Path,
    engine_id: int,
    plugin_path: Optional[Path],
    config: SuiteConfig,
    out_dir: Path,
    save_outputs: bool,
    *,
    rotate_count: int = 1,
    input_spec_path: Optional[Path] = None,
    knobs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run ``cli/hipdnn_tuned_child.py``; return its ``result.json``.

    Frees this process's cold-cache flush buffer first, so the child gets the
    device memory the OOTB row had; the next cold iteration reallocates it.

    Raises:
        StallFallbackError: The child reports a failed stall gate.
        RuntimeError: The child failed, timed out (``--oracle-timeout``)
            or wrote no result.
    """
    timeout_s = config.oracle_timeout_s or None
    release_flush_buffers()
    argv = _hipdnn_tuned_argv(
        graph_path,
        engine_id,
        plugin_path,
        config,
        out_dir,
        save_outputs,
        rotate_count=rotate_count,
        knobs=knobs,
    )
    if input_spec_path is not None:
        argv += ["--input-spec", str(input_spec_path)]
    try:
        proc = run_capped(argv, timeout_s, env=_hipdnn_tuned_env(config, out_dir))
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"tuned hipDNN child timed out after {timeout_s} s (--oracle-timeout)"
        ) from None
    failure_path = out_dir / FAILURE_FILE
    if failure_path.is_file():
        failure = json.loads(failure_path.read_text())
        if failure["kind"] == "stall":
            raise StallFallbackError(failure["message"])
        if failure["kind"] == IPC_FAILURE:
            raise ReferenceIpcUnavailable(failure["message"])
        raise RuntimeError(failure["message"])
    result_path = out_dir / RESULT_FILE
    if proc.returncode != 0 or not result_path.is_file():
        raise RuntimeError(
            f"tuned hipDNN child exited {proc.returncode}: {_child_failure(proc)}"
        )
    return json.loads(result_path.read_text())


def run_cudnn_tuned(
    *,
    row: ProviderEngineResult,
    graph_path: Path,
    config: SuiteConfig,
    validate_philox: Optional[Callable[[Any], CorrectnessResult]],
    rotate_count: int,
    reference_outputs: Optional[Dict[int, ReferenceOutput]] = None,
    input_spec_path: Optional[Path] = None,
    host_uids: Collection[int] = (),
) -> None:
    """Attach one independently measured cuDNN tuning winner."""
    with tempfile.TemporaryDirectory(prefix="dnn-bench-cudnn-tuned-") as state:
        out_dir = Path(state)
        timeout_s = config.oracle_timeout_s or None
        try:
            release_flush_buffers()
            argv = [
                sys.executable,
                "-m",
                "dnn_benchmarking.cli.cudnn_tuned_child",
                "--graph",
                str(graph_path),
                "--seed",
                str(config.seed),
                "--input-recipe",
                config.input_recipe,
                "--timing-policy",
                json.dumps(asdict(config.timing_policy)),
                "--out-dir",
                str(out_dir),
                "--rotate-count",
                str(rotate_count),
            ]
            if input_spec_path is not None:
                argv += ["--input-spec", str(input_spec_path)]
            if validate_philox is not None:
                argv.append("--save-outputs")
            result = run_with_references(
                lambda: _run_cudnn_tuned_child(argv, timeout_s, out_dir),
                out_dir,
                config.validation,
                reference_outputs,
                host_uids,
                FAILURE_FILE,
            )
            m = Measurement(**result["measurement"])
            oracle = OracleResult(
                tuning_available=result["tuning_available"],
                cpu_build_time_ms=result["build_ms"],
                timing=TimingInfo.from_measurement(m),
                gpu_kernel_stats=BenchmarkStats.from_timings(m.kernel_ms),
                host_stats=BenchmarkStats.from_timings(m.host_ms),
                workspace_bytes=(
                    result["workspace_bytes"] if config.metrics.basic else None
                ),
                dispatch=result.get("dispatch"),
                selection=result["selection"],
            )
            _set_throughputs(oracle, row)
            _set_tuned_correctness(
                oracle, result, reference_outputs, validate_philox, out_dir
            )
            row.oracle = oracle
            _record_tuned_dispatch_warning(row, result)
        except StallFallbackError:
            raise
        except Exception as e:
            _record_error(row, f"cuDNN on {graph_path.stem}", e)


def _run_cudnn_tuned_child(argv, timeout_s, out_dir):
    try:
        proc = run_capped(argv, timeout_s)
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"tuned cuDNN child timed out after {timeout_s} s (--oracle-timeout)"
        ) from None
    failure_path = out_dir / FAILURE_FILE
    if failure_path.is_file():
        failure = json.loads(failure_path.read_text())
        if failure["kind"] == "mixed":
            raise MixedModeFallbackError(failure["message"])
        if failure["kind"] == "stall":
            raise StallFallbackError(failure["message"])
        if failure["kind"] == IPC_FAILURE:
            raise ReferenceIpcUnavailable(failure["message"])
        raise RuntimeError(failure["message"])
    result_path = out_dir / RESULT_FILE
    if proc.returncode or not result_path.is_file():
        raise RuntimeError(
            f"tuned cuDNN child exited {proc.returncode}: {_child_failure(proc)}"
        )
    return json.loads(result_path.read_text())


def _pytorch_tuned_argv(
    graph_path: Path,
    config: SuiteConfig,
    output: Path,
    *,
    rotate_count: Optional[int] = None,
) -> List[str]:
    """CLI argv for the tuned-PyTorch child: one timed PyTorch row, no oracle.

    The child's untimed first launch runs the tuning search, so it gets the
    same warmup and sampling settings as the OOTB row, and the same stall-gate
    state: after a stall-gate fallback both plans time unstalled.
    """
    argv = [
        sys.executable,
        "-m",
        "dnn_benchmarking.cli.pytorch_tuned_child",
        "--runtime",
        "pytorch",
        "--no-metrics",
        "--quiet",
        "--graph",
        str(graph_path),
        "--warmup",
        str(config.warmup_iters),
        "--warmup-ms",
        str(config.warmup_ms),
        "--iters",
        str(config.benchmark_iters),
        "--min-time-ms",
        str(config.min_time_ms),
        "--cache-mode",
        config.cache_mode,
        "--rotate-buffers",
        str(
            rotate_count
            if rotate_count is not None and rotate_count > 1
            else config.rotate_buffers
        ),
        "--timing-block",
        str(config.timing_block),
        "--seed",
        str(config.seed),
        "--input-recipe",
        config.input_recipe,
        "--pytorch-sdpa-backend",
        config.pytorch_sdpa_backend.value,
        "--output",
        str(output),
        "--benchmark-work-dir",
        str(work_dir(config.benchmark_work_dir)),
    ]
    if config.pytorch_rocm_fa_library is not None:
        argv += ["--pytorch-rocm-fa-library", config.pytorch_rocm_fa_library]
    if config.fresh_state:
        argv.append("--fresh-state")
    if not config.timing_policy.stall_gate:
        argv.append("--no-stall-gate")
    return argv


def _run_pytorch_tuned_child(
    graph_path: Path,
    config: SuiteConfig,
    *,
    rotate_count: Optional[int] = None,
    input_spec_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Time tuned PyTorch in a fresh process and return its result row.

    The child owns the conv algorithm cache and the TunableOp results, in a
    temporary directory that is deleted afterwards. It runs on the tuned
    selection state of the work dir; no OOTB run uses it. This process's
    cold-cache flush buffer is freed first, as for the hipDNN child.

    Raises:
        RuntimeError: If the child fails, times out (``--oracle-timeout``)
            or reports no successful row.
    """
    from ..common.pytorch_tuning import tuned_subprocess_env

    release_flush_buffers()
    with tempfile.TemporaryDirectory(prefix="dnn-bench-pytorch-tuned-") as state_dir:
        output = Path(state_dir) / "result.json"
        timeout_s = config.oracle_timeout_s or None
        argv = _pytorch_tuned_argv(
            graph_path, config, output, rotate_count=rotate_count
        )
        if input_spec_path is not None:
            argv += ["--internal-input-spec", str(input_spec_path)]
        try:
            proc = run_capped(
                argv,
                timeout_s,
                env=tuned_subprocess_env(
                    state_dir, _tuned_state(config, "pytorch", Path(state_dir))
                ),
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError(
                f"tuned PyTorch child timed out after {timeout_s} s "
                "(--oracle-timeout)"
            ) from None
        if not output.is_file():
            raise RuntimeError(
                f"tuned PyTorch child exited {proc.returncode}: "
                f"{_child_failure(proc)}"
            )
        document = json.loads(output.read_text())
    rows = [row for graph in document["graphs"] for row in graph["results"]]
    if len(rows) != 1:
        raise RuntimeError(f"tuned PyTorch child returned {len(rows)} rows")
    if rows[0]["status"] != "success":
        raise RuntimeError(rows[0]["message"] or rows[0]["status"])
    return rows[0]


def _stats(data: Optional[Dict[str, Any]], samples: int) -> Optional[BenchmarkStats]:
    """Rebuild stats from a v2 stats object and the plan's ``timing.samples``.

    The file keeps only the quartiles; the console-only fields (mean, std,
    min, p95, max) are None, and nothing reads them for a tuned row (the
    speedup, throughput and table use the median).
    """
    if not data:
        return None
    values = {**data, "n": samples}
    return BenchmarkStats(
        **{f.name: values.get(f.name) for f in fields(BenchmarkStats)}
    )


def run_pytorch_tuned(
    *,
    row: ProviderEngineResult,
    graph_path: Path,
    graph_json: Dict[str, Any],
    graph_name: str,
    config: SuiteConfig,
    rotate_count: Optional[int] = None,
    input_spec_path: Optional[Path] = None,
) -> None:
    """Attach a tuned PyTorch run as ``row.oracle``; never fails the row.

    Call after the OOTB buffers are released, so the child's allocations do
    not stack on top of them. Tuned outputs are not validated: they never
    enter this process. ``tuning_available`` is true only when the graph has
    a conv or matmul node, the ops the child searches. ``dispatch`` is what
    the child's launch ran with the tuned state; the child's warnings about
    it are copied to the row.

    Raises:
        StallFallbackError: The child remeasured its graph unstalled after a
            stall-gate failure while this run still times staged; the suite
            runner remeasures the whole graph unstalled. Other failures set
            ``row.oracle_error``.
    """
    try:
        extra = (
            {"input_spec_path": input_spec_path} if input_spec_path is not None else {}
        )
        child = _run_pytorch_tuned_child(
            graph_path, config, rotate_count=rotate_count, **extra
        )
        plan = child["ootb"]
        timing = TimingInfo(**plan["timing"])
        kernel = _stats(plan["kernel"], timing.samples)
        host = _stats(plan["host"], timing.samples)
        if (
            config.timing_policy.stall_gate
            and timing.fallback_reason == STALL_RERUN_REASON
        ):
            raise StallFallbackError("stall gate failed in the tuned PyTorch child")
        oracle = OracleResult(
            tuning_available=any(
                node.get("type") in _PYTORCH_TUNABLE_OPS
                for node in graph_json.get("nodes") or []
            ),
            timing=timing,
            gpu_kernel_stats=kernel,
            host_stats=host,
            dispatch=plan["dispatch"],
        )
        _set_throughputs(oracle, row)
        row.oracle = oracle
        row.warnings = (row.warnings or []) + [
            f"tuned run: {w}"
            for w in child["warnings"]
            if w.startswith(DISPATCH_NOT_RECORDED)
        ]
    except StallFallbackError:
        raise  # The suite runner remeasures the whole graph unstalled.
    except Exception as e:
        _record_error(row, f"PyTorch on {graph_name}", e)

# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Suite CLI: config, startup checks, the per-graph loop, result writes, exit codes."""

import argparse
import os
import signal
import sys
import threading
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..common.exceptions import ExecutionError, InvalidKnobError, UnsupportedGraphError
from ..common.pytorch_tuning import (
    _DEFAULT_ENV as PYTORCH_OOTB_ENV,
    apply_pytorch_environment,
)
from ..common.work_dir import (
    env_switch_on,
    miopen_mode_overrides,
    miopen_selection_mode_tag,
    ootb_state,
    state_runtime_for,
    tuned_state,
    work_dir,
)
from ..config.benchmark_config import (
    INPUT_RECIPE_VERSION,
    RuntimeName,
    PyTorchSdpaBackendName,
    ReferenceProviderName,
    SuiteConfig,
)
from ..execution.pytorch_worker import needs_isolated_pytorch, worker_selection_state
from ..graph.loader import GraphLoader
from ..metrics.gpu_smi import is_amdsmi_available
from ..metrics.machine_info import collect_environment_info
from ..metrics.profiling_orchestrator import check_requested_tools
from ..reporting.reporter import Reporter
from ..reporting.suite_results import (
    GraphResult,
    RunInfo,
    SuiteResult,
    engine_id_hex,
    graph_id_for,
)
from .runtimes import RuntimeStartupError, GraphRunner, start_runtime

#: Minimum seconds between intermediate result writes.
WRITE_INTERVAL_S = 10.0

#: Seconds a SIGTERM'd run gets to write its partial file before a forced exit.
SIGTERM_GRACE_S = 30.0

#: Variables that decide hipDNN/MIOpen kernel selection; always recorded.
_SELECTION_ENV = (
    "HIPDNN_DISABLE_EXACT_ENGINE_CACHE",
    "HIPDNN_CACHE_DIR",
    "HIPDNN_DISABLE_CACHE",
    "HIPDNN_FORCE_BENCHMARKING",
    "MIOPEN_USER_DB_PATH",
    "MIOPEN_CUSTOM_CACHE_DIR",
    "MIOPEN_FIND_MODE",
    "MIOPEN_FIND_ENFORCE",
)


class _Terminated(BaseException):
    """Raised by the SIGTERM handler; BaseException so per-graph isolation
    (``except Exception``) does not swallow it and the final write runs."""


def _raise_terminated(signum: int, frame: Any) -> None:
    raise _Terminated()


def _arm_sigterm_watchdog() -> Callable[[], None]:
    """Force exit 143 if a SIGTERM is not handled within SIGTERM_GRACE_S.

    A Python handler runs only between bytecodes, so it never runs while the
    main thread waits in native GPU code (a hung kernel). The C-level handler
    still writes the signal number to the wakeup fd, which wakes this thread.
    Returns the function that disarms it once the run has handled the signal."""
    if sys.platform == "win32":  # no wakeup-fd pipe; os.kill(SIGTERM) ends it
        return lambda: None
    handled = threading.Event()
    read_fd, write_fd = os.pipe()
    os.set_blocking(write_fd, False)  # required by set_wakeup_fd
    previous_fd = signal.set_wakeup_fd(write_fd)
    grace_s = SIGTERM_GRACE_S

    def watch() -> None:
        try:
            while data := os.read(read_fd, 64):  # b"" once disarmed
                if signal.SIGTERM in data and not handled.wait(grace_s):
                    os._exit(143)
        finally:
            os.close(read_fd)

    threading.Thread(target=watch, name="sigterm-watchdog", daemon=True).start()

    def disarm() -> None:
        handled.set()
        signal.set_wakeup_fd(previous_fd)
        os.close(write_fd)

    return disarm


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def run_suite_cli(
    args: argparse.Namespace,
    graph_paths: List[Path],
    reporter: Reporter,
    tarball_source: Optional[str] = None,
    argv: Optional[List[str]] = None,
    *,
    tuned_child: bool = False,
) -> int:
    """Build the config, run startup checks, run the suite; return the exit code.

    ``argv`` is the command line recorded as ``run.argv`` (default ``sys.argv``).
    """
    try:
        config = SuiteConfig.from_namespace(args)
    except ValueError as e:
        reporter.error(str(e))
        return 2

    output_path: Optional[Path] = args.output
    if output_path is not None:
        problem = _output_problem(output_path)
        if problem:
            reporter.error(f"--output {output_path}: {problem}")
            return 2
    if config.metrics.opt_in_pass_requested:
        # The orchestrator puts its timestamped run directory under this root.
        profiling_dir = config.metrics.profiling_output_dir or Path("profiling-output")
        problem = _dir_problem(profiling_dir)
        if problem:
            reporter.error(f"--profiling-output-dir {profiling_dir}: {problem}")
            return 2

    missing = check_requested_tools(config.metrics)
    for message in missing:
        reporter.error(message)
    if missing:
        return 2
    if config.knob_candidates is not None:
        from ..execution.knob_sweep import load_knob_candidates

        try:
            config.parsed_knob_candidates = tuple(
                load_knob_candidates(config.knob_candidates)
            )
        except ExecutionError as e:
            reporter.error(str(e))
            return 2

    # The runtime's handles are destroyed when ``resources`` closes, on every
    # exit path, while the selection state that ``cli.main`` owns still
    # exists.
    with ExitStack() as resources:
        _report_selection_state(config, reporter)
        _warn_miopen_mode_overrides(config, reporter)
        if config.fast:
            reporter.info("--fast: one process, one handle for every graph")
        _warn_ignored_options(config, reporter)
        _apply_pytorch_environment(config, reporter, tuned=tuned_child)
        if RuntimeName.HIPDNN in config.runtimes:
            _apply_tuning_environment(config, reporter)
            if config.oracle:
                _warn_oracle(reporter)
        # Initialise amdsmi before start_runtime() imports torch: on ROCm,
        # importing torch first can load a bundled libamd_smi that makes
        # amdsmi_get_processor_handles() return empty.
        is_amdsmi_available()
        try:
            run_graph = start_runtime(config, reporter, resources)
        except RuntimeStartupError as e:
            reporter.error(str(e))
            return e.exit_code

        if tarball_source:
            reporter.info(f"Graphs from {tarball_source}")
        if config.metrics.extra_runs_per_engine:
            reporter.info(
                f"Profiling: {config.metrics.extra_runs_per_engine} extra run(s) "
                "per engine"
            )
        if argv is None:
            argv = list(sys.argv)
        return _run_suite(graph_paths, config, run_graph, output_path, reporter, argv)


def _output_problem(path: Path) -> Optional[str]:
    """Why results cannot be written to ``path``, or None when they can."""
    if path.is_dir():
        return "is a directory"
    return _dir_problem(path.parent)


def _dir_problem(directory: Path) -> Optional[str]:
    """Why files cannot be created in ``directory`` (created if missing), or None."""
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        return f"cannot create {directory}: {e.strerror or e}"
    if not os.access(directory, os.W_OK | os.X_OK):
        return f"{directory} is not writable"
    return None


def _run_config(config: SuiteConfig) -> Dict[str, Any]:
    """The effective configuration recorded as ``run.config``."""
    pytorch = (
        RuntimeName.PYTORCH in config.runtimes
        or config.validation.provider is ReferenceProviderName.PYTORCH
    )
    metrics = config.metrics
    return {
        "runtime": config.runtime.value,
        "runtimes": [r.value for r in config.runtimes],
        "engine_filter": (
            [engine_id_hex(e) for e in config.engine_filter]
            if config.engine_filter is not None
            else None
        ),
        "plugin_paths": (
            [str(p) for p in config.plugin_paths]
            if config.plugin_paths is not None
            else None
        ),
        "warmup_iters": config.warmup_iters,
        "warmup_ms": config.warmup_ms,
        "iters": config.benchmark_iters,
        "min_time_ms": config.min_time_ms,
        "cache_mode": config.cache_mode,
        "rotate_buffers": config.rotate_buffers,
        "timing_block": config.timing_block,
        "seed": config.seed,
        "input_recipe": config.input_recipe,
        "input_recipe_version": INPUT_RECIPE_VERSION,
        "knobs": dict(config.knobs) if config.knobs else None,
        "sweep_knobs": config.sweep_knobs,
        "validate": (
            config.validation.provider.value if config.validation.enabled else None
        ),
        "rtol": config.validation.rtol,
        "atol": config.validation.atol,
        "reference_precision": (
            config.validation.precision.value if config.validation.enabled else None
        ),
        "oracle": config.oracle,
        "autotune": config.autotune,
        "benchmark_work_dir": str(work_dir(config.benchmark_work_dir)),
        "fresh_state": config.fresh_state,
        "fast": config.fast,
        "pytorch_sdpa_backend": config.pytorch_sdpa_backend.value if pytorch else None,
        "pytorch_rocm_fa_library": config.pytorch_rocm_fa_library if pytorch else None,
        "pytorch_dispatch": config.pytorch_dispatch if pytorch else None,
        "aiter_rows": (
            config.aiter_rows.value if RuntimeName.AITER in config.runtimes else None
        ),
        "metrics": metrics.basic,
        "profiling": {
            "pmc": metrics.pmc_set,
            "trace": metrics.trace,
            "perf": metrics.perf,
            "roofline": metrics.roofline,
        },
    }


def _run_one_graph(graph_path: Path, run_graph: GraphRunner) -> GraphResult:
    """Load and run one graph; any failure becomes a graph-level error.

    An unsupported graph (e.g. a tensor data type this tool cannot allocate)
    becomes ``no_engines`` like a graph no engine applies to, not an error."""
    graph_id = None
    try:
        loader = GraphLoader()
        graph_json = loader.load_json(graph_path)
        graph_id = graph_id_for(graph_json)
        loader.validate(graph_json)
        tensor_infos = loader.extract_tensor_info(graph_json)
        return run_graph(graph_path, graph_json, tensor_infos)
    except InvalidKnobError:
        raise
    except UnsupportedGraphError as e:
        return GraphResult(
            graph_name=graph_path.stem,
            graph_path=str(graph_path),
            results=[],
            graph_id=graph_id,
            message=str(e),
        )
    except Exception as e:
        return GraphResult(
            graph_name=graph_path.stem,
            graph_path=str(graph_path),
            results=[],
            graph_id=graph_id,
            error=f"{type(e).__name__}: {e}",
        )


def _run_suite(
    graph_paths: List[Path],
    config: SuiteConfig,
    run_graph: GraphRunner,
    output_path: Optional[Path],
    reporter: Reporter,
    argv: List[str],
) -> int:
    """Run every graph, writing results as it goes; return the exit code."""
    environment = collect_environment_info()
    environment["selection_env"] = {n: os.environ.get(n) for n in _SELECTION_ENV}
    run_config = _run_config(config)
    total = len(graph_paths)
    reporter.print_suite_header(environment, run_config, total)
    suite = SuiteResult(
        run=RunInfo(started_at=_now(), argv=argv, config=run_config),
        environment=environment,
        graphs=[],
    )

    def write() -> bool:
        if output_path is None:
            return True
        try:
            suite.write(output_path, compact=config.compact_json)
            return True
        except (OSError, TypeError, ValueError) as e:
            reporter.error(f"writing {output_path} failed: {e}")
            return False

    interrupted: Optional[int] = None
    invalid_knob: Optional[str] = None
    previous_sigterm = (
        signal.signal(signal.SIGTERM, _raise_terminated)
        if signal.getsignal(signal.SIGTERM) is not None
        else None
    )
    disarm_watchdog = _arm_sigterm_watchdog()
    try:
        last_write = time.monotonic()
        for i, graph_path in enumerate(graph_paths, start=1):
            reporter.graph_start(i, total, graph_path.stem)
            gr = _run_one_graph(graph_path, run_graph)
            suite.graphs.append(gr)
            reporter.print_graph_table(gr)
            if time.monotonic() - last_write >= WRITE_INTERVAL_S:
                write()  # a failure is reported; the final write decides
                last_write = time.monotonic()
        suite.run.finished_at = _now()
        suite.run.complete = True
    except InvalidKnobError as e:
        invalid_knob = str(e)
    except KeyboardInterrupt:
        interrupted = 130
    except _Terminated:
        interrupted = 143
    finally:
        # A second Ctrl-C or SIGTERM must not lose the results on disk.
        # Preserve non-Python native signal handlers (e.g. rocprofv3), for
        # which getsignal() returns None and signal.signal(sig, None) raises.
        previous_sigint = (
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            if signal.getsignal(signal.SIGINT) is not None
            else None
        )
        if previous_sigterm is not None:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            write_ok = write()
        finally:
            disarm_watchdog()
            if previous_sigint is not None:
                signal.signal(signal.SIGINT, previous_sigint)
            if previous_sigterm is not None:
                signal.signal(signal.SIGTERM, previous_sigterm)

    if invalid_knob is not None:
        reporter.error(invalid_knob)
        return 2
    if interrupted is not None:
        where = (
            f"partial results in {output_path}"
            if output_path is not None and write_ok
            else "no results file written"
        )
        reporter.error(
            f"interrupted after {len(suite.graphs)}/{total} graph(s); {where}"
        )
        return interrupted

    reporter.print_summary(
        suite, str(output_path) if output_path and write_ok else None
    )
    if config.oracle:
        reporter.print_oracle_summary(suite.graphs)
    return _exit_code(suite, write_ok)


def _exit_code(suite: SuiteResult, write_ok: bool) -> int:
    """3 on any failed engine verdict, else 1 on any engine error, graph error
    or write failure, else 0. Reference rows do not count, matching summary()."""
    verdicts = {
        r.verdict for g in suite.graphs for r in g.results if r.role == "engine"
    }
    if "failed" in verdicts:
        return 3
    if "error" in verdicts or any(g.error for g in suite.graphs) or not write_ok:
        return 1
    return 0


def _warn_ignored_options(config: SuiteConfig, reporter: Reporter) -> None:
    """Options that are accepted but would silently do nothing."""
    metrics = config.metrics
    if metrics.profiling_output_dir is not None and not metrics.opt_in_pass_requested:
        reporter.warning(
            "--profiling-output-dir has no effect without --pmc, --trace, "
            "--perf or --roofline"
        )
    pytorch_selected = (
        RuntimeName.PYTORCH in config.runtimes
        or config.validation.provider is ReferenceProviderName.PYTORCH
    )
    sdpa_set = (
        config.pytorch_sdpa_backend is not PyTorchSdpaBackendName.DEFAULT
        or config.pytorch_rocm_fa_library is not None
    )
    if sdpa_set and not pytorch_selected:
        reporter.warning(
            "PyTorch SDPA options have no effect without --runtime pytorch or "
            "--validate pytorch"
        )
    if config.pytorch_dispatch and not pytorch_selected:
        reporter.warning(
            "--pytorch-dispatch has no effect without --runtime pytorch or "
            "--validate pytorch"
        )


def _warn_oracle(reporter: Reporter) -> None:
    """State what the tuned run does, and warn when the environment overrides
    the knob. The OOTB plans run on the OOTB selection state, which no tuned
    run writes, so no tuned ranking can reach them."""
    reporter.info(
        "--oracle: each engine gets a tuned run in a child, built with "
        "global.benchmarking=1 (kernel ingestor and MIOpen sample kernels; other "
        "engines re-measure the OOTB plan), on the kept tuned state of the work "
        "dir"
    )
    forced = os.environ.get("HIPDNN_FORCE_BENCHMARKING")
    if forced is not None:
        # Providers apply the variable as override.value_or(knob): it wins over
        # the tuned plan's knob and also reaches the OOTB plan.
        reporter.warning(
            f"--oracle with HIPDNN_FORCE_BENCHMARKING={forced} in the environment: "
            "it overrides the global.benchmarking knob for the OOTB and the tuned "
            "plan, so the two may not differ"
        )


def _apply_pytorch_environment(
    config: SuiteConfig, reporter: Reporter, *, tuned: bool = False
) -> None:
    """Set PyTorch's kernel-selection controls when PyTorch is timed or used.

    Must run before the first PyTorch conv or SDPA call. A replaced shell
    value is a warning, so ``--quiet`` still shows it. When PyTorch runs in an
    isolated worker process, do not mutate the hipDNN parent's environment.
    """
    if not (
        RuntimeName.PYTORCH in config.runtimes
        or config.validation.provider is ReferenceProviderName.PYTORCH
    ):
        return
    if needs_isolated_pytorch(config) and not tuned:
        effective = dict(PYTORCH_OOTB_ENV)
        replaced = {
            name: os.environ[name]
            for name, value in effective.items()
            if os.environ.get(name, value) != value
        }
        for name, old in replaced.items():
            reporter.warning(
                f"PyTorch kernel selection: {name}={old!r} from the environment is "
                f"replaced with {name}={effective[name]!r} in the isolated worker"
            )
        settings = ", ".join(f"{k}={v}" for k, v in effective.items())
        notes = ["isolated worker process"]
        if config.oracle:
            notes.append("tuned runs use an isolated subprocess")
        reporter.info(f"PyTorch kernel selection: {settings}; {'; '.join(notes)}")
        return
    effective, replaced = apply_pytorch_environment(tuned=tuned)
    for name, old in replaced.items():
        reporter.warning(
            f"PyTorch kernel selection: {name}={old!r} from the environment is "
            f"replaced with {name}={effective[name]!r}"
        )
    settings = ", ".join(f"{k}={v}" for k, v in effective.items())
    tuned_note = "; tuned runs use an isolated subprocess" if config.oracle else ""
    reporter.info(f"PyTorch kernel selection: {settings}{tuned_note}")


def _warn_miopen_mode_overrides(config: SuiteConfig, reporter: Reporter) -> None:
    """Warn when MIOPEN_FIND_MODE or MIOPEN_FIND_ENFORCE is inherited."""
    overrides = miopen_mode_overrides()
    if not overrides:
        return
    pairs = ", ".join(f"{k}={v}" for k, v in overrides.items())
    if config.fresh_state:
        where = "a new, empty selection state (--fresh-state)"
    else:
        tag = miopen_selection_mode_tag()
        where = f"isolated mode subdirectory '{tag}'"
    reporter.warning(
        f"MIOpen environment override active ({pairs}); selection state uses "
        f"{where} so default runs are unaffected"
    )


def _report_selection_state(config: SuiteConfig, reporter: Reporter) -> None:
    """State where this run's hipDNN cache and MIOpen user database are (set by
    ``cli.main``), and the tuned state that ``--oracle`` tuned runs use. The
    label follows the paths in effect, so a tuned child reports them right."""
    work = work_dir(config.benchmark_work_dir)
    runtime = state_runtime_for(config.runtimes)
    mode_tag = miopen_selection_mode_tag()
    tuned = tuned_state(work, runtime=runtime, mode_tag=mode_tag)
    ootb = ootb_state(work, runtime=runtime, mode_tag=mode_tag)
    cache = os.environ.get("HIPDNN_CACHE_DIR")
    user_db = os.environ.get("MIOPEN_USER_DB_PATH")
    kept = {
        tuned.env()["HIPDNN_CACHE_DIR"]: "tuned, kept across commands",
        ootb.env()["HIPDNN_CACHE_DIR"]: "OOTB, kept across commands",
    }
    in_effect = kept.get(
        cache or "", "created empty for this command, removed after it"
    )
    extras: List[str] = []
    if needs_isolated_pytorch(config):
        if config.fresh_state:
            extras.append("PyTorch worker uses a separate empty selection state")
        else:
            pt_state = worker_selection_state(config)
            extras.append(f"PyTorch worker uses {pt_state.miopen_user_db}")
    if config.oracle:
        extras.append(f"--oracle tuned runs use {work / 'tuned'}")
    suffix = f"; {'; '.join(extras)}" if extras else ""
    reporter.info(
        f"selection state: hipDNN cache {cache}, MIOpen user database {user_db} "
        f"({in_effect}){suffix}"
    )


def _apply_tuning_environment(config: SuiteConfig, reporter: Reporter) -> None:
    """Set the kernel-selection environment and state the path in effect.

    Prints one info line ``kernel selection: heuristic|autotune; cache: ...``
    plus one warning per hazard.
    """
    leaked = False
    cache_disabled = env_switch_on("HIPDNN_DISABLE_CACHE")
    if cache_disabled:
        cache = "disabled (HIPDNN_DISABLE_CACHE)"
    else:
        cache = (
            os.environ.get("HIPDNN_CACHE_DIR") or "shared per-user (~/.cache/hipdnn)"
        )

    if config.autotune:
        os.environ["HIPDNN_FORCE_BENCHMARKING"] = "1"
    elif env_switch_on("HIPDNN_FORCE_BENCHMARKING"):
        # Process-wide and inherited from the shell: the run is NOT on the
        # heuristic path even though --autotune was not passed. cli.main
        # put it on the tuned (or fresh) state, so its winners do not reach
        # OOTB runs.
        leaked = True
        state = (
            "a new, empty selection state (--fresh-state)"
            if config.fresh_state
            else "the tuned selection state"
        )
        reporter.warning(
            "HIPDNN_FORCE_BENCHMARKING is set in the environment without "
            f"--autotune; kernels are benchmarked, not heuristic-selected, on "
            f"{state}"
        )
    autotune = config.autotune or leaked
    if config.autotune and not cache_disabled and not config.fresh_state:
        # The tuned state outlives the command and hipDNN reads cached
        # rankings without benchmarking again.
        reporter.info(
            "--autotune: rankings and find results that earlier commands saved "
            "in the tuned state are reused; use --fresh-state to search again"
        )
    reporter.info(
        f"kernel selection: {'autotune' if autotune else 'heuristic'}; cache: {cache}"
    )

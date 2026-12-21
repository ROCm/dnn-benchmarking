# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Runtime startup: check each selected runtime once, return a per-graph runner."""

import importlib.util
from contextlib import ExitStack
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..common import torch_support
from ..common.engine_ids import loaded_engine_names
from ..common.rocm_runtime import initialize_pip_rocm_runtime
from ..config.benchmark_config import (
    EngineSelection,
    ReferenceProviderName,
    RuntimeName,
    SuiteConfig,
)
from ..execution.oracle import TunedWorkerPool
from ..execution.pytorch_dispatch import preload_torch
from ..execution.pytorch_worker import PyTorchWorker, isolate_pytorch
from ..execution.worker_process import WorkerError
from ..execution.suite_runner import (
    GraphPlanner,
    aiter_planner,
    aiter_session,
    cudnn_planner,
    hipdnn_planner,
    isolated_pytorch_plan,
    pytorch_plan,
    rocke_planner,
    rocke_session,
    run_graph,
    set_plugin_path,
)
from ..reporting.reporter import Reporter
from ..reporting.suite_results import GraphResult, engine_id_hex
from ..validation.reference_provider import ReferenceProviderRegistry
from .parser import TYPED_ENGINE_NAMES

#: ``run_graph(graph_path, graph_json, tensor_infos) -> GraphResult``
GraphRunner = Callable[[Path, Dict[str, Any], list], GraphResult]


class RuntimeStartupError(Exception):
    """Startup failed before any graph ran; ``exit_code`` is the CLI exit code."""

    def __init__(self, message: str, exit_code: int = 1) -> None:
        super().__init__(message)
        self.exit_code = exit_code


def start_runtime(
    config: SuiteConfig, reporter: Reporter, resources: ExitStack
) -> GraphRunner:
    """Check every selected runtime (and the reference provider); return the runner.

    Each graph runs through the runtimes in ``config.runtimes`` order, and
    every runtime adds its rows to the same graph result. The shared hipDNN
    handle is destroyed when ``resources`` closes, so the caller decides
    which state (the ``--fast`` MIOpen user database) outlives it.

    Raises:
        RuntimeStartupError: a runtime is unavailable (exit 1) or an explicit
            ``--engine`` that no loaded plugin provides (exit 2).
    """
    _check_plugin_paths(config)
    if RuntimeName.HIPDNN in config.runtimes:
        hipdnn, load_error = _load_hipdnn_bindings()
        if hipdnn is not None and not config.fast:
            preload_torch()
    gpu = RuntimeName.PYTORCH in config.runtimes
    reference = config.validation.provider is ReferenceProviderName.PYTORCH
    worker = None
    cuda_worker = False
    if isolate_pytorch(config.runtimes, gpu or reference):
        worker = PyTorchWorker(config)
        resources.callback(worker.close)
        try:
            cuda_worker = worker.check(gpu=gpu, reference=reference)
        except WorkerError as e:
            raise RuntimeStartupError(str(e)) from e
    else:
        _check_reference_provider(config)
    planners: List[GraphPlanner] = []
    for runtime in config.runtimes:
        if runtime is RuntimeName.HIPDNN:
            handle = _create_hipdnn_handle(config, hipdnn, load_error, resources)
            planners.append(hipdnn_planner(handle, prime_once=config.fast))
        elif runtime is RuntimeName.CUDNN:
            planners.append(_start_cudnn(reporter, resources))
        elif runtime is RuntimeName.PYTORCH and worker is not None:
            planners.append(isolated_pytorch_plan)
        else:
            planners.append(_STARTERS[runtime](config, reporter))
    tuned_workers = TunedWorkerPool() if config.oracle else None
    if tuned_workers is not None:
        resources.callback(tuned_workers.close)
    return lambda path, graph_json, infos: run_graph(
        path,
        graph_json,
        infos,
        config,
        reporter,
        planners,
        pytorch_worker=worker,
        cuda_worker=cuda_worker,
        tuned_workers=tuned_workers,
    )


def _start_pytorch(config: SuiteConfig, reporter: Reporter) -> GraphPlanner:
    _check_torch_gpu("pytorch")
    return pytorch_plan


def _start_cudnn(reporter: Reporter, resources: ExitStack) -> GraphPlanner:
    from ..execution.cudnn_executor import require_cuda_frontend

    try:
        frontend = require_cuda_frontend()
        handle = frontend.create_handle()
        resources.callback(frontend.destroy_handle, handle)
        backend = frontend.backend_version()
    except Exception as e:
        raise RuntimeStartupError(f"--runtime cudnn: {type(e).__name__}: {e}") from e
    reporter.info(f"cuDNN Frontend {frontend.__version__} (backend {backend})")
    return cudnn_planner(frontend, handle)


def _start_rocke(config: SuiteConfig, reporter: Reporter) -> GraphPlanner:
    _check_torch_gpu("rocke")
    if not torch_support.is_rocm_build():
        raise RuntimeStartupError(
            "--runtime rocke: rocKE kernels need a ROCm build of torch"
        )
    missing = [
        name
        for name in ("rocke", "kernels", "builders", "dispatch")
        if importlib.util.find_spec(name) is None
    ]
    if missing:
        raise RuntimeStartupError(
            f"--runtime rocke: rocKE Python packages are not importable "
            f"({', '.join(missing)}); run setup_env.py on Linux, or "
            "pip install -e rocke/platform and rocke/library from "
            "rocm-libraries/dnn-providers/hip-kernel-provider"
        )
    try:
        session = rocke_session(config, reporter)
    except (OSError, ValueError) as e:
        raise RuntimeStartupError(
            f"--runtime rocke: cannot read the rocKE descriptors: {e}"
        ) from e
    return rocke_planner(session)


def _start_aiter(config: SuiteConfig, reporter: Reporter) -> GraphPlanner:
    _check_torch_gpu("aiter")
    if not torch_support.is_rocm_build():
        raise RuntimeStartupError(
            "--runtime aiter: AITER kernels need a ROCm build of torch"
        )
    # From the repository root, an uninstalled aiter/ submodule directory
    # imports as a namespace package, which has no origin.
    spec = importlib.util.find_spec("aiter")
    if spec is None or spec.origin is None:
        raise RuntimeStartupError(
            "--runtime aiter: the aiter package is not importable; run "
            "setup_env.py on Linux with ROCm torch, or `pip install "
            "--config-settings editable_mode=compat -e aiter` from the "
            "repository root"
        )
    try:
        session = aiter_session()
    except Exception as e:
        raise RuntimeStartupError(
            f"--runtime aiter: AITER does not load: {type(e).__name__}: {e}"
        ) from e
    return aiter_planner(session)


#: Startup of each runtime except hipDNN, whose bindings must load before
#: torch (see :func:`start_runtime`). A new runtime adds one entry here.
_STARTERS: Dict[RuntimeName, Callable[[SuiteConfig, Reporter], GraphPlanner]] = {
    RuntimeName.PYTORCH: _start_pytorch,
    RuntimeName.ROCKE: _start_rocke,
    RuntimeName.AITER: _start_aiter,
}


def _check_torch_gpu(runtime: str) -> None:
    """Require a GPU-capable torch; torch.cuda is the authoritative check.

    A CPU-only torch cannot run these benchmarks even when ROCm tools see a
    device.
    """
    if not torch_support.module_available():
        raise RuntimeStartupError(
            f"--runtime {runtime}: PyTorch is not importable; install a ROCm "
            "or CUDA build of torch"
        )
    if not torch_support.gpu_available():
        raise RuntimeStartupError(
            f"--runtime {runtime}: PyTorch sees no GPU (torch.cuda.is_available() "
            "is False); install a ROCm or CUDA build of torch"
        )


def _check_reference_provider(config: SuiteConfig) -> None:
    if not config.validation.enabled:
        return
    name = config.validation.provider.value
    try:
        ref = ReferenceProviderRegistry.get_provider(name)
    except ValueError as e:
        raise RuntimeStartupError(f"--validate {name}: {e}") from e
    if not ref.is_available():
        raise RuntimeStartupError(
            f"--validate {name}: reference runtime unavailable "
            "(check that its dependencies are installed)"
        )


def _load_hipdnn_bindings() -> tuple[Any, Optional[Exception]]:
    """Load the hipDNN bindings and preserve the native loader error."""
    try:
        initialize_pip_rocm_runtime()
        import hipdnn_frontend as hipdnn
    except (ImportError, OSError, RuntimeError) as e:
        return None, e
    return hipdnn, None


def _create_hipdnn_handle(
    config: SuiteConfig,
    hipdnn: Any,
    load_error: Optional[Exception],
    resources: ExitStack,
) -> Any:
    """Create the shared hipDNN handle; None when plugin paths are per engine.

    Handle creation is the authoritative GPU/runtime check for hipDNN. With
    ``--fast`` the plugin path names one plugin library, so the handle loads
    and initialises only that plugin.
    """
    if load_error is not None:
        if isinstance(load_error, ImportError):
            raise RuntimeStartupError(
                f"hipdnn_frontend is not importable ({load_error}); install the hipDNN "
                "Python bindings or use --runtime pytorch"
            ) from load_error
        raise RuntimeStartupError(
            f"hipDNN handle creation failed: {load_error}"
        ) from load_error

    requested = config.engine_selections_for(config.engine_filter or [])
    scoped_paths = len(config.plugin_paths or ()) > 1
    exclusions = {
        selector: [selector] if isinstance(selector, int) else []
        for selector in config.excluded_engines or ()
    }
    exclusion_globs = {e: ids for e, ids in exclusions.items() if isinstance(e, str)}
    unresolved = [e for e in exclusions if isinstance(e, int)]
    picked: List[EngineSelection[int]] = []
    glob_ids: set[int] = set()

    def resolve(handle: Any, selections: List[EngineSelection[int | str]]) -> None:
        nonlocal unresolved
        exact = [s.engine_id for s in selections if isinstance(s.engine_id, int)]
        path = selections[0].plugin_path if scoped_paths else None
        _check_engines_loaded(hipdnn, [handle], exact, plugin_path=path)
        unresolved = _missing_engines([handle], unresolved)
        catalog = []
        if len(exact) != len(selections) or exclusion_globs:
            try:
                catalog = sorted(loaded_engine_names(handle))
            except (AttributeError, OSError, RuntimeError) as e:
                raise RuntimeStartupError(
                    f"Cannot enumerate loaded hipDNN engines: {e}"
                ) from e
            for pattern, ids in exclusion_globs.items():
                ids.extend(e for name, e in catalog if fnmatchcase(name, pattern))
        for selection in selections:
            selector = selection.engine_id
            if isinstance(selector, int):
                ids = [selector]
            else:
                ids = [e for name, e in catalog if fnmatchcase(name, selector)]
                if not ids:
                    path = selection.plugin_path
                    source = f" from {path}" if path is not None else ""
                    raise RuntimeStartupError(
                        f"--engine: glob {selector!r} matches no engine in loaded plugins{source}",
                        exit_code=2,
                    )
                glob_ids.update(ids)
            picked.extend(
                EngineSelection(e, selection.plugin_path, selection.knobs) for e in ids
            )

    handle = None
    try:
        if scoped_paths:
            for selection in requested:
                set_plugin_path(hipdnn, selection.plugin_path)
                probe = hipdnn.Handle()
                try:
                    resolve(probe, [selection])
                finally:
                    hipdnn.destroy_handle(probe)
        else:
            set_plugin_path(hipdnn, config.plugin_path)
            handle = hipdnn.Handle()
            resources.callback(hipdnn.destroy_handle, handle)
            resolve(handle, requested)
    except ImportError as e:
        raise RuntimeStartupError(
            f"hipdnn_frontend is not importable ({e}); install the hipDNN "
            "Python bindings or use --runtime pytorch"
        ) from e
    except (OSError, RuntimeError) as e:
        raise RuntimeStartupError(f"hipDNN handle creation failed: {e}") from e
    _check_engines_loaded(hipdnn, [], unresolved, option="--exclude-engine")
    if config.excluded_engines is not None:
        config.excluded_engines = list(
            dict.fromkeys(e for ids in exclusions.values() for e in ids)
        )
    if config.engine_filter is not None:
        config.resolved_engine_selections = _deduplicate_glob_matches(
            hipdnn, picked, glob_ids
        )
        if config.fast and len(config.resolved_engine_selections) != 1:
            raise RuntimeStartupError(
                "--fast requires exactly one --engine match", exit_code=2
            )
    return handle


def _deduplicate_glob_matches(
    hipdnn: Any, selections: List[EngineSelection[int]], glob_ids: set[int]
) -> List[EngineSelection[int]]:
    if not glob_ids:
        return selections
    unique = []
    seen = {}
    for selection in selections:
        engine_id = selection.engine_id
        if engine_id in glob_ids:
            key = (
                selection.plugin_path,
                {k: (type(v), v) for k, v in (selection.knobs or {}).items()},
            )
            if engine_id in seen:
                if seen[engine_id] != key:
                    raise RuntimeStartupError(
                        f"--engine: glob overlaps a selection with different settings for "
                        f"{_engine_label(hipdnn, engine_id)}",
                        exit_code=2,
                    )
                continue
            seen[engine_id] = key
        unique.append(selection)
    return unique


def _check_plugin_paths(config: SuiteConfig) -> None:
    """Reject unusable ``--plugin-path`` entries before any runtime starts.

    hipDNN takes a plugin directory, whose libraries all load, or one plugin
    library file, which loads alone; with ``--fast`` the one path must be a
    library file. rocKE reads the kernel descriptors under plugin
    directories, so it rejects a file.
    """
    paths = config.plugin_paths or []
    if RuntimeName.HIPDNN in config.runtimes:
        unusable = [str(p) for p in paths if not (p.is_file() or p.is_dir())]
        if unusable:
            raise RuntimeStartupError(
                "hipDNN plugin path is not a plugin directory or library file: "
                f"{', '.join(unusable)} (check --plugin-path)",
                exit_code=2,
            )
        if config.fast and not config.plugin_path.is_file():
            raise RuntimeStartupError(
                f"--fast: --plugin-path must name one plugin library file "
                f"(for example .../hipdnn_plugins/engines/libmiopen_plugin.so); "
                f"got {config.plugin_path}",
                exit_code=2,
            )
    if RuntimeName.ROCKE in config.runtimes:
        files = [str(p) for p in paths if p.is_file()]
        if files:
            raise RuntimeStartupError(
                "--runtime rocke reads the kernel descriptors under plugin "
                f"directories; --plugin-path names a file: {', '.join(files)}",
                exit_code=2,
            )


def _check_engines_loaded(
    hipdnn: Any,
    handles: List[Any],
    engine_ids: List[int],
    plugin_path: Optional[Path] = None,
    option: str = "--engine",
) -> None:
    unknown = _missing_engines(handles, engine_ids)
    if unknown:
        raise RuntimeStartupError(
            f"{option}: not provided by any "
            + (f"plugin loaded from {plugin_path}" if plugin_path else "loaded plugin")
            + ": "
            + ", ".join(_engine_label(hipdnn, e) for e in unknown),
            exit_code=2,
        )


def _missing_engines(handles: List[Any], engine_ids: List[int]) -> List[int]:
    unknown = []
    for engine_id in dict.fromkeys(engine_ids):
        for handle in handles:
            get_info = getattr(handle, "get_engine_info", None)
            if get_info is None:
                break
            try:
                get_info(engine_id)
                break
            except Exception:
                continue
        else:
            unknown.append(engine_id)
    return unknown


def _engine_label(hipdnn: Any, engine_id: int) -> str:
    """``NAME/0xHEX`` when the ID has a registered or typed name, else ``0xHEX``."""
    try:
        name = hipdnn.engine_id_to_name(engine_id)
    except Exception:
        name = ""
    name = name or TYPED_ENGINE_NAMES.get(engine_id, "")
    hex_id = engine_id_hex(engine_id)
    return f"{name}/{hex_id}" if name else hex_id

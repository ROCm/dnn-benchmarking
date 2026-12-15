# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Main entry point for dnn-benchmark CLI."""

import os
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Sequence

from ..common.exceptions import GraphLoadError
from ..common.work_dir import (
    COMPILE_CACHE_SUBDIRS,
    FRESH_STATE_PREFIX,
    SelectionRuntime,
    SelectionState,
    benchmarks_kernels,
    graph_store_cache,
    kept_state,
    seed_files,
    seed_selection_state,
    work_dir,
)
from ..config.benchmark_config import RuntimeName, parse_runtimes
from .config_file import apply_config_file
from .parser import create_parser


def _configure_cache_env(
    work: Path,
    *,
    tuned: bool,
    fresh: bool,
    replace_compile_caches: bool,
    runtime: SelectionRuntime = "hipdnn",
) -> List[tempfile.TemporaryDirectory[str]]:
    """Point the caches and the selection state into the work directory.

    The one owner of ``HIPDNN_CACHE_DIR`` and ``MIOPEN_USER_DB_PATH``
    (``common.work_dir``):

    - Compile caches go to ``<work>/cache``. They fill unset variables, and
      replace inherited values when ``replace_compile_caches``.
    - With ``fresh``, the selection state is a new, empty directory in the
      system temporary directory, removed when the command ends. Otherwise
      it is kept across commands, separately by runtime and Find policy.
      The state replaces inherited values.

    MIOpen reads ``MIOPEN_USER_DB_PATH`` once per process. When hipDNN runs,
    the suite process owns the hipDNN state and PyTorch gets its own worker.
    Keep the returned objects alive for the run, past the hipDNN handle;
    their finalizers remove the fresh state.

    Raises:
        ValueError: A directory cannot be created.
    """
    lifetimes: List[tempfile.TemporaryDirectory[str]] = []
    try:
        for var, subdir in COMPILE_CACHE_SUBDIRS.items():
            if replace_compile_caches or var not in os.environ:
                path = work / "cache" / subdir
                path.mkdir(parents=True, exist_ok=True)
                os.environ[var] = str(path)
        if fresh:
            run_dir = tempfile.TemporaryDirectory(prefix=FRESH_STATE_PREFIX)
            lifetimes.append(run_dir)
            state = SelectionState.under(Path(run_dir.name)).create()
        else:
            state = kept_state(work, runtime, tuned=tuned)
            state.create()
    except OSError as e:
        raise ValueError(f"benchmark work dir {work}: {e}") from e
    os.environ.update(state.env())
    return lifetimes


def _check_inherited_selection_state() -> None:
    """A child runs on the selection state its parent chose, unchanged.

    Profilers reuse the timed row's selection state so they do not record
    search kernels. The parent keeps that state alive for the child.

    Raises:
        ValueError: The parent did not set a variable of the state.
    """
    missing = [
        name
        for name in ("HIPDNN_CACHE_DIR", "MIOPEN_USER_DB_PATH")
        if not os.environ.get(name)
    ]
    if missing:
        raise ValueError(f"child process needs the parent's {', '.join(missing)}")


def _configure_work_dir(
    args, tuned_child: bool
) -> List[tempfile.TemporaryDirectory[str]]:
    """Set command state before GPU startup, or preserve it in a tuned child."""
    work_arg = str(args.benchmark_work_dir) if args.benchmark_work_dir else None
    work = work_dir(work_arg)
    args.benchmark_work_dir = work
    if tuned_child:
        _check_inherited_selection_state()
        return []
    runtimes = parse_runtimes(args.runtime)
    hipdnn = RuntimeName.HIPDNN in runtimes
    uses_pytorch = RuntimeName.PYTORCH in runtimes or args.validate == "pytorch"
    if getattr(args, "oracle", False) and hipdnn and benchmarks_kernels(False):
        raise ValueError(
            "--oracle requires untuned hipDNN baselines; unset HIPDNN_FORCE_BENCHMARKING"
        )
    tuned = benchmarks_kernels(bool(args.autotune)) and (hipdnn or not uses_pytorch)
    runtime = "pytorch" if uses_pytorch and not hipdnn else "hipdnn"
    source = getattr(args, "seed_selection_state", None)
    args.selection_seed_sha256 = None
    if source:
        source = Path(source).expanduser()
        seed_files(source)
        source_resolved = source.resolve()
        paths = [work / "cache" / subdir for subdir in COMPILE_CACHE_SUBDIRS.values()]
        if args.fresh_state:
            temp_root = Path(tempfile.gettempdir()).resolve()
            if source_resolved == temp_root or source_resolved in temp_root.parents:
                raise ValueError(
                    "seed selection state contains the temporary directory"
                )
        else:
            state = kept_state(work, runtime, tuned=tuned)
            paths.extend((state.hipdnn_cache, state.miopen_user_db))
        for path in paths:
            resolved = path.resolve()
            if (
                source_resolved == resolved
                or source_resolved in resolved.parents
                or resolved in source_resolved.parents
            ):
                raise ValueError(
                    "seed selection state overlaps the run's selection or cache directories"
                )
    lifetimes = _configure_cache_env(
        work,
        tuned=tuned,
        fresh=bool(args.fresh_state),
        replace_compile_caches=work_arg is not None,
        runtime=runtime,
    )
    if source:
        args.selection_seed_sha256 = seed_selection_state(
            source, Path(os.environ["MIOPEN_USER_DB_PATH"])
        )
    return lifetimes


def _sync_stores(urls: List[str], cache_root: Path, reporter) -> List[str]:
    """Copy each graph store URL into the cache; return the cached files.

    Raises:
        GraphLoadError: A listing or a download fails.
    """
    from ..graph import store

    files: List[str] = []
    for url in urls:
        synced = store.sync(url, cache_root)
        tombstone_note = (
            f", {len(synced.tombstoned)} tombstoned" if synced.tombstoned else ""
        )
        reporter.info(
            f"Graph store {url}: {len(synced.paths)} object(s), "
            f"{synced.downloaded} downloaded, {synced.removed} removed"
            f"{tombstone_note} (cache {store.store_cache_dir(cache_root, url)})"
        )
        if synced.rejected:
            reporter.warning(
                f"Graph store {url}: skipped {len(synced.rejected)} object(s) "
                f"whose content does not hash to their key, first {synced.rejected[0]}"
            )
        if synced.ignored:
            reporter.warning(
                f"Graph store {url}: ignored {len(synced.ignored)} name(s) that "
                f"are not object keys, first {synced.ignored[0]}"
            )
        for warning in synced.tag_warnings:
            reporter.warning(f"Graph store {url}: {warning}")
        files.extend(str(p) for p in synced.paths)
    return files


def _resolve_graphs(args, reporter) -> tuple[list, Optional[List[str]], Optional[str]]:
    """Resolve --graph args, then keep the graphs that match --tag.

    Returns (tmpdirs, files or None, tarball_source). Store URLs
    (``s3://BUCKET/PREFIX/``) are copied into ``<work>/graph-store`` first.
    """
    from ..graph import store
    from ..graph.resolver import is_tarball, resolve_graph_files_multi

    graphs = " ".join(args.graph)
    urls = [g for g in args.graph if store.is_store_url(g)]
    local_args = [g for g in args.graph if not store.is_store_url(g)]
    if len(args.graph) == 1 and is_tarball(args.graph[0]):
        reporter.info(f"Extracting {graphs} ...")
    try:
        store_files = _sync_stores(
            urls, graph_store_cache(Path(args.benchmark_work_dir)), reporter
        )
        tmpdirs, files, tarball_source = (
            resolve_graph_files_multi(local_args) if local_args else ([], [], None)
        )
    except GraphLoadError as e:
        reporter.error(str(e))
        return [], None, None
    if tmpdirs:
        reporter.info(f"Extracted {len(files)} graph file(s) from {graphs}")
    if files:
        files = [f for f in files if not store.is_tombstone_file(f)]
    files = list(dict.fromkeys([*files, *store_files]))
    if not files:
        reporter.error(f"No graph files found in: {graphs}")
        return tmpdirs, None, None
    if args.tag:
        found = len(files)
        files = store.select_by_tags(files, store.tag_query(args.tag))
        terms = " ".join(f"--tag {t}" for t in args.tag)
        if not files:
            reporter.error(f"No graph in {graphs} matches {terms}")
            return tmpdirs, None, None
        reporter.info(f"{len(files)} of {found} graph file(s) match {terms}")
    return tmpdirs, files, tarball_source


def main(argv: Optional[Sequence[str]] = None, *, tuned_child: bool = False) -> int:
    """CLI entry point.

    Args:
        argv: Command line without the program name (default ``sys.argv``).
        tuned_child: Set by ``cli.pytorch_tuned_child``: the run is the tuned
            run of an ``--oracle`` row and uses the tuned selection state.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["compare"]:
        from ..reporting.compare import main as compare_main

        return compare_main(argv[1:])

    parser = create_parser(suppress_defaults=True)
    args = parser.parse_args(argv)
    try:
        apply_config_file(args)
    except ValueError as e:
        parser.error(str(e))
    # After parsing (--autotune, --fresh-state and --benchmark-work-dir can
    # come from the config file), before any GPU runtime initialises.
    try:
        if args.internal_profiling_run:
            _check_inherited_selection_state()
        else:
            _cache_lifetimes = _configure_work_dir(  # noqa: F841 - keeps dirs alive
                args, tuned_child
            )
    except ValueError as e:
        parser.error(str(e))

    # Runtime startup (in the suite runner) is the authoritative GPU check;
    # optional telemetry tools such as amd-smi are not gated here.
    if args.internal_profiling_run:
        from .internal_profiling import run_internal_profiling

        return run_internal_profiling(args)
    if not args.graph:
        parser.error("--graph is required unless --config provides graphs")
    # Report option errors as usage errors (exit 2) before a missing graph
    # can give exit 1. run_suite_cli builds the config again from args.
    from ..config.benchmark_config import SuiteConfig
    from ..graph.store import is_store_url, split_store_url

    try:
        SuiteConfig.from_namespace(args)
        for url in filter(is_store_url, args.graph):
            split_store_url(url)
    except ValueError as e:
        parser.error(str(e))

    from ..reporting.reporter import Reporter

    reporter = Reporter(quiet=args.quiet, verbose=args.verbose)
    tmpdirs, resolved_files, tarball_source = _resolve_graphs(args, reporter)
    try:
        if resolved_files is None:
            return 1
        from .suite_runner_cli import run_suite_cli

        return run_suite_cli(
            args,
            graph_paths=[Path(p) for p in resolved_files],
            reporter=reporter,
            tarball_source=tarball_source,
            argv=[sys.argv[0], *argv],
            tuned_child=tuned_child,
        )
    finally:
        for td in tmpdirs:
            td.cleanup()

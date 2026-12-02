# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""The benchmark work directory: the caches and the kernel-selection state.

Layout of ``--benchmark-work-dir`` (default :func:`work_dir`)::

    <work>/
      cache/                 compile caches, kept: they only save time
        xdg/  miopen-kernels/  comgr/
      ootb/                  selection state of OOTB runs, kept across commands
        {hipdnn,pytorch}/    hipdnn-cache/ and miopen-user-db/
      tuned/                 selection state of tuned runs, kept across commands
        {hipdnn,pytorch}/    hipdnn-cache/ and miopen-user-db/
      graph-store/           local copy of each graph store prefix (-g s3://...),
        <bucket>/<prefix>/   kept: a sync downloads only new or changed objects

Each untuned ``MIOPEN_ENGINE`` row starts a child with empty selection
state, including with ``--fast``. Deterministic MIOpen and tuned hipDNN
use a child when PyTorch also runs, so they do not read PyTorch's Find
records. Compile caches remain shared.
With ``--fresh-state``, the command uses temporary state instead of the kept
state (:data:`FRESH_STATE_PREFIX`). ``cli.main`` sets the variables.
"""

import getpass
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Literal, Optional

from .engine_ids import MIOPEN_DETERMINISTIC_ENGINE_ID, MIOPEN_ENGINE_ID

SelectionRuntime = Literal["hipdnn", "pytorch"]
MIOPEN_FIND_ENV = ("MIOPEN_FIND_MODE", "MIOPEN_FIND_ENFORCE")

#: Compile caches under ``<work>/cache``: variable -> subdirectory.
COMPILE_CACHE_SUBDIRS: Dict[str, str] = {
    "XDG_CACHE_HOME": "xdg",
    "MIOPEN_CUSTOM_CACHE_DIR": "miopen-kernels",
    "AMD_COMGR_CACHE_DIR": "comgr",
}

#: Prefix of the ``--fresh-state`` directory in the system temporary directory.
FRESH_STATE_PREFIX = "dnn-bench-state-"

#: Prefix of each isolated MIOPEN_ENGINE row's temporary directory.
OOTB_ROW_STATE_PREFIX = "dnn-bench-miopen-ootb-"

# hipDNN's documented truthy values. Notably, "0" leaves a switch off.
_TRUTHY_ENV = {"1", "true", "on", "yes", "enable", "enabled"}


def env_switch_on(name: str) -> bool:
    """Whether the environment sets the hipDNN switch ``name`` to a true value."""
    return os.environ.get(name, "").strip().lower() in _TRUTHY_ENV


def benchmarks_kernels(autotune: bool) -> bool:
    """Whether the process benchmarks kernels: ``--autotune``, or
    ``HIPDNN_FORCE_BENCHMARKING`` set to a true value in the environment.

    Such a run stores the winners of its search, so it must use the tuned
    state: in the OOTB state, the winners would reach later heuristic runs.
    """
    return autotune or env_switch_on("HIPDNN_FORCE_BENCHMARKING")


@dataclass(frozen=True)
class SelectionState:
    """Where hipDNN and MIOpen keep what decides a kernel selection."""

    hipdnn_cache: Path
    miopen_user_db: Path

    @classmethod
    def under(cls, root: Path) -> "SelectionState":
        return cls(root / "hipdnn-cache", root / "miopen-user-db")

    def create(self) -> "SelectionState":
        """Create both directories; return self."""
        self.hipdnn_cache.mkdir(parents=True, exist_ok=True)
        self.miopen_user_db.mkdir(parents=True, exist_ok=True)
        return self

    def env(self) -> Dict[str, str]:
        """The variables that point hipDNN and MIOpen at this state."""
        return {
            "HIPDNN_CACHE_DIR": str(self.hipdnn_cache),
            "MIOPEN_USER_DB_PATH": str(self.miopen_user_db),
        }


def isolates_miopen_row(engine_id: int, *, autotune: bool) -> bool:
    """Only the untuned default MIOpen engine needs empty state every row."""
    return engine_id == MIOPEN_ENGINE_ID and not benchmarks_kernels(autotune)


def needs_miopen_child(engine_id: int, *, autotune: bool, uses_pytorch: bool) -> bool:
    """Keep MIOpen writes out of the PyTorch process, even on old ROCm builds."""
    return isolates_miopen_row(engine_id, autotune=autotune) or (
        uses_pytorch and engine_id in (MIOPEN_ENGINE_ID, MIOPEN_DETERMINISTIC_ENGINE_ID)
    )


def work_dir(benchmark_work_dir: Optional[str]) -> Path:
    """The absolute work directory, ``~`` expanded.

    In order: ``--benchmark-work-dir``, ``$DNN_BENCH_WORKSPACE/work``,
    ``$XDG_CACHE_HOME/dnn-benchmark/work``, else a per-user directory in the
    system temporary directory. The home directory is not a default: it can
    be on a network file system, which is slow for the SQLite and comgr
    caches. ``cli.main`` resolves the path once, before it points
    ``XDG_CACHE_HOME`` into the work directory.
    """
    if benchmark_work_dir:
        return Path(benchmark_work_dir).expanduser().resolve()
    workspace = os.environ.get("DNN_BENCH_WORKSPACE")
    if workspace:
        return (Path(workspace).expanduser() / "work").resolve()
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache:
        return (Path(xdg_cache).expanduser() / "dnn-benchmark" / "work").resolve()
    user_dir = f"dnn-benchmark-{_user()}"
    return (Path(tempfile.gettempdir()) / user_dir / "work").resolve()


def _user() -> str:
    """The user name, else the numeric uid: a container started with
    ``--user <uid>`` can have no passwd entry and no ``USER``/``LOGNAME``."""
    try:
        return getpass.getuser()
    except (KeyError, OSError, ImportError):
        if hasattr(os, "getuid"):
            return str(os.getuid())
        raise


def kept_state(work: Path, runtime: SelectionRuntime, *, tuned: bool) -> SelectionState:
    """Keep separate records for each runtime and Find policy."""
    root = work / ("tuned" if tuned else "ootb") / runtime
    policy = [os.environ.get(name) for name in MIOPEN_FIND_ENV]
    if any(value is not None for value in policy):
        digest = hashlib.sha256(json.dumps(policy).encode()).hexdigest()
        root /= f"find-{digest}"
    return SelectionState.under(root)


def graph_store_cache(work: Path) -> Path:
    """The root of the local graph store copies, kept across commands.

    ``--fresh-state`` does not change it: the copies hold graphs, not state.
    """
    return work / "graph-store"

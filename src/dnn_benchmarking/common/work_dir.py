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

Each runtime keeps its own selection state. With ``--fresh-state``, each
process uses temporary state instead of kept state (:data:`FRESH_STATE_PREFIX`).
Compile caches remain shared.
"""

import getpass
import hashlib
import json
import os
import tempfile
import shutil
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Literal, Optional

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
        root /= f"find-{digest[:16]}"
    return SelectionState.under(root)


def graph_store_cache(work: Path) -> Path:
    """The root of the local graph store copies, kept across commands.

    ``--fresh-state`` does not change it: the copies hold graphs, not state.
    """
    return work / "graph-store"


def seed_files(source: Path) -> list[Path]:
    """Validate a seed directory and return its matching files in name order."""
    try:
        if source.is_symlink() or not source.is_dir():
            raise ValueError("must be a directory, not a symlink")
        mode = source.stat().st_mode
        if not mode & 0o444 or not mode & 0o111:
            raise ValueError("directory is not readable")
        files = sorted(
            (
                p
                for p in source.iterdir()
                if p.name.endswith((".ufdb.txt", ".udb.txt", ".udb"))
            ),
            key=lambda p: os.fsencode(p.name),
        )
        if not files:
            raise ValueError("directory contains no MIOpen user database files")
        for path in files:
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"{path.name} is not a regular file")
            if not info.st_mode & 0o444:
                raise ValueError(f"{path.name} is not readable")
        return files
    except (OSError, ValueError) as e:
        raise ValueError(f"seed selection state {source}: {e}") from e


def seed_selection_state(source: Path, destination: Path) -> str:
    """Replace a user database with writable copies and return their digest."""
    files = seed_files(source)
    try:
        with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
            staged = Path(temporary) / "miopen-user-db"
            staged.mkdir()
            digest = hashlib.sha256()
            for path in files:
                flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                flags |= getattr(os, "O_NONBLOCK", 0)
                fd = os.open(path, flags)
                with os.fdopen(fd, "rb") as original:
                    info = os.fstat(original.fileno())
                    if not stat.S_ISREG(info.st_mode):
                        raise ValueError(f"{path.name} is not a regular file")
                    copy = staged / path.name
                    with copy.open("wb") as target:
                        shutil.copyfileobj(original, target)
                    copy.chmod(0o600)
                name = os.fsencode(path.name)
                digest.update(len(name).to_bytes(8, "big"))
                digest.update(name)
                digest.update(copy.stat().st_size.to_bytes(8, "big"))
                with copy.open("rb") as copied:
                    for block in iter(lambda: copied.read(1024 * 1024), b""):
                        digest.update(block)
            if destination.is_symlink():
                raise ValueError("destination is a symlink")
            shutil.rmtree(destination)
            staged.replace(destination)
            return digest.hexdigest()
    except (OSError, ValueError) as e:
        raise ValueError(f"seed selection state {source}: {e}") from e

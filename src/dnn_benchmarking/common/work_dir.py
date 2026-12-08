# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""The benchmark work directory: the caches and the kernel-selection state.

Layout of ``--benchmark-work-dir`` (default :func:`work_dir`)::

    <work>/
      cache/                           compile caches, kept: they only save time
        xdg/  miopen-kernels/  comgr/
      ootb/                            selection state of OOTB runs, kept across commands
        hipdnn[/<mode_tag>]/           HIPDNN_CACHE_DIR + MIOPEN_USER_DB_PATH for hipDNN
          hipdnn-cache/
          miopen-user-db/
        pytorch[/<mode_tag>]/          isolated MIOpen user DB for PyTorch
          hipdnn-cache/
          miopen-user-db/
      tuned/                           selection state of tuned runs, kept across commands
        hipdnn[/<mode_tag>]/           --autotune / --oracle hipDNN tuned state
          hipdnn-cache/
          miopen-user-db/
        pytorch[/<mode_tag>]/          --oracle PyTorch tuned state
          hipdnn-cache/
          miopen-user-db/
      graph-store/                     local copy of each graph store prefix (-g s3://...),
        <bucket>/<prefix>/             kept: a sync downloads only new or changed objects

OOTB state serves every run that does not tune, ``--fast`` included, and the
OOTB plans of ``--oracle``. Only such runs write it, so a stored find result
is the one the heuristic path selects. Tuned state serves ``--autotune`` runs,
runs with a true ``HIPDNN_FORCE_BENCHMARKING`` in the environment
(:func:`benchmarks_kernels`), and the tuned runs of ``--oracle`` (child
processes, ``execution.oracle``).

States are split by runtime (``hipdnn`` vs ``pytorch``) so MIOpen find records
written by PyTorch never override hipDNN's heuristic or tuned selection (and
vice versa). When ``MIOPEN_FIND_MODE`` or ``MIOPEN_FIND_ENFORCE`` is set in the
environment, a deterministic mode tag isolates that find/enforce mode under a
separate subdirectory because MIOpen's user FindDb key does not include the
find mode.

With ``--fresh-state``, the process instead gets a new, empty state in the
system temporary directory (:data:`FRESH_STATE_PREFIX`), removed when the
command ends. ``cli.main`` sets the variables.
"""

import getpass
import hashlib
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

#: Compile caches under ``<work>/cache``: variable -> subdirectory.
COMPILE_CACHE_SUBDIRS: Dict[str, str] = {
    "XDG_CACHE_HOME": "xdg",
    "MIOPEN_CUSTOM_CACHE_DIR": "miopen-kernels",
    "AMD_COMGR_CACHE_DIR": "comgr",
}

#: Prefix of the ``--fresh-state`` directory in the system temporary directory.
FRESH_STATE_PREFIX = "dnn-bench-state-"

#: MIOpen environment variables that alter find/search behaviour without
#: changing MIOpen's user FindDb key.
MIOPEN_MODE_ENV: tuple[str, ...] = ("MIOPEN_FIND_MODE", "MIOPEN_FIND_ENFORCE")

#: Default runtime namespace for selection state directories.
DEFAULT_STATE_RUNTIME = "hipdnn"

# hipDNN's documented truthy values. Notably, "0" leaves a switch off.
_TRUTHY_ENV = {"1", "true", "on", "yes", "enable", "enabled"}
_SAFE_TAG_RE = re.compile(r"[^a-z0-9._-]+")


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


def _sanitize_tag(value: str) -> str:
    """Turn an env value into a deterministic, filesystem-safe path token."""
    lowered = value.strip().lower()
    cleaned = _SAFE_TAG_RE.sub("-", lowered).strip("-.")
    if cleaned == lowered and cleaned and len(cleaned) <= 48:
        return cleaned
    digest = hashlib.sha256(lowered.encode("utf-8")).hexdigest()[:8]
    prefix = cleaned[:24] if cleaned else "val"
    return f"{prefix}-{digest}"


def miopen_mode_overrides(
    env: Optional[Mapping[str, str]] = None,
) -> Dict[str, str]:
    """Return non-empty ``MIOPEN_FIND_MODE`` / ``MIOPEN_FIND_ENFORCE`` values."""
    source = os.environ if env is None else env
    overrides: Dict[str, str] = {}
    for name in MIOPEN_MODE_ENV:
        raw = source.get(name)
        if raw is not None and raw.strip():
            overrides[name] = raw.strip()
    return overrides


def miopen_selection_mode_tag(
    env: Optional[Mapping[str, str]] = None,
) -> Optional[str]:
    """Deterministic subdirectory tag for non-default MIOpen find/enforce vars.

    Returns ``None`` when neither ``MIOPEN_FIND_MODE`` nor
    ``MIOPEN_FIND_ENFORCE`` is set, keeping the default state path clean.
    """
    overrides = miopen_mode_overrides(env)
    if not overrides:
        return None
    parts = []
    if "MIOPEN_FIND_MODE" in overrides:
        parts.append(f"find-{_sanitize_tag(overrides['MIOPEN_FIND_MODE'])}")
    if "MIOPEN_FIND_ENFORCE" in overrides:
        parts.append(f"enforce-{_sanitize_tag(overrides['MIOPEN_FIND_ENFORCE'])}")
    return "__".join(parts)


def state_runtime_for(runtimes: Sequence[object]) -> str:
    """Selection-state runtime namespace for a parent process.

    Returns ``"pytorch"`` when PyTorch is selected without hipDNN; otherwise
    ``"hipdnn"`` (when hipDNN and PyTorch are co-scheduled, PyTorch runs in an
    isolated worker on the ``"pytorch"`` state).
    """
    names = {getattr(r, "value", str(r)).lower() for r in runtimes}
    if "pytorch" in names and "hipdnn" not in names:
        return "pytorch"
    return DEFAULT_STATE_RUNTIME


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


def _state_root(
    work: Path,
    kind: str,
    *,
    runtime: str = DEFAULT_STATE_RUNTIME,
    mode_tag: Optional[str] = None,
) -> Path:
    root = work / kind / runtime
    return root / mode_tag if mode_tag else root


def ootb_state(
    work: Path,
    *,
    runtime: str = DEFAULT_STATE_RUNTIME,
    mode_tag: Optional[str] = None,
) -> SelectionState:
    """The OOTB selection state for ``runtime`` (and optional MIOpen mode tag)."""
    return SelectionState.under(
        _state_root(work, "ootb", runtime=runtime, mode_tag=mode_tag)
    )


def tuned_state(
    work: Path,
    *,
    runtime: str = DEFAULT_STATE_RUNTIME,
    mode_tag: Optional[str] = None,
) -> SelectionState:
    """The tuned selection state for ``runtime`` (and optional MIOpen mode tag)."""
    return SelectionState.under(
        _state_root(work, "tuned", runtime=runtime, mode_tag=mode_tag)
    )


def graph_store_cache(work: Path) -> Path:
    """The root of the local graph store copies, kept across commands.

    ``--fresh-state`` does not change it: the copies hold graphs, not state.
    """
    return work / "graph-store"

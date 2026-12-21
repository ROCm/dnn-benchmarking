# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Reserve the worker reply stream before loading a runtime."""

import importlib
import os
import signal
import sys


def _bind_to_parent() -> None:
    parent_pid = os.environ.pop("DNN_BENCH_WORKER_PARENT_PID", None)
    if sys.platform != "linux" or parent_pid is None:
        return
    import ctypes

    prctl = ctypes.CDLL(None, use_errno=True).prctl
    PR_SET_PDEATHSIG = 1
    if prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0) != 0:
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))
    if os.getppid() != int(parent_pid):
        raise SystemExit(1)


def main() -> None:
    _bind_to_parent()
    sys.stdout.flush()
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as reply:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        module = importlib.import_module(sys.argv[1])
        entrypoint = sys.argv[2] if len(sys.argv) > 2 else "main"
        getattr(module, entrypoint)(reply)


if __name__ == "__main__":
    main()

# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import gc
import json
import re
import sys
from pathlib import Path

from .timing import release_flush_buffers
from .worker_process import serve


_GPU_FAILURE = re.compile(
    r"out[ _-]?of[ _-]?memory|(?:cudnn|cublas)_status_alloc_failed|"
    r"illegal[ _-]?address|illegal memory access|misaligned[ _-]?address|"
    r"(?:cuda|hip)(?:[ _-]error)?[^\n]*\b(?:700|716)\b",
    re.IGNORECASE,
)


def is_gpu_failure(message: str) -> bool:
    return _GPU_FAILURE.search(message) is not None


def dispatch_failure(warning: str | None) -> str | None:
    if not warning:
        return None
    _, _, message = warning.partition(": ")
    return message if is_gpu_failure(message) else None


def release_tuned_memory() -> bool:
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_initialized():
        return False
    torch.cuda.synchronize()
    release_flush_buffers()
    gc.collect()
    clear_workspaces = getattr(
        getattr(torch, "_C", None), "_cuda_clearCublasWorkspaces", None
    )
    if clear_workspaces is not None:
        clear_workspaces()
    torch.cuda.empty_cache()
    return torch.cuda.memory_reserved() != 0


def serve_cli(run, reply) -> None:
    def dispatch(job):
        argv = json.loads(Path(job["argv_file"]).read_text(encoding="utf-8"))
        return run(argv)

    serve(dispatch, reply)

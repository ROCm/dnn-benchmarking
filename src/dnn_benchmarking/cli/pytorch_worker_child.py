# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Execute PyTorch requests in a process with a fixed selection state."""

import io
import os
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

from ..config.benchmark_config import (
    MetricsConfig,
    SuiteConfig,
    TimingPolicy,
    ValidationConfig,
)
from ..execution import suite_runner as runner
from ..execution.buffer_manager import generate_input_data
from ..execution.timing import is_cuda_torch, release_flush_buffers
from ..execution.worker_process import serve
from ..graph.loader import GraphLoader
from ..metrics.gpu_smi import is_amdsmi_available
from ..reporting.reporter import Reporter
from .runtimes import _check_reference_provider, _check_torch_gpu


_TUNED = os.environ.get("DNN_BENCH_TUNED_WORKER") == "1"


def _enable_tuning() -> None:
    from ..common.pytorch_tuning import apply_pytorch_environment

    apply_pytorch_environment(tuned=True)
    import torch

    torch.backends.cudnn.benchmark = True


def _dispatch(job: dict[str, Any]) -> dict[str, Any]:
    op = job["op"]
    if _TUNED and op != "engine":
        raise ValueError("tuned PyTorch worker accepts engine jobs only")
    is_amdsmi_available()
    if op == "check":
        if job["gpu"]:
            _check_torch_gpu("pytorch")
        if job["reference"]:
            _check_reference_provider(
                SuiteConfig(validation=ValidationConfig(provider="pytorch"))
            )
        return {"cuda": is_cuda_torch()}

    policy = TimingPolicy(**job["timing_policy"])
    if job["rotate_count"] is not None:
        policy = replace(policy, rotate_buffers=job["rotate_count"])
    config = SuiteConfig(
        cache_mode=policy.cache_mode,
        rotate_buffers=policy.rotate_buffers,
        seed=job["seed"],
        input_recipe=job["input_recipe"],
        metrics=MetricsConfig(basic=job["basic"]),
        validation=ValidationConfig(**job["validation"]),
        pytorch_sdpa_backend=job["sdpa_backend"],
        pytorch_rocm_fa_library=job["fa_library"],
        pytorch_dispatch=job["dispatch"],
    )
    config.timing_policy = policy
    graph_path, root = Path(job["graph"]), Path(job["root"])
    loader = GraphLoader()
    graph = loader.load_json(graph_path)
    infos = loader.extract_tensor_info(graph)
    if op == "inputs":
        inputs = generate_input_data(
            infos, config.seed, graph, recipe=config.input_recipe
        )
        np.savez(job["inputs_path"], **{str(uid): data for uid, data in inputs.items()})
        return {"inputs": True}
    if job["inputs_path"] is None:
        inputs = None
    else:
        with np.load(job["inputs_path"], allow_pickle=False) as arrays:
            inputs = {int(uid): arrays[uid] for uid in arrays}
    if _TUNED:
        _enable_tuning()
    ctx = runner._graph_context(
        graph_path,
        graph,
        infos,
        config,
        Reporter(output=io.StringIO(), quiet=True),
        input_data=inputs,
    )
    expected = job["expected_fingerprint"]
    if expected is not None and ctx.input_fingerprint != expected:
        raise RuntimeError("PyTorch worker input fingerprint mismatch")
    if op == "engine":
        from ..execution import pytorch_ops

        unsupported = sorted(pytorch_ops.get_unsupported_operations(graph))
        if unsupported:
            make = runner._error_or_skip(config.pytorch_sdpa_backend.value != "default")
            return {
                "row": asdict(
                    make(
                        "pytorch",
                        None,
                        f"Graph contains unsupported operations: {unsupported}",
                        engine_name="pytorch",
                    )
                )
            }
        row, _ = runner._run_pytorch_row(ctx, "engine")
        return {"row": asdict(row)}
    if op == "reference":
        row = runner._prepare_references(ctx)
        return {
            "row": asdict(row) if row is not None else None,
            "references": _save_outputs(ctx.reference_outputs, root),
            "reference_error": ctx.reference_error,
            "validation_skip_reason": ctx.validation_skip_reason,
        }
    if op == "philox":
        provider, error = runner._reference_provider(config, graph)
        if provider is None:
            return {"failure": asdict(runner.mismatch(config, error))}
        outputs, failure = runner._philox_reference(
            ctx, provider, np.load(root / "dump.npy")
        )
        return {
            "references": _save_outputs(outputs, root),
            "failure": asdict(failure) if failure is not None else None,
        }
    raise ValueError(f"unknown PyTorch worker operation: {op}")


def _save_outputs(outputs, root: Path) -> dict[int, str] | None:
    if outputs is None:
        return None
    for uid, ref in outputs.items():
        np.save(root / f"ref_{uid}.npy", ref.host_data())
    return {uid: ref.precision for uid, ref in outputs.items()}


def _request(job: dict[str, Any]) -> dict[str, Any]:
    try:
        return _dispatch(job)
    finally:
        release_flush_buffers()
        runner._release_torch_cache()


if __name__ == "__main__":
    serve(_request)

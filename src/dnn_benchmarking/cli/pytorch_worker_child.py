# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Execute PyTorch requests in a process with a fixed selection state."""

import io
import json
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from ..config.benchmark_config import (
    MetricsConfig,
    SuiteConfig,
    TimingPolicy,
    ValidationConfig,
)
from ..execution import suite_runner as runner
from ..execution.reference_transfer import save_host_references, stage_references
from ..execution.timing import is_cuda_torch, release_flush_buffers
from ..execution.worker_process import serve
from ..graph.loader import GraphLoader
from ..metrics.gpu_smi import is_amdsmi_available
from ..reporting.reporter import Reporter
from .runtimes import _check_reference_provider, _check_torch_gpu


def _dispatch(job: dict[str, Any], references: ExitStack, kept: dict) -> dict[str, Any]:
    op = job["op"]
    if op == "host_references":
        save_host_references(Path(job["root"]), kept)
        return {}
    if op in {"reference", "philox", "release_references"}:
        kept.clear()
        references.close()
        if op == "release_references":
            return {}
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
    config = SuiteConfig(
        cache_mode=policy.cache_mode,
        rotate_buffers=policy.rotate_buffers,
        seed=job["seed"],
        input_recipe=job["input_recipe"],
        metrics=MetricsConfig(basic=job["basic"]),
        validation=ValidationConfig(**job["validation"]),
        pytorch_sdpa_backend=job["sdpa_backend"],
        pytorch_rocm_fa_library=job["fa_library"],
    )
    config.timing_policy = policy
    graph_path, root = Path(job["graph"]), Path(job["root"])
    loader = GraphLoader()
    graph = loader.load_json(graph_path)
    infos = loader.extract_tensor_info(graph)
    path = job["input_spec_path"]
    payload = (
        json.loads(Path(path).read_text(encoding="utf-8")) if path is not None else None
    )
    ctx = runner._graph_context(
        graph_path,
        graph,
        infos,
        config,
        Reporter(output=io.StringIO(), quiet=True),
        input_payload=payload,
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
        outputs = ctx.reference_outputs
        return {
            "row": asdict(row) if row is not None else None,
            "references": (
                stage_references(
                    references,
                    root,
                    outputs,
                    host_uids={info.uid for info in ctx.tensor_infos if info.is_ragged},
                    kept=kept,
                )
                if outputs is not None
                else None
            ),
            "reference_error": ctx.reference_error,
            "reference_fault": ctx.reference_fault,
            "validation_skip_reason": ctx.validation_skip_reason,
        }
    if op == "philox":
        provider, error = runner._reference_provider(config, ctx.validation_graph)
        if provider is None:
            return {"failure": asdict(runner.mismatch(config, error))}
        dumps = {
            uid: np.load(root / f"dump_{uid}.npy", allow_pickle=False)
            for uid in job["dump_uids"]
        }
        outputs, failure = runner._philox_reference(ctx, provider, dumps)
        if outputs is not None:
            save_host_references(root, outputs)
        return {
            "references": (
                {uid: {"precision": ref.precision} for uid, ref in outputs.items()}
                if outputs is not None
                else None
            ),
            "failure": asdict(failure) if failure is not None else None,
        }
    raise ValueError(f"unknown PyTorch worker operation: {op}")


def _request(job: dict[str, Any], references: ExitStack, kept: dict) -> dict[str, Any]:
    try:
        return _dispatch(job, references, kept)
    except BaseException:
        if job["op"] in {"reference", "philox"}:
            kept.clear()
            references.close()
        raise
    finally:
        release_flush_buffers()
        runner._release_torch_cache()


def main(reply: TextIO) -> None:
    with ExitStack() as references:
        kept = {}
        try:
            serve(lambda job: _request(job, references, kept), reply)
        finally:
            kept.clear()

# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Entry point of the persistent isolated PyTorch worker process.

Spawned by :class:`dnn_benchmarking.execution.pytorch_worker.PyTorchWorker`
when hipDNN and PyTorch are co-scheduled in one command so PyTorch uses its own
``MIOPEN_USER_DB_PATH`` and GPU runtime without contaminating hipDNN.
"""

from __future__ import annotations

import argparse
import io
import os
import socket
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np

from ..common import torch_support
from ..common.pytorch_tuning import apply_pytorch_environment
from ..execution import suite_runner
from ..execution.pytorch_worker import (
    WORKER_TOKEN_ENV,
    _serialize_correctness,
    deserialize_config,
    recv_message,
    send_message,
    serialize_row,
)
from ..execution.timing import StallFallbackError, release_flush_buffers
from ..graph.loader import GraphLoader
from ..metrics.gpu_smi import is_amdsmi_available
from ..reporting.reporter import Reporter
from ..validation.reference_provider import ReferenceProviderRegistry


def _handle_hello(req: Dict[str, Any]) -> Dict[str, Any]:
    if req.get("need_gpu"):
        if not torch_support.module_available():
            return {
                "ok": False,
                "exit_code": 1,
                "error": (
                    "--runtime pytorch: PyTorch is not importable; install a ROCm "
                    "or CUDA build of torch"
                ),
            }
        if not torch_support.gpu_available():
            return {
                "ok": False,
                "exit_code": 1,
                "error": (
                    "--runtime pytorch: PyTorch sees no GPU "
                    "(torch.cuda.is_available() is False); install a ROCm or "
                    "CUDA build of torch"
                ),
            }
    if req.get("need_reference"):
        try:
            ref = ReferenceProviderRegistry.get_provider("pytorch")
        except ValueError as e:
            return {"ok": False, "exit_code": 1, "error": f"--validate pytorch: {e}"}
        if not ref.is_available():
            return {
                "ok": False,
                "exit_code": 1,
                "error": (
                    "--validate pytorch: reference runtime unavailable "
                    "(check that its dependencies are installed)"
                ),
            }
    return {"ok": True}


def _build_ctx(graph_path: Path, config: Any) -> suite_runner._GraphContext:
    loader = GraphLoader()
    graph_json = loader.load_json(graph_path)
    loader.validate(graph_json)
    tensor_infos = loader.extract_tensor_info(graph_json)
    reporter = Reporter(quiet=True, output=io.StringIO())
    ctx = suite_runner._graph_context(
        graph_path, graph_json, tensor_infos, config, reporter
    )
    return ctx


def _save_reference_outputs(
    outputs: Dict[int, Any], out_dir: Path
) -> Dict[str, Dict[str, str]]:
    saved: Dict[str, Dict[str, str]] = {}
    for uid, ref in outputs.items():
        path = out_dir / f"ref_{uid}.npy"
        np.save(path, ref.host_data())
        saved[str(uid)] = {"path": str(path), "precision": ref.precision}
    return saved


def _handle_engine_row(req: Dict[str, Any]) -> Dict[str, Any]:
    config = deserialize_config(req["config"])
    ctx = _build_ctx(Path(req["graph_path"]), config)
    expected = req.get("expected_fingerprint")
    if expected is not None and ctx.input_fingerprint != expected:
        raise RuntimeError(
            "PyTorch worker input fingerprint mismatch: "
            f"{ctx.input_fingerprint} != {expected}"
        )
    try:
        row, _ = suite_runner._run_pytorch_row(ctx, "engine")
        return {"ok": True, "row": serialize_row(row)}
    finally:
        release_flush_buffers()
        suite_runner._release_torch_cache()


def _handle_reference(req: Dict[str, Any]) -> Dict[str, Any]:
    config = deserialize_config(req["config"])
    ctx = _build_ctx(Path(req["graph_path"]), config)
    expected = req.get("expected_fingerprint")
    if expected is not None and ctx.input_fingerprint != expected:
        raise RuntimeError(
            "PyTorch worker input fingerprint mismatch: "
            f"{ctx.input_fingerprint} != {expected}"
        )
    out_dir = Path(req["out_dir"])
    try:
        row = suite_runner._prepare_references(ctx)
        ref_files = (
            _save_reference_outputs(ctx.reference_outputs, out_dir)
            if ctx.reference_outputs is not None
            else None
        )
        return {
            "ok": True,
            "row": serialize_row(row) if row is not None else None,
            "reference_files": ref_files,
            "reference_error": ctx.reference_error,
            "validation_skip_reason": ctx.validation_skip_reason,
        }
    finally:
        ctx.reference_outputs = None
        release_flush_buffers()
        suite_runner._release_torch_cache()


def _handle_philox_reference(req: Dict[str, Any]) -> Dict[str, Any]:
    config = deserialize_config(req["config"])
    ctx = _build_ctx(Path(req["graph_path"]), config)
    out_dir = Path(req["out_dir"])
    dump = np.load(req["dump_path"])
    provider, err = suite_runner._reference_provider(config, ctx.graph_json)
    if provider is None:
        from ..execution.correctness import mismatch

        failure = mismatch(config, err or "Reference outputs unavailable")
        return {
            "ok": True,
            "reference_files": None,
            "failure": _serialize_correctness(failure),
        }
    try:
        outputs, failure = suite_runner._philox_reference(ctx, provider, dump)
        ref_files = (
            _save_reference_outputs(outputs, out_dir) if outputs is not None else None
        )
        return {
            "ok": True,
            "reference_files": ref_files,
            "failure": _serialize_correctness(failure),
        }
    finally:
        release_flush_buffers()
        suite_runner._release_torch_cache()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pytorch-worker")
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args(argv)

    token = os.environ.pop(WORKER_TOKEN_ENV, None)
    if not token:
        print("pytorch-worker: missing auth token", file=sys.stderr)
        return 2

    # Match suite_runner_cli: probe amdsmi before importing torch so ROCm
    # torch's bundled libamd_smi does not shadow the system one.
    is_amdsmi_available()
    apply_pytorch_environment(tuned=False)

    sock = socket.create_connection(("127.0.0.1", args.port), timeout=30.0)
    sock.settimeout(None)
    reader = sock.makefile("rb")
    try:
        send_message(sock, {"token": token})
        while True:
            req = recv_message(reader)
            if req is None:
                break
            op = req.get("op")
            if op == "shutdown":
                break
            try:
                if op == "hello":
                    reply = _handle_hello(req)
                elif op == "engine_row":
                    reply = _handle_engine_row(req)
                elif op == "reference":
                    reply = _handle_reference(req)
                elif op == "philox_reference":
                    reply = _handle_philox_reference(req)
                else:
                    reply = {"ok": False, "error": f"unknown worker op: {op!r}"}
            except StallFallbackError as e:
                reply = {"ok": False, "kind": "stall_fallback", "message": str(e)}
            except Exception as e:
                reply = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            send_message(sock, reply)
    finally:
        reader.close()
        sock.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

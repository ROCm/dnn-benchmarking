# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Search cuDNN candidates in an isolated, timeout-bound process."""

import argparse
import json
from contextlib import ExitStack
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np

from ..config.benchmark_config import TimingPolicy
from ..execution.buffer_manager import buffer_set_bytes, load_input_spec
from ..execution.cudnn_executor import CudnnExecutor, require_cuda_frontend
from ..execution.oracle import FAILURE_FILE, RESULT_FILE, output_file
from ..execution.pytorch_dispatch import try_capture_dispatch
from ..execution.sdpa_dropout import find_rng_dump
from ..execution.timing import MixedModeFallbackError, StallFallbackError
from ..execution.tuned_cleanup import dispatch_failure, release_tuned_memory, serve_cli
from ..execution.tuned_validation import (
    IPC_FAILURE,
    ReferenceIpcUnavailable,
    load_validation,
)
from ..graph.loader import GraphLoader
from ..graph.varlen import resolve_varlen_layouts


def _run(args, *, persistent=False) -> bool:
    loader = GraphLoader()
    graph = loader.load_json(args.graph)
    loader.validate(graph)
    infos = loader.extract_tensor_info(graph)
    input_data = load_input_spec(
        infos, args.seed, graph, args.input_recipe, args.input_spec
    )
    infos = resolve_varlen_layouts(infos, graph, input_data.controls)
    frontend = require_cuda_frontend()
    with ExitStack() as stack:
        cleanup_failed = []
        validation = load_validation(stack, args.out_dir, cleanup_failed.append)
        with ExitStack() as handle_scope:
            handle = frontend.create_handle()
            handle_scope.callback(frontend.destroy_handle, handle)
            result = _measure(
                args, graph, infos, input_data, frontend, handle, validation, persistent
            )
    retire = bool(cleanup_failed) or (persistent and release_tuned_memory())
    (args.out_dir / RESULT_FILE).write_text(json.dumps(result))
    return retire


def _measure(args, graph, infos, input_data, frontend, handle, validation, persistent):
    from ..execution.pytorch_buffer_manager import PyTorchCudaBufferManager

    with ExitStack() as stack:
        executor = CudnnExecutor(graph, args.timing_policy, frontend, handle)
        bm = None
        ring = None
        rotated_bytes = (
            args.rotate_count * buffer_set_bytes(infos)
            if args.rotate_count > 1
            else None
        )

        def load_ring():
            nonlocal bm, ring
            buffers = [
                stack.enter_context(
                    PyTorchCudaBufferManager(infos, device=executor.device)
                )
                for _ in range(args.rotate_count)
            ]
            for buf in buffers:
                buf.allocate_all()
                buf.load_input_data(input_data)
                buf.zero_outputs()
            bm = buffers[0]
            ring = [buf.get_tensors() for buf in buffers]
            return ring

        validate = None
        if validation is not None:

            def validate():
                bm.zero_outputs()
                executor.execute_once()
                return validation.check(bm, infos).passed

        executor.tune(
            load_ring,
            rotated_bytes=rotated_bytes,
            validate=validate,
            decline_oom=not persistent,
        )
        m = executor.benchmark(tensors_ring=ring, rotated_bytes=rotated_bytes)
        if m.mode != executor.selection["search_timing_mode"]:
            raise MixedModeFallbackError(
                "cuDNN search and tuned measurement used different timing modes"
            )
        dispatch, warning = try_capture_dispatch(executor.capture_dispatch)
        if message := dispatch_failure(warning):
            raise RuntimeError(message)
        correctness = None
        if validation is not None or args.save_outputs:
            dump = find_rng_dump(graph)
            bm.zero_outputs(nan_uids={dump.uid} if dump is not None else ())
            executor.execute_once()
        if validation is not None:
            correctness = asdict(validation.check(bm, infos))
        elif args.save_outputs:
            for t in bm.get_output_tensors():
                np.save(output_file(args.out_dir, t.uid), bm.get_output_data(t.uid))
        return {
            "measurement": asdict(m),
            "build_ms": executor.build_time_ms,
            "workspace_bytes": executor.workspace_size,
            "selection": executor.selection,
            "tuning_available": executor.selection["candidates_timed"] > 1,
            "dispatch": dispatch,
            "dispatch_warning": warning,
            "correctness": correctness,
        }


def _request(argv, *, persistent):
    parser = argparse.ArgumentParser(prog="cudnn_tuned_child")
    parser.add_argument("--graph", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--input-recipe", required=True)
    parser.add_argument("--input-spec", type=Path)
    parser.add_argument(
        "--timing-policy", required=True, type=lambda s: TimingPolicy(**json.loads(s))
    )
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--rotate-count", required=True, type=int)
    parser.add_argument("--save-outputs", action="store_true")
    args = parser.parse_args(argv)
    try:
        retire = _run(args, persistent=persistent)
    except Exception as e:
        if isinstance(e, ReferenceIpcUnavailable):
            kind = IPC_FAILURE
        elif isinstance(e, MixedModeFallbackError):
            kind = "mixed"
        elif isinstance(e, StallFallbackError):
            kind = "stall"
        else:
            kind = "error"
        (args.out_dir / FAILURE_FILE).write_text(
            json.dumps({"kind": kind, "message": f"{type(e).__name__}: {e}"})
        )
        return {"returncode": 1}
    return {"returncode": 0, "retire": retire}


def serve_stdin(reply):
    serve_cli(partial(_request, persistent=True), reply)


def main(argv=None):
    return _request(argv, persistent=False)["returncode"]


if __name__ == "__main__":
    raise SystemExit(main())

# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Search cuDNN candidates in an isolated, timeout-bound process."""

import argparse
import json
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..config.benchmark_config import SuiteConfig, TimingPolicy, ValidationConfig
from ..execution.buffer_manager import buffer_set_bytes, load_input_spec
from ..execution.correctness import check_correctness
from ..execution.cudnn_executor import CudnnExecutor, require_cuda_frontend
from ..execution.oracle import FAILURE_FILE, RESULT_FILE, output_file, reference_file
from ..execution.pytorch_dispatch import try_capture_dispatch
from ..execution.sdpa_dropout import find_rng_dump
from ..execution.timing import MixedModeFallbackError, StallFallbackError
from ..graph.loader import GraphLoader
from ..graph.varlen import resolve_varlen_layouts
from ..validation import ReferenceOutput


def _run(args):
    from ..execution.pytorch_buffer_manager import PyTorchCudaBufferManager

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
        handle = frontend.create_handle()
        stack.callback(frontend.destroy_handle, handle)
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
        if args.reference:
            config = SuiteConfig(
                validation=ValidationConfig(**args.reference["validation"])
            )
            refs = {
                int(uid): ReferenceOutput(
                    np.load(reference_file(args.out_dir, int(uid)), mmap_mode="r"),
                    int(uid),
                    precision=precision,
                )
                for uid, precision in args.reference["outputs"].items()
            }

            def validate():
                bm.zero_outputs()
                executor.execute_once()
                return check_correctness(
                    bm, infos, refs, config.validation.provider.value, config
                ).passed

        executor.tune(load_ring, rotated_bytes=rotated_bytes, validate=validate)
        m = executor.benchmark(tensors_ring=ring, rotated_bytes=rotated_bytes)
        if m.mode != executor.selection["search_timing_mode"]:
            raise MixedModeFallbackError(
                "cuDNN search and tuned measurement used different timing modes"
            )
        dispatch, warning = try_capture_dispatch(executor.capture_dispatch)
        if args.save_outputs:
            dump = find_rng_dump(graph)
            bm.zero_outputs(nan_uids={dump.uid} if dump is not None else ())
            executor.execute_once()
            for t in bm.get_output_tensors():
                np.save(output_file(args.out_dir, t.uid), bm.get_output_data(t.uid))
        result = {
            "measurement": asdict(m),
            "build_ms": executor.build_time_ms,
            "workspace_bytes": executor.workspace_size,
            "selection": executor.selection,
            "tuning_available": executor.selection["candidates_timed"] > 1,
            "dispatch": dispatch,
            "dispatch_warning": warning,
        }
    (args.out_dir / RESULT_FILE).write_text(json.dumps(result))


def main(argv=None):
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
    parser.add_argument("--reference", type=json.loads)
    args = parser.parse_args(argv)
    try:
        _run(args)
    except Exception as e:
        kind = (
            "mixed"
            if isinstance(e, MixedModeFallbackError)
            else "stall" if isinstance(e, StallFallbackError) else "error"
        )
        (args.out_dir / FAILURE_FILE).write_text(
            json.dumps({"kind": kind, "message": f"{type(e).__name__}: {e}"})
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

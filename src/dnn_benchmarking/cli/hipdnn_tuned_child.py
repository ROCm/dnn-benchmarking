# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Tuned hipDNN child process: the ``--oracle`` tuned run of one engine.

``python -m dnn_benchmarking.cli.hipdnn_tuned_child --graph G --engine ID
--seed S --timing-policy JSON --out-dir D [--plugin-path P] [--save-outputs]``

Each tuned row gets a fresh child process. Consecutive MIOpen searches in
one process can deadlock. MIOpen reads ``MIOPEN_USER_DB_PATH`` once per
process. The parent sets the tuned state
(``HIPDNN_CACHE_DIR`` and ``MIOPEN_USER_DB_PATH``) and the controls in
``execution.oracle.TUNED_CHILD_ENV``. This script checks them before hipDNN
loads.

The script primes the engine, builds its plan with ``global.benchmarking=1``,
fills the inputs from the seed, and times the plan with the parent's timing
policy. The first, untimed launch runs the search. It writes D/result.json
(the timing, build time, workspace, and whether the engine exposes the
knob). If references are available, it also writes a correctness result.
For Philox graphs, ``--save-outputs`` writes files for the parent's
validation. The child fills ``rng_dump`` with NaN before that execution.
A failure goes to D/failure.json.
"""

import argparse
import json
import os
import sys
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

from ..common.exceptions import UnsupportedGraphError
from ..common.rocm_runtime import initialize_pip_rocm_runtime
from ..config.benchmark_config import TimingPolicy
from ..execution.buffer_manager import (
    BufferManager,
    buffer_set_bytes,
    hipdnn_input_device,
    initialize_buffer_ring,
    load_input_spec,
)
from ..execution.executor import Executor, hipdnn_rng_dump_pass
from ..execution.oracle import (
    BENCHMARKING_KNOB,
    FAILURE_FILE,
    RESULT_FILE,
    TUNED_CHILD_ENV,
    save_outputs,
)
from ..execution.pytorch_dispatch import preload_torch, try_capture_dispatch
from ..execution.sdpa_dropout import find_rng_dumps, synthesize_rng_dumps
from ..execution.suite_runner import set_plugin_path
from ..execution.timing import StallFallbackError
from ..execution.tuned_validation import (
    IPC_FAILURE,
    ReferenceIpcUnavailable,
    load_validation,
)
from ..graph.loader import GraphLoader
from ..graph.varlen import resolve_varlen_layouts


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse the argv that ``execution.oracle`` builds."""
    parser = argparse.ArgumentParser(prog="hipdnn_tuned_child")
    parser.add_argument("--graph", required=True, type=Path)
    parser.add_argument("--engine", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--input-recipe", default="centered", type=str)
    parser.add_argument(
        "--timing-policy",
        required=True,
        type=lambda text: TimingPolicy(**json.loads(text)),
        help="TimingPolicy fields as a JSON object, stall_gate included",
    )
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--plugin-path", type=Path)
    parser.add_argument("--save-outputs", action="store_true")
    parser.add_argument("--rotate-count", type=int, default=1)
    parser.add_argument("--input-spec", type=Path)
    parser.add_argument(
        "--knobs",
        type=lambda text: json.loads(text),
        default=None,
        help="Optional base knobs as a JSON object merged under global.benchmarking=1",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """Run the tuned plan once; return the exit code."""
    args = parse_args(argv)
    try:
        result = _run(args)
        (args.out_dir / RESULT_FILE).write_text(json.dumps(result))
    except StallFallbackError as e:
        return _fail(args.out_dir, "stall", str(e))
    except ReferenceIpcUnavailable as e:
        return _fail(args.out_dir, IPC_FAILURE, str(e))
    except Exception as e:
        return _fail(args.out_dir, "error", f"{type(e).__name__}: {e}")
    return 0


def _fail(out_dir: Path, kind: str, message: str) -> int:
    (out_dir / FAILURE_FILE).write_text(json.dumps({"kind": kind, "message": message}))
    return 1


def _run(args: argparse.Namespace) -> dict:
    wrong = [
        f"{name}={os.environ.get(name)!r}"
        for name, value in TUNED_CHILD_ENV.items()
        if os.environ.get(name) != value
    ]
    for name in ("HIPDNN_CACHE_DIR", "MIOPEN_USER_DB_PATH"):
        path = os.environ.get(name)
        if not path or not Path(path).is_dir():
            wrong.append(f"{name}={path!r} is not a directory")
    if wrong:
        raise RuntimeError(f"tuned child environment not set by the parent: {wrong}")
    initialize_pip_rocm_runtime()
    import hipdnn_frontend as hipdnn

    preload_torch()
    set_plugin_path(hipdnn, args.plugin_path)
    handle = hipdnn.Handle()
    with ExitStack() as stack:
        stack.callback(hipdnn.destroy_handle, handle)
        validation = load_validation(stack, args.out_dir)
        return _measure(args, handle, validation)


def _measure(args: argparse.Namespace, handle, validation) -> dict:
    loader = GraphLoader()
    graph_json = loader.load_json(args.graph)
    loader.validate(graph_json)
    tensor_infos = loader.extract_tensor_info(graph_json)
    graph_json_str = json.dumps(graph_json)
    policy: TimingPolicy = args.timing_policy

    # Absorb the engine's one-time build costs before the timed build, as
    # the OOTB row does.
    Executor(graph_json_str, policy).prime(handle, args.engine)
    executor = Executor(graph_json_str, policy)
    knobs = {**(args.knobs or {}), BENCHMARKING_KNOB: 1}
    executor.prepare(handle, engine_id=args.engine, knobs=knobs)
    # hipDNN ignores a knob the engine does not expose; such a tuned run
    # re-measures the OOTB configuration.
    tuning_available = BENCHMARKING_KNOB in executor.engine_knob_ids(args.engine)
    input_data = load_input_spec(
        tensor_infos, args.seed, graph_json, args.input_recipe, args.input_spec
    )
    tensor_infos = resolve_varlen_layouts(tensor_infos, graph_json, input_data.controls)
    device = (
        "cuda"
        if validation is not None and validation.has_device_references
        else hipdnn_input_device(input_data)
    )
    n_rot = max(1, int(args.rotate_count))
    dump_graph = None
    validation_skip_reason = None
    with ExitStack() as stack:
        bms = [
            stack.enter_context(BufferManager(tensor_infos, device=device))
            for _ in range(n_rot)
        ]
        initialize_buffer_ring(bms, input_data)
        bm = bms[0]
        variant_pack = bm.create_variant_pack()
        if n_rot > 1:
            vps = [m.create_variant_pack() for m in bms]
            rot_bytes = n_rot * buffer_set_bytes(tensor_infos)
            m = executor.benchmark(
                handle, variant_pack, variant_packs=vps, rotated_bytes=rot_bytes
            )
        else:
            m = executor.benchmark(handle, variant_pack)
        dispatch, warning = try_capture_dispatch(
            lambda: executor.capture_dispatch(handle, variant_pack)
        )
        correctness = None
        if validation is not None:
            bm.zero_outputs()
            executor.execute_once(handle, variant_pack)
            correctness = asdict(validation.check(bm, tensor_infos))
        elif args.save_outputs:
            dump_graph = synthesize_rng_dumps(graph_json)
            if dump_graph is None:
                bm.zero_outputs(
                    nan_uids={dump.uid for dump in find_rng_dumps(graph_json)}
                )
                executor.execute_once(handle, variant_pack)
                save_outputs(args.out_dir, bm)
    build_ms, workspace_bytes = executor.build_time_ms, executor.workspace_size
    if dump_graph is not None:
        del executor
        try:
            kernels = dispatch and dispatch["kernels"]
            if not kernels:
                raise UnsupportedGraphError("cannot identify the timed Philox kernel")
            with hipdnn_rng_dump_pass(
                dump_graph.graph,
                [*tensor_infos, *dump_graph.outputs],
                input_data,
                {dump.uid for dump in find_rng_dumps(dump_graph.graph)},
                policy,
                handle,
                args.engine,
                knobs,
                device,
                expected_kernels=kernels,
            ) as buffers:
                save_outputs(args.out_dir, buffers)
        except UnsupportedGraphError as e:
            validation_skip_reason = f"validation skipped: {e}"
    return {
        "measurement": asdict(m),
        "build_ms": build_ms,
        "workspace_bytes": workspace_bytes,
        "tuning_available": tuning_available,
        "dispatch": dispatch,
        "dispatch_warning": warning,
        "correctness": correctness,
        "validation_skip_reason": validation_skip_reason,
    }


if __name__ == "__main__":
    sys.exit(main())

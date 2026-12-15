# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Tuned hipDNN child process: the ``--oracle`` tuned run of one engine.

``python -m dnn_benchmarking.cli.hipdnn_tuned_child --graph G --engine ID
--seed S --timing-policy JSON --out-dir D [--plugin-path P] [--save-outputs]``

Each tuned row gets a fresh child process. MIOpen reads
``MIOPEN_USER_DB_PATH`` once per process. The parent sets the tuned state
(``HIPDNN_CACHE_DIR`` and ``MIOPEN_USER_DB_PATH``) and the controls in
``execution.oracle.TUNED_CHILD_ENV``. This script checks them before hipDNN
loads.

The script primes the engine, builds its plan with ``global.benchmarking=1``,
fills the inputs from the seed, and times the plan with the parent's timing
policy. The first, untimed launch runs the search. It writes D/result.json
(the timed loop, build time, workspace and whether the engine exposes the
knob) and, with ``--save-outputs``, one ``output_<uid>.npy`` per output for
the parent's validation. Before that output run, the outputs are zeroed and
a Philox ``rng_dump`` output is filled with NaN instead. A failure goes to
D/failure.json: kind ``stall`` when the stall gate failed (the parent then
remeasures the whole graph without it), else ``error``.
"""

import argparse
import json
import os
import sys
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

import numpy as np

from ..common.rocm_runtime import initialize_pip_rocm_runtime
from ..config.benchmark_config import TimingPolicy
from ..execution.buffer_manager import (
    BufferManager,
    buffer_set_bytes,
    generate_input_data,
)
from ..execution.executor import Executor
from ..execution.oracle import (
    BENCHMARKING_KNOB,
    FAILURE_FILE,
    RESULT_FILE,
    TUNED_CHILD_ENV,
    output_file,
)
from ..execution.pytorch_dispatch import preload_torch, try_capture_dispatch
from ..execution.sdpa_dropout import find_rng_dump
from ..execution.suite_runner import set_plugin_path
from ..execution.timing import StallFallbackError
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
    parser.add_argument("--record-kernels", action="store_true")
    parser.add_argument("--rotate-count", type=int, default=1)
    parser.add_argument("--inputs", type=Path)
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

    set_plugin_path(hipdnn, args.plugin_path)
    if args.record_kernels:
        preload_torch()
    handle = hipdnn.Handle()
    try:
        return _measure(args, handle)
    finally:
        hipdnn.destroy_handle(handle)


def _measure(args: argparse.Namespace, handle) -> dict:
    loader = GraphLoader()
    graph_json = loader.load_json(args.graph)
    loader.validate(graph_json)
    tensor_infos = loader.extract_tensor_info(graph_json)
    rng_dump = find_rng_dump(graph_json)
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
    if args.inputs is not None:
        with np.load(args.inputs, allow_pickle=False) as arrays:
            input_data = {int(uid): arrays[uid] for uid in arrays}
    elif args.input_recipe == "centered":
        input_data = generate_input_data(tensor_infos, args.seed, graph_json)
    else:
        input_data = generate_input_data(
            tensor_infos, args.seed, graph_json, recipe=args.input_recipe
        )
    tensor_infos = resolve_varlen_layouts(tensor_infos, graph_json, input_data)
    n_rot = max(1, int(args.rotate_count))
    with ExitStack() as stack:
        bms = [stack.enter_context(BufferManager(tensor_infos)) for _ in range(n_rot)]
        for bm in bms:
            bm.allocate_all()
            bm.load_input_data(input_data)
            bm.zero_outputs()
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
        dispatch = warning = None
        if args.record_kernels:
            dispatch, warning = try_capture_dispatch(
                lambda: executor.capture_dispatch(handle, variant_pack)
            )
        if args.save_outputs:
            # An engine that does not write its rng_dump then leaves NaN,
            # which the parent's dump check rejects.
            if rng_dump is not None:
                bm.zero_outputs(nan_uids={rng_dump.uid})
            else:
                bm.zero_outputs()
            executor.execute_once(handle, variant_pack)
            for tensor_info in bm.get_output_tensors():
                data = bm.get_output_data(tensor_info.uid)
                if data is not None:
                    np.save(output_file(args.out_dir, tensor_info.uid), data)
    return {
        "measurement": asdict(m),
        "build_ms": executor.build_time_ms,
        "workspace_bytes": executor.workspace_size,
        "tuning_available": tuning_available,
        "dispatch": dispatch,
        "dispatch_warning": warning,
    }


if __name__ == "__main__":
    sys.exit(main())

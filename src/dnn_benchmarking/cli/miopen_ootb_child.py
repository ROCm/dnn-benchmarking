# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Time one OOTB MIOpen row with the selection environment set by its parent."""

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..common.rocm_runtime import initialize_pip_rocm_runtime
from ..config.benchmark_config import MetricsConfig, SuiteConfig, TimingPolicy
from ..execution.oracle import FAILURE_FILE, RESULT_FILE, output_file
from ..execution.suite_runner import (
    EnginePrimer,
    _GraphContext,
    _time_hipdnn_row,
    set_plugin_path,
)
from ..execution.timing import StallFallbackError
from ..graph.loader import GraphLoader
from ..graph.varlen import resolve_varlen_layouts
from ..metrics.gpu_smi import is_amdsmi_available
from ..reporting.reporter import Reporter
from .main import _check_inherited_selection_state


def _run(out_dir: Path) -> None:
    _check_inherited_selection_state()
    request = json.loads((out_dir / "row.json").read_text())
    initialize_pip_rocm_runtime()
    is_amdsmi_available()
    import hipdnn_frontend as hipdnn

    plugin = Path(request["plugin"]) if request["plugin"] is not None else None
    set_plugin_path(hipdnn, plugin)
    handle = hipdnn.Handle()
    try:
        graph = request["graph"]
        policy = TimingPolicy(**request["timing_policy"])
        config = SuiteConfig(
            cache_mode=policy.cache_mode,
            rotate_buffers=policy.rotate_buffers,
            metrics=MetricsConfig(basic=request["basic_metrics"]),
        )
        config.timing_policy = policy
        with np.load(out_dir / "inputs.npz", allow_pickle=False) as inputs:
            data = {int(uid): inputs[uid] for uid in inputs.files}
        infos = resolve_varlen_layouts(
            GraphLoader().extract_tensor_info(graph), graph, data
        )
        ctx = _GraphContext(
            graph_path=out_dir / "row.json",
            graph_json=graph,
            graph_name=graph.get("name", "MIOPEN_ENGINE"),
            tensor_infos=infos,
            config=config,
            reporter=Reporter(quiet=True),
            input_data=data,
            flops=request["flops"],
            io_bytes=request["io_bytes"],
            graph_json_str=json.dumps(graph),
        )

        def save_outputs(bm: Any, execute: Callable[[], None]) -> None:
            if not request["save_outputs"]:
                return
            uid = request["nan_uid"]
            if uid is None:
                bm.zero_outputs()
            else:
                bm.zero_outputs(nan_uids={uid})
            execute()
            for info in bm.get_output_tensors():
                data = bm.get_output_data(info.uid)
                if data is not None:
                    np.save(output_file(out_dir, info.uid), data, allow_pickle=False)

        row = _time_hipdnn_row(
            ctx,
            handle,
            EnginePrimer(),
            request["engine_id"],
            request["engine_name"],
            request["engine_version"],
            plugin,
            save_outputs=save_outputs,
            buffer_device=request["buffer_device"],
        )
        (out_dir / RESULT_FILE).write_text(json.dumps(asdict(row)))
    finally:
        hipdnn.destroy_handle(handle)


def main(out_dir: Path) -> int:
    try:
        _run(out_dir)
    except StallFallbackError as e:
        failure = {"kind": "stall", "message": str(e)}
    except Exception as e:
        failure = {"kind": "error", "message": f"{type(e).__name__}: {e}"}
    else:
        return 0
    (out_dir / FAILURE_FILE).write_text(json.dumps(failure))
    return 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))

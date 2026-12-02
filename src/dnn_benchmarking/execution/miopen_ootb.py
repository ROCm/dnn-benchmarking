# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Time a MIOpen row outside the suite process."""

import json
import os
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import numpy as np

from ..common.work_dir import (
    OOTB_ROW_STATE_PREFIX,
    SelectionState,
    benchmarks_kernels,
    kept_state,
    work_dir,
)
from ..metrics._subprocess import run_capped
from ..reporting.statistics import BenchmarkStats, TimingInfo
from ..reporting.suite_results import PlanResult, ProviderEngineResult
from .oracle import FAILURE_FILE, RESULT_FILE, _SavedOutputs, _child_failure
from .timing import StallFallbackError, release_flush_buffers

if TYPE_CHECKING:
    from .suite_runner import _GraphContext


def run_isolated_row(
    ctx: "_GraphContext",
    engine_id: int,
    engine_name: str,
    engine_version: str,
    plugin_path: Optional[Path],
    *,
    fresh_row: bool,
) -> ProviderEngineResult:
    """Run the timed plan with the parent's inputs; validate against its reference."""
    from .suite_runner import (
        _failure_message,
        _gpu_memory_at_row_start,
        _release_torch_cache,
        _tuned_validator,
        _validate_row,
    )

    config = ctx.config
    timeout_s = config.oracle_timeout_s or None

    plugin = str(plugin_path) if plugin_path is not None else None
    memory = _gpu_memory_at_row_start()
    try:
        with tempfile.TemporaryDirectory(prefix="dnn-bench-row-io-") as exchange:
            out_dir = Path(exchange)
            with ExitStack() as row_resources:
                if fresh_row:
                    # Profilers need the same state after all timed rows finish.
                    resources = (
                        ctx.resources
                        if config.metrics.opt_in_pass_requested
                        else row_resources
                    )
                    state_root = Path(
                        resources.enter_context(
                            tempfile.TemporaryDirectory(prefix=OOTB_ROW_STATE_PREFIX)
                        )
                    )
                    state = SelectionState.under(state_root)
                elif config.fresh_state:
                    # The parent owns the command's temporary directory.
                    root = Path(os.environ["MIOPEN_USER_DB_PATH"]).parent
                    state = SelectionState.under(root / "hipdnn")
                else:
                    state = kept_state(
                        work_dir(config.benchmark_work_dir),
                        "hipdnn",
                        tuned=benchmarks_kernels(config.autotune),
                    )
                state_root = state.miopen_user_db.parent
                env = {**os.environ, **state.create().env()}
                policy = config.timing_policy
                (out_dir / "row.json").write_text(
                    json.dumps(
                        {
                            "graph": ctx.graph_json,
                            "engine_id": engine_id,
                            "engine_name": engine_name,
                            "engine_version": engine_version,
                            "plugin": plugin,
                            "timing_policy": asdict(policy),
                            "basic_metrics": ctx.config.metrics.basic,
                            "flops": ctx.flops,
                            "io_bytes": ctx.io_bytes,
                            "save_outputs": _tuned_validator(ctx) is not None,
                            "nan_uid": (
                                ctx.philox.uid if ctx.philox is not None else None
                            ),
                        }
                    )
                )
                # Reuse the exact inputs, including resolved SDPA operands, not a
                # second generation that might run PyTorch in the child.
                np.savez(
                    out_dir / "inputs.npz",
                    **{str(k): v for k, v in ctx.input_data.items()},
                )
                release_flush_buffers()
                _release_torch_cache()
                argv = [
                    sys.executable,
                    "-m",
                    "dnn_benchmarking.cli.miopen_ootb_child",
                    exchange,
                ]
                try:
                    proc = run_capped(argv, timeout_s, env=env)
                except subprocess.TimeoutExpired as e:
                    raise RuntimeError(
                        f"isolated MIOpen child timed out after {timeout_s} s "
                        f"(--oracle-timeout): {_child_failure(e)}"
                    ) from None
                failure_path = out_dir / FAILURE_FILE
                if failure_path.is_file():
                    failure = json.loads(failure_path.read_text())
                    if failure["kind"] == "stall":
                        raise StallFallbackError(failure["message"])
                    raise RuntimeError(failure["message"])
                result_path = out_dir / RESULT_FILE
                if proc.returncode != 0 or not result_path.is_file():
                    raise RuntimeError(
                        f"isolated MIOpen child exited {proc.returncode} without "
                        f"a result: {_child_failure(proc)}"
                    )
                row = _read_row(result_path)
                if row.status == "success":
                    _validate_row(row, ctx, _SavedOutputs(out_dir))
                    if ctx.config.metrics.opt_in_pass_requested:
                        ctx.profiling_states[id(row)] = state_root
                return row
    except StallFallbackError:
        raise
    except Exception as e:
        row = ProviderEngineResult.error_row(
            "hipdnn",
            engine_id,
            _failure_message(e, memory),
            engine_name=engine_name,
            plugin_path=plugin,
        )
        row.engine_version = engine_version
        return row


def _read_row(path: Path) -> ProviderEngineResult:
    """Restore the private dataclass payload, before validation and oracle."""
    data = json.loads(path.read_text())
    plan = data.pop("ootb")
    for key, cls in (
        ("timing", TimingInfo),
        ("gpu_kernel_stats", BenchmarkStats),
        ("host_stats", BenchmarkStats),
    ):
        if plan[key] is not None:
            plan[key] = cls(**plan[key])
    return ProviderEngineResult(**data, ootb=PlanResult(**plan))

# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Run PyTorch rows and references outside the hipDNN process."""

import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from ..common.pytorch_tuning import tuned_subprocess_env
from ..common.work_dir import SelectionState, kept_state, work_dir
from ..config.benchmark_config import RuntimeName, SuiteConfig
from ..reporting.statistics import BenchmarkStats, TimingInfo
from ..reporting.suite_results import (
    CorrectnessResult,
    PlanResult,
    ProviderEngineResult,
)
from ..validation import ReferenceOutput
from .worker_process import WorkerProcess


def isolate_pytorch(runtimes: tuple[RuntimeName, ...], uses_pytorch: bool) -> bool:
    return RuntimeName.HIPDNN in runtimes and uses_pytorch


def pytorch_state(config: SuiteConfig, root: Path, *, tuned: bool) -> SelectionState:
    if config.fresh_state:
        return SelectionState.under(root / "selection").create()
    return kept_state(
        work_dir(config.benchmark_work_dir), "pytorch", tuned=tuned
    ).create()


def row_from_worker(data: dict[str, Any]) -> ProviderEngineResult:
    plan = data.pop("ootb")
    for key, cls in (
        ("timing", TimingInfo),
        ("gpu_kernel_stats", BenchmarkStats),
        ("host_stats", BenchmarkStats),
        ("correctness", CorrectnessResult),
    ):
        if plan[key] is not None:
            plan[key] = cls(**plan[key])
    return ProviderEngineResult(**data, ootb=PlanResult(**plan))


class PyTorchWorker:
    def __init__(self, config: SuiteConfig, *, tuned: bool = False):
        def env(root: Path) -> dict[str, str]:
            state = pytorch_state(config, root, tuned=tuned)
            if tuned:
                return {
                    **tuned_subprocess_env(str(root), state),
                    "DNN_BENCH_TUNED_WORKER": "1",
                }
            return {**os.environ, **state.env(), "DNN_BENCH_TUNED_WORKER": "0"}

        self.process = WorkerProcess(
            "dnn_benchmarking.cli.pytorch_worker_child",
            "tuned PyTorch worker" if tuned else "PyTorch worker",
            env,
        )
        self.timeout = config.oracle_timeout_s
        self.tuned = tuned

    def check(self, *, gpu: bool, reference: bool) -> bool:
        response = self.process.request(
            {"op": "check", "gpu": gpu, "reference": reference}, self.timeout
        )
        return response["cuda"]

    def run(
        self,
        op: str,
        graph_path: Path,
        config: SuiteConfig,
        *,
        expected_fingerprint: str | None = None,
        inputs_path: Path | None = None,
        dump: Any = None,
        rotate_count: int | None = None,
    ) -> dict[str, Any]:
        """Use the same input recipe and exact timing policy, including reruns."""
        with tempfile.TemporaryDirectory(dir=self.process.root) as directory:
            root = Path(directory)
            if dump is not None:
                np.save(root / "dump.npy", dump)
            response = self.process.request(
                {
                    "op": op,
                    "graph": str(graph_path),
                    "root": directory,
                    "timing_policy": asdict(config.timing_policy),
                    "seed": config.seed,
                    "input_recipe": config.input_recipe,
                    "basic": config.metrics.basic and not self.tuned,
                    "validation": asdict(config.validation),
                    "sdpa_backend": config.pytorch_sdpa_backend.value,
                    "fa_library": config.pytorch_rocm_fa_library,
                    "dispatch": config.pytorch_dispatch,
                    "rotate_count": rotate_count,
                    "expected_fingerprint": expected_fingerprint,
                    "inputs_path": (
                        str(inputs_path) if inputs_path is not None else None
                    ),
                },
                self.timeout,
            )
            if response.get("row") is not None:
                response["row"] = row_from_worker(response["row"])
            refs = response.pop("references", None)
            if refs is not None:
                response["outputs"] = {
                    int(uid): ReferenceOutput(
                        data=np.load(root / f"ref_{uid}.npy", allow_pickle=False),
                        tensor_uid=int(uid),
                        precision=precision,
                    )
                    for uid, precision in refs.items()
                }
            if response.pop("inputs", False):
                with np.load(inputs_path, allow_pickle=False) as arrays:
                    response["input_data"] = {int(uid): arrays[uid] for uid in arrays}
            if response.get("failure") is not None:
                response["failure"] = CorrectnessResult(**response["failure"])
            return response

    def close(self) -> None:
        self.process.close()

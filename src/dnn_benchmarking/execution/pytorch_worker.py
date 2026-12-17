# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Run PyTorch rows and references outside the hipDNN process."""

import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from ..common.rocm_runtime import profiler_child_env
from ..common.work_dir import SelectionState, kept_state, work_dir
from ..config.benchmark_config import RuntimeName, SuiteConfig
from ..reporting.statistics import BenchmarkStats, TimingInfo
from ..reporting.suite_results import (
    CorrectnessResult,
    PlanResult,
    ProviderEngineResult,
)
from ..validation import ReferenceOutput
from .timing import release_flush_buffers
from .worker_process import WorkerProcess


def isolate_pytorch(runtimes: tuple[RuntimeName, ...], uses_pytorch: bool) -> bool:
    return RuntimeName.HIPDNN in runtimes and uses_pytorch


def _ootb_state(config: SuiteConfig, root: Path) -> SelectionState:
    if config.fresh_state:
        return SelectionState.under(root / "selection").create()
    return kept_state(
        work_dir(config.benchmark_work_dir), "pytorch", tuned=False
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
    def __init__(self, config: SuiteConfig):
        def env(root: Path) -> dict[str, str]:
            return {**profiler_child_env(), **_ootb_state(config, root).env()}

        self.process = WorkerProcess(
            "dnn_benchmarking.cli.pytorch_worker_child",
            "OOTB PyTorch worker",
            env,
        )
        self.timeout = config.oracle_timeout_s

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
        create_inputs: bool = False,
        dump: Any = None,
    ) -> dict[str, Any]:
        """Use the same input recipe and exact timing policy, including reruns."""
        release_flush_buffers()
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
                    "basic": config.metrics.basic,
                    "validation": asdict(config.validation),
                    "sdpa_backend": config.pytorch_sdpa_backend.value,
                    "fa_library": config.pytorch_rocm_fa_library,
                    "expected_fingerprint": expected_fingerprint,
                    "inputs_path": (
                        str(inputs_path) if inputs_path is not None else None
                    ),
                    "create_inputs": create_inputs,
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

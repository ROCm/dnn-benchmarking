# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Run PyTorch rows and references outside the hipDNN process."""

import tempfile
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from ..common.rocm_runtime import profiler_child_env
from ..common.work_dir import SelectionState, kept_state, work_dir
from ..config.benchmark_config import RuntimeName, SuiteConfig
from ..metrics._diagnostic import warn_once
from ..reporting.statistics import BenchmarkStats, TimingInfo
from ..reporting.suite_results import (
    CorrectnessResult,
    PlanResult,
    ProviderEngineResult,
)
from .gpu_ipc import IpcUnavailable
from .reference_transfer import open_references
from .timing import release_flush_buffers
from .worker_process import WorkerError, WorkerProcess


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

        self._reference_views = ExitStack()
        self._exports_active = False
        self.process = WorkerProcess(
            "dnn_benchmarking.cli.pytorch_worker_child",
            "OOTB PyTorch worker",
            env,
            before_stop=self._close_reference_views,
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
        input_spec_path: Path | None = None,
        dumps: dict[int, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Use the same input recipe and exact timing policy, including reruns."""
        if op in {"reference", "philox"}:
            self.release_references()
        release_flush_buffers()
        with tempfile.TemporaryDirectory(dir=self.process.root) as directory:
            root = Path(directory)
            if dumps is not None:
                for uid, dump in dumps.items():
                    np.save(root / f"dump_{uid}.npy", dump)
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
                    "dump_uids": list(dumps) if dumps is not None else [],
                    "input_spec_path": (
                        str(input_spec_path) if input_spec_path is not None else None
                    ),
                },
                self.timeout,
            )
            if response.get("row") is not None:
                response["row"] = row_from_worker(response["row"])
            refs = response.pop("references", None)
            if refs is not None:
                response["outputs"] = self._receive_references(root, refs)
            if response.get("failure") is not None:
                response["failure"] = CorrectnessResult(**response["failure"])
            return response

    def _receive_references(self, root, specs):
        self._exports_active = any("ipc" in spec for spec in specs.values())
        try:
            return open_references(self._reference_views, root, specs)
        except IpcUnavailable:
            self._reference_views.close()
            try:
                self.process.request(
                    {"op": "host_references", "root": str(root)}, self.timeout
                )
                return open_references(self._reference_views, root, specs, host=True)
            finally:
                self.release_references()

    def _close_reference_views(self) -> None:
        self._exports_active = False
        self._reference_views.close()

    def release_references(self) -> None:
        if self._exports_active:
            self._close_reference_views()
            try:
                self.process.request_if_running(
                    {"op": "release_references"}, self.timeout
                )
            except WorkerError as e:
                warn_once("worker", f"PyTorch reference release failed: {e}")

    def close(self) -> None:
        self.process.close()

# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from contextlib import ExitStack
import ctypes as ct
from dataclasses import dataclass, replace
from functools import partial
from itertools import cycle
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Any, Callable

from ..common.exceptions import ExecutionError
from ..common.work_dir import work_dir
from ..config.benchmark_config import SuiteConfig
from ..reporting.statistics import (
    BenchmarkStats,
    TimingInfo,
    host_bound_warnings,
    noise_warnings,
)
from ..reporting.suite_results import GraphResult, PlanResult, ProviderEngineResult
from .synthetic_driver import open_driver
from .synthetic_kernels import KERNEL_SOURCE, SOURCE_SHA12, KernelSpec
from .timing import (
    STALL_RERUN_REASON,
    StallFallbackError,
    flush_bytes_for_arch,
    measure,
)


def _compiled_image(compiler, arch: str, work: Path | None) -> bytes:
    if work is None:
        return compiler.compile(KERNEL_SOURCE, arch)
    key = f"{arch.replace(':', '_')}-{compiler.cache_name}-{SOURCE_SHA12}"
    path = work / "cache" / "synthetic" / key / "module.bin"
    try:
        image = path.read_bytes()
    except FileNotFoundError:
        pass
    else:
        if image:
            return image
    image = compiler.compile(KERNEL_SOURCE, arch)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            temp.write(image)
            temp.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)
    return image


@dataclass(frozen=True)
class _NativeTiming:
    events: Any
    synchronize: Callable[[], None]
    gate: Any
    fallback_reason: str | None
    flush: Callable[[], tuple[str, int]] | None


class SyntheticExecutor:
    def __init__(self, config: SuiteConfig, resources: ExitStack):
        self._config = config
        self._driver = driver = open_driver(resources)
        arch = driver.arch.split(":")[0]
        self.device_identity = {
            "gpu_arch": arch,
            "gpu_model": driver.model,
            (
                "rocm_version" if driver.is_hip else "cuda_version"
            ): driver.compiler.release,
        }
        self._eviction_bytes = (
            flush_bytes_for_arch(arch)
            if driver.is_hip
            else max(2 * driver.l2_bytes, 16 << 20)
        )
        work = (
            work_dir(config.benchmark_work_dir) if config.benchmark_work_dir else None
        )
        self._gate = self._flush = None
        module_resources = ExitStack()
        resources.callback(self._close_module_resources, module_resources)
        start = perf_counter()
        self._module = driver.load(
            _compiled_image(driver.compiler, driver.arch, work), module_resources
        )
        self._module_ms = (perf_counter() - start) * 1000
        self._engine_id = f"synthetic:{driver.compiler.name}"
        self._engine_name = f"SYNTHETIC_{driver.compiler.name.upper()}"
        self._fill = driver.function(self._module, "synthetic_fill")
        self._fallback_reason = None
        policy = config.timing_policy
        if policy.stall_gate and policy.timing_block == 1:
            with ExitStack() as gate_resources:
                try:
                    self._gate = driver.gate(self._module, gate_resources)
                except (AttributeError, ExecutionError) as exc:
                    self._fallback_reason = str(exc)
                else:
                    module_resources.enter_context(gate_resources.pop_all())
        if policy.cache_mode == "cold":
            self._prepare_flush(module_resources)

    def _close_module_resources(self, resources):
        if self._gate is not None:
            self._gate.close()
        resources.close()

    def _prepare_flush(self, resources):
        driver = self._driver
        nbytes = self._eviction_bytes
        blocks = 1024
        data = driver.alloc(nbytes, resources)
        sink = driver.alloc(blocks * 256 * 4, resources)
        driver.memset_zero(data, nbytes)
        sweep = driver.command(
            driver.function(self._module, "synthetic_sweep"),
            (blocks, 1, 1),
            (256, 1, 1),
            (driver.pointer(data), ct.c_int(nbytes // 4), driver.pointer(sink)),
        )
        driver.synchronize()

        def flush():
            sweep()
            driver.synchronize()
            return "read_sweep", nbytes

        self._flush = flush

    def _rotation_count(self, spec: KernelSpec, allocation_bytes: int) -> int:
        config = self._config
        if config.cache_mode != "rotate":
            return 1
        fit = (self._driver.free_bytes() * 3 // 5) // allocation_bytes
        requested = config.rotate_buffers
        if not requested:
            requested = min(
                max(2, math.ceil(self._eviction_bytes / spec.io_bytes)), fit
            )
        if not 2 <= requested <= fit:
            raise ExecutionError(
                f"--cache-mode rotate needs at least two sets and fits {fit} sets for {spec.graph_id}"
            )
        return requested

    def _prepare(self, spec, kernel, resources):
        driver = self._driver
        offsets = [0]
        for count in spec.buffers:
            offsets.append(offsets[-1] + ((count * 4 + 255) & -256))
        count = self._rotation_count(spec, offsets[-1])
        jobs = []
        seed = ct.c_uint(self._config.seed)
        input_words = offsets[-2] // 4
        lo, hi = (
            (offsets[2] // 4, offsets[3] // 4) if spec.op == "batchnorm" else (0, 0)
        )
        fill_args = (ct.c_int(input_words), seed, ct.c_int(lo), ct.c_int(hi))
        first = driver.alloc(offsets[-1], resources)
        driver.command(
            self._fill,
            (min(1024, (input_words + 255) // 256), 1, 1),
            (256, 1, 1),
            (driver.pointer(first), *fill_args),
        )()
        for index in range(count):
            address = driver.alloc(offsets[-1], resources) if index else first
            if index:
                driver.copy_device(address, first, offsets[-2])
            pointers = tuple(
                driver.pointer(address + offset) for offset in offsets[:-1]
            )
            jobs.append(driver.command(kernel, spec.grid, spec.block, pointers))
        driver.synchronize()
        if count == 1:
            return jobs[0], count
        commands = cycle(jobs)

        def enqueue():
            next(commands)()

        return enqueue, count

    def _plan(self, spec: KernelSpec) -> tuple[PlanResult, list[str]]:
        driver = self._driver
        start = perf_counter()
        kernel = driver.function(self._module, spec.kernel_name)
        build_ms = self._module_ms + (perf_counter() - start) * 1000
        self._module_ms = 0.0
        with ExitStack() as resources:
            enqueue, count = self._prepare(spec, kernel, resources)
            native = _NativeTiming(
                driver.event_pair(resources),
                driver.synchronize,
                self._gate,
                self._fallback_reason,
                self._flush,
            )
            timed = partial(
                measure,
                enqueue,
                stream=driver.stream,
                timer=driver.timer,
                native=native,
                rotated_buffers=count,
                rotated_bytes=count * spec.io_bytes,
            )
            policy = self._config.timing_policy
            try:
                measurement = timed(policy=policy)
            except StallFallbackError:
                measurement = timed(
                    policy=replace(
                        policy,
                        stall_gate=False,
                        stall_fallback_reason=STALL_RERUN_REASON,
                    )
                )
        kernel_stats = BenchmarkStats.from_timings(measurement.kernel_ms)
        host_stats = BenchmarkStats.from_timings(measurement.host_ms)
        median = kernel_stats.median_ms
        if not math.isfinite(median) or median <= 0:
            raise ExecutionError(f"invalid device median {median} ms")
        return PlanResult(
            cpu_build_time_ms=build_ms,
            timing=TimingInfo.from_measurement(measurement),
            gpu_kernel_stats=kernel_stats,
            host_stats=host_stats,
            workspace_bytes=0,
            dispatch={
                "sdpa_backend": None,
                "fa_library": None,
                "kernels": [spec.kernel_name],
            },
            derived_tflops_per_s=spec.flops / (median * 1e9),
            derived_gbytes_per_s=spec.io_bytes / (median * 1e6),
        ), noise_warnings(kernel_stats) + host_bound_warnings(
            kernel_stats, host_stats, measurement.mode
        )

    def run(self, spec: KernelSpec) -> GraphResult:
        start = perf_counter()
        row = ProviderEngineResult(
            runtime="synthetic",
            engine_id=self._engine_id,
            engine_name=self._engine_name,
            engine_version=spec.version(KERNEL_SOURCE),
            plan_name=spec.kernel_name,
            status="success",
            analytical_flops=spec.flops,
            analytical_io_bytes=spec.io_bytes,
            flops_formula_version=1,
        )
        try:
            row.ootb, row.warnings = self._plan(spec)
        except ExecutionError as exc:
            row.status = "error"
            row.error_message = str(exc)
        row.elapsed_time_ms = (perf_counter() - start) * 1000
        return GraphResult(
            graph_name=spec.graph_name,
            graph_path=None,
            graph_id=spec.graph_id,
            operation=spec.op,
            engine_ids=[self._engine_id],
            results=[row],
        )

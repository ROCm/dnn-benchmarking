# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Persistent isolated PyTorch worker subprocess.

When hipDNN and PyTorch are co-scheduled in one command (``--runtime
hipdnn,pytorch`` or ``--validate pytorch``), running both inside the same
process shares MIOpen's process-wide ``MIOPEN_USER_DB_PATH`` cache, risks ROCm
shared-library collisions, and lets ``--validate pytorch`` alter hipDNN buffer
allocation.

This module spawns one persistent PyTorch worker per suite on PyTorch's own
selection state (``<work>/ootb/pytorch`` or an empty ``--fresh-state`` dir),
communicating over an authenticated loopback TCP socket so library output on
stdout/stderr cannot corrupt messages.
"""

from __future__ import annotations

import json
import math
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..common.pytorch_tuning import _DEFAULT_ENV as PYTORCH_OOTB_ENV
from ..common.work_dir import (
    FRESH_STATE_PREFIX,
    SelectionState,
    benchmarks_kernels,
    miopen_selection_mode_tag,
    ootb_state,
    tuned_state,
    work_dir,
)
from ..config.benchmark_config import (
    MetricsConfig,
    PyTorchSdpaBackendName,
    ReferencePrecision,
    ReferenceProviderName,
    RuntimeName,
    SuiteConfig,
    ValidationConfig,
)
from ..reporting.statistics import BenchmarkStats, TimingInfo
from ..reporting.suite_results import (
    CorrectnessResult,
    OracleResult,
    PlanResult,
    ProviderEngineResult,
)
from ..validation.reference_provider import ReferenceOutput
from .timing import StallFallbackError

#: Environment variable carrying the per-session loopback auth token.
WORKER_TOKEN_ENV = "_DNN_BENCH_PYTORCH_WORKER_TOKEN"

#: Seconds to wait for the worker to start, import torch, and connect back.
_STARTUP_TIMEOUT_S = 120.0

#: Minimum per-request socket timeout (seconds) when ``oracle_timeout_s > 0``.
_MIN_REQUEST_TIMEOUT_S = 600.0


def needs_isolated_pytorch(config: SuiteConfig) -> bool:
    """True when hipDNN and PyTorch are co-scheduled in one suite run."""
    return RuntimeName.HIPDNN in config.runtimes and (
        RuntimeName.PYTORCH in config.runtimes
        or config.validation.provider is ReferenceProviderName.PYTORCH
    )


def worker_selection_state(
    config: SuiteConfig, fresh_root: Optional[Path] = None
) -> SelectionState:
    """Selection state (HIPDNN_CACHE_DIR, MIOPEN_USER_DB_PATH) for the PyTorch worker."""
    if config.fresh_state and fresh_root is not None:
        return SelectionState.under(fresh_root / "pytorch-state").create()
    work = work_dir(config.benchmark_work_dir)
    mode_tag = miopen_selection_mode_tag()
    if benchmarks_kernels(config.autotune):
        return tuned_state(work, runtime="pytorch", mode_tag=mode_tag).create()
    return ootb_state(work, runtime="pytorch", mode_tag=mode_tag).create()


def worker_env(
    config: SuiteConfig, state: SelectionState, token: str
) -> Dict[str, str]:
    """Environment for the isolated PyTorch worker process."""
    env = dict(os.environ)
    env.update(state.env())
    env.update(PYTORCH_OOTB_ENV)
    env[WORKER_TOKEN_ENV] = token
    return env


def _clean_float(val: Any) -> Any:
    if isinstance(val, float) and not math.isfinite(val):
        return None
    return val


def _serialize_stats(stats: Optional[BenchmarkStats]) -> Optional[Dict[str, Any]]:
    if stats is None:
        return None
    return {k: _clean_float(v) for k, v in asdict(stats).items()}


def _deserialize_stats(data: Optional[Dict[str, Any]]) -> Optional[BenchmarkStats]:
    if data is None:
        return None
    return BenchmarkStats(**data)


def _serialize_correctness(c: Optional[CorrectnessResult]) -> Optional[Dict[str, Any]]:
    if c is None:
        return None
    return {k: _clean_float(v) for k, v in asdict(c).items()}


def _deserialize_correctness(
    data: Optional[Dict[str, Any]],
) -> Optional[CorrectnessResult]:
    if data is None:
        return None
    return CorrectnessResult(**data)


def _serialize_plan(plan: Optional[PlanResult]) -> Optional[Dict[str, Any]]:
    if plan is None:
        return None
    out: Dict[str, Any] = {
        "cpu_build_time_ms": _clean_float(plan.cpu_build_time_ms),
        "timing": asdict(plan.timing) if plan.timing is not None else None,
        "gpu_kernel_stats": _serialize_stats(plan.gpu_kernel_stats),
        "host_stats": _serialize_stats(plan.host_stats),
        "correctness": _serialize_correctness(plan.correctness),
        "derived_tflops_per_s": _clean_float(plan.derived_tflops_per_s),
        "derived_gbytes_per_s": _clean_float(plan.derived_gbytes_per_s),
        "workspace_bytes": plan.workspace_bytes,
        "dispatch": plan.dispatch,
        "selection": plan.selection,
    }
    if isinstance(plan, OracleResult):
        out["tuning_available"] = plan.tuning_available
    return out


def _deserialize_plan(
    data: Optional[Dict[str, Any]], *, oracle: bool = False
) -> Optional[Any]:
    if data is None:
        return None
    timing_raw = data.get("timing")
    timing = TimingInfo(**timing_raw) if timing_raw is not None else None
    kwargs: Dict[str, Any] = {
        "cpu_build_time_ms": data.get("cpu_build_time_ms"),
        "timing": timing,
        "gpu_kernel_stats": _deserialize_stats(data.get("gpu_kernel_stats")),
        "host_stats": _deserialize_stats(data.get("host_stats")),
        "correctness": _deserialize_correctness(data.get("correctness")),
        "derived_tflops_per_s": data.get("derived_tflops_per_s"),
        "derived_gbytes_per_s": data.get("derived_gbytes_per_s"),
        "workspace_bytes": data.get("workspace_bytes"),
        "dispatch": data.get("dispatch"),
        "selection": data.get("selection"),
    }
    if oracle:
        kwargs["tuning_available"] = bool(data.get("tuning_available", False))
        return OracleResult(**kwargs)
    return PlanResult(**kwargs)


def serialize_row(row: ProviderEngineResult) -> Dict[str, Any]:
    """Losslessly serialize a ``ProviderEngineResult`` for worker IPC."""
    return {
        "runtime": row.runtime,
        "engine_id": row.engine_id,
        "status": row.status,
        "role": row.role,
        "engine_name": row.engine_name,
        "engine_version": row.engine_version,
        "plugin_path": row.plugin_path,
        "started_at": row.started_at,
        "elapsed_time_ms": _clean_float(row.elapsed_time_ms),
        "error_message": row.error_message,
        "skip_reason": row.skip_reason,
        "warnings": list(row.warnings) if row.warnings is not None else None,
        "analytical_flops": row.analytical_flops,
        "analytical_io_bytes": row.analytical_io_bytes,
        "extra_metrics": row.extra_metrics,
        "ootb": _serialize_plan(row.ootb),
        "oracle": _serialize_plan(row.oracle),
        "oracle_error": row.oracle_error,
        "clocks_after": row.clocks_after,
    }


def deserialize_row(data: Dict[str, Any]) -> ProviderEngineResult:
    """Reconstruct a ``ProviderEngineResult`` from :func:`serialize_row`."""
    ootb = _deserialize_plan(data.get("ootb"), oracle=False)
    return ProviderEngineResult(
        runtime=data["runtime"],
        engine_id=data["engine_id"],
        status=data["status"],
        role=data["role"],
        engine_name=data["engine_name"],
        engine_version=data["engine_version"],
        plugin_path=data["plugin_path"],
        started_at=data["started_at"],
        elapsed_time_ms=data["elapsed_time_ms"] or 0.0,
        error_message=data["error_message"],
        skip_reason=data["skip_reason"],
        warnings=data["warnings"],
        analytical_flops=data["analytical_flops"],
        analytical_io_bytes=data["analytical_io_bytes"],
        extra_metrics=data["extra_metrics"],
        ootb=ootb if ootb is not None else PlanResult(),
        oracle=_deserialize_plan(data.get("oracle"), oracle=True),
        oracle_error=data["oracle_error"],
        clocks_after=data["clocks_after"],
    )


def serialize_config(config: SuiteConfig, *, role: str) -> Dict[str, Any]:
    """Serialize the subset of ``SuiteConfig`` needed by the PyTorch worker."""
    return {
        "role": role,
        "warmup_iters": config.warmup_iters,
        "warmup_ms": config.warmup_ms,
        "benchmark_iters": config.benchmark_iters,
        "min_time_ms": config.min_time_ms,
        "cache_mode": config.cache_mode,
        "rotate_buffers": config.rotate_buffers,
        "timing_block": config.timing_block,
        "seed": config.seed,
        "input_recipe": config.input_recipe,
        "verbose": config.verbose,
        "quiet": config.quiet,
        "oracle": config.oracle,
        "oracle_timeout_s": config.oracle_timeout_s,
        "autotune": config.autotune,
        "benchmark_work_dir": str(work_dir(config.benchmark_work_dir)),
        "fresh_state": config.fresh_state,
        "pytorch_sdpa_backend": config.pytorch_sdpa_backend.value,
        "pytorch_rocm_fa_library": config.pytorch_rocm_fa_library,
        "pytorch_dispatch": config.pytorch_dispatch,
        "stall_gate": config.timing_policy.stall_gate,
        "stall_fallback_reason": config.timing_policy.stall_fallback_reason,
        "metrics_basic": config.metrics.basic,
        "validation": {
            "provider": config.validation.provider.value,
            "rtol": config.validation.rtol,
            "atol": config.validation.atol,
            "precision": config.validation.precision.value,
        },
    }


def deserialize_config(data: Dict[str, Any]) -> SuiteConfig:
    """Rebuild a ``SuiteConfig`` inside the PyTorch worker."""
    role = data["role"]
    val = data["validation"]
    if role == "reference":
        # SuiteConfig forbids runtime=PYTORCH + validate=pytorch; the worker
        # runs only reference helpers, never hipDNN.
        runtime = RuntimeName.HIPDNN
        validation = ValidationConfig(
            provider=ReferenceProviderName(val["provider"]),
            rtol=val["rtol"],
            atol=val["atol"],
            precision=ReferencePrecision(val["precision"]),
        )
    else:
        runtime = RuntimeName.PYTORCH
        validation = ValidationConfig()

    cfg = SuiteConfig(
        warmup_iters=data["warmup_iters"],
        warmup_ms=data["warmup_ms"],
        benchmark_iters=data["benchmark_iters"],
        min_time_ms=data["min_time_ms"],
        cache_mode=data["cache_mode"],
        rotate_buffers=data["rotate_buffers"],
        timing_block=data["timing_block"],
        seed=data["seed"],
        input_recipe=data["input_recipe"],
        verbose=data["verbose"],
        quiet=data["quiet"],
        oracle=data["oracle"],
        oracle_timeout_s=data["oracle_timeout_s"],
        autotune=data["autotune"],
        benchmark_work_dir=data["benchmark_work_dir"],
        fresh_state=data["fresh_state"],
        runtime=runtime,
        pytorch_sdpa_backend=PyTorchSdpaBackendName(data["pytorch_sdpa_backend"]),
        pytorch_rocm_fa_library=data["pytorch_rocm_fa_library"],
        pytorch_dispatch=data["pytorch_dispatch"],
        stall_gate=data["stall_gate"],
        metrics=MetricsConfig(basic=data["metrics_basic"]),
        validation=validation,
    )
    if data.get("stall_fallback_reason") is not None:
        cfg.timing_policy = replace(
            cfg.timing_policy,
            stall_fallback_reason=data["stall_fallback_reason"],
        )
    return cfg


def send_message(sock: socket.socket, payload: Dict[str, Any]) -> None:
    """Write one newline-delimited JSON message."""
    raw = (json.dumps(payload, allow_nan=False) + "\n").encode("utf-8")
    sock.sendall(raw)


def recv_message(reader: Any) -> Optional[Dict[str, Any]]:
    """Read one newline-delimited JSON message, or None on EOF."""
    line = reader.readline()
    if not line:
        return None
    return json.loads(line.decode("utf-8"))


class PyTorchWorkerError(RuntimeError):
    """Startup or protocol failure in the isolated PyTorch worker."""

    def __init__(self, message: str, *, exit_code: int = 1) -> None:
        super().__init__(message)
        self.exit_code = exit_code


class PyTorchWorker:
    """One persistent PyTorch child process shared across all graphs in a suite."""

    def __init__(self, config: SuiteConfig) -> None:
        self._config = config
        self._tmpdir: Optional[tempfile.TemporaryDirectory[str]] = None
        self._state: Optional[SelectionState] = None
        self._log_path: Optional[Path] = None
        self._log_file: Optional[Any] = None
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._sock: Optional[socket.socket] = None
        self._reader: Optional[Any] = None
        self._started = False

    @property
    def selection_state(self) -> Optional[SelectionState]:
        return self._state

    def __enter__(self) -> "PyTorchWorker":
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _log_tail(self) -> str:
        if self._log_path is None or not self._log_path.is_file():
            return "no output"
        try:
            text = self._log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return "unreadable log"
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        errors = [ln for ln in lines if "error" in ln.lower()]
        return (errors or lines or ["no output"])[-1]

    def start(self) -> None:
        """Spawn the worker process and verify PyTorch availability."""
        if self._started and self._proc is not None and self._proc.poll() is None:
            return
        self._cleanup_process()
        if self._tmpdir is None:
            self._tmpdir = tempfile.TemporaryDirectory(prefix=FRESH_STATE_PREFIX)
        root = Path(self._tmpdir.name)
        self._state = worker_selection_state(self._config, root)
        self._log_path = root / "pytorch_worker.log"
        self._log_file = open(self._log_path, "wb")

        token = secrets.token_hex(24)
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            server.bind(("127.0.0.1", 0))
            port = server.getsockname()[1]
            server.listen(1)
            server.settimeout(0.2)

            argv = [
                sys.executable,
                "-m",
                "dnn_benchmarking.cli.pytorch_worker_child",
                "--port",
                str(port),
            ]
            popen_kwargs: Dict[str, Any] = {
                "env": worker_env(self._config, self._state, token),
                "stdin": subprocess.DEVNULL,
                "stdout": self._log_file,
                "stderr": subprocess.STDOUT,
            }
            if sys.platform != "win32":
                popen_kwargs["start_new_session"] = True
            self._proc = subprocess.Popen(argv, **popen_kwargs)

            deadline = time.monotonic() + _STARTUP_TIMEOUT_S
            conn: Optional[socket.socket] = None
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    raise PyTorchWorkerError(
                        f"isolated PyTorch worker exited {self._proc.returncode} "
                        f"during startup: {self._log_tail()}"
                    )
                try:
                    conn, _ = server.accept()
                    break
                except socket.timeout:
                    continue
            if conn is None:
                raise PyTorchWorkerError(
                    f"isolated PyTorch worker timed out after {_STARTUP_TIMEOUT_S:.0f} s "
                    f"during startup: {self._log_tail()}"
                )
        except Exception:
            self._cleanup_process()
            raise
        finally:
            server.close()

        self._sock = conn
        self._sock.settimeout(_STARTUP_TIMEOUT_S)
        self._reader = self._sock.makefile("rb")
        try:
            auth = recv_message(self._reader)
            if not auth or auth.get("token") != token:
                raise PyTorchWorkerError(
                    "isolated PyTorch worker failed auth handshake"
                )
            need_gpu = RuntimeName.PYTORCH in self._config.runtimes
            need_ref = self._config.validation.provider is ReferenceProviderName.PYTORCH
            send_message(
                self._sock,
                {
                    "op": "hello",
                    "need_gpu": need_gpu,
                    "need_reference": need_ref,
                },
            )
            reply = recv_message(self._reader)
            if not reply:
                raise PyTorchWorkerError(
                    f"isolated PyTorch worker closed during handshake: {self._log_tail()}"
                )
            if not reply.get("ok"):
                raise PyTorchWorkerError(
                    reply.get("error") or "isolated PyTorch worker startup failed",
                    exit_code=int(reply.get("exit_code", 1)),
                )
        except Exception:
            self._cleanup_process()
            raise
        self._started = True

    def _request_timeout(self, config: SuiteConfig) -> Optional[float]:
        if config.oracle_timeout_s <= 0:
            return None
        return max(float(config.oracle_timeout_s), _MIN_REQUEST_TIMEOUT_S)

    def _request(self, payload: Dict[str, Any], config: SuiteConfig) -> Dict[str, Any]:
        if not self._started or self._proc is None or self._proc.poll() is not None:
            self.start()
        assert self._sock is not None and self._reader is not None
        timeout = self._request_timeout(config)
        self._sock.settimeout(timeout)
        try:
            send_message(self._sock, payload)
            reply = recv_message(self._reader)
        except (OSError, socket.timeout) as e:
            self._cleanup_process()
            raise RuntimeError(
                f"isolated PyTorch worker failed ({type(e).__name__}: {e}): "
                f"{self._log_tail()}"
            ) from e
        if reply is None:
            rc = self._proc.poll() if self._proc is not None else None
            self._cleanup_process()
            raise RuntimeError(
                f"isolated PyTorch worker exited unexpectedly (rc={rc}): "
                f"{self._log_tail()}"
            )
        kind = reply.get("kind")
        if kind == "stall_fallback":
            raise StallFallbackError(reply.get("message") or "stall gate failed")
        if not reply.get("ok"):
            raise RuntimeError(reply.get("error") or "isolated PyTorch worker error")
        return reply

    def run_engine_row(self, ctx: Any) -> ProviderEngineResult:
        """Run one ``--runtime pytorch`` row inside the isolated worker."""
        reply = self._request(
            {
                "op": "engine_row",
                "graph_path": str(ctx.graph_path),
                "config": serialize_config(ctx.config, role="engine"),
                "expected_fingerprint": ctx.input_fingerprint,
            },
            ctx.config,
        )
        return deserialize_row(reply["row"])

    def run_reference(self, ctx: Any, out_dir: Path) -> Tuple[
        Optional[ProviderEngineResult],
        Optional[Dict[int, ReferenceOutput]],
        Optional[str],
        Optional[str],
    ]:
        """Run PyTorch reference timing + outputs inside the isolated worker."""
        reply = self._request(
            {
                "op": "reference",
                "graph_path": str(ctx.graph_path),
                "config": serialize_config(ctx.config, role="reference"),
                "out_dir": str(out_dir),
                "expected_fingerprint": ctx.input_fingerprint,
            },
            ctx.config,
        )
        row = deserialize_row(reply["row"]) if reply.get("row") is not None else None
        ref_files = reply.get("reference_files")
        outputs: Optional[Dict[int, ReferenceOutput]] = None
        if ref_files is not None:
            outputs = {
                int(uid): ReferenceOutput(
                    data=None,
                    tensor_uid=int(uid),
                    device_data=None,
                    precision=info["precision"],
                    data_path=Path(info["path"]),
                )
                for uid, info in ref_files.items()
            }
        return (
            row,
            outputs,
            reply.get("reference_error"),
            reply.get("validation_skip_reason"),
        )

    def run_philox_reference(
        self, ctx: Any, dump_uid: int, dump: np.ndarray, out_dir: Path
    ) -> Tuple[Optional[Dict[int, ReferenceOutput]], Optional[CorrectnessResult]]:
        """Compute one Philox-dropout reference inside the isolated worker."""
        dump_path = out_dir / f"philox_dump_{dump_uid}.npy"
        np.save(dump_path, dump)
        reply = self._request(
            {
                "op": "philox_reference",
                "graph_path": str(ctx.graph_path),
                "config": serialize_config(ctx.config, role="reference"),
                "dump_uid": int(dump_uid),
                "dump_path": str(dump_path),
                "out_dir": str(out_dir),
            },
            ctx.config,
        )
        ref_files = reply.get("reference_files")
        outputs: Optional[Dict[int, ReferenceOutput]] = None
        if ref_files is not None:
            outputs = {
                int(uid): ReferenceOutput(
                    data=None,
                    tensor_uid=int(uid),
                    device_data=None,
                    precision=info["precision"],
                    data_path=Path(info["path"]),
                )
                for uid, info in ref_files.items()
            }
        return outputs, _deserialize_correctness(reply.get("failure"))

    def _cleanup_process(self) -> None:
        self._started = False
        if self._sock is not None:
            try:
                self._sock.settimeout(2.0)
                send_message(self._sock, {"op": "shutdown"})
            except OSError:
                pass
        if self._reader is not None:
            try:
                self._reader.close()
            except OSError:
                pass
            self._reader = None
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._proc is not None:
            try:
                self._proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=5.0)
            except OSError:
                pass
            self._proc = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None

    def close(self) -> None:
        """Stop the worker process and remove temporary worker directories."""
        self._cleanup_process()
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None

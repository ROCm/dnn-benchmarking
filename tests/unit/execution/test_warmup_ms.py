# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Unit tests for time-budgeted warmup (``--warmup-ms``)."""

from __future__ import annotations

import types
from pathlib import Path
from typing import List

import pytest

from dnn_benchmarking.cli.config_file import apply_config_file
from dnn_benchmarking.cli.parser import create_parser
from dnn_benchmarking.config.benchmark_config import SuiteConfig, TimingPolicy
from dnn_benchmarking.execution import oracle, timing
from dnn_benchmarking.execution.timing import measure


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def perf_counter(self) -> float:
        return self.now

    def advance_ms(self, ms: float) -> None:
        self.now += ms / 1000.0


def _install_fake_hip(
    monkeypatch, *, kernel_ms: float, clock: _FakeClock | None = None
):
    log: List[str] = []

    class FakeEvent:
        def record(self, stream: int) -> None:
            log.append("record")

        def synchronize(self) -> None:
            log.append("event_sync")

        def elapsed_time(self, other) -> float:
            return kernel_ms

    class FakeGate:
        def arm(self, stream: int) -> None:
            log.append("arm")

        def release(self) -> None:
            log.append("release")

        def timed_out(self) -> bool:
            return False

    class FakeBuffer:
        def __init__(self, size: int) -> None:
            pass

        def zeros(self) -> None:
            log.append("flush")
            if clock is not None:
                clock.advance_ms(5.0)

    fake = types.SimpleNamespace(
        HipEvent=FakeEvent,
        HipStallGate=FakeGate,
        DeviceBuffer=FakeBuffer,
        hip_get_device_count=lambda: 1,
        hip_device_synchronize=lambda: log.append("device_sync"),
        hip_can_use_stream_wait_value=lambda: True,
    )
    monkeypatch.setattr(timing, "hipdnn", fake)
    monkeypatch.setattr(timing, "_flush_buffers", {})
    if clock is not None:
        monkeypatch.setattr(timing, "time", clock)
    return log


def test_warmup_ms_extends_short_kernels_and_records_provenance(monkeypatch) -> None:
    log = _install_fake_hip(monkeypatch, kernel_ms=0.5)
    calls = 0

    def enqueue() -> None:
        nonlocal calls
        calls += 1

    policy = TimingPolicy(warmup_iters=2, warmup_ms=10.0, iters=3)
    m = measure(enqueue, stream=7, policy=policy)

    # 1 priming + 20 timed-path warmups (20 * 0.5 ms = 10.0 ms) + 3 timed iters
    assert m.warmup_iters == 21
    assert m.requested_warmup_iters == 2
    assert m.requested_warmup_ms == 10.0
    assert m.warmup_time_ms == pytest.approx(10.0)
    assert len(m.kernel_ms) == 3
    assert calls == 21 + 3
    assert "arm" in log


def test_warmup_ms_still_honors_minimum_warmup_iters_on_long_kernels(
    monkeypatch,
) -> None:
    _install_fake_hip(monkeypatch, kernel_ms=15.0)
    policy = TimingPolicy(warmup_iters=5, warmup_ms=25.0, iters=2)
    m = measure(lambda: None, stream=7, policy=policy)

    # 1 priming + 4 timed-path warmups = 5 total warmups (60 ms >= 25 ms).
    assert m.warmup_iters == 5
    assert m.warmup_time_ms == pytest.approx(60.0)


def test_warmup_ms_respects_max_warmup_iters_cap(monkeypatch) -> None:
    _install_fake_hip(monkeypatch, kernel_ms=0.0)
    policy = TimingPolicy(warmup_iters=2, warmup_ms=25.0, max_warmup_iters=12, iters=2)
    m = measure(lambda: None, stream=7, policy=policy)

    assert m.warmup_iters == 12
    assert len(m.kernel_ms) == 2


def test_cold_mode_warmup_ms_uses_wall_time_guard(monkeypatch) -> None:
    clock = _FakeClock()
    _install_fake_hip(monkeypatch, kernel_ms=0.01, clock=clock)
    # Each cold flush advances wall clock by 5.0 ms, so 2 warmups hit 10 ms wall
    # time instead of spinning for 1000 iterations on a 10 us kernel.
    policy = TimingPolicy(warmup_iters=2, warmup_ms=10.0, iters=2, cache_mode="cold")
    m = measure(lambda: None, stream=7, policy=policy)

    assert m.warmup_iters == 3  # 1 priming + 2 cold warmups (10 ms wall)
    assert len(m.kernel_ms) == 2


def test_block_mode_runs_warmup_ms_pre_warmup(monkeypatch) -> None:
    _install_fake_hip(monkeypatch, kernel_ms=4.0)
    policy = TimingPolicy(warmup_iters=1, warmup_ms=10.0, iters=2, timing_block=4)
    m = measure(lambda: None, stream=7, policy=policy)

    # 3 pre-warmup blocks of 4 launches = 12 ms >= 10 ms.
    assert m.warmup_time_ms == pytest.approx(12.0)
    assert m.requested_warmup_ms == 10.0
    assert m.warmup_iters == 1 + 12 + 3  # priming + pre-warmup + 1 per 3 block samples
    assert len(m.kernel_ms) == 2


def test_warmup_ms_cli_default_and_oracle_forwarding(tmp_path: Path) -> None:
    assert SuiteConfig().warmup_ms == 25.0
    assert TimingPolicy().warmup_ms == 25.0

    args = create_parser(suppress_defaults=True).parse_args(["--warmup-ms", "40"])
    apply_config_file(args)
    cfg = SuiteConfig.from_namespace(args)
    assert cfg.warmup_ms == 40.0
    assert cfg.timing_policy.warmup_ms == 40.0

    argv = oracle._pytorch_tuned_argv(tmp_path / "g.json", cfg, tmp_path / "out.json")
    idx = argv.index("--warmup-ms")
    assert argv[idx + 1] == "40.0"

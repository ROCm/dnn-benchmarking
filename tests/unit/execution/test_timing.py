# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""CPU-only tests for ``timing.measure`` driven through a fake HIP runtime."""

import sys
import types
from typing import List

import pytest

import dnn_benchmarking.execution.timing as timing_module
from dnn_benchmarking.common.exceptions import ExecutionError
from dnn_benchmarking.config.benchmark_config import TimingPolicy
from dnn_benchmarking.execution.timing import (
    StalledRegionTimer,
    StallFallbackError,
    measure,
)


class FakeClock:
    """Deterministic perf_counter: only explicit advances move time."""

    def __init__(self) -> None:
        self.now = 0.0

    def perf_counter(self) -> float:
        return self.now

    def advance_ms(self, ms: float) -> None:
        self.now += ms / 1000.0


def _install_fake_hip(
    monkeypatch,
    log: List[str],
    *,
    kernel_ms: float = 1.0,
    staged: bool = True,
    buffer_error: Exception = None,
    clock: FakeClock = None,
):
    class FakeEvent:
        # With a clock, elapsed_time is the span between the two record()
        # calls, so a missing or misplaced record changes kernel_ms.
        recorded_at = None

        def record(self, stream: int) -> None:
            log.append("record")
            if clock is not None:
                self.recorded_at = clock.now

        def synchronize(self) -> None:
            log.append("event_sync")
            if clock is not None:
                clock.advance_ms(50.0)  # waiting on the GPU is not submit time

        def elapsed_time(self, other) -> float:
            if clock is None:
                return kernel_ms
            return (other.recorded_at - self.recorded_at) * 1000.0

    class FakeGate:
        # Class-level knobs so a test can make every gate fail.
        arm_error: Exception = None
        watchdog_fired = False

        def arm(self, stream: int) -> None:
            if self.arm_error is not None:
                raise self.arm_error
            log.append("arm")

        def release(self) -> None:
            log.append("release")

        def timed_out(self) -> bool:
            return self.watchdog_fired

    class FakeBuffer:
        def __init__(self, size: int) -> None:
            if buffer_error is not None:
                raise buffer_error
            log.append(f"alloc:{size}")

        def zeros(self) -> None:
            log.append("flush")

        def __del__(self) -> None:
            log.append("free")

    fake = types.SimpleNamespace(
        HipEvent=FakeEvent,
        HipStallGate=FakeGate,
        DeviceBuffer=FakeBuffer,
        hip_get_device_count=lambda: 1,
        hip_device_synchronize=lambda: log.append("device_sync"),
        hip_can_use_stream_wait_value=lambda: staged,
    )
    monkeypatch.setattr(timing_module, "hipdnn", fake)
    monkeypatch.setattr(timing_module, "_flush_buffers", {})
    if clock is not None:
        monkeypatch.setattr(timing_module, "time", clock)
    return fake


def _enqueue(log: List[str], clock: FakeClock = None, ms: float = 0.0):
    def enqueue() -> None:
        log.append("enqueue")
        if clock is not None:
            clock.advance_ms(ms)

    return enqueue


def test_zero_warmup_still_primes_before_first_gated_enqueue(monkeypatch) -> None:
    """A first-call compile inside a stalled region never drains; measure()
    must run and drain one untimed enqueue even with warmup_iters=0."""
    log: List[str] = []
    _install_fake_hip(monkeypatch, log)

    m = measure(_enqueue(log), stream=7, policy=TimingPolicy(warmup_iters=0, iters=2))

    first_arm = log.index("arm")
    assert log.index("enqueue") < first_arm
    assert "device_sync" in log[log.index("enqueue") : first_arm]
    assert m.mode == "staged"
    assert m.warmup_iters == 1
    assert log.count("enqueue") == 3


def test_warmups_run_the_timed_path_and_are_discarded(monkeypatch) -> None:
    """After one priming enqueue (never flushed), the remaining warmups use
    the same flush + stall-gated path as timed iterations, so clocks and
    caches are in steady state when sampling starts; only timed ones are kept."""
    log: List[str] = []
    _install_fake_hip(monkeypatch, log)

    m = measure(
        _enqueue(log),
        stream=7,
        policy=TimingPolicy(warmup_iters=3, iters=2, cache_mode="cold"),
    )

    priming = log.index("enqueue")
    assert log[priming + 1] == "device_sync"
    assert "flush" not in log[: priming + 2]
    arms = [i for i, e in enumerate(log) if e == "arm"]
    assert len(arms) == 2 + 2  # 2 warmups after priming, 2 timed
    for arm in arms:
        # flush, then a full device drain, then the gate is armed.
        assert log[arm - 2 : arm] == ["flush", "device_sync"]
    assert log.count("enqueue") == 1 + 2 + 2
    assert len(m.kernel_ms) == len(m.host_ms) == 2
    assert m.warmup_iters == 3
    assert log.count(f"alloc:{timing_module._FLUSH_BYTES}") == 1
    assert m.cache_mode == "cold"


@pytest.mark.parametrize("raw", ["0", "1"])
def test_telemetry_bounds_exclude_warmups(monkeypatch, raw):
    from dnn_benchmarking.reporting.statistics import TimingInfo

    log = []
    _install_fake_hip(monkeypatch, log)
    monkeypatch.setenv("DNN_BENCH_RAW_SAMPLES", raw)
    monkeypatch.setattr(
        timing_module.time, "monotonic_ns", lambda: log.count("enqueue")
    )
    m = measure(_enqueue(log), stream=7, policy=TimingPolicy(warmup_iters=3, iters=2))
    timing = TimingInfo.from_measurement(m).to_dict()
    if raw == "1":
        assert timing["sample_window_ns"] == [3, 5]
    else:
        assert "sample_window_ns" not in timing


def test_warm_mode_never_flushes(monkeypatch) -> None:
    log: List[str] = []
    _install_fake_hip(monkeypatch, log)

    measure(_enqueue(log), stream=7, policy=TimingPolicy(warmup_iters=1, iters=3))

    assert "flush" not in log
    assert not any(e.startswith("alloc") for e in log)


@pytest.mark.parametrize(
    "ms,minimum,warmups,samples",
    [(1, 0, 200, 500), (40, 0, 51, 50), (250, 0, 10, 30), (100, 4000, 21, 40)],
)
def test_iteration_budget(monkeypatch, ms, minimum, warmups, samples):
    log = []
    _install_fake_hip(monkeypatch, log, kernel_ms=ms)
    policy = TimingPolicy(
        warmup_iters=200, iters=500, min_time_ms=minimum, iteration_budget_ms=2000
    )
    m = measure(_enqueue(log), stream=7, policy=policy)
    assert m.requested_warmup_iters == 200
    assert m.warmup_iters == warmups
    assert log.count("enqueue") == warmups + samples
    assert len(m.host_ms) == len(m.kernel_ms) == samples
    assert not m.capped


def test_iteration_budget_rejects_blocks():
    with pytest.raises(ValueError, match="--timing-block 1"):
        TimingPolicy(iteration_budget_ms=100, timing_block=4)


def test_min_time_extends_sample_count(monkeypatch) -> None:
    log: List[str] = []
    _install_fake_hip(monkeypatch, log, kernel_ms=1.0)

    m = measure(
        _enqueue(log),
        stream=7,
        policy=TimingPolicy(warmup_iters=1, iters=2, min_time_ms=5.0),
    )

    assert len(m.kernel_ms) == 5
    assert m.capped is False


@pytest.mark.parametrize("timing_block", [1, 4])  # block mode has its own loop
def test_max_iters_caps_loop_and_flags_it(monkeypatch, timing_block) -> None:
    log: List[str] = []
    _install_fake_hip(monkeypatch, log, kernel_ms=1.0)

    m = measure(
        _enqueue(log),
        stream=7,
        policy=TimingPolicy(
            warmup_iters=1,
            iters=2,
            min_time_ms=100.0,
            max_iters=3,
            timing_block=timing_block,
        ),
    )

    assert len(m.kernel_ms) == len(m.host_ms) == 3
    assert m.capped is True


def test_fixed_count_reaching_iters_is_not_capped(monkeypatch) -> None:
    log: List[str] = []
    _install_fake_hip(monkeypatch, log)

    m = measure(
        _enqueue(log),
        stream=7,
        policy=TimingPolicy(warmup_iters=1, iters=3, max_iters=3),
    )

    assert len(m.kernel_ms) == 3
    assert m.capped is False


def test_events_mode_times_exactly_one_enqueue(monkeypatch) -> None:
    """Without staging, each sample is one event pair around one enqueue:
    kernel_ms is stop minus start, and host_ms is submit time. Waiting for the
    stop event (50 ms on the fake clock) leaks into neither."""
    log: List[str] = []
    clock = FakeClock()
    _install_fake_hip(monkeypatch, log, staged=False, clock=clock)

    m = measure(
        _enqueue(log, clock, ms=2.0),
        stream=7,
        policy=TimingPolicy(warmup_iters=1, iters=3),
    )

    assert m.mode == "events"
    assert m.fallback_reason == "device does not support hipStreamWaitValue32"
    sample = ["record", "enqueue", "record", "event_sync"]
    assert log == ["enqueue", "device_sync"] + sample * 3
    assert m.host_ms == pytest.approx([2.0, 2.0, 2.0])
    assert m.kernel_ms == pytest.approx([2.0, 2.0, 2.0])


def _install_fake_torch_cuda(monkeypatch, log: List[str]) -> None:
    """torch with just what the torch timer and its flush use."""

    class Event:
        def __init__(self, enable_timing: bool = False) -> None:
            pass

        def record(self, stream) -> None:
            log.append("record")

        def synchronize(self) -> None:
            log.append("event_sync")

        def elapsed_time(self, other) -> float:
            return 1.0

    class Buffer:
        def zero_(self) -> None:
            log.append("flush")

        def __del__(self) -> None:
            log.append("free")

    cuda = types.SimpleNamespace(
        Event=Event,
        current_stream=lambda: "torch-stream",
        synchronize=lambda: log.append("device_sync"),
        empty_cache=lambda: log.append("empty_cache"),
    )

    def empty(*args, **kwargs) -> Buffer:
        log.append("alloc")
        return Buffer()

    torch = types.SimpleNamespace(cuda=cuda, uint8="uint8", empty=empty)
    monkeypatch.setitem(sys.modules, "torch", torch)


@pytest.mark.parametrize("backend", ["hip", "torch"])
def test_cold_flushes_before_every_events_mode_iteration(monkeypatch, backend) -> None:
    """Cold mode flushes and drains before every warmup and timed sample in
    events mode too (CUDA rows, hosts without stream-wait-value)."""
    log: List[str] = []
    _install_fake_hip(monkeypatch, log, staged=backend == "torch")
    if backend == "torch":
        _install_fake_torch_cuda(monkeypatch, log)

    m = measure(
        _enqueue(log),
        stream=7,
        policy=TimingPolicy(warmup_iters=3, iters=2, cache_mode="cold"),
        timer=backend,
    )

    assert m.mode == "events"
    sample = ["flush", "device_sync", "record", "enqueue", "record", "event_sync"]
    # Priming (never flushed), then 2 warmups and 2 timed samples.
    steps = [e for e in log if not e.startswith("alloc")]
    assert steps == ["enqueue", "device_sync"] + sample * 4
    assert len(m.kernel_ms) == 2


@pytest.mark.parametrize("backend", ["hip", "torch"])
def test_first_call_ms_covers_first_enqueue_and_its_sync(monkeypatch, backend) -> None:
    """The first-call cost includes the device sync: the enqueue only submits,
    the compile and the first kernel finish during the sync."""
    log: List[str] = []
    clock = FakeClock()
    fake = _install_fake_hip(monkeypatch, log, clock=clock)
    calls = []

    def enqueue() -> None:
        calls.append(1)
        clock.advance_ms(30.0 if len(calls) == 1 else 1.0)  # first call compiles

    def device_sync() -> None:
        log.append("device_sync")
        clock.advance_ms(20.0)  # the device drains the first call

    if backend == "torch":
        _install_fake_torch_cuda(monkeypatch, log)
        monkeypatch.setattr(sys.modules["torch"].cuda, "synchronize", device_sync)
    else:
        monkeypatch.setattr(fake, "hip_device_synchronize", device_sync)

    m = measure(
        enqueue, stream=7, policy=TimingPolicy(warmup_iters=2, iters=1), timer=backend
    )

    assert m.first_call_ms == pytest.approx(50.0)
    assert m.warmup_iters == 2


def test_cold_flush_allocation_failure_names_warm_mode(monkeypatch) -> None:
    log: List[str] = []
    _install_fake_hip(monkeypatch, log, buffer_error=RuntimeError("out of memory"))

    with pytest.raises(ExecutionError, match="--cache-mode warm"):
        measure(
            _enqueue(log),
            stream=7,
            policy=TimingPolicy(warmup_iters=1, iters=1, cache_mode="cold"),
        )


@pytest.mark.parametrize("backend", ["hip", "torch"])
def test_released_flush_buffer_is_freed_and_reallocated(monkeypatch, backend) -> None:
    """A tuned child must not run with the parent's 512 MiB flush buffer
    still held; the next cold loop allocates a new one."""
    log: List[str] = []
    _install_fake_hip(monkeypatch, log, staged=backend == "torch")
    if backend == "torch":
        _install_fake_torch_cuda(monkeypatch, log)
    policy = TimingPolicy(warmup_iters=0, iters=1, cache_mode="cold")

    measure(_enqueue(log), stream=7, policy=policy, timer=backend)
    assert "free" not in log

    timing_module.release_flush_buffers()

    # torch keeps freed blocks in its cache until empty_cache().
    released = ["free", "empty_cache"] if backend == "torch" else ["free"]
    assert log[-len(released) :] == released
    measure(_enqueue(log), stream=7, policy=policy, timer=backend)
    assert sum(e.startswith("alloc") for e in log) == 2


def test_flush_buffers_get_one_exit_handler_across_releases(monkeypatch) -> None:
    """Each row with --oracle releases and reallocates the buffer; the exit
    handler must not pile up, and it must free the buffer held at exit."""
    log: List[str] = []
    _install_fake_hip(monkeypatch, log)
    handlers = []
    monkeypatch.setattr(timing_module.atexit, "register", handlers.append)
    monkeypatch.setattr(timing_module, "_flush_exit_registered", False)
    policy = TimingPolicy(warmup_iters=0, iters=1, cache_mode="cold")

    for _ in range(3):
        measure(_enqueue(log), stream=7, policy=policy)
        timing_module.release_flush_buffers()
    measure(_enqueue(log), stream=7, policy=policy)

    assert len(handlers) == 1
    handlers[0]()
    assert log[-1] == "free"


def _install_fake_torch_sync_debug(monkeypatch, modes: List[str]):
    cuda = types.SimpleNamespace(
        get_sync_debug_mode=lambda: 0,
        set_sync_debug_mode=lambda mode: modes.append(mode),
    )
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))


def test_host_sync_in_torch_enqueue_falls_back_to_events(monkeypatch) -> None:
    """A syncing enqueue would deadlock the stalled stream, so measure() must
    detect it during priming and time in events mode instead."""
    log: List[str] = []
    _install_fake_hip(monkeypatch, log)
    modes: List[str] = []
    _install_fake_torch_sync_debug(monkeypatch, modes)

    def enqueue() -> None:
        log.append("enqueue")
        if modes and modes[-1] == "error":
            raise RuntimeError("called a synchronizing CUDA operation")

    m = measure(
        enqueue,
        stream=7,
        policy=TimingPolicy(warmup_iters=0, iters=2),
        torch_stream=object(),
    )

    assert m.mode == "events"
    assert m.fallback_reason.startswith("host sync in enqueue: ")
    assert "arm" not in log
    assert modes == ["error", 0]  # debug mode restored
    assert len(m.kernel_ms) == 2
    # Priming, the failed checked call, and its unchecked rerun.
    assert m.warmup_iters == 3 == log.count("enqueue") - len(m.kernel_ms)


@pytest.mark.parametrize("host_sync", [False, True])
def test_cuda_unstalled_rerun_keeps_host_sync_diagnostic(monkeypatch, host_sync):
    log: List[str] = []
    _install_fake_torch_cuda(monkeypatch, log)
    torch = sys.modules["torch"]
    torch.version = types.SimpleNamespace(cuda="13.4", hip=None)
    modes = [0]
    torch.cuda.set_sync_debug_mode = modes.append
    torch.cuda.get_sync_debug_mode = lambda: modes[-1]

    def enqueue():
        if host_sync and modes[-1] == "error":
            raise RuntimeError("test enqueue synchronizes")

    rerun = timing_module.MIXED_MODE_RERUN_REASON
    m = measure(
        enqueue,
        timer="torch",
        stream=1,
        torch_stream=object(),
        policy=TimingPolicy(iters=2, stall_gate=False, stall_fallback_reason=rerun),
    )
    assert m.mode == "events"
    assert m.fallback_reason == (
        "host sync in enqueue: test enqueue synchronizes" if host_sync else rerun
    )


def test_host_sync_in_torch_enqueue_is_recorded_in_block_mode(monkeypatch) -> None:
    """Block mode does not stall the stream, so a syncing enqueue still runs,
    but its host round-trips fall inside the block's event span: the probe's
    finding must stay on the measurement as in per-launch mode."""
    log: List[str] = []
    _install_fake_hip(monkeypatch, log)
    modes: List[str] = []
    _install_fake_torch_sync_debug(monkeypatch, modes)

    def enqueue() -> None:
        if modes and modes[-1] == "error":
            raise RuntimeError("called a synchronizing CUDA operation")

    m = measure(
        enqueue,
        stream=7,
        policy=TimingPolicy(warmup_iters=0, iters=2, timing_block=4),
        torch_stream=object(),
    )

    assert m.mode == "block"
    assert m.fallback_reason.startswith("host sync in enqueue: ")


def test_async_torch_enqueue_stays_staged(monkeypatch) -> None:
    log: List[str] = []
    _install_fake_hip(monkeypatch, log)
    modes: List[str] = []
    _install_fake_torch_sync_debug(monkeypatch, modes)

    m = measure(
        _enqueue(log),
        stream=7,
        policy=TimingPolicy(warmup_iters=0, iters=1),
        torch_stream=object(),
    )

    assert m.mode == "staged"
    assert m.fallback_reason is None
    # First call populates host caches unchecked; one more checked call.
    assert m.warmup_iters == 2
    # The probe's work drains before the first gated iteration is armed.
    assert log[:5] == ["enqueue", "device_sync", "enqueue", "device_sync", "arm"]


def test_genuine_enqueue_error_during_sync_probe_propagates(monkeypatch) -> None:
    log: List[str] = []
    _install_fake_hip(monkeypatch, log)
    _install_fake_torch_sync_debug(monkeypatch, [])
    calls = []

    def enqueue() -> None:
        calls.append(1)
        if len(calls) > 1:
            raise ExecutionError("kernel launch failed")

    with pytest.raises(ExecutionError, match="kernel launch failed"):
        measure(
            enqueue,
            stream=7,
            policy=TimingPolicy(warmup_iters=1, iters=1),
            torch_stream=object(),
        )


def test_staged_measure_success_path_ordering(monkeypatch) -> None:
    """The work is enqueued behind the armed gate, between the two records, and
    the gate is released before waiting on the stop event (else it hangs)."""
    log: List[str] = []
    _install_fake_hip(monkeypatch, log, kernel_ms=2.5)
    timer = StalledRegionTimer(stream=7)

    _, kernel_ms = timer.measure(_enqueue(log))

    assert log == ["arm", "record", "enqueue", "record", "release", "event_sync"]
    assert kernel_ms == 2.5


def test_staged_measure_releases_gate_when_enqueue_raises(monkeypatch) -> None:
    log: List[str] = []
    _install_fake_hip(monkeypatch, log)
    timer = StalledRegionTimer(stream=7)

    def boom() -> None:
        raise RuntimeError("enqueue failed")

    with pytest.raises(RuntimeError, match="enqueue failed"):
        timer.measure(boom)

    # Gate released after arm, device drained, stop event never waited on.
    assert log == ["arm", "record", "release", "device_sync"]


def test_watchdog_release_rejects_the_sample(monkeypatch) -> None:
    """A gate the watchdog released timed host gaps too: no sample is returned."""
    log: List[str] = []
    fake = _install_fake_hip(monkeypatch, log)
    fake.HipStallGate.watchdog_fired = True
    timer = StalledRegionTimer(stream=7)

    with pytest.raises(StallFallbackError, match="watchdog invalidated"):
        timer.measure(_enqueue(log))


def test_gate_that_cannot_arm_requests_fallback(monkeypatch) -> None:
    log: List[str] = []
    fake = _install_fake_hip(monkeypatch, log)
    fake.HipStallGate.arm_error = RuntimeError("unsupported stream")
    timer = StalledRegionTimer(stream=7)

    with pytest.raises(StallFallbackError, match="could not arm"):
        timer.measure(_enqueue(log))
    assert log == []  # nothing enqueued behind a gate that never armed


def test_stall_failure_in_the_loop_propagates_from_measure(monkeypatch) -> None:
    """measure() must not turn a stall failure into an events-mode row: the
    suite runner remeasures the whole graph so its rows share one mode."""
    log: List[str] = []
    fake = _install_fake_hip(monkeypatch, log)
    fake.HipStallGate.watchdog_fired = True

    with pytest.raises(StallFallbackError):
        measure(_enqueue(log), stream=7, policy=TimingPolicy(warmup_iters=1, iters=2))


def test_gate_that_cannot_be_created_requests_fallback(monkeypatch) -> None:
    """A per-row silent events fallback would mix modes inside one graph."""
    log: List[str] = []
    fake = _install_fake_hip(monkeypatch, log)

    def no_gate(self) -> None:
        raise RuntimeError("out of signal memory")

    monkeypatch.setattr(fake.HipStallGate, "__init__", no_gate)

    with pytest.raises(StallFallbackError, match="stall gate unavailable"):
        measure(_enqueue(log), stream=7, policy=TimingPolicy(warmup_iters=1, iters=1))


def test_disabled_stall_gate_times_in_events_mode(monkeypatch) -> None:
    log: List[str] = []
    _install_fake_hip(monkeypatch, log)

    m = measure(
        _enqueue(log),
        stream=7,
        policy=TimingPolicy(warmup_iters=1, iters=2, stall_gate=False),
    )

    assert m.mode == "events"
    assert "arm" not in log
    assert m.fallback_reason.startswith("stall gate failed in this graph")


def test_binding_without_watchdog_state_is_not_staged(monkeypatch) -> None:
    """Without HipStallGate.timed_out a released gate is undetectable, so the
    loop uses events mode and records why."""
    log: List[str] = []
    fake = _install_fake_hip(monkeypatch, log)
    monkeypatch.delattr(fake.HipStallGate, "timed_out")

    m = measure(_enqueue(log), stream=7, policy=TimingPolicy(warmup_iters=1, iters=1))

    assert m.mode == "events"
    assert "HipStallGate.timed_out" in m.fallback_reason


def test_missing_hipdnn_reports_hip_unavailable(monkeypatch) -> None:
    import builtins

    monkeypatch.setattr(timing_module, "hipdnn", None)
    real_import = builtins.__import__

    def blocking_import(name, *args, **kwargs):
        if name == "hipdnn_frontend":
            raise ImportError("blocked hipdnn_frontend")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocking_import)

    assert timing_module.is_hip_available() is False
    with pytest.raises(RuntimeError, match="not importable"):
        measure(lambda: None, stream=0, policy=TimingPolicy())


def test_block_timing_follows_rocke_protocol(monkeypatch) -> None:
    """timing_block=N follows rocKE time_launches / Solera measure(): every
    sample runs warmup_iters untimed executions, drains, then times N
    back-to-back executions in one event pair (elapsed / N); the first sample
    is discarded. The stall gate is skipped even where staging is available,
    because N gated enqueues can fill the HIP queue."""
    log: List[str] = []
    clock = FakeClock()
    fake = _install_fake_hip(monkeypatch, log, staged=True, clock=clock)
    elapsed = iter([40.0, 8.0, 12.0])
    fake.HipEvent.elapsed_time = lambda self, other: next(elapsed)

    m = measure(
        _enqueue(log, clock, ms=0.5),
        stream=7,
        policy=TimingPolicy(warmup_iters=2, iters=2, timing_block=4),
    )

    assert "arm" not in log
    sample = ["enqueue"] * 2 + ["device_sync", "record"]
    sample += ["enqueue"] * 4 + ["record", "event_sync"]
    priming = ["enqueue", "device_sync"]
    assert log == priming + sample * 3
    assert m.kernel_ms == [2.0, 3.0]
    assert m.host_ms == [pytest.approx(0.5), pytest.approx(0.5)]
    # One priming enqueue plus two untimed executions before each of 3 samples.
    assert (m.mode, m.timing_block, m.warmup_iters) == ("block", 4, 7)
    assert m.fallback_reason is None


def test_block_min_time_counts_every_execution_in_the_block(monkeypatch) -> None:
    """The --min-time-ms budget is device time: a block of 4 that takes 8 ms
    adds 8 ms, not its 2 ms per-execution average."""
    log: List[str] = []
    _install_fake_hip(monkeypatch, log, kernel_ms=8.0)

    m = measure(
        _enqueue(log),
        stream=7,
        policy=TimingPolicy(warmup_iters=0, iters=1, min_time_ms=9.0, timing_block=4),
    )

    assert m.kernel_ms == [2.0, 2.0]


def test_cold_cache_rejects_block_timing() -> None:
    """A flush before a block of N leaves only the first execution cold."""
    with pytest.raises(ValueError, match="--timing-block"):
        TimingPolicy(cache_mode="cold", timing_block=2)


def test_timer_measures_the_with_block(monkeypatch) -> None:
    clock = FakeClock()
    clock.advance_ms(100.0)  # elapsed is relative to entry, not the epoch
    monkeypatch.setattr(timing_module, "time", clock)

    with timing_module.Timer() as timer:
        clock.advance_ms(250.0)
    clock.advance_ms(1000.0)  # after exit: not counted

    assert timer.elapsed_ms == pytest.approx(250.0)
    assert timer.elapsed_s == pytest.approx(0.25)

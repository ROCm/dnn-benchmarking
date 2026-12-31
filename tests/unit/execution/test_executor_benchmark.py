# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""hipDNN Executor.benchmark / execute_once against a fake HIP runtime."""

import sys
import types
from typing import Any, Dict, List

import pytest

import dnn_benchmarking.execution.executor as executor_module
import dnn_benchmarking.execution.timing as timing_module
from dnn_benchmarking.common.exceptions import ExecutionError
from dnn_benchmarking.config.benchmark_config import TimingPolicy


_CAPTURE_NOTE = object()


class _Result:
    def __init__(self, message: str = "") -> None:
        self._message = message

    def is_bad(self) -> bool:
        return bool(self._message)

    def get_message(self) -> str:
        return self._message


class _Graph:
    def __init__(self, log: List[Any], fail: str = "") -> None:
        self._log = log
        self._fail = fail

    def get_execution_plan_engine_id(self) -> int:
        return 7

    def get_behavior_notes_for_engine(self, engine_id: int) -> list:
        return [_CAPTURE_NOTE] if engine_id == 7 else []

    def execute(self, handle: Any, variant_pack: Dict[int, int], ws: int) -> _Result:
        self._log.append("execute")
        return _Result(self._fail)


class _Handle:
    def __init__(self, stream: int) -> None:
        self._stream = stream

    def get_stream(self) -> int:
        return self._stream


@pytest.fixture
def hip_log(monkeypatch) -> List[Any]:
    log: List[Any] = []

    class Event:
        def record(self, stream: int) -> None:
            log.append(("record", stream))

        def synchronize(self) -> None:
            log.append("event_sync")

        def elapsed_time(self, other) -> float:
            return 0.5

    class Gate:
        def arm(self, stream: int) -> None:
            log.append(("arm", stream))

        def release(self) -> None:
            log.append("release")

        def timed_out(self) -> bool:
            return False

    hipdnn = types.SimpleNamespace(
        BehaviorNote=types.SimpleNamespace(SUPPORTS_GRAPH_CAPTURE=_CAPTURE_NOTE),
        HipEvent=Event,
        HipStallGate=Gate,
        hip_get_device_count=lambda: 1,
        hip_device_synchronize=lambda: log.append("device_sync"),
        hip_can_use_stream_wait_value=lambda: True,
    )
    monkeypatch.setattr(timing_module, "hipdnn", hipdnn)
    monkeypatch.setitem(sys.modules, "hipdnn_frontend", hipdnn)
    return log


def _executor(log: List[Any], fail: str = "", **policy) -> executor_module.Executor:
    executor = executor_module.Executor("{}", TimingPolicy(**policy))
    executor._graph = _Graph(log, fail)
    return executor


@pytest.mark.parametrize(
    "capture_note,device_support",
    [(True, True), (False, True), (None, True), (None, False)],
)
def test_benchmark_times_on_the_handle_stream(
    hip_log, monkeypatch, capture_note, device_support
) -> None:
    executor = _executor(hip_log, warmup_iters=2, warmup_ms=0.0, iters=3)
    monkeypatch.setattr(
        timing_module.hipdnn, "hip_can_use_stream_wait_value", lambda: device_support
    )
    if not capture_note:

        def notes(_engine_id):
            if capture_note is None:
                raise RuntimeError("notes unavailable")
            return []

        monkeypatch.setattr(executor._graph, "get_behavior_notes_for_engine", notes)

    m = executor.benchmark(_Handle(123), {})

    assert m.timer == "hip"
    arms = [
        entry for entry in hip_log if isinstance(entry, tuple) and entry[0] == "arm"
    ]
    if capture_note:
        assert m.mode == "staged"
        assert len(arms) == 4
        assert m.fallback_reason is None
    else:
        assert m.mode == "events"
        assert not arms
        if not device_support:
            assert m.fallback_reason == "device does not support hipStreamWaitValue32"
        else:
            expected = (
                "could not query" if capture_note is None else "does not advertise"
            )
            assert f"{expected} SUPPORTS_GRAPH_CAPTURE" in m.fallback_reason
            assert "host launch gaps" in m.fallback_reason
    assert m.kernel_ms == [0.5, 0.5, 0.5]
    assert hip_log.count("execute") == 2 + 3
    streams = {entry[1] for entry in hip_log if isinstance(entry, tuple)}
    assert streams == {123}


def test_benchmark_execution_failure_is_execution_error(hip_log) -> None:
    executor = _executor(hip_log, fail="bad kernel", iters=1)

    with pytest.raises(ExecutionError, match="bad kernel"):
        executor.benchmark(_Handle(0), {})


def test_stall_failure_is_not_wrapped_as_execution_error(hip_log, monkeypatch) -> None:
    """The suite runner remeasures a graph only on StallFallbackError; wrapping
    it in ExecutionError would turn a watchdog release into an error row."""
    executor = _executor(hip_log, iters=1)
    monkeypatch.setattr(
        timing_module.hipdnn.HipStallGate, "timed_out", lambda self: True
    )

    with pytest.raises(timing_module.StallFallbackError):
        executor.benchmark(_Handle(0), {})


def test_benchmark_without_prepare_raises() -> None:
    executor = executor_module.Executor("{}", TimingPolicy())

    with pytest.raises(ExecutionError, match="not prepared"):
        executor.benchmark(_Handle(0), {})


def test_handle_stream_change_after_prepare_raises(hip_log) -> None:
    """Reject hipDNN handle stream drift so every enqueue uses one stream."""
    executor = _executor(hip_log)
    executor._execution_stream = 123

    with pytest.raises(ExecutionError, match="stream changed"):
        executor.benchmark(_Handle(456), {})


def test_execute_once_resets_the_workspace_then_drains_the_device(hip_log) -> None:
    """A validation run must not read workspace left over from the timed loop."""
    executor = _executor(hip_log)
    executor._workspace = types.SimpleNamespace(
        zeros=lambda: hip_log.append("workspace_zeros")
    )

    executor.execute_once(_Handle(99), {})

    assert hip_log == ["workspace_zeros", "execute", "device_sync"]


def test_execute_once_sync_failure_is_execution_error(hip_log, monkeypatch) -> None:
    def failing_sync() -> None:
        raise RuntimeError("hipDeviceSynchronize: illegal address")

    monkeypatch.setattr(timing_module.hipdnn, "hip_device_synchronize", failing_sync)

    with pytest.raises(ExecutionError, match="illegal address"):
        _executor(hip_log).execute_once(_Handle(99), {})

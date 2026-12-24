# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import json
import os
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from hypothesis import example, given, settings, strategies as st
import numpy as np
import pytest

from dnn_benchmarking.config.benchmark_config import SuiteConfig
from dnn_benchmarking.execution import oracle, tuned_validation
from dnn_benchmarking.execution.timing import StallFallbackError
from dnn_benchmarking.reporting.statistics import TimingInfo
from dnn_benchmarking.reporting.suite_results import ProviderEngineResult
from dnn_benchmarking.validation import ReferenceOutput


_CHILD = r"""
import json, os, sys, time
from types import SimpleNamespace
from dnn_benchmarking.cli import cudnn_tuned_child as child
from dnn_benchmarking.execution import tuned_validation
from dnn_benchmarking.execution.gpu_ipc import IpcUnavailable
from dnn_benchmarking.execution.timing import Measurement, StallFallbackError
from dnn_benchmarking.reporting.suite_results import CorrectnessResult
from dnn_benchmarking.worker_entry import main


def record(*values):
    with open(os.environ['TEST_LOG'], 'a', encoding='utf-8') as log:
        log.write(json.dumps([os.getpid(), *values]) + '\n')

reserved = 0



def cleanup():
    assert not handles
    record('cache-released')


def create_handle():
    handle = object()
    handles.add(handle)
    return handle


def measure(args, graph, infos, input_data, frontend, handle, validation, persistent):
    assert handles == {handle}
    record('request', graph['name'], os.environ.get('CUDA_VISIBLE_DEVICES'))
    os.write(1, b'{"native stdout": "not a reply"}\n')
    global reserved
    reserved = 512 if graph['name'] == 'retire' else 0
    fault = graph.get('fault')
    if fault == 'crash':
        print('RuntimeError: native crash', file=sys.stderr, flush=True)
        os._exit(17)
    if fault == 'timeout':
        time.sleep(60)
    if fault == 'stall':
        raise StallFallbackError('watchdog released the stream')
    if fault:
        raise RuntimeError(fault)
    verdict = None
    if validation is not None:
        assert validation.references[1].data.item() == 1
        verdict = CorrectnessResult(tolerance_match=True, rtol=0.0, atol=0.0)
    from dataclasses import asdict
    return dict(
        measurement=asdict(Measurement(
            kernel_ms=[0.5], host_ms=[0.1], mode='staged', timer='torch',
            cache_mode='warm', warmup_iters=1, first_call_ms=2.0,
        )),
        selection={'plan_index': 3}, tuning_available=True,
        build_ms=0.25, workspace_bytes=0,
        correctness=asdict(verdict) if verdict is not None else None,
    )


open_references = tuned_validation.open_references


def open_refs(stack, root, specs, **kwargs):
    if any('ipc' in spec for spec in specs.values()):
        record('ipc-failed')
        raise IpcUnavailable('import failed')
    return open_references(stack, root, specs, **kwargs)


handles = set()
child.require_cuda_frontend = lambda: SimpleNamespace(
    create_handle=create_handle, destroy_handle=handles.remove,
)
child._measure = measure
sys.modules['torch'] = SimpleNamespace(cuda=SimpleNamespace(
    is_initialized=lambda: True, empty_cache=cleanup, synchronize=lambda: None,
    memory_reserved=lambda: reserved,
))
tuned_validation.open_references = open_refs
main()
"""


@contextmanager
def _worker_scope(root):
    log = root / "events.jsonl"
    pool = oracle.TunedWorkerPool()
    processes = []
    popen = subprocess.Popen

    def launch(argv, **kwargs):
        if argv[:3] != [sys.executable, "-m", "dnn_benchmarking.worker_entry"]:
            return popen(argv, **kwargs)
        proc = popen([sys.executable, "-c", _CHILD, *argv[3:]], **kwargs)
        processes.append(proc)
        return proc

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(subprocess, "Popen", launch)
        patch.setenv("TEST_LOG", str(log))
        patch.setenv("CUDA_VISIBLE_DEVICES", "0")
        try:
            yield pool, processes, log, patch
        finally:
            pool.close()
    assert all(proc.poll() is not None for proc in processes)


def _run(root, pool, name, *, fault=None, fresh=False, timeout=10, references=None):
    graph = root / "g.json"
    graph.write_text(
        json.dumps({"name": name, "nodes": [{}], "tensors": [], "fault": fault})
    )
    row = ProviderEngineResult("cudnn", None, "success")
    ootb = TimingInfo(
        mode="staged", timer="torch", warmup_iters=1, samples=3, first_call_ms=9.0
    )
    row.ootb.timing = ootb
    oracle.run_cudnn_tuned(
        row=row,
        graph_path=graph,
        config=SuiteConfig(
            runtime="cudnn", oracle_timeout_s=timeout, fresh_state=fresh
        ),
        validate_philox=None,
        rotate_count=1,
        reference_outputs=references,
        pool=pool,
    )
    assert row.status == "success" and row.ootb.timing is ootb
    return row


def _events(log):
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


@settings(max_examples=5, deadline=None)
@given(name=st.text(max_size=64), change_device=st.booleans(), fresh=st.booleans())
@example(name='line\n"quoted" é', change_device=False, fresh=False)
@example(name="fresh", change_device=False, fresh=True)
@example(name="device", change_device=True, fresh=False)
def test_framing_and_worker_key(name, change_device, fresh):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        with _worker_scope(root) as (pool, processes, log, patch):
            first = _run(root, pool, name)
            assert first.oracle.selection == {"plan_index": 3}
            if change_device:
                patch.setenv("CUDA_VISIBLE_DEVICES", "1")
            second = _run(root, pool, name[::-1], fresh=fresh)
            assert second.oracle.selection == {"plan_index": 3}
            events = _events(log)
            pid1, pid2 = events[0][0], events[2][0]
            assert (pid1 != pid2) is (change_device or fresh)
            assert events == [
                [pid1, "request", name, "0"],
                [pid1, "cache-released"],
                [pid2, "request", name[::-1], "1" if change_device else "0"],
                [pid2, "cache-released"],
            ]
        assert processes[-1].returncode == 0


@pytest.mark.parametrize(
    "cuda,hip,fresh,reuse",
    [
        ("13.0", None, False, True),
        (None, "7.0", False, False),
        ("13.0", None, True, False),
    ],
    ids=["cuda", "rocm", "cuda-fresh-state"],
)
def test_pytorch_tuned_process_reuse(tmp_path, monkeypatch, cuda, hip, fresh, reuse):
    version = SimpleNamespace(cuda=cuda, hip=hip)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(version=version))
    module = "dnn_benchmarking.cli.pytorch_tuned_child"
    popen = subprocess.Popen
    script = """
import json, sys
from pathlib import Path

def record(path):
    Path(path).write_text(sys.argv[1], encoding="utf-8")

if len(sys.argv) > 2:
    record(sys.argv[2])
else:
    for line in sys.stdin:
        request = json.loads(line)
        (path,) = json.loads(Path(request["argv_file"]).read_text(encoding="utf-8"))
        record(path)
        print('{"returncode": 0}', flush=True)
"""
    launches = []

    def launch(argv, **kwargs):
        worker = [sys.executable, "-m", "dnn_benchmarking.worker_entry", module]
        child = [sys.executable, "-m", module]
        if argv[:4] == worker or argv[:3] == child:
            launches.append(len(launches))
            args = [] if argv[:4] == worker else argv[3:]
            return popen(
                [sys.executable, "-c", script, str(launches[-1]), *args], **kwargs
            )
        return popen(argv, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", launch)
    config = SuiteConfig(fresh_state=fresh, benchmark_work_dir=str(tmp_path / "work"))
    pool = oracle.TunedWorkerPool()
    identities = []
    try:
        for index in range(2):
            output = tmp_path / f"graph-{index}"
            argv = [sys.executable, "-m", module, str(output)]
            with oracle._tuned_run(pool, argv, 10, config, tmp_path) as proc:
                assert proc.returncode == 0
            identities.append(output.read_text(encoding="utf-8"))
    finally:
        pool.close()
    assert identities == (["0", "0"] if reuse else ["0", "1"])


_STICKY = st.sampled_from(
    [
        "CUDA_ERROR_MISALIGNED_ADDRESS (716)",
        "CUDA driver error 700",
        "hipErrorIllegalAddress",
    ]
)


@settings(max_examples=3, deadline=None)
@given(fault=_STICKY)
@example(fault="crash")
@example(fault="timeout")
@example(fault="CUDA out of memory")
@example(fault="HIP out of memory")
@example(fault="stall")
def test_failed_graph_retires_worker(fault):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        with _worker_scope(root) as (pool, processes, log, _):
            assert _run(root, pool, "first").oracle is not None
            old = processes[0]
            if fault == "stall":
                with pytest.raises(
                    StallFallbackError, match="watchdog released the stream"
                ):
                    _run(root, pool, "failure", fault=fault)
            else:
                failure = _run(root, pool, "failure", fault=fault, timeout=1)
                expected = {
                    "crash": "tuned cuDNN child exited 17: RuntimeError: native crash",
                    "timeout": "tuned cuDNN child timed out after 1 s (--oracle-timeout)",
                }.get(fault, f"RuntimeError: {fault}")
                assert failure.oracle is None
                assert failure.oracle_error == f"RuntimeError: {expected}"
            assert old.poll() is not None
            assert _run(root, pool, "last").oracle is not None
            requests = [event[0] for event in _events(log) if event[1] == "request"]
            first_pid, failed_pid, last_pid = requests
            assert first_pid == failed_pid != last_pid


def test_ipc_failure_restarts_before_host_fallback(tmp_path):
    def stage(stack, root, references, *, host_uids):
        return {1: {"ipc": {}, "precision": "native"}}

    with _worker_scope(tmp_path) as (pool, processes, log, patch):
        patch.setattr(tuned_validation, "stage_references", stage)
        row = _run(
            tmp_path, pool, "ipc", references={1: ReferenceOutput(np.ones(1), 1)}
        )
        assert row.oracle_error is None
        assert row.oracle.correctness.passed
        assert len(processes) == 2 and processes[0].poll() is not None
        events = _events(log)
        ipc_pid, host_pid = events[0][0], events[1][0]
        assert ipc_pid != host_pid
        assert events == [
            [ipc_pid, "ipc-failed"],
            [host_pid, "request", "ipc", "0"],
            [host_pid, "cache-released"],
        ]


def test_worker_with_reserved_memory_retires_after_success(tmp_path):
    with _worker_scope(tmp_path) as (pool, processes, _, _):
        assert _run(tmp_path, pool, "retire").oracle is not None
        assert processes[0].poll() is not None
        assert _run(tmp_path, pool, "last").oracle is not None
        assert len(processes) == 2

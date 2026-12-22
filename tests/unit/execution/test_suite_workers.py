# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Suite worker lifecycle tests with real processes and fake GPU kernels."""

import io
import json
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from dnn_benchmarking.cli import runtimes
from dnn_benchmarking.cli.main import _configure_work_dir
from dnn_benchmarking.cli.parser import create_parser
from dnn_benchmarking.cli.suite_runner_cli import _Terminated
from dnn_benchmarking.common.exceptions import UnsupportedGraphError
from dnn_benchmarking.config.benchmark_config import SuiteConfig
from dnn_benchmarking.execution import suite_runner, worker_process
from dnn_benchmarking.execution.oracle import run_hipdnn_tuned
from dnn_benchmarking.execution.pytorch_worker import PyTorchWorker
from dnn_benchmarking.execution.timing import _flush_buffers
from dnn_benchmarking.graph.loader import GraphLoader
from dnn_benchmarking.reporting.reporter import Reporter
from dnn_benchmarking.reporting.statistics import TimingInfo
from dnn_benchmarking.reporting.suite_results import ProviderEngineResult


# Replace GPU work only; launch the real worker and tuned child entry points.
_CHILD = r"""
import json, os, runpy, sys, time, types
from pathlib import Path
from dataclasses import asdict
import numpy as np
from dnn_benchmarking.cli import hipdnn_tuned_child as hip, pytorch_worker_child as pt
from dnn_benchmarking.execution import suite_runner as runner
from dnn_benchmarking.execution.timing import Measurement, StallFallbackError
from dnn_benchmarking.reporting.statistics import BenchmarkStats, TimingInfo
from dnn_benchmarking.reporting.suite_results import ProviderEngineResult
from dnn_benchmarking.validation import ReferenceOutput

state = Path(os.environ['MIOPEN_USER_DB_PATH'])
module = sys.argv[1]
mode = 'hipdnn' if module.endswith('hipdnn_tuned_child') else 'pytorch'
tuned = not module.endswith('pytorch_worker_child')
sys.modules['torch'] = types.SimpleNamespace(
    backends=types.SimpleNamespace(cudnn=types.SimpleNamespace(benchmark=False)),
    cuda=types.SimpleNamespace(is_available=lambda: False, is_initialized=lambda: False),
)
sys.modules['dnn_benchmarking.execution.pytorch_ops'] = types.SimpleNamespace(get_unsupported_operations=lambda graph: [])
pt.is_amdsmi_available = pt._check_torch_gpu = pt._check_reference_provider = lambda *a: None

def sample(policy):
    return Measurement(kernel_ms=[0.5] * policy.iters, host_ms=[0.1] * policy.iters,
        mode='staged' if policy.stall_gate else 'events', timer='hip', cache_mode=policy.cache_mode,
        warmup_iters=policy.warmup_iters, first_call_ms=7.5, fallback_reason=policy.stall_fallback_reason)

solver_cache = {}

def record(graph, policy, role):
    record_file = state / 'gpu.ufdb.txt'
    before = record_file.read_text() if record_file.exists() else None
    perf_file = state / 'gpu.udb'
    prior_perf = perf_file.read_text() if perf_file.exists() else None
    assert prior_perf == before
    cached = solver_cache.get('same-problem')
    assert cached in (None, before) if tuned else cached == before
    with open(os.environ['TEST_WORKERS_LOG'], 'a') as f:
        f.write(json.dumps([os.getpid(), mode, tuned, role, graph, str(state), before, asdict(policy)]) + '\n')
    record_file.write_text(f'{mode}/{tuned}')
    perf_file.write_text(f'{mode}/{tuned}')
    solver_cache['same-problem'] = f'{mode}/{tuned}'
    if graph == 'stall' and mode == 'hipdnn' and policy.stall_gate:
        raise StallFallbackError('GPU watchdog')
    if graph == 'pytorch-stall' and mode == 'pytorch' and tuned and policy.stall_gate:
        raise StallFallbackError('GPU watchdog')
    if graph == 'timeout' and tuned:
        time.sleep(60)
    return sample(policy)

def pt_row(ctx, role):
    assert sys.modules['torch'].backends.cudnn.benchmark == tuned
    m = record(ctx.graph_path.stem, ctx.config.timing_policy, role)
    row = ProviderEngineResult('pytorch', None, 'success', role=role)
    row.ootb.timing = TimingInfo.from_measurement(m)
    row.ootb.gpu_kernel_stats = BenchmarkStats.from_timings(m.kernel_ms)
    return row, None

def reference(ctx):
    row, _ = pt_row(ctx, 'reference')
    ctx.reference_outputs = {2: ReferenceOutput(np.ones(4), 2, precision='float64')}
    return row

def hip_row(args, handle, validation):
    assert args.engine == 1
    m = record(args.graph.stem, args.timing_policy, 'engine')
    correctness = None
    if validation is not None:
        outputs = types.SimpleNamespace(get_output_data=lambda uid: np.ones(4))
        loader = hip.GraphLoader()
        infos = loader.extract_tensor_info(loader.load_json(args.graph))
        correctness = asdict(validation.check(outputs, infos))
    return dict(measurement=asdict(m), build_ms=2.5, workspace_bytes=256,
        tuning_available=True, correctness=correctness)

runner._run_pytorch_row = pt_row
runner._prepare_references = reference
hip.initialize_pip_rocm_runtime = lambda: None
hip._measure = hip_row
sys.modules['hipdnn_frontend'] = types.SimpleNamespace(
    Handle=object, destroy_handle=lambda handle: None,
    set_engine_plugin_paths=lambda paths, mode: None,
    PluginLoadingMode=types.SimpleNamespace(ABSOLUTE=0),
)
if mode == 'hipdnn':
    sys.exit(hip.main(sys.argv[2:]))
elif tuned and sys.argv[2:3] == ['serve_stdin']:
    from dnn_benchmarking.cli import runtimes
    runtimes._check_torch_gpu = lambda *a: None
    from dnn_benchmarking.worker_entry import main
    main()
elif tuned:
    from dnn_benchmarking.cli import runtimes
    runtimes._check_torch_gpu = lambda *a: None
    sys.argv = sys.argv[1:]
    runpy.run_module(module, run_name='__main__')
else:
    pt.main(sys.stdout)
"""


@pytest.mark.parametrize("validation", [False, True], ids=["timing", "validation"])
@pytest.mark.parametrize("fresh", [False, True], ids=["kept", "fresh"])
def test_mixed_suite_keeps_tuned_and_ootb_state_separate(
    tmp_path, monkeypatch, validation, fresh
):
    work = tmp_path / "work"
    tuned_plugin = tmp_path / "plugins"
    tuned_plugin.mkdir()
    log = tmp_path / "requests.jsonl"
    monkeypatch.setenv("TEST_WORKERS_LOG", str(log))
    monkeypatch.setenv("MIOPEN_FIND_MODE", "5")
    monkeypatch.delenv("HIPDNN_FORCE_BENCHMARKING", raising=False)
    monkeypatch.setenv("PYTORCH_TUNABLEOP_TUNING", "0")
    launches = []
    launch = subprocess.Popen
    modules = {
        "dnn_benchmarking.cli.hipdnn_tuned_child",
        "dnn_benchmarking.cli.pytorch_tuned_child",
        "dnn_benchmarking.cli.pytorch_worker_child",
    }

    def launch_child(argv, **kwargs):
        if len(argv) < 3 or argv[:2] != [sys.executable, "-m"]:
            return launch(argv, **kwargs)
        child_args = (
            argv[3:] if argv[2] == "dnn_benchmarking.worker_entry" else argv[2:]
        )
        if child_args[0] not in modules:
            return launch(argv, **kwargs)
        proc = launch([sys.executable, "-c", _CHILD, *child_args], **kwargs)
        launches.append((child_args[0], proc))
        return proc

    monkeypatch.setattr(worker_process.subprocess, "Popen", launch_child)
    ootb_solver_cache = {}

    def fake_hipdnn_row(ctx, *args, **kwargs):
        db = Path(os.environ["MIOPEN_USER_DB_PATH"])
        assert os.environ.get("HIPDNN_FORCE_BENCHMARKING") != "1"
        previous = ootb_solver_cache.get("same-problem")
        for filename in ("gpu.ufdb.txt", "gpu.udb"):
            record = db / filename
            assert (record.read_text() if record.exists() else None) == previous
            record.write_text("hipdnn/False")
        ootb_solver_cache["same-problem"] = "hipdnn/False"
        row = ProviderEngineResult("hipdnn", 1, "success")
        row.ootb.timing = TimingInfo(
            mode="staged" if ctx.config.timing_policy.stall_gate else "events",
            timer="hip",
            samples=3,
            warmup_iters=2,
            first_call_ms=4.0,
        )
        if validation:
            ctx.prepare_references()
            assert suite_runner._hipdnn_buffer_device(ctx.reference_outputs) is None
            suite_runner._validate_row(
                row,
                ctx,
                type(
                    "Outputs", (), {"get_output_data": lambda self, uid: np.ones(4)}
                )(),
            )
        with log.open("a") as stream:
            stream.write(
                json.dumps(
                    [
                        os.getpid(),
                        "hipdnn",
                        False,
                        "engine",
                        ctx.graph_path.stem,
                        str(db),
                        previous,
                        {"stall_gate": ctx.config.timing_policy.stall_gate},
                    ]
                )
                + "\n"
            )
        return row

    monkeypatch.setattr(runtimes, "_create_hipdnn_handle", lambda *a: object())
    monkeypatch.setattr(
        runtimes,
        "_load_hipdnn_bindings",
        lambda: (
            type("Hip", (), {"destroy_handle": staticmethod(lambda handle: None)}),
            None,
        ),
    )
    monkeypatch.setattr(suite_runner, "run_single_provider_engine", fake_hipdnn_row)
    flags = ["--validate", "pytorch"] if validation else ["--runtime", "hipdnn,pytorch"]
    args = create_parser().parse_args(
        [
            *flags,
            "--oracle",
            "-e",
            "1",
            "--plugin-path",
            str(tuned_plugin),
            "--warmup",
            "2",
            "--iters",
            "3",
            "--benchmark-work-dir",
            str(work),
            "--oracle-timeout",
            "2",
            *(["--fresh-state"] if fresh else []),
        ]
    )
    config = suite_runner.SuiteConfig.from_namespace(args)
    for var in (
        "HIPDNN_CACHE_DIR",
        "MIOPEN_USER_DB_PATH",
        "XDG_CACHE_HOME",
        "MIOPEN_CUSTOM_CACHE_DIR",
        "AMD_COMGR_CACHE_DIR",
    ):
        monkeypatch.setenv(var, os.environ.get(var, str(tmp_path / "inherited")))
    loader = GraphLoader()
    graph = {
        "name": "g",
        "nodes": [{"type": "PointwiseAttributes", "outputs": {"out": 2}}],
        "tensors": [
            {"uid": 2, "name": "y", "dims": [4], "strides": [1], "data_type": "float"}
        ],
    }
    with ExitStack() as resources:
        for directory in _configure_work_dir(args, tuned_child=False):
            resources.callback(directory.cleanup)
        parent_db = Path(os.environ["MIOPEN_USER_DB_PATH"])
        run = runtimes.start_runtime(config, Reporter(output=io.StringIO()), resources)
        # Run the same problem in a tuned child before any OOTB hipDNN
        # pass. A path mix-up would seed both DBs in the suite process's state.
        graph_path = tmp_path / "first.json"
        graph_path.write_text(json.dumps(graph))
        seed_row = ProviderEngineResult("hipdnn", 1, "success")
        run_hipdnn_tuned(
            row=seed_row,
            graph_path=graph_path,
            graph_name="g",
            engine_id=1,
            plugin_path=tuned_plugin,
            config=config,
            validate_philox=None,
        )
        assert seed_row.oracle is not None and seed_row.oracle_error is None
        pid, runtime, tuned, _, _, state, prior, _ = json.loads(log.read_text())
        assert (runtime, tuned, prior) == ("hipdnn", True, None)
        assert pid != os.getpid()
        for filename in ("gpu.ufdb.txt", "gpu.udb"):
            if not fresh:
                assert (Path(state) / filename).read_text() == "hipdnn/True"
            else:
                assert not Path(state).exists()
            assert not (parent_db / filename).exists()
        names = ["first", "stall", "timeout", "last"]
        if not fresh:
            names.insert(1, "pytorch-stall")
        for name in names:
            path = tmp_path / f"{name}.json"
            path.write_text(json.dumps(graph))
            result = run(path, graph, loader.extract_tensor_info(graph))
            assert result.error is None
            assert len(result.results) == 2
            for row in result.results:
                assert row.status == "success", row
                if name == "timeout":
                    assert row.oracle is None and "timed out" in row.oracle_error
                    continue
                assert row.oracle_error is None, row
                assert row.oracle.gpu_kernel_stats.median_ms == 0.5
                assert row.oracle.timing.first_call_ms == 7.5
                assert row.oracle.timing.samples == 3
                assert row.oracle.timing.warmup_iters == 2
                assert row.oracle.timing.mode == (
                    "events" if name in {"stall", "pytorch-stall"} else "staged"
                )
                if validation and row.runtime == "hipdnn":
                    assert row.verdict == "passed" and row.oracle.correctness.passed
        ootb = [
            proc for module, proc in launches if module.endswith("pytorch_worker_child")
        ]
        hip_children = [
            proc for module, proc in launches if module.endswith("hipdnn_tuned_child")
        ]
        pt_children = [
            proc for module, proc in launches if module.endswith("pytorch_tuned_child")
        ]
        assert len(ootb) == 1 and ootb[0].poll() is None
        assert all(proc.poll() is not None for proc in hip_children)
        if fresh:
            assert all(proc.poll() is not None for proc in pt_children)
        else:
            assert [proc.poll() is None for proc in pt_children] == [False, False, True]
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        ootb_hipdnn = [row for row in rows if row[1:3] == ["hipdnn", False]]
        assert ootb_hipdnn[0][6] is None
        assert all(row[6] == "hipdnn/False" for row in ootb_hipdnn[1:])
        rows = [row for row in rows if row[0] != os.getpid()]
        by_mode = {(mode, tuned) for _, mode, tuned, *_ in rows}
        assert by_mode == {("hipdnn", True), ("pytorch", True), ("pytorch", False)}
        dbs = {Path(row[5]) for row in rows}
        for mode, tuned in by_mode:
            group = [r for r in rows if r[1:3] == [mode, tuned]]
            if tuned and (fresh or mode == "hipdnn"):
                assert len({r[0] for r in group}) == len(group)
            elif tuned:
                pids = {r[4]: r[0] for r in group}
                attempts = [r[0] for r in group if r[4] == "pytorch-stall"]
                assert attempts == [pids["first"], pids["stall"]]
                assert pids["timeout"] == pids["stall"] != pids["last"]
            else:
                assert len({r[0] for r in group}) == 1
            assert group[0][6] is None
            if fresh and tuned:
                assert len({r[5] for r in group}) == len(group)
                assert all(r[6] is None for r in group)
            else:
                assert len({r[5] for r in group}) == 1
                assert all(r[6] == f"{mode}/{tuned}" for r in group[1:])
            if not fresh:
                assert (
                    Path(group[0][5]).parents[1]
                    == work / ("tuned" if tuned else "ootb") / mode
                )
        assert parent_db not in dbs
        assert (parent_db / "gpu.ufdb.txt").read_text() == "hipdnn/False"
    assert ootb[0].poll() == 0
    assert all(proc.poll() is not None for _, proc in launches)
    assert all(db.exists() != fresh for db in {*dbs, parent_db})


@pytest.mark.parametrize("timeout", [False, True], ids=["crash", "timeout"])
def test_failed_request_restarts_child(monkeypatch, capsys, timeout):
    program = r"""
import os, sys, time
from dnn_benchmarking.execution.worker_process import serve
def dispatch(req):
    if req.get('fail'):
        print('native failure', file=sys.stderr, flush=True)
        if req['hang']:
            time.sleep(60)
        os._exit(17)
    return {'pid': os.getpid()}
serve(dispatch, sys.stdout)
"""

    cleanup_error = f"cleanup after child failure (timeout={timeout})"

    def fail_cleanup():
        raise RuntimeError(cleanup_error)

    worker = worker_process.WorkerProcess(
        "unused", "test worker", lambda root: dict(os.environ), before_stop=fail_cleanup
    )
    monkeypatch.setattr(worker, "_argv", [sys.executable, "-c", program])
    try:
        old = worker.request({}, 10)["pid"]
        with pytest.raises(worker_process.WorkerError, match="native failure"):
            worker.request({"fail": True, "hang": timeout}, 1)
        assert cleanup_error in capsys.readouterr().err
        assert worker.request({}, 10)["pid"] != old
    finally:
        worker.close()
    assert not worker.root.exists()


@pytest.fixture
def worker_module(tmp_path, monkeypatch):
    pythonpath = [str(tmp_path)]
    if os.environ.get("PYTHONPATH"):
        pythonpath.append(os.environ["PYTHONPATH"])
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(pythonpath))

    def install(source):
        (tmp_path / "fake_worker.py").write_text(source, encoding="utf-8")
        return "fake_worker"

    return install


def test_worker_redirects_startup_and_request_output(worker_module):
    module = worker_module(
        """
import os
import sys
os.write(1, b'native startup\\n')
print('python startup', flush=True)
from dnn_benchmarking.execution.worker_process import serve

def dispatch(req):
    os.write(1, b'native dispatch\\n')
    if req.get('unencodable'):
        return {'result': object()}
    return {'pid': os.getpid()}

def main(reply):
    serve(dispatch, reply)
    print('clean EOF', flush=True)
"""
    )
    worker = worker_process.WorkerProcess(
        module, "test worker", lambda _: dict(os.environ)
    )
    try:
        pid = worker.request({}, 10)["pid"]
        with pytest.raises(worker_process.WorkerError, match="TypeError"):
            worker.request({"unencodable": True}, 10)
        assert worker.request({}, 10)["pid"] == pid
        log = worker.root / "worker.log"
        assert {"native startup", "python startup", "native dispatch"} <= set(
            log.read_text().splitlines()
        )
        proc = worker._proc
        worker._stop()
        assert proc.returncode == 0
        assert "clean EOF" in log.read_text().splitlines()
    finally:
        worker.close()


@pytest.mark.parametrize("interruption", [KeyboardInterrupt, _Terminated])
def test_failed_shutdown_cleanup_preserves_interruption(
    worker_module, monkeypatch, interruption
):
    module = worker_module(
        """
from dnn_benchmarking.execution.worker_process import serve

def main(reply):
    serve(lambda req: {}, reply)
"""
    )
    original = interruption()

    def interrupt(*args, **kwargs):
        raise original

    def fail_cleanup():
        raise RuntimeError("cleanup after interruption")

    worker = worker_process.WorkerProcess(
        module, "test worker", lambda _: dict(os.environ), before_stop=fail_cleanup
    )
    try:
        worker.request({}, 10)
        proc = worker._proc
        monkeypatch.setattr(worker._responses, "get", interrupt)

        with pytest.raises(interruption) as failure:
            worker.request({}, 10)

        assert failure.value is original
        assert proc.poll() is not None
    finally:
        worker.close()


def test_worker_restarts_after_idle_exit(worker_module):
    module = worker_module(
        """
import os
from dnn_benchmarking.execution.worker_process import serve

def main(reply):
    serve(lambda req: {'pid': os.getpid()}, reply)
"""
    )
    worker = worker_process.WorkerProcess(
        module, "test worker", lambda _: dict(os.environ)
    )
    try:
        pid = worker.request({}, 10)["pid"]
        worker._proc.kill()
        worker._proc.wait(timeout=10)
        assert worker.request({}, 10)["pid"] != pid
    finally:
        worker.close()


@pytest.mark.parametrize("kill", [False, True], ids=["graceful", "timeout"])
def test_worker_teardown_bounds_unresponsive_child(monkeypatch, kill):
    worker = worker_process.WorkerProcess("unused", "test worker", lambda _: {})
    proc = Mock()
    proc.poll.return_value = None
    proc.wait.side_effect = subprocess.TimeoutExpired("worker", 5)
    monkeypatch.setattr(worker, "_proc", proc)
    terminate = Mock()
    monkeypatch.setattr(worker_process, "_kill_tree", terminate)

    if kill:
        with pytest.raises(worker_process.WorkerError, match="timed out"):
            worker.request({}, 0.01)
    worker.close()

    assert [wait.kwargs["timeout"] for wait in proc.wait.call_args_list] == (
        [5] if kill else [15, 5]
    )
    terminate.assert_called_once_with(proc)
    assert not worker.root.exists()


@pytest.fixture
def pytorch_rpc(worker_module, tmp_path):
    module = worker_module(
        """
import os
import sys
from types import SimpleNamespace

import numpy as np
from dnn_benchmarking.cli import pytorch_worker_child as child
from dnn_benchmarking.common.exceptions import UnsupportedGraphError
from dnn_benchmarking.reporting.statistics import BenchmarkStats
from dnn_benchmarking.reporting.suite_results import CorrectnessResult, ProviderEngineResult
from dnn_benchmarking.validation import ReferenceOutput

def philox(ctx, provider, dumps):
    dump = dumps[7] - dumps[8]
    if dump.size == 0:
        return None, CorrectnessResult(False, 0.01, 0.001, error_message='Empty dump')
    return {3: ReferenceOutput(dump + 2, 3, precision='native')}, None

def row(ctx, role):
    if ctx.graph_name == 'crash':
        print('worker crashed', file=sys.stderr, flush=True)
        os._exit(17)
    result = ProviderEngineResult('pytorch', None, 'success', role=role)
    result.ootb.host_stats = BenchmarkStats.from_timings([0.25, 0.5, 0.75])
    result.ootb.correctness = CorrectnessResult(True, 0.01, 0.001, n_total=4)
    result.ootb.dispatch = {'sdpa_backend': 'math', 'kernels': [{'name': 'sdpa'}]}
    result.clocks_after = {'sclk_mhz': 1700}
    return result, None

child.is_amdsmi_available = lambda: False
child.runner._philox_reference = philox
child.runner._reference_provider = lambda config, graph: (object(), None)
child.runner._run_pytorch_row = row
sys.modules['dnn_benchmarking.execution.pytorch_ops'] = SimpleNamespace(
    get_unsupported_operations=lambda graph: []
)
main = child.main
"""
    )
    config = SuiteConfig(benchmark_work_dir=str(tmp_path), fresh_state=True)
    worker = PyTorchWorker(config)
    worker.process._argv[-1] = module
    try:
        yield worker, config
    finally:
        worker.close()


@pytest.mark.parametrize("state", ["not-started", "exited", "release-error"])
def test_pytorch_reference_release_preserves_worker_state(
    worker_module, tmp_path, capsys, state
):
    module = worker_module(
        """
from dnn_benchmarking.execution.worker_process import serve

def dispatch(req):
    if req["op"] == "release_references":
        raise RuntimeError("could not free reference")
    return {"cuda": False}

def main(reply):
    serve(dispatch, reply)
"""
    )
    config = SuiteConfig(benchmark_work_dir=str(tmp_path), fresh_state=True)
    worker = PyTorchWorker(config)
    worker.process._argv[-1] = module
    closed = []
    try:
        if state != "not-started":
            worker.check(gpu=False, reference=False)
            if state == "exited":
                worker.process._proc.kill()
                worker.process._proc.wait(timeout=10)
        proc = worker.process._proc
        worker._exports_active = True
        worker._reference_views.callback(closed.append, True)

        worker.release_references()

        assert closed == [True]
        assert worker.process._proc is proc
        if state == "release-error":
            assert "could not free reference" in capsys.readouterr().err
            assert not worker.check(gpu=False, reference=False)
    finally:
        worker.close()


def test_pytorch_worker_rebuilds_inputs_from_spec(tmp_path, monkeypatch, pytorch_rpc):
    from dnn_benchmarking.execution.buffer_manager import (
        input_fingerprint,
        make_input_spec,
    )
    from dnn_benchmarking.graph.loader import GraphLoader

    worker, config = pytorch_rpc
    path = tmp_path / "graph.json"
    graph = {
        "name": "supported",
        "nodes": [],
        "tensors": [
            {"uid": 7, "dims": [1], "data_type": "float", "value": 2.5},
            {"uid": 8, "dims": [1 << 35], "data_type": "bfloat16"},
        ],
    }
    path.write_text(json.dumps(graph), encoding="utf-8")
    infos = GraphLoader().extract_tensor_info(graph)
    spec = make_input_spec(infos, config.seed, graph)
    spec_path = tmp_path / "inputs.json"
    spec_path.write_text(json.dumps(spec.payload()), encoding="utf-8")
    monkeypatch.setitem(_flush_buffers, "hip", object())

    result = worker.run(
        "engine",
        path,
        config,
        input_spec_path=spec_path,
        expected_fingerprint=input_fingerprint(spec, infos),
    )

    assert result["row"].status == "success"
    assert "hip" not in _flush_buffers
    assert spec_path.stat().st_size < 1024
    payload = spec.payload()
    payload["version"] = 0
    spec_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(worker_process.WorkerError):
        worker.run("engine", path, config, input_spec_path=spec_path)


def test_pytorch_worker_philox_transfers_dump_and_result(tmp_path, pytorch_rpc):
    worker, config = pytorch_rpc
    path = tmp_path / "forward.json"
    path.write_text("{}", encoding="utf-8")

    reply = worker.run(
        "philox",
        path,
        config,
        dumps={7: np.array([1.0, 0.0]), 8: np.array([0.5, 0.25])},
    )
    assert reply["failure"] is None
    assert reply["outputs"][3].precision == "native"
    np.testing.assert_array_equal(reply["outputs"][3].host_data(), [2.5, 1.75])

    reply = worker.run("philox", path, config, dumps={7: np.array([]), 8: np.array([])})
    assert reply["failure"].explicitly_failed
    assert "outputs" not in reply


def test_mixed_suite_preserves_worker_rows_after_mid_suite_crash(tmp_path, pytorch_rpc):
    worker, config = pytorch_rpc
    reporter = Reporter(output=io.StringIO())

    def hipdnn_plan(*args):
        return suite_runner.RuntimePlan(
            "hipdnn",
            [1],
            rows=lambda ctx: [ProviderEngineResult("hipdnn", 1, "success")],
        )

    for name in ("first", "crash", "last"):
        graph = {"name": name, "nodes": []}
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(graph), encoding="utf-8")
        result = suite_runner.run_graph(
            path,
            graph,
            [],
            config,
            reporter,
            [hipdnn_plan, suite_runner.isolated_pytorch_plan],
            pytorch_worker=worker,
        )
        assert result.status == "ok"
        hipdnn, pytorch = result.results
        assert hipdnn.status == "success"
        if name == "crash":
            assert pytorch.status == "error"
            assert "worker crashed" in pytorch.error_message
            continue
        row = pytorch.to_dict()
        assert row["verdict"] == "passed"
        assert row["ootb"]["host"]["median_ms"] == 0.5
        assert row["ootb"]["correctness"]["n_total"] == 4
        assert row["ootb"]["dispatch"]["kernels"] == [{"name": "sdpa"}]
        assert row["metrics"]["clocks_after"] == {"sclk_mhz": 1700}

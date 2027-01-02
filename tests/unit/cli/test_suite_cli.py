# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Suite CLI: startup checks, per-graph isolation, result writes, exit codes."""

import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import types
from contextlib import ExitStack
from pathlib import Path
from typing import Callable, List

import pytest
from hypothesis import given
from hypothesis import strategies as st

from dnn_benchmarking.cli import internal_profiling, runtimes, suite_runner_cli
from dnn_benchmarking.cli.config_file import apply_config_file
from dnn_benchmarking.cli.main import main as cli_main
from dnn_benchmarking.cli.parser import create_parser
from dnn_benchmarking.common import pytorch_tuning
from dnn_benchmarking.common.engine_ids import engine_name_id
from dnn_benchmarking.common.exceptions import is_gpu_context_fault
from dnn_benchmarking.common.work_dir import FRESH_STATE_PREFIX
from dnn_benchmarking.config import SuiteConfig
from dnn_benchmarking.execution import suite_runner, tuned_cleanup
from dnn_benchmarking.reporting import compare
from dnn_benchmarking.reporting.reporter import Reporter
from dnn_benchmarking.reporting.suite_results import (
    CorrectnessResult,
    GraphResult,
    PlanResult,
    ProviderEngineResult,
    RunInfo,
    SuiteResult,
)
from tests.unit.execution.test_suite_runner import fake as fake

SAMPLE_GRAPH = Path(__file__).parents[3] / "graphs" / "sample_conv_fwd.json"


def _args(*argv: str):
    args = create_parser(suppress_defaults=True).parse_args(["-g", "unused", *argv])
    apply_config_file(args)
    return args


def _graphs(tmp_path: Path, n: int) -> List[Path]:
    paths = []
    for i in range(n):
        p = tmp_path / f"g{i}.json"
        shutil.copy(SAMPLE_GRAPH, p)
        paths.append(p)
    return paths


def _passed(engine_id: int = 1) -> ProviderEngineResult:
    return ProviderEngineResult(
        runtime="hipdnn",
        engine_id=engine_id,
        status="success",
        ootb=PlanResult(
            correctness=CorrectnessResult(tolerance_match=True, rtol=1e-3, atol=1e-3)
        ),
    )


def _failed() -> ProviderEngineResult:
    return ProviderEngineResult(
        runtime="hipdnn",
        engine_id=2,
        status="success",
        ootb=PlanResult(
            correctness=CorrectnessResult(tolerance_match=False, rtol=1e-3, atol=1e-3)
        ),
    )


def _graph(path: Path, rows: List[ProviderEngineResult]) -> GraphResult:
    return GraphResult(
        graph_name=path.stem, graph_path=str(path), results=rows, engine_ids=[1]
    )


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    monkeypatch.setattr(suite_runner_cli, "collect_environment_info", lambda: {})
    # Runs set these process-wide. setenv records the caller's value so teardown
    # restores it; delenv then gives every test an unset starting point.
    for name in (
        *pytorch_tuning.ENV_NAMES,
        "HIPDNN_FORCE_BENCHMARKING",
        "MIOPEN_FIND_MODE",
        "MIOPEN_FIND_ENFORCE",
    ):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


@pytest.fixture
def runtime(monkeypatch):
    """Install a fake runtime; returns a setter taking run_graph(path)->GraphResult."""
    calls = []

    def install(run: Callable[[Path], GraphResult]) -> None:
        def start(config, reporter, resources):
            calls.append(config)
            return lambda path, graph_json, infos: run(path)

        monkeypatch.setattr(suite_runner_cli, "start_runtime", start)

    install.calls = calls  # type: ignore[attr-defined]
    return install


def _run(args, graphs) -> tuple:
    out = io.StringIO()
    code = suite_runner_cli.run_suite_cli(args, graphs, Reporter(output=out))
    return code, out.getvalue()


@pytest.mark.parametrize(
    "rows, expected",
    [
        ([_passed()], 0),
        ([ProviderEngineResult.skipped_row("hipdnn", 1, "unsupported")], 0),
        ([_passed(), ProviderEngineResult.error_row("hipdnn", 2, "boom")], 1),
        ([_failed(), ProviderEngineResult.error_row("hipdnn", 3, "boom")], 3),
    ],
    ids=["passed", "all-skipped", "error-row", "failed-beats-error"],
)
def test_exit_code_follows_row_verdicts(tmp_path, runtime, rows, expected) -> None:
    runtime(lambda path: _graph(path, rows))
    code, _ = _run(_args(), _graphs(tmp_path, 1))
    assert code == expected


def test_graph_exception_is_isolated_and_written(tmp_path, runtime) -> None:
    g0, g1 = _graphs(tmp_path, 2)
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    out = tmp_path / "res" / "out.json"

    def run(path):
        if path == g0:
            raise RuntimeError("boom")
        return _graph(path, [_passed()])

    runtime(run)
    code, _ = _run(_args("-o", str(out)), [g0, bad, g1])

    doc = SuiteResult.load(out)
    graphs = doc["graphs"]
    assert code == 1
    assert doc["run"]["complete"] is True and doc["run"]["finished_at"]
    assert graphs[0]["status"] == "error"
    assert graphs[0]["error"] == "RuntimeError: boom"
    assert graphs[0]["graph_id"]  # the JSON parsed before the failure
    assert graphs[1]["status"] == "error" and graphs[1]["graph_id"] is None
    assert graphs[2]["status"] == "ok"
    assert doc["summary"]["graph_errors"] == 2


_DEVICE_FAULTS = [
    "CUDA_ERROR_MISALIGNED_ADDRESS",
    "CUDA_ERROR_ILLEGAL_ADDRESS",
    "CUDA_ERROR_ILLEGAL_INSTRUCTION",
    "CUDA_ERROR_LAUNCH_FAILED",
    "CUDA_ERROR_HARDWARE_STACK_ERROR",
    "CUDA_ERROR_ASSERT",
    "CUDA_ERROR_ECC_UNCORRECTABLE",
    "Sticky error detected",
    "hipErrorIllegalAddress",
    "hipErrorMisalignedAddress",
    "hipErrorLaunchFailure",
    "CUDA error: 716",
    "cuDNN execution failed: CUDA status 700",
    "CUDA error: device-side assert triggered",
]


@given(fault=st.sampled_from(_DEVICE_FAULTS), prefix=st.text(max_size=30))
def test_sticky_fault_classification(fault, prefix):
    assert is_gpu_context_fault(f"{prefix}\n{fault}")


@given(
    code=st.integers(min_value=0, max_value=999).filter(
        lambda value: value not in {214, 700, 702, 710, 714, 715, 716, 717, 718, 719}
    )
)
def test_other_cuda_status_codes_are_not_sticky(code):
    assert not is_gpu_context_fault(f"CUDA error: {code}")


@given(n=st.integers(min_value=1, max_value=10), data=st.data())
def test_sticky_fault_preserves_graph_prefix(n, data):
    fault_index = data.draw(st.integers(min_value=0, max_value=n - 1))
    seen = []
    with tempfile.TemporaryDirectory() as directory:
        paths = _graphs(Path(directory), n)
        output = Path(directory) / "results.json"
        items = []
        for index, path in enumerate(paths):

            def run(index=index, path=path):
                seen.append(path.stem)
                if index == fault_index:
                    return _graph(
                        path,
                        [
                            _passed(),
                            ProviderEngineResult.error_row(
                                "cudnn", None, "CUDA error: 716"
                            ),
                        ],
                    )
                return _graph(path, [_passed()])

            items.append((path.stem, run))
        reporter = Reporter(output=io.StringIO())
        config = SuiteConfig.from_namespace(_args())
        code = suite_runner_cli._run_items(items, n, config, output, reporter, [], {})
        doc = json.loads(output.read_text())
    expected = [path.stem for path in paths[: fault_index + 1]]
    assert code != 0
    assert seen == expected
    assert [graph["graph_name"] for graph in doc["graphs"]] == expected
    assert doc["run"]["complete"] is False
    assert doc["graphs"][-1]["results"][0]["verdict"] == "passed"
    assert doc["graphs"][-1]["results"][1]["status"] == "error"


@pytest.mark.parametrize("kind", ["graph", "row", "correctness"])
def test_recorded_device_fault_stops_suite(tmp_path, runtime, kind):
    paths = _graphs(tmp_path, 3)
    output = tmp_path / "results.json"
    seen = []
    fault = "CUDA_ERROR_ILLEGAL_ADDRESS"

    def run(path):
        seen.append(path)
        if path != paths[1]:
            return _graph(path, [_passed()])
        result = _graph(path, [_passed()])
        if kind == "graph":
            result.error = fault
        elif kind == "row":
            result.results.append(ProviderEngineResult.error_row("cudnn", None, fault))
        else:
            result.results[0].ootb.correctness.error_message = fault
        return result

    runtime(run)
    code, text = _run(_args("-o", str(output)), paths)
    doc = json.loads(output.read_text())
    assert code != 0
    assert seen == paths[:2]
    assert [graph["graph_name"] for graph in doc["graphs"]] == ["g0", "g1"]
    assert doc["run"]["complete"] is False
    assert "g1" in text and fault in text


@pytest.mark.parametrize(
    "parent_fault",
    [
        None,
        "CUDA error: unspecified launch failure",
        "CUDA error: an illegal instruction was encountered",
        "CUDA error: hardware stack error",
        "CUDA error: the launch timed out and was terminated",
    ],
)
def test_oracle_fault_stops_suite_only_if_parent_probe_fails(
    tmp_path, runtime, monkeypatch, parent_fault
):
    paths = _graphs(tmp_path, 3)
    output = tmp_path / "results.json"
    child_fault = "CUDA error: an illegal memory access was encountered"

    def synchronize():
        if parent_fault:
            raise RuntimeError(parent_fault)

    cuda = types.SimpleNamespace(is_initialized=lambda: True, synchronize=synchronize)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(suite_runner_cli, "_loaded_hip_runtime", lambda: None)

    def run(path):
        row = _passed()
        if path == paths[1]:
            row.oracle_error = child_fault
        return _graph(path, [row])

    runtime(run)
    code, text = _run(_args("-o", str(output)), paths)
    doc = json.loads(output.read_text())
    assert doc["graphs"][1]["results"][0]["oracle_error"] == child_fault
    assert doc["run"]["complete"] is (parent_fault is None)
    assert len(doc["graphs"]) == (3 if parent_fault is None else 2)
    assert code == (0 if parent_fault is None else 1)
    if parent_fault:
        assert parent_fault in text
        assert (
            tuned_cleanup.dispatch_failure(f"dispatch: {parent_fault}") == parent_fault
        )


@pytest.mark.parametrize(
    "failure",
    ["unsupported shape", "CUDA out of memory", "missing compiler"],
)
def test_recoverable_errors_continue_suite(tmp_path, runtime, monkeypatch, failure):
    paths = _graphs(tmp_path, 3)
    output = tmp_path / "results.json"
    seen = []
    monkeypatch.setattr(suite_runner_cli, "_probe_device_fault", lambda: None)

    def run(path):
        seen.append(path)
        if path == paths[1]:
            return _graph(
                path, [ProviderEngineResult.error_row("cudnn", None, failure)]
            )
        return _graph(path, [_passed()])

    runtime(run)
    code, _ = _run(_args("-o", str(output)), paths)
    doc = json.loads(output.read_text())
    assert code == 1
    assert seen == paths
    assert len(doc["graphs"]) == 3 and doc["run"]["complete"] is True


@pytest.mark.parametrize("fault", [None, "CUDA_ERROR_LAUNCH_FAILED"])
def test_device_probe_after_graph_error(tmp_path, runtime, monkeypatch, fault):
    paths = _graphs(tmp_path, 3)
    output = tmp_path / "results.json"
    seen = []
    probes = []

    def probe():
        probes.append(True)
        return fault

    monkeypatch.setattr(suite_runner_cli, "_probe_device_fault", probe)

    def run(path):
        seen.append(path)
        if path == paths[1]:
            return _graph(
                path, [ProviderEngineResult.error_row("cudnn", None, "failed")]
            )
        return _graph(path, [_passed()])

    runtime(run)
    code, _ = _run(_args("-o", str(output)), paths)
    doc = json.loads(output.read_text())
    assert code == 1
    assert probes == [True]
    assert seen == (paths[:2] if fault else paths)
    assert doc["run"]["complete"] is (fault is None)


def test_torch_probe_only_checks_initialized_context(monkeypatch):
    calls = []
    cuda = types.SimpleNamespace(
        is_initialized=lambda: False,
        synchronize=lambda: calls.append(True),
    )
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(suite_runner_cli, "_loaded_hip_runtime", lambda: None)
    assert suite_runner_cli._probe_device_fault() is None
    assert not calls
    cuda.is_initialized = lambda: True

    def synchronize():
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    cuda.synchronize = synchronize
    assert "illegal memory access" in suite_runner_cli._probe_device_fault()


def test_hip_probe_checks_active_context(monkeypatch):
    calls = []

    class Hip:
        def hipCtxGetCurrent(self, pointer):
            pointer._obj.value = 1
            return 0

        def hipDeviceSynchronize(self):
            calls.append(True)
            return 716

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(suite_runner_cli, "_loaded_hip_runtime", lambda: Hip())
    assert "716" in suite_runner_cli._probe_device_fault()
    assert calls == [True]


def test_intermediate_write_is_a_loadable_partial_file(
    tmp_path, runtime, monkeypatch
) -> None:
    monkeypatch.setattr(suite_runner_cli, "WRITE_INTERVAL_S", 0.0)
    g0, g1 = _graphs(tmp_path, 2)
    out = tmp_path / "out.json"
    seen = []

    def run(path):
        if path == g1:
            doc = SuiteResult.load(out)
            seen.append((len(doc["graphs"]), doc["run"]["complete"]))
        return _graph(path, [_passed()])

    runtime(run)
    code, _ = _run(_args("-o", str(out)), [g0, g1])

    assert code == 0
    assert seen == [(1, False)]
    assert SuiteResult.load(out)["run"]["complete"] is True


_SIGNALS = (signal.SIGINT, signal.SIGTERM)


def _sentinel_handler(signum, frame) -> None:
    raise AssertionError(f"signal {signum} reached the caller's handler")


@pytest.fixture
def caller_handlers():
    """Install known SIGINT/SIGTERM handlers; the run must hand them back.

    Comparing against whatever was installed before would let a leaked
    handler from an earlier test pass as "restored"."""
    saved = {s: signal.signal(s, _sentinel_handler) for s in _SIGNALS}
    yield
    for s, handler in saved.items():
        signal.signal(s, handler)


@pytest.mark.parametrize(
    "interrupt, expected",
    [
        (lambda: (_ for _ in ()).throw(KeyboardInterrupt()), 130),
        # raise_signal runs the Python handler on every OS; os.kill(SIGTERM)
        # terminates the whole process on Windows.
        (lambda: signal.raise_signal(signal.SIGTERM), 143),
    ],
    ids=["sigint", "sigterm"],
)
def test_interrupt_writes_partial_file(
    tmp_path, runtime, caller_handlers, interrupt, expected
) -> None:
    g0, g1, g2 = _graphs(tmp_path, 3)
    out = tmp_path / "out.json"

    def run(path):
        if path == g1:
            interrupt()
        return _graph(path, [_passed()])

    runtime(run)
    code, text = _run(_args("-o", str(out)), [g0, g1, g2])

    doc = SuiteResult.load(out)
    assert code == expected
    assert doc["run"]["complete"] is False and doc["run"]["finished_at"] is None
    assert [g["graph_name"] for g in doc["graphs"]] == ["g0"]
    assert str(out) in text
    assert all(signal.getsignal(s) is _sentinel_handler for s in _SIGNALS)


def test_interrupt_without_output_claims_no_partial_file(
    tmp_path, runtime, caller_handlers
) -> None:
    def run(path):
        raise KeyboardInterrupt

    runtime(run)
    code, text = _run(_args(), _graphs(tmp_path, 1))
    assert code == 130
    assert "no results file written" in text and "partial results" not in text


_NATIVE_BLOCK_RUN = """
import ctypes, io, sys
from pathlib import Path
from dnn_benchmarking.cli import suite_runner_cli as cli
from dnn_benchmarking.cli.config_file import apply_config_file
from dnn_benchmarking.cli.parser import create_parser
from dnn_benchmarking.reporting.reporter import Reporter

def run_graph(path, graph_json, infos):
    print("blocked", flush=True)
    mutex = ctypes.create_string_buffer(64)  # zeroed: a default pthread mutex
    libc = ctypes.CDLL(None)
    libc.pthread_mutex_lock(mutex)
    libc.pthread_mutex_lock(mutex)  # self-deadlock; futex waits survive signals

cli.SIGTERM_GRACE_S = 0.5
cli.collect_environment_info = lambda: {}
cli.start_runtime = lambda config, reporter, resources: run_graph
args = create_parser(suppress_defaults=True).parse_args(["-g", "unused"])
apply_config_file(args)
code = cli.run_suite_cli(args, [Path(sys.argv[1])], Reporter(output=io.StringIO()))
sys.exit(code)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal delivery")
def test_sigterm_ends_a_run_blocked_in_native_code(tmp_path) -> None:
    """The Python handler cannot run while native code holds the main thread."""
    src = str(Path(suite_runner_cli.__file__).parents[2])
    env = {**os.environ, "PYTHONPATH": src}
    proc = subprocess.Popen(
        [sys.executable, "-c", _NATIVE_BLOCK_RUN, str(_graphs(tmp_path, 1)[0])],
        stdout=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert proc.stdout.readline().strip() == "blocked"
        time.sleep(0.3)  # let it enter the native wait
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=4) == 143
    finally:
        proc.kill()
        proc.wait()


def test_final_write_failure_exits_1(tmp_path, runtime) -> None:
    out = tmp_path / "out.json"

    def run(path):
        out.mkdir()  # the output path turns into a directory mid-run
        return _graph(path, [_passed()])

    runtime(run)
    code, _ = _run(_args("-o", str(out)), _graphs(tmp_path, 1))
    assert code == 1


def test_non_os_write_error_is_reported_and_exits_1(
    tmp_path, runtime, monkeypatch
) -> None:
    def bad_write(self, path, compact=False):
        raise ValueError("Out of range float values are not JSON compliant")

    monkeypatch.setattr(SuiteResult, "write", bad_write)
    runtime(lambda path: _graph(path, [_passed()]))
    code, text = _run(_args("-o", str(tmp_path / "out.json")), _graphs(tmp_path, 1))
    assert code == 1
    assert "not JSON compliant" in text


def test_intermediate_writes_are_throttled(tmp_path, runtime, monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        SuiteResult, "write", lambda self, path, compact=False: calls.append(path)
    )
    runtime(lambda path: _graph(path, [_passed()]))
    _run(_args("-o", str(tmp_path / "out.json")), _graphs(tmp_path, 3))
    assert len(calls) == 1  # well inside WRITE_INTERVAL_S: only the final write


def test_failed_intermediate_write_does_not_override_final_write(
    tmp_path, runtime, monkeypatch
) -> None:
    monkeypatch.setattr(suite_runner_cli, "WRITE_INTERVAL_S", 0.0)
    real_write = SuiteResult.write
    calls = []

    def flaky_write(self, path, compact=False):
        calls.append(path)
        if len(calls) == 1:
            raise OSError(28, "No space left on device")
        real_write(self, path, compact)

    monkeypatch.setattr(SuiteResult, "write", flaky_write)
    out = tmp_path / "out.json"
    runtime(lambda path: _graph(path, [_passed()]))
    code, text = _run(_args("-o", str(out)), _graphs(tmp_path, 2))

    assert code == 0
    assert "No space left on device" in text  # the transient failure is reported
    assert SuiteResult.load(out)["run"]["complete"] is True
    assert f"Results: {out}" in text


@pytest.mark.parametrize(
    "flag, argv",
    [
        ("--output", lambda d: ["-o", str(d / "out.json")]),
        (
            "--profiling-output-dir",
            lambda d: ["--perf", "--profiling-output-dir", str(d / "x")],
        ),
    ],
    ids=["output", "profiling-output-dir"],
)
def test_unwritable_output_is_usage_error(
    tmp_path, runtime, monkeypatch, flag, argv
) -> None:
    monkeypatch.setattr(suite_runner_cli, "check_requested_tools", lambda m: [])
    blocker = tmp_path / "file"
    blocker.write_text("")
    runtime(lambda path: _graph(path, [_passed()]))
    code, text = _run(_args(*argv(blocker)), _graphs(tmp_path, 1))
    assert code == 2
    assert f"ERROR: {flag} " in text
    assert runtime.calls == []


def test_output_that_is_a_directory_is_usage_error(tmp_path, runtime) -> None:
    runtime(lambda path: _graph(path, [_passed()]))
    code, text = _run(_args("-o", str(tmp_path)), _graphs(tmp_path, 1))
    assert code == 2
    assert "is a directory" in text
    assert runtime.calls == []


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0, reason="POSIX mode bits as non-root"
)
def test_read_only_profiling_dir_is_usage_error(tmp_path, runtime, monkeypatch) -> None:
    monkeypatch.setattr(suite_runner_cli, "check_requested_tools", lambda m: [])
    ro = tmp_path / "ro"
    ro.mkdir(mode=0o500)
    runtime(lambda path: _graph(path, [_passed()]))
    try:
        code, text = _run(
            _args("--perf", "--profiling-output-dir", str(ro)), _graphs(tmp_path, 1)
        )
    finally:
        ro.chmod(0o700)
    assert code == 2
    assert "is not writable" in text


def test_plain_run_creates_no_profiling_directory(
    tmp_path, runtime, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    runtime(lambda path: _graph(path, [_passed()]))
    graphs = _graphs(tmp_path, 1)
    assert _run(_args(), graphs)[0] == 0
    assert not (tmp_path / "profiling-output").exists()


def test_config_error_is_usage_error(tmp_path, runtime) -> None:
    runtime(lambda path: _graph(path, [_passed()]))
    code, _ = _run(_args("-r", "pytorch", "-e", "1"), _graphs(tmp_path, 1))
    assert code == 2
    assert runtime.calls == []


def test_missing_profiling_tool_exits_2_before_runtime_startup(
    tmp_path, runtime, monkeypatch
) -> None:
    monkeypatch.setattr(
        suite_runner_cli, "check_requested_tools", lambda m: ["--perf needs perf"]
    )
    runtime(lambda path: _graph(path, [_passed()]))
    code, text = _run(_args("--perf"), _graphs(tmp_path, 1))
    assert code == 2
    assert "--perf needs perf" in text
    assert runtime.calls == []


def test_main_routes_compare_subcommand(monkeypatch) -> None:
    seen = []
    monkeypatch.setattr(compare, "main", lambda argv: seen.append(argv) or 7)
    assert cli_main(["compare", "a.json", "b.json"]) == 7
    assert seen == [["a.json", "b.json"]]


def test_main_without_matching_graphs_exits_1(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("DNN_BENCH_WORKSPACE", str(tmp_path))
    assert cli_main(["--graph", str(tmp_path / "none*.json")]) == 1
    assert "No graph files found" in capsys.readouterr().err


def test_bad_option_combination_with_missing_graph_exits_2(
    tmp_path, monkeypatch, capsys
) -> None:
    """Usage errors win over graph resolution, which would exit 1."""
    monkeypatch.setenv("DNN_BENCH_WORKSPACE", str(tmp_path))
    with pytest.raises(SystemExit) as exc:
        cli_main(["--graph", str(tmp_path / "none.json"), "-r", "pytorch", "-e", "1"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--runtime pytorch" in err
    assert "No graph files found" not in err


@pytest.mark.parametrize(
    "old, new",
    [
        (["--backend", "pytorch"], "--runtime"),
        (["-b", "pytorch"], "--runtime"),
        (["--emit-trace", "pftrace"], "--trace"),
        (["--metrics-tier=off"], "--no-metrics"),
        (["--cache-dir", "d"], "--benchmark-work-dir"),
        (["--hipdnn-cache-dir", "d"], "--benchmark-work-dir"),
        (["--oracle-mode", "plan"], "--oracle"),
    ],
)
def test_renamed_flag_usage_error_names_the_new_flag(
    tmp_path, monkeypatch, capsys, old, new
) -> None:
    monkeypatch.setenv("DNN_BENCH_WORKSPACE", str(tmp_path))
    with pytest.raises(SystemExit) as exc:
        cli_main(["--graph", "g.json", *old])
    assert exc.value.code == 2
    # The lines after the "unrecognized arguments" line name the new flag.
    err = capsys.readouterr().err
    hint = err.split("unrecognized arguments:", 1)[1].split("\n", 1)[1]
    assert old[0].split("=")[0] in hint and new in hint


def test_main_records_its_argv_and_wires_verbose(
    tmp_path, runtime, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("DNN_BENCH_WORKSPACE", str(tmp_path))
    runtime(lambda path: _graph(path, [_passed()]))
    out = tmp_path / "out.json"
    argv = ["--graph", str(_graphs(tmp_path, 1)[0]), "-o", str(out), "-v"]

    assert cli_main(argv) == 0

    assert SuiteResult.load(out)["run"]["argv"] == [sys.argv[0], *argv]
    assert "correctness passed" in capsys.readouterr().out  # verbose block


def test_run_config_records_effective_values_that_compare_checks(
    tmp_path, runtime, capsys
) -> None:
    runtime(lambda path: _graph(path, [_passed()]))
    warm, cold = tmp_path / "warm.json", tmp_path / "cold.json"
    _run(_args("-o", str(warm), "--timing-block", "4"), _graphs(tmp_path, 1))
    _run(
        _args(
            *("-o", str(cold), "--cache-mode", "cold", "--seed", "7"),
            *("--iters", "11", "--warmup", "3", "--min-time-ms", "5"),
            *("--iteration-budget-ms", "2000"),
            *("--validate", "pytorch", "--pytorch-sdpa-backend", "flash"),
            *("--pytorch-rocm-fa-library", "aotriton", "--pytorch-dispatch"),
        ),
        _graphs(tmp_path, 1),
    )

    warm_config = SuiteResult.load(warm)["run"]["config"]
    assert warm_config["timing_block"] == 4
    assert warm_config["pytorch_sdpa_backend"] is None  # PyTorch not used
    assert warm_config["pytorch_rocm_fa_library"] is None
    assert warm_config["pytorch_dispatch"] is None
    config = SuiteResult.load(cold)["run"]["config"]
    del config["plugin_paths"]  # the default depends on the installed ROCm
    assert config == {
        "runtime": "hipdnn",
        "runtimes": ["hipdnn"],
        "engine_filter": None,
        "excluded_engines": None,
        "warmup_iters": 3,
        "iters": 11,
        "min_time_ms": 5.0,
        "iteration_budget_ms": 2000,
        "cache_mode": "cold",
        "rotate_buffers": 0,
        "timing_block": 1,
        "seed": 7,
        "input_recipe": "centered",
        "input_recipe_version": 2,
        "knobs": None,
        "engine_knobs": None,
        "sweep_knobs": False,
        "validate": "pytorch",
        "rtol": None,
        "atol": None,
        "reference_precision": "float64",
        "oracle": False,
        "autotune": False,
        "benchmark_work_dir": str(tmp_path / "workspace" / "work"),
        "fresh_state": False,
        "fast": False,
        "pytorch_sdpa_backend": "flash",
        "pytorch_rocm_fa_library": "aotriton",
        "pytorch_dispatch": True,
        "aiter_rows": None,  # AITER not selected
        "synthetic_op": None,
        "synthetic_size": None,
        "metrics": True,
        "profiling": {
            "pmc": None,
            "trace": False,
            "perf": False,
            "roofline": False,
        },
    }
    capsys.readouterr()
    assert compare.main([str(warm), str(cold)]) == 2
    assert "cache_mode differs" in capsys.readouterr().err


@given(
    recipe=st.none() | st.booleans(),
    flag=st.sampled_from([None, "--pytorch-dispatch", "--no-pytorch-dispatch"]),
    use=st.sampled_from([(), ("--runtime", "pytorch"), ("--validate", "pytorch")]),
)
def test_legacy_pytorch_dispatch_settings_do_not_change_run_config(recipe, flag, use):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "recipe.toml"
        path.write_text(
            "" if recipe is None else f"pytorch_dispatch = {str(recipe).lower()}\n"
        )
        argv = ["--config", str(path), *use, *([flag] if flag else [])]
        config = SuiteConfig.from_namespace(_args(*argv))
        run = RunInfo("", argv, suite_runner_cli._run_config(config))

    assert json.loads(json.dumps(run.to_dict()))["config"]["pytorch_dispatch"] is (
        True if use else None
    )


def test_run_config_records_non_default_selection_and_validation(
    tmp_path, runtime, monkeypatch
) -> None:
    # The run sets these process-wide; register them so teardown restores them.
    monkeypatch.setenv("HIPDNN_FORCE_BENCHMARKING", "")
    monkeypatch.setenv("HIPDNN_CACHE_DIR", "")
    runtime(lambda path: _graph(path, [_passed()]))
    out, work = tmp_path / "out.json", tmp_path / "work"
    _run(
        _args(
            *("-o", str(out), "-e", "MIOPEN_ENGINE", "--plugin-path", str(tmp_path)),
            *("--validate", "pytorch", "--rtol", "1e-3"),
            *("--autotune", "--fresh-state", "--benchmark-work-dir", str(work)),
        ),
        _graphs(tmp_path, 1),
    )
    config = SuiteResult.load(out)["run"]["config"]
    picked = {k: config[k] for k in ("engine_filter", "excluded_engines", "rtol")}
    assert picked == {
        "engine_filter": ["0x15B46865C717A122"],
        "excluded_engines": None,
        "rtol": 1e-3,
    }
    selection = ("autotune", "fresh_state", "benchmark_work_dir")
    assert [config[k] for k in selection] == [True, True, str(work)]


def test_selection_env_records_find_policy_on_ootb_and_tuned_runs(
    tmp_path, runtime, monkeypatch
) -> None:
    monkeypatch.setenv("MIOPEN_FIND_MODE", "5")
    monkeypatch.setenv("MIOPEN_FIND_ENFORCE", "1")
    runtime(lambda path: _graph(path, [_passed()]))
    plain, oracle = tmp_path / "plain.json", tmp_path / "oracle.json"
    tuned = tmp_path / "tuned.json"
    _run(_args("-o", str(plain)), _graphs(tmp_path, 1))
    _run(_args("-o", str(oracle), "--oracle"), _graphs(tmp_path, 1))
    _run(_args("-o", str(tuned), "--autotune"), _graphs(tmp_path, 1))

    for path in (plain, oracle, tuned):
        env = SuiteResult.load(path)["environment"]["selection_env"]
        assert env["MIOPEN_FIND_MODE"] == "5"
        assert env["MIOPEN_FIND_ENFORCE"] == "1"
    assert SuiteResult.load(oracle)["run"]["config"]["oracle"] is True
    env = SuiteResult.load(tuned)["environment"]["selection_env"]
    assert env["HIPDNN_FORCE_BENCHMARKING"] == "1"


def _fake_hipdnn(monkeypatch, *, loaded=(), handle_error=None, names=None) -> list:
    """Install a fake hipdnn_frontend whose handle knows only ``loaded`` IDs
    (or ``loaded[plugin_path]``); return the plugin-path/Handle call log."""
    calls: list = []

    class Handle:
        def __init__(self):
            calls.append("Handle")
            if handle_error is not None:
                raise handle_error
            paths = [c for c in calls if isinstance(c, list)]
            self.loaded = loaded[paths[-1][0]] if isinstance(loaded, dict) else loaded

        def get_engine_info(self, engine_id):
            if engine_id not in self.loaded:
                raise IndexError("Engine ID is not loaded")
            name = names.get(engine_id, "")
            return types.SimpleNamespace(engine_name=name, version="1.0")

    names = {0x15B46865C717A122: "MIOPEN_ENGINE", **(names or {})}
    module = types.SimpleNamespace(
        Handle=Handle,
        PluginLoadingMode=types.SimpleNamespace(ABSOLUTE="abs"),
        set_engine_plugin_paths=lambda paths, mode: calls.append(paths),
        engine_id_to_name=lambda engine_id: names.get(engine_id, ""),
        # Records whether the MIOpen user database still exists at the destroy.
        destroy_handle=lambda handle: calls.append(
            ("destroy", os.path.isdir(os.environ.get("MIOPEN_USER_DB_PATH", "")))
        ),
    )
    monkeypatch.setitem(sys.modules, "hipdnn_frontend", module)
    monkeypatch.setattr(runtimes, "initialize_pip_rocm_runtime", lambda: None)
    monkeypatch.setattr(
        runtimes,
        "loaded_engine_names",
        lambda handle: [(names[e], e) for e in handle.loaded],
    )
    return calls


def _plugin_dirs(tmp_path) -> tuple:
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    return str(a), str(b)


def test_per_engine_plugin_paths_check_each_pair_without_a_shared_handle(
    tmp_path, monkeypatch
) -> None:
    a, b = _plugin_dirs(tmp_path)
    calls = _fake_hipdnn(monkeypatch, loaded={a: {1}, b: {1}})
    handles = []
    monkeypatch.setattr(
        runtimes,
        "hipdnn_planner",
        lambda handle, prime_once: handles.append(handle),
    )
    monkeypatch.setattr(runtimes, "run_graph", lambda *args, **kw: None)
    config = suite_runner_cli.SuiteConfig.from_namespace(
        _args("-e", "1,1", "--plugin-path", f"{a},{b}")
    )

    runtimes.start_runtime(config, Reporter(output=io.StringIO()), ExitStack())(
        None, {}, []
    )

    assert [call[0] if isinstance(call, tuple) else call for call in calls] == [
        [a],
        "Handle",
        "destroy",
        [b],
        "Handle",
        "destroy",
    ]
    assert handles == [None]  # the runner creates one handle per pair
    selections = config.engine_selections_for(config.engine_filter)
    assert [str(s.plugin_path) for s in selections] == [a, b]


def test_unknown_engine_in_one_plugin_path_is_usage_error(
    tmp_path, monkeypatch
) -> None:
    a, b = _plugin_dirs(tmp_path)
    _fake_hipdnn(monkeypatch, loaded={a: {1}, b: set()})
    code, text = _run(
        _args("-e", "1,1", "--plugin-path", f"{a},{b}"), _graphs(tmp_path, 1)
    )
    assert code == 2
    assert f"plugin loaded from {b}: 0x0000000000000001" in text


def test_excluded_engine_must_be_loaded(tmp_path, monkeypatch):
    _fake_hipdnn(monkeypatch, loaded={1})
    code, text = _run(
        _args("--exclude-engine", "missing", "--plugin-path", str(tmp_path)),
        _graphs(tmp_path, 1),
    )
    assert code == 2
    assert "--exclude-engine" in text and "missing" in text


def test_exclusion_checks_all_per_engine_plugin_paths(tmp_path, monkeypatch):
    a, b = _plugin_dirs(tmp_path)
    calls = _fake_hipdnn(monkeypatch, loaded={a: {1, 4}, b: {2, 3}})
    config = suite_runner_cli.SuiteConfig.from_namespace(
        _args("-e", "1,2", "--exclude-engine", "3,4", "--plugin-path", f"{a},{b}")
    )
    runtimes.start_runtime(config, Reporter(output=io.StringIO()), ExitStack())
    assert {tuple(call) for call in calls if isinstance(call, list)} == {(a,), (b,)}


def test_exclusion_unknown_in_all_per_engine_plugin_paths(tmp_path, monkeypatch):
    a, b = _plugin_dirs(tmp_path)
    calls = _fake_hipdnn(monkeypatch, loaded={a: {1, 4}, b: {2, 3}})
    code, text = _run(
        _args("-e", "1,2", "--exclude-engine", "3,4,5", "--plugin-path", f"{a},{b}"),
        _graphs(tmp_path, 1),
    )
    assert code == 2
    assert "--exclude-engine" in text and "0x0000000000000005" in text
    assert "0x0000000000000003" not in text
    assert "0x0000000000000004" not in text
    assert {tuple(call) for call in calls if isinstance(call, list)} == {(a,), (b,)}


@pytest.fixture
def engine_catalog():
    names = [
        "hipkernel:flydsl_sdpa_cdna",
        "hipkernel:Gfx950AttentionUnified3D",
        "hipkernel:flydsl_rmsnorm",
        "hipkernel:Gfx942AttentionUnified3d",
        "MIOPEN_ENGINE",
    ]
    return {name: engine_name_id(name) for name in names}


def _install_catalog(monkeypatch, catalog, loaded=None):
    _fake_hipdnn(
        monkeypatch,
        loaded=list(catalog.values()) if loaded is None else loaded,
        names={engine_id: name for name, engine_id in catalog.items()},
    )


def test_engine_globs_select_in_name_order_and_compose_with_exclusions(
    tmp_path, monkeypatch, fake, engine_catalog
):
    _install_catalog(monkeypatch, engine_catalog)
    out = tmp_path / "results.json"
    code, text = _run(
        _args(
            "-e",
            "MIOPEN_ENGINE,hipkernel:flydsl_*,hipkernel:Gfx*Attention*,"
            "hipkernel:Gfx950AttentionUnified3?,hipkernel:flydsl_sdpa_cdna",
            "--exclude-engine",
            "*rmsnorm*,*Unified3d,missing*",
            "--exclude-engine",
            "*rmsnorm*",
            "--plugin-path",
            str(tmp_path),
            "-o",
            str(out),
        ),
        _graphs(tmp_path, 1),
    )

    assert code == 0, text
    data = SuiteResult.load(out)
    names = [row["engine"]["name"] for row in data["graphs"][0]["results"]]
    assert names == [
        "MIOPEN_ENGINE",
        "hipkernel:flydsl_sdpa_cdna",
        "hipkernel:Gfx950AttentionUnified3D",
    ]
    assert [
        event[1]
        for event in fake.events
        if isinstance(event, tuple) and event[0] == "benchmark"
    ] == [engine_catalog[name] for name in names]
    config = data["run"]["config"]
    assert config["engine_filter"] == [
        f"0x{engine_catalog[name] % (1 << 64):016X}"
        for name in [
            "MIOPEN_ENGINE",
            "hipkernel:flydsl_rmsnorm",
            "hipkernel:flydsl_sdpa_cdna",
            "hipkernel:Gfx942AttentionUnified3d",
            "hipkernel:Gfx950AttentionUnified3D",
        ]
    ]
    assert config["excluded_engines"] == [
        f"0x{engine_catalog[name] % (1 << 64):016X}"
        for name in ["hipkernel:flydsl_rmsnorm", "hipkernel:Gfx942AttentionUnified3d"]
    ]


@pytest.mark.parametrize(
    ("selector", "message"),
    [
        ("hipkernel:flydsl_sdpaa_*", "matches no engine"),
        ("miopen*", "matches no engine"),
        ("UnknownEngine", "not provided by any loaded plugin"),
    ],
)
def test_unknown_engine_selector_exits_2(
    tmp_path, monkeypatch, engine_catalog, selector, message
):
    _install_catalog(monkeypatch, engine_catalog)
    code, text = _run(
        _args("-e", f"MIOPEN_ENGINE,{selector}", "--plugin-path", str(tmp_path)),
        _graphs(tmp_path, 1),
    )
    assert code == 2
    assert selector in text and message in text


def test_config_engine_glob_expands_plugin_paths_and_knobs(
    tmp_path, monkeypatch, fake, engine_catalog
):
    a, b = _plugin_dirs(tmp_path)
    rms = "hipkernel:flydsl_rmsnorm"
    sdpa = "hipkernel:flydsl_sdpa_cdna"
    miopen = "MIOPEN_ENGINE"
    _install_catalog(
        monkeypatch,
        engine_catalog,
        {a: [engine_catalog[sdpa], engine_catalog[rms]], b: [engine_catalog[miopen]]},
    )
    config = tmp_path / "bench.toml"
    config.write_text(
        'exclude_engine = ["*absent*"]\n'
        '[[engines]]\nid = "hipkernel:flydsl_*"\nplugin_path = "a"\n'
        'knobs = {"global.workspace_size_limit" = 1024, "global.benchmarking" = 0}\n'
        '[[engines]]\nid = "MIOPEN_ENGINE"\nplugin_path = "b"\n'
    )
    plans = []
    executor = suite_runner.Executor
    prepare = executor.prepare

    def prepare_plan(self, handle, engine_id, knobs=None, **kwargs):
        assert engine_id in handle.loaded
        plans.append((engine_id, knobs))
        return prepare(self, handle, engine_id, knobs)

    monkeypatch.setattr(executor, "prepare", prepare_plan)
    monkeypatch.setattr(
        executor,
        "validate_knobs",
        lambda self, handle, engine_id, knobs: knobs,
        raising=False,
    )
    out = tmp_path / "results.json"
    code, text = _run(
        _args(
            "--config", str(config), "--knob", "global.benchmarking=1", "-o", str(out)
        ),
        _graphs(tmp_path, 1),
    )
    assert code == 0, text
    wanted = {"global.workspace_size_limit": 1024, "global.benchmarking": 1}
    assert plans == [
        (engine_catalog[rms], wanted),
        (engine_catalog[sdpa], wanted),
        (engine_catalog[miopen], {"global.benchmarking": 1}),
    ]
    data = SuiteResult.load(out)
    assert [r["engine"]["name"] for r in data["graphs"][0]["results"]] == [
        rms,
        sdpa,
        miopen,
    ]
    assert [r["engine"]["knobs"] for r in data["graphs"][0]["results"]] == [
        wanted,
        wanted,
        {"global.benchmarking": 1},
    ]
    recorded = data["run"]["config"]
    assert recorded["plugin_paths"] == [a, a, b]
    supplied = {"global.workspace_size_limit": 1024, "global.benchmarking": 0}
    assert recorded["engine_knobs"] == [supplied, supplied, None]
    assert recorded["excluded_engines"] is None


def test_config_glob_conflicting_knobs_exit_2(tmp_path, monkeypatch, engine_catalog):
    _install_catalog(monkeypatch, engine_catalog)
    config = tmp_path / "bench.toml"
    config.write_text(
        'plugin_path = "."\n'
        '[[engines]]\nid = "MIOPEN*"\nknobs = {"global.benchmarking" = 0}\n'
        '[[engines]]\nid = "MIOPEN_ENGINE"\nknobs = {"global.benchmarking" = 1}\n'
    )
    code, text = _run(_args("--config", str(config)), _graphs(tmp_path, 1))
    assert code == 2
    assert "MIOPEN_ENGINE" in text


def test_config_glob_knobs_conflict_with_sweep(tmp_path, monkeypatch, engine_catalog):
    _install_catalog(monkeypatch, engine_catalog)
    config = tmp_path / "bench.toml"
    config.write_text(
        'plugin_path = "."\n'
        '[[engines]]\nid = "MIOPEN*"\nknobs = {"global.benchmarking" = 0}\n'
    )

    code, text = _run(
        _args("--config", str(config), "--sweep-knobs"), _graphs(tmp_path, 1)
    )

    assert code == 2
    assert "--sweep-knobs" in text


def test_run_config_records_exclusions(tmp_path, runtime):
    runtime(lambda path: _graph(path, [_passed()]))
    out = tmp_path / "out.json"
    _run(
        _args(
            "-o",
            str(out),
            "--exclude-engine",
            "MIOPEN_ENGINE,7,-1",
            "--exclude-engine",
            "7",
        ),
        _graphs(tmp_path, 1),
    )
    config = SuiteResult.load(out)["run"]["config"]
    assert config["excluded_engines"] == [
        "0x15B46865C717A122",
        "0x0000000000000007",
        "0xFFFFFFFFFFFFFFFF",
    ]


def test_missing_plugin_path_is_usage_error(tmp_path, monkeypatch) -> None:
    calls = _fake_hipdnn(monkeypatch)
    missing = tmp_path / "nonexistent"
    code, text = _run(_args("--plugin-path", str(missing)), _graphs(tmp_path, 1))
    assert code == 2
    assert f"not a plugin directory or library file: {missing}" in text
    assert calls == []  # rejected before any handle


def test_plugin_library_file_loads_only_that_plugin(tmp_path, monkeypatch) -> None:
    """Without --fast too, a --plugin-path file is the only plugin loaded."""
    plugin = tmp_path / "libmiopen_plugin.so"
    plugin.write_bytes(b"")
    calls = _fake_hipdnn(monkeypatch, loaded=(0x15B46865C717A122,))
    monkeypatch.setattr(runtimes, "run_graph", lambda *args: None)
    config = suite_runner_cli.SuiteConfig.from_namespace(
        _args("-e", "MIOPEN_ENGINE", "--plugin-path", str(plugin))
    )

    runtimes.start_runtime(config, Reporter(output=io.StringIO()), ExitStack())

    assert calls == [[str(plugin)], "Handle"]


def test_fast_loads_only_the_named_plugin_file(tmp_path, monkeypatch) -> None:
    """--fast creates one handle with just the plugin under test loaded,
    and asks the planner to prime once per run."""
    plugin = tmp_path / "libmiopen_plugin.so"
    plugin.write_bytes(b"")
    calls = _fake_hipdnn(monkeypatch, loaded=(0x15B46865C717A122,))
    planners = []
    monkeypatch.setattr(
        runtimes,
        "hipdnn_planner",
        lambda handle, prime_once: planners.append(prime_once) or "plan",
    )
    monkeypatch.setattr(runtimes, "run_graph", lambda *args: None)
    config = suite_runner_cli.SuiteConfig.from_namespace(
        _args("--fast", "-e", "MIOPEN_ENGINE", "--plugin-path", str(plugin))
    )

    runtimes.start_runtime(config, Reporter(output=io.StringIO()), ExitStack())

    assert calls == [[str(plugin)], "Handle"]
    assert planners == [True]


def test_fast_rejects_glob_matching_multiple_engines(
    tmp_path, monkeypatch, engine_catalog
):
    _install_catalog(monkeypatch, engine_catalog)
    plugin = tmp_path / "plugin.so"
    plugin.write_bytes(b"")

    code, text = _run(
        _args("--fast", "-e", "hipkernel:flydsl_*", "--plugin-path", str(plugin)),
        _graphs(tmp_path, 1),
    )

    assert code == 2
    assert "--fast" in text and "--engine" in text


def test_fast_with_a_plugin_directory_is_usage_error(tmp_path, monkeypatch) -> None:
    calls = _fake_hipdnn(monkeypatch)
    code, text = _run(
        _args("--fast", "-e", "MIOPEN_ENGINE", "--plugin-path", str(tmp_path)),
        _graphs(tmp_path, 1),
    )
    assert code == 2
    assert "--plugin-path must name one plugin library file" in text
    assert calls == []  # rejected before any handle


def _engine_main(tmp_path, n_graphs: int, *extra: str) -> int:
    """Run the MIOpen engine on copies of the sample graph."""
    plugin = tmp_path / "libmiopen_plugin.so"
    plugin.write_bytes(b"")
    graphs = _graphs(tmp_path, n_graphs)
    return cli_main(
        [
            *("--graph", *map(str, graphs)),
            *("-e", "MIOPEN_ENGINE", "--plugin-path", str(plugin)),
            *extra,
        ]
    )


def _recording_state(runtime) -> list:
    """Install a runtime that records the selection state each graph sees and
    adds one find record per graph."""
    seen = []

    def run(path):
        cache = Path(os.environ["HIPDNN_CACHE_DIR"])
        db = Path(os.environ["MIOPEN_USER_DB_PATH"])
        seen.append((cache, db, sorted(p.name for p in db.iterdir())))
        (db / f"{path.stem}.ufdb.txt").write_text("record")
        return _graph(path, [_passed()])

    runtime(run)
    return seen


@pytest.mark.parametrize(
    "extra, state",
    [((), "ootb"), (("--fast",), "ootb"), (("--autotune",), "tuned")],
    ids=["plain", "fast", "autotune"],
)
def test_runs_keep_their_selection_state_across_commands(
    tmp_path, monkeypatch, runtime, extra, state
) -> None:
    """A run without --autotune (--fast included) uses <work>/ootb, and
    --autotune uses <work>/tuned. Either replaces the inherited state and is
    kept, so the next command starts with the find records of the first;
    run.config records the work dir and --fast."""
    monkeypatch.setenv("MIOPEN_USER_DB_PATH", "/shell/db")
    seen = _recording_state(runtime)
    work, out = tmp_path / "work", tmp_path / "out.json"
    args = (*extra, "--benchmark-work-dir", str(work), "-o", str(out))

    assert _engine_main(tmp_path, 1, *args) == 0
    assert _engine_main(tmp_path, 1, *args) == 0

    (cache, db, first), (_, db2, second) = seen
    root = work / state / "hipdnn"
    assert (cache, db) == (root / "hipdnn-cache", root / "miopen-user-db")
    assert (db2, first, second) == (db, [], ["g0.ufdb.txt"])
    config = SuiteResult.load(out)["run"]["config"]
    fast = "--fast" in extra
    assert (config["benchmark_work_dir"], config["fast"]) == (str(work), fast)


@pytest.mark.parametrize("extra", [(), ("--autotune",)], ids=["ootb", "autotune"])
def test_fresh_state_is_new_empty_and_removed_after_the_command(
    tmp_path, monkeypatch, runtime, extra
) -> None:
    """--fresh-state: graphs of one command share a new, empty state in the
    system temp dir that replaces the kept one and is removed at exit; the
    next command starts empty again and the kept states get no records."""
    system_tmp = tmp_path / "system-tmp"
    system_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(system_tmp))
    seen = _recording_state(runtime)
    work = tmp_path / "work"
    args = ("--fresh-state", *extra, "--benchmark-work-dir", str(work))

    assert _engine_main(tmp_path, 2, *args) == 0
    assert _engine_main(tmp_path, 1, *args) == 0

    (cache, db, first), (_, db2, second), (_, db3, third) = seen
    assert db.parent.parent == system_tmp
    assert db.parent.name.startswith(FRESH_STATE_PREFIX)
    assert cache.parent == db.parent
    assert (db2, first, second) == (db, [], ["g0.ufdb.txt"])
    assert (db3 != db, third) == (True, [])  # the next command starts empty
    assert list(system_tmp.iterdir()) == []
    assert not list(work.glob("**/miopen-user-db/*"))


def _profiling_child(monkeypatch) -> list:
    """Run ``main`` as a profiling child; record the state the stubbed
    profiling run sees. No GPU work."""
    seen: list = []

    def run_internal_profiling(args):
        seen.append(
            (os.environ.get("HIPDNN_CACHE_DIR"), os.environ.get("MIOPEN_USER_DB_PATH"))
        )
        return 0

    monkeypatch.setattr(
        internal_profiling, "run_internal_profiling", run_internal_profiling
    )
    return seen


_PROFILING_CHILD_ARGV = ["--internal-profiling-run", "--graph", "g.json", "-e", "1"]


def test_profiling_child_runs_on_the_inherited_selection_state(monkeypatch) -> None:
    """The profiled process must not search again on a new state, so it
    keeps the parent's state unchanged."""
    monkeypatch.setenv("HIPDNN_CACHE_DIR", "/parent/hipdnn-cache")
    monkeypatch.setenv("MIOPEN_USER_DB_PATH", "/parent/miopen-user-db")
    seen = _profiling_child(monkeypatch)

    assert cli_main(_PROFILING_CHILD_ARGV) == 0

    assert seen == [("/parent/hipdnn-cache", "/parent/miopen-user-db")]


@pytest.mark.parametrize("missing", ["HIPDNN_CACHE_DIR", "MIOPEN_USER_DB_PATH"])
def test_profiling_child_without_the_parent_state_is_a_usage_error(
    monkeypatch, capsys, missing
) -> None:
    monkeypatch.setenv("HIPDNN_CACHE_DIR", "/parent/hipdnn-cache")
    monkeypatch.setenv("MIOPEN_USER_DB_PATH", "/parent/miopen-user-db")
    monkeypatch.delenv(missing)
    seen = _profiling_child(monkeypatch)

    with pytest.raises(SystemExit) as exit_info:
        cli_main(_PROFILING_CHILD_ARGV)

    assert exit_info.value.code == 2
    assert missing in capsys.readouterr().err
    assert seen == []


def test_unusable_work_dir_is_a_usage_error_before_startup(
    tmp_path, runtime, capsys
) -> None:
    runtime(lambda path: _graph(path, [_passed()]))
    blocker = tmp_path / "file"
    blocker.write_text("")
    graph = str(_graphs(tmp_path, 1)[0])
    with pytest.raises(SystemExit) as exit_info:
        cli_main(["--graph", graph, "--benchmark-work-dir", str(blocker)])
    assert exit_info.value.code == 2
    assert f"benchmark work dir {blocker}" in capsys.readouterr().err
    assert runtime.calls == []  # no runtime started


@pytest.mark.parametrize("probe_fails", [False, True], ids=["returns", "raises"])
def test_handle_is_destroyed_while_the_ootb_state_exists(
    tmp_path, monkeypatch, probe_fails
) -> None:
    """The hipDNN handle (and its MIOpen handle) is destroyed before the
    command's OOTB state is removed, also when an error escapes the run."""
    engine = create_parser().parse_args(["-e", "MIOPEN_ENGINE"]).engine[0]
    calls = _fake_hipdnn(monkeypatch, loaded=(engine,))
    monkeypatch.setattr(
        runtimes, "run_graph", lambda *a, **kw: _graph(a[0], [_passed()])
    )
    if probe_fails:

        def probe():
            raise RuntimeError("amdsmi crashed")

        monkeypatch.setattr(suite_runner_cli, "collect_environment_info", probe)
        with pytest.raises(RuntimeError, match="amdsmi crashed"):
            _engine_main(tmp_path, 1)
    else:
        assert _engine_main(tmp_path, 1) == 0

    assert calls[1:] == ["Handle", ("destroy", True)]


def test_unknown_engine_is_usage_error(tmp_path, monkeypatch) -> None:
    _fake_hipdnn(monkeypatch, loaded=())
    code, text = _run(
        _args("-e", "MIOPEN_ENGINE,0x63,NOT_AN_ENGINE", "--plugin-path", str(tmp_path)),
        _graphs(tmp_path, 1),
    )
    assert code == 2
    assert "MIOPEN_ENGINE/0x15B46865C717A122" in text
    assert ", 0x0000000000000063," in text  # an ID typed as an ID stays bare
    # Not registered, so only the parser knows the name the user typed.
    assert "NOT_AN_ENGINE/0x" in text


def test_loaded_engine_passes_startup(tmp_path, monkeypatch) -> None:
    _fake_hipdnn(monkeypatch, loaded=(0x15B46865C717A122,))
    handles, seen = [], []
    monkeypatch.setattr(
        runtimes,
        "hipdnn_planner",
        lambda handle, prime_once: handles.append(handle) or "plan",
    )
    monkeypatch.setattr(
        runtimes, "run_graph", lambda *args, **kw: seen.append(args) or "ran"
    )
    config = suite_runner_cli.SuiteConfig.from_namespace(
        _args("-e", "MIOPEN_ENGINE", "--plugin-path", str(tmp_path))
    )
    runner = runtimes.start_runtime(config, Reporter(output=io.StringIO()), ExitStack())
    assert runner("g.json", {}, []) == "ran"
    # The hipDNN planner, bound to the handle that startup created and checked.
    ((path, _, _, run_config, _, planners),) = seen
    [handle] = handles
    assert (path, run_config, planners, handle.loaded) == (
        "g.json",
        config,
        ["plan"],
        (0x15B46865C717A122,),
    )


def test_hipdnn_handle_failure_exits_1(tmp_path, monkeypatch) -> None:
    _fake_hipdnn(monkeypatch, handle_error=RuntimeError("no GPU"))
    code, text = _run(_args("--plugin-path", str(tmp_path)), _graphs(tmp_path, 1))
    assert code == 1
    assert "no GPU" in text


def test_reference_row_error_does_not_set_exit_code(tmp_path, runtime) -> None:
    # Exit code counts engine rows only, like the summary.
    ref = ProviderEngineResult.error_row("pytorch", None, "boom", role="reference")
    runtime(lambda path: _graph(path, [_passed(), ref]))
    code, _ = _run(_args(), _graphs(tmp_path, 1))
    assert code == 0


def test_failed_final_write_reports_no_results_path(tmp_path, runtime) -> None:
    out = tmp_path / "out.json"

    def run(path):
        out.mkdir()
        return _graph(path, [_passed()])

    runtime(run)
    code, text = _run(_args("-o", str(out)), _graphs(tmp_path, 1))
    assert code == 1
    assert "Results:" not in text


def test_interrupt_with_failed_write_claims_no_partial_file(tmp_path, runtime) -> None:
    out = tmp_path / "out.json"

    def run(path):
        out.mkdir()
        raise KeyboardInterrupt

    runtime(run)
    code, text = _run(_args("-o", str(out)), _graphs(tmp_path, 1))
    assert code == 130
    assert "partial results" not in text and "no results file written" in text


def test_unavailable_reference_provider_fails_before_any_graph(
    tmp_path, monkeypatch
) -> None:
    _fake_hipdnn(monkeypatch)

    def unavailable(self, *, gpu, reference):
        assert reference and not gpu
        raise runtimes.WorkerError("--validate pytorch: reference runtime unavailable")

    monkeypatch.setattr(runtimes.PyTorchWorker, "check", unavailable)

    def no_runtime(config):
        raise AssertionError("runtime started despite the unavailable provider")

    monkeypatch.setattr(runtimes, "_create_hipdnn_handle", no_runtime)
    code, text = _run(_args("--validate", "pytorch"), _graphs(tmp_path, 1))
    assert code == 1
    assert "--validate pytorch" in text


def test_available_reference_provider_passes_startup(tmp_path, monkeypatch) -> None:
    _fake_hipdnn(monkeypatch)

    def available(self, *, gpu, reference):
        assert reference and not gpu
        return False

    monkeypatch.setattr(runtimes.PyTorchWorker, "check", available)
    config = suite_runner_cli.SuiteConfig.from_namespace(
        _args("--validate", "pytorch", "--plugin-path", str(tmp_path))
    )
    with ExitStack() as resources:
        assert callable(
            runtimes.start_runtime(config, Reporter(output=io.StringIO()), resources)
        )


def test_cli_flags_reach_suite_config() -> None:
    config = suite_runner_cli.SuiteConfig.from_namespace(
        _args("--timing-block", "4", "--profiling-timeout", "99", "--perf")
    )
    assert config.timing_policy.timing_block == 4
    assert config.metrics.profiling_timeout_s == 99


@pytest.mark.parametrize("pmc_set", ["basic", "memory", "flops"])
def test_single_pass_pmc_sets_are_accepted(pmc_set) -> None:
    config = suite_runner_cli.SuiteConfig.from_namespace(_args("--pmc", pmc_set))
    assert config.metrics.pmc_set == pmc_set


def _warnings(text: str) -> str:
    return "\n".join(line for line in text.splitlines() if "WARNING:" in line)


def test_oracle_needs_no_cache_warning(tmp_path, runtime, monkeypatch) -> None:
    """OOTB plans run on an empty selection state, so hipDNN's caches no
    longer make the baseline warm."""
    for name in ("HIPDNN_DISABLE_EXACT_ENGINE_CACHE", "HIPDNN_DISABLE_CACHE"):
        monkeypatch.delenv(name, raising=False)
    runtime(lambda path: _graph(path, [_passed()]))
    _, text = _run(_args("--oracle"), _graphs(tmp_path, 1))
    assert _warnings(text) == ""


def test_final_write_survives_a_second_signal(
    tmp_path, runtime, monkeypatch, caller_handlers
) -> None:
    original = SuiteResult.write

    def write(self, *args, **kwargs):
        signal.raise_signal(signal.SIGTERM)
        signal.raise_signal(signal.SIGINT)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(SuiteResult, "write", write)
    runtime(lambda path: (_ for _ in ()).throw(KeyboardInterrupt()))
    out = tmp_path / "out.json"

    code, _ = _run(_args("-o", str(out)), _graphs(tmp_path, 1))

    assert code == 130
    assert SuiteResult.load(out)["run"]["complete"] is False
    assert all(signal.getsignal(s) is _sentinel_handler for s in _SIGNALS)


def test_hipdnn_default_records_unforced_selection():
    config = SuiteConfig.from_namespace(_args("--hipdnn-default"))
    recorded = suite_runner_cli._run_config(config)
    assert recorded["hipdnn_default"] is True
    assert recorded["engine_filter"] is None


@pytest.mark.parametrize("flag", ["--oracle", "--hipdnn-default"])
def test_rejects_forced_hipdnn_baseline_tuning(tmp_path, monkeypatch, flag):
    monkeypatch.setenv("HIPDNN_FORCE_BENCHMARKING", "1")
    code, text = _run(_args(flag), _graphs(tmp_path, 1))
    assert code == 2
    assert "HIPDNN_FORCE_BENCHMARKING" in text


def test_empty_nodes_graph_is_a_graph_error(tmp_path, runtime) -> None:
    (empty,) = _graphs(tmp_path, 1)
    doc = json.loads(empty.read_text())
    doc["nodes"] = []
    empty.write_text(json.dumps(doc))
    out = tmp_path / "out.json"
    runtime(lambda path: _graph(path, [_passed()]))
    code, _ = _run(_args("-o", str(out)), [empty])
    (graph,) = SuiteResult.load(out)["graphs"]
    assert code == 1 and graph["status"] == "error" and graph["error"]


def test_unsupported_tensor_dtype_is_no_engines_not_an_error(tmp_path, runtime) -> None:
    (graph_path,) = _graphs(tmp_path, 1)
    doc = json.loads(graph_path.read_text())
    doc["tensors"][0]["data_type"] = "int3"
    graph_path.write_text(json.dumps(doc))
    out = tmp_path / "out.json"
    runtime(lambda path: _graph(path, [_passed()]))
    code, _ = _run(_args("-o", str(out)), [graph_path])
    (graph,) = SuiteResult.load(out)["graphs"]
    assert (code, graph["status"], graph["results"]) == (0, "no_engines", [])
    assert "int3" in graph["message"] and graph["graph_id"]


def test_internal_flags_are_hidden_from_help() -> None:
    help_text = create_parser().format_help()
    assert "--internal-profiling-run" not in help_text
    assert "--no-stall-gate" not in help_text


_PYTORCH_ENV = dict(pytorch_tuning._DEFAULT_ENV)


@pytest.mark.parametrize(
    "argv", [["--validate", "pytorch"], ["-r", "pytorch"]], ids=["validate", "runtime"]
)
def test_pytorch_runs_set_rocm_flags(tmp_path, runtime, argv) -> None:
    runtime(lambda path: _graph(path, [_passed()]))
    _run(_args(*argv), _graphs(tmp_path, 1))
    assert {n: os.environ.get(n) for n in _PYTORCH_ENV} == _PYTORCH_ENV


def test_shell_value_cannot_override_pytorch_flag(tmp_path, runtime, monkeypatch):
    """The command line is the only control of what PyTorch rows measure."""
    monkeypatch.setenv("PYTORCH_MIOPEN_SUGGEST_NHWC", "0")
    runtime(lambda path: _graph(path, [_passed()]))
    _run(_args("-r", "pytorch"), _graphs(tmp_path, 1))
    assert os.environ["PYTORCH_MIOPEN_SUGGEST_NHWC"] == "1"


@pytest.mark.parametrize(("shell", "warned"), [("0", True), ("1", False)])
def test_replaced_shell_pytorch_flag_is_a_warning_under_quiet(
    tmp_path, runtime, monkeypatch, shell, warned
):
    """A shell value the run replaces must stay visible with -q: the user
    otherwise believes PyTorch rows ran with it."""
    monkeypatch.setenv("PYTORCH_MIOPEN_SUGGEST_NHWC", shell)
    runtime(lambda path: _graph(path, [_passed()]))
    out = io.StringIO()

    suite_runner_cli.run_suite_cli(
        _args("-r", "pytorch"), _graphs(tmp_path, 1), Reporter(output=out, quiet=True)
    )

    lines = [
        line
        for line in _warnings(out.getvalue()).splitlines()
        if "PYTORCH_MIOPEN_SUGGEST_NHWC" in line
    ]
    if warned:
        assert len(lines) == 1
        assert "'0'" in lines[0] and "'1'" in lines[0]
    else:
        assert lines == []


def test_hipdnn_only_run_leaves_pytorch_flags_unset(tmp_path, runtime) -> None:
    """hipDNN rows must not run under PyTorch-only settings."""
    runtime(lambda path: _graph(path, [_passed()]))
    _run(_args(), _graphs(tmp_path, 1))
    assert not any(n in os.environ for n in _PYTORCH_ENV)


@pytest.mark.parametrize(
    "argv, expected",
    [
        (["--profiling-output-dir", "x"], "--profiling-output-dir"),
        (["--pytorch-sdpa-backend", "math"], "--runtime pytorch"),
        (["--pytorch-sdpa-backend", "math", "--validate", "pytorch"], None),
        (["--pytorch-sdpa-backend", "math", "-r", "pytorch"], None),
    ],
    ids=[
        "profiling-output-dir",
        "sdpa-without-pytorch",
        "sdpa-validate",
        "sdpa-backend",
    ],
)
def test_ignored_options_warn(tmp_path, runtime, argv, expected) -> None:
    runtime(lambda path: _graph(path, [_passed()]))
    _, text = _run(_args(*argv), _graphs(tmp_path, 1))
    if expected is None:
        assert "SDPA" not in _warnings(text)
    else:
        assert expected in _warnings(text)

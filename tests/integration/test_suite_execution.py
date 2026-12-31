# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Suite runner on a real GPU: rows, metrics, engine selection, oracle, PyTorch."""

import io
import json
import re
import sys
from pathlib import Path

import pytest
from dnn_benchmarking.common.exceptions import InvalidKnobError
from dnn_benchmarking.config.benchmark_config import TimingPolicy

from dnn_benchmarking.config import (
    RuntimeName,
    MetricsConfig,
    PyTorchSdpaBackendName,
    SuiteConfig,
)
from dnn_benchmarking.execution import Executor
from dnn_benchmarking.execution.suite_runner import (
    hipdnn_planner,
    pytorch_plan,
    run_graph,
)
from dnn_benchmarking.metrics._subprocess import run_capped
from dnn_benchmarking.reporting.reporter import Reporter
from tests.conftest import expected_timer
from tests.integration.conftest import load_graph

pytestmark = pytest.mark.gpu

HEX_ID = re.compile(r"0x[0-9A-F]{16}")


def _run_conv(hipdnn, **config):
    path, graph_json, tensor_infos = load_graph("sample_conv_fwd.json")
    result = run_graph(
        path,
        graph_json,
        tensor_infos,
        SuiteConfig(
            warmup_iters=1,
            benchmark_iters=3,
            **config,
        ),
        Reporter(output=io.StringIO()),
        [hipdnn_planner(hipdnn.Handle())],
    )
    assert result.error is None, result.error
    successes = [r for r in result.results if r.status == "success"]
    assert successes, [r.skip_reason or r.error_message for r in result.results]
    return result, successes


def test_rows_carry_timing_metrics_and_v3_schema(hipdnn) -> None:
    """Default metrics on: timing, derived metrics, and a strict-JSON v3 row."""
    result, successes = _run_conv(hipdnn, warmup_ms=0.0)
    assert result.status == "ok"
    assert re.fullmatch(r"[0-9a-f]{64}", result.graph_id)

    for r in successes:
        assert r.runtime == "hipdnn"
        assert r.engine_name and not r.engine_name.startswith("0x")
        assert r.ootb.cpu_build_time_ms > 0
        assert r.ootb.gpu_kernel_stats.n == r.ootb.host_stats.n == 3
        assert r.ootb.timing.timer == "hip" and r.ootb.timing.warmup_iters == 1
        assert r.ootb.workspace_bytes >= 0
        assert r.analytical_flops > 0 and r.analytical_io_bytes > 0
        assert r.ootb.derived_tflops_per_s > 0 and r.ootb.derived_gbytes_per_s > 0

        row = json.loads(json.dumps(r.to_dict(), allow_nan=False))
        assert HEX_ID.fullmatch(row["engine"]["id"])
        assert row["engine"]["name"] == r.engine_name
        assert row["verdict"] == "unchecked"
        ootb = row["ootb"]
        assert ootb["kernel"]["median_ms"] > 0
        assert ootb["host"]["median_ms"] > 0
        assert set(ootb["kernel"]) == {"p25_ms", "median_ms", "p75_ms"}
        assert ootb["correctness"] is None
        assert row["oracle"] is None


def test_no_metrics_suppresses_basic_fields(hipdnn) -> None:
    """``--no-metrics`` skips the always-on probes; timing still runs."""
    _, successes = _run_conv(hipdnn, metrics=MetricsConfig(basic=False))
    for r in successes:
        assert r.ootb.gpu_kernel_stats is not None
        assert r.ootb.workspace_bytes is None
        assert r.analytical_flops is None
        assert r.analytical_io_bytes is None
        assert r.ootb.derived_tflops_per_s is None
        assert r.clocks_after is None


def test_engine_selection_runs_in_caller_order(hipdnn) -> None:
    """--engine is a selection kept in the caller's order, not a filter."""
    path, graph_json, _ = load_graph("sample_conv_fwd.json")
    ranked = Executor(json.dumps(graph_json), SuiteConfig().timing_policy)
    ids = ranked.discover_engines(hipdnn.Handle())
    if len(ids) < 2:
        pytest.skip(f"need two engines for the conv graph, found {len(ids)}")

    selection = list(reversed(ids))
    result, _ = _run_conv(hipdnn, engine_filter=selection)
    assert [r.engine_id for r in result.results] == selection


def test_oracle_times_a_knob_built_plan(hipdnn, plugin_path_cli_args, tmp_path) -> None:
    """--oracle builds and times a global.benchmarking plan of MIOPEN_ENGINE.

    Runs the CLI in a child process: hipDNN keeps a tuned winner in memory
    for the life of the process, so an in-process run would leave later
    tests unable to time the OOTB plan of this graph. The work dir is the
    test's own, so the tuned state starts empty and no developer state moves.
    """
    out = tmp_path / "oracle.json"
    proc = run_capped(
        [
            sys.executable,
            "-m",
            "dnn_benchmarking",
            "--graph",
            str(load_graph("sample_conv_fwd.json")[0]),
            "--warmup",
            "1",
            "--iters",
            "3",
            "--oracle",
            "--benchmark-work-dir",
            str(tmp_path / "work"),
            "-o",
            str(out),
            *plugin_path_cli_args,
        ],
        600,
    )
    assert out.is_file(), proc.stderr
    graphs = json.loads(out.read_text())["graphs"]
    rows = [r for g in graphs for r in g["results"]]
    miopen = [r for r in rows if r["engine"]["name"] == "MIOPEN_ENGINE"]
    assert miopen, (
        [(g["status"], g["message"]) for g in graphs],
        [(r["engine"]["name"], r["status"], r["message"]) for r in rows],
        proc.stderr[-4000:],
    )
    row = miopen[0]
    assert row["status"] == "success" and row["oracle_error"] is None, row

    ootb, oracle = row["ootb"], row["oracle"]
    # The tuned plan is the same object as the OOTB plan, plus one key.
    assert set(oracle) - set(ootb) == {"tuning_available"}
    # Both plans report their own plan build through the same timed path.
    assert ootb["build_ms"] > 0 and oracle["build_ms"] > 0
    assert oracle["kernel"]["median_ms"] > 0
    assert oracle["tuning_available"] is True
    for plan in (ootb, oracle):
        dispatch = plan["dispatch"]
        assert dispatch and dispatch["kernels"], (row["warnings"], proc.stderr)
        assert all("<unknown kernel>" not in name for name in dispatch["kernels"])
    # The provider logs no tuning line for plain convolution plans, so the
    # knob is pinned by the unit test
    # test_tuned_run_is_a_benchmarking_build_of_the_row_engine_with_the_run_policy.


def test_oracle_times_dgrad_and_fwd(hipdnn, plugin_path_cli_args, tmp_path):
    """Both tuned rows must complete when the suite measures two convolutions."""
    dgrad, fwd = (
        load_graph(f"sample_conv_{direction}.json")[0] for direction in ("dgrad", "fwd")
    )

    def run(name, paths):
        output = tmp_path / f"{name}.json"
        proc = run_capped(
            [
                sys.executable,
                "-m",
                "dnn_benchmarking",
                "--graph",
                *map(str, paths),
                "--engine",
                "MIOPEN_ENGINE",
                "--oracle",
                "--fresh-state",
                "--oracle-timeout",
                "180",
                "--warmup",
                "1",
                "--iters",
                "3",
                "--benchmark-work-dir",
                str(tmp_path / "work"),
                "--output",
                str(output),
                *plugin_path_cli_args,
            ],
            900,
        )
        assert proc.returncode == 0, proc.stderr[-4000:]
        graphs = json.loads(output.read_text())["graphs"]
        assert [Path(graph["graph_path"]).name for graph in graphs] == [
            path.name for path in paths
        ]
        for graph in graphs:
            [row] = graph["results"]
            assert row["status"] == "success" and row["oracle_error"] is None, row
            assert row["oracle"]["tuning_available"]
            assert row["oracle"]["kernel"]["median_ms"] > 0
            assert row["oracle"]["timing"]["samples"] == 3

    run("dgrad-control", [dgrad])
    run("fwd-control", [fwd])
    run("mixed-suite", [dgrad, fwd])


@pytest.mark.parametrize("graph_name", ["sample_conv_fwd.json", "sample_relu.json"])
def test_pytorch_runtime_times_graph(torch_gpu, graph_name: str) -> None:
    """--runtime pytorch: one timed pytorch row per graph, no hipDNN."""
    path, graph_json, tensor_infos = load_graph(graph_name)
    config = SuiteConfig(warmup_iters=1, benchmark_iters=2, runtime=RuntimeName.PYTORCH)
    result = run_graph(
        path,
        graph_json,
        tensor_infos,
        config,
        Reporter(output=io.StringIO()),
        [pytorch_plan],
    )

    [row] = result.results
    assert (row.runtime, row.status, row.verdict) == (
        "pytorch",
        "success",
        "unchecked",
    ), row.error_message
    assert row.ootb.gpu_kernel_stats.n == row.ootb.host_stats.n == 2
    assert row.ootb.timing.timer == expected_timer()


@pytest.mark.parametrize(
    "graph_name, selection",
    [
        ("sample_sdpa.json", PyTorchSdpaBackendName.DEFAULT),
        ("sample_sdpa.json", PyTorchSdpaBackendName.FLASH),
        ("sample_sdpa.json", PyTorchSdpaBackendName.EFFICIENT),
        ("sample_sdpa.json", PyTorchSdpaBackendName.MATH),
        ("sample_sdpa_backward.json", PyTorchSdpaBackendName.DEFAULT),
        ("sample_sdpa_backward.json", PyTorchSdpaBackendName.EFFICIENT),
    ],
)
def test_pytorch_sdpa_row_records_its_backend_and_kernels(
    torch_gpu, graph_name: str, selection: PyTorchSdpaBackendName
) -> None:
    """The row names the GPU kernels of one launch of its timed path, and the
    SDPA backend that a strict selection forced."""
    from dnn_benchmarking.common import torch_support

    path, graph_json, tensor_infos = load_graph(graph_name)
    config = SuiteConfig(
        warmup_iters=1,
        benchmark_iters=2,
        runtime=RuntimeName.PYTORCH,
        pytorch_sdpa_backend=selection,
    )
    result = run_graph(
        path,
        graph_json,
        tensor_infos,
        config,
        Reporter(output=io.StringIO()),
        [pytorch_plan],
    )

    [row] = result.results
    if selection is not PyTorchSdpaBackendName.DEFAULT and row.status != "success":
        pytest.skip(f"{selection.value} SDPA does not run here: {row.error_message}")
    assert row.status == "success", row.error_message or row.skip_reason
    dispatch = json.loads(json.dumps(row.to_dict()))["ootb"]["dispatch"]
    kernels = dispatch["kernels"]
    assert kernels and len(set(kernels)) == len(kernels), (dispatch, row.warnings)
    assert all("<unknown kernel>" not in name for name in kernels)
    if selection is not PyTorchSdpaBackendName.DEFAULT:
        assert dispatch["sdpa_backend"] == selection.value, dispatch
    backends = (dispatch["sdpa_backend"] or "").split(",")
    if torch_support.is_rocm_build() and {"flash", "efficient"}.intersection(backends):
        assert dispatch["fa_library"] in {"aotriton", "ck"}, dispatch
    else:
        assert dispatch["fa_library"] is None, dispatch


@pytest.fixture
def rocm_ck(torch_gpu):
    if torch_gpu.version.hip is None:
        pytest.skip("CK SDPA requires ROCm PyTorch")
    preference = getattr(torch_gpu.backends.cuda, "preferred_rocm_fa_library", None)
    if preference is None:
        pytest.skip("PyTorch does not expose the ROCm attention library preference")
    previous = preference()
    try:
        if preference("ck").name.lower() != "ck":
            pytest.skip("PyTorch did not select CK")
    except (RuntimeError, ValueError) as error:
        pytest.skip(f"PyTorch cannot select CK: {error}")
    finally:
        preference(previous)
    return torch_gpu


def test_pytorch_efficient_ck_dispatch_with_bias(rocm_ck, tmp_path) -> None:
    _, graph, _ = load_graph("sample_sdpa.json")
    graph["nodes"][0]["inputs"]["attn_mask_tensor_uid"] = 5
    graph["tensors"].append(
        {
            "uid": 5,
            "name": "bias",
            "dims": [1, 1, 16, 16],
            "strides": [256, 256, 16, 1],
            "data_type": "bfloat16",
            "virtual": False,
        }
    )
    graph_path = tmp_path / "biased_sdpa.json"
    graph_path.write_text(json.dumps(graph))
    output = tmp_path / "results.json"
    proc = run_capped(
        [
            sys.executable,
            "-m",
            "dnn_benchmarking",
            "-g",
            str(graph_path),
            "--runtime",
            "pytorch",
            "--pytorch-sdpa-backend",
            "efficient",
            "--pytorch-rocm-fa-library",
            "ck",
            "--pytorch-dispatch",
            "--warmup",
            "1",
            "--iters",
            "2",
            "--benchmark-work-dir",
            str(tmp_path / "work"),
            "-o",
            str(output),
        ],
        120,
    )

    assert proc.returncode == 0, proc.stderr
    [result] = json.loads(output.read_text())["graphs"]
    [row] = result["results"]
    assert row["verdict"] == "unchecked", row
    dispatch = row["ootb"]["dispatch"]
    assert (dispatch["sdpa_backend"], dispatch["fa_library"]) == ("efficient", "ck")
    assert dispatch["kernels"]


def test_pytorch_flash_ck_backward_matches_reference_with_unaligned_heads(
    rocm_ck,
) -> None:
    from dnn_benchmarking.execution.buffer_manager import generate_input_data
    from dnn_benchmarking.execution.pytorch_buffer_manager import (
        PyTorchCudaBufferManager,
    )
    from dnn_benchmarking.execution.pytorch_executor import PyTorchCudaExecutor
    from dnn_benchmarking.graph import GraphLoader
    from dnn_benchmarking.validation import ReferenceProviderRegistry

    _, graph, _ = load_graph("sample_sdpa_backward.json")
    graph["name"] = "sdpa_backward_2x2x64x60"
    graph["io_data_type"] = graph["intermediate_data_type"] = "half"
    for tensor in graph["tensors"]:
        width = 1 if tensor["name"] == "stats" else 60
        tensor["dims"] = [2, 2, 64, width]
        tensor["strides"] = [2 * 64 * width, 64 * width, width, 1]
        tensor["data_type"] = "float" if width == 1 else "half"
    graph["nodes"][0]["parameters"]["attn_scale_value"] = 60**-0.5
    infos = GraphLoader().extract_tensor_info(graph)
    inputs = generate_input_data(infos, seed=0, graph_json=graph)
    reference = ReferenceProviderRegistry.get_provider("pytorch").compute_reference(
        graph, inputs
    )
    executor = PyTorchCudaExecutor(
        graph,
        TimingPolicy(warmup_iters=1, iters=2),
        pytorch_sdpa_backend=PyTorchSdpaBackendName.FLASH,
        pytorch_rocm_fa_library="ck",
    )
    executor.prepare()

    with PyTorchCudaBufferManager(infos, device=executor.device) as buffers:
        buffers.allocate_all()
        buffers.load_input_data(inputs)
        buffers.zero_outputs()
        measurement = executor.benchmark(buffers.get_tensors())
        dispatch = executor.capture_dispatch()
        assert (dispatch["sdpa_backend"], dispatch["fa_library"]) == ("flash", "ck")
        assert dispatch["kernels"]
        assert "head_padding" in measurement.timed_work_notes
        executor.execute_once(buffers.get_tensors())
        for uid in graph["nodes"][0]["outputs"].values():
            if uid is not None:
                actual = buffers.get_output_tensor(uid).float().cpu()
                expected = rocm_ck.from_numpy(reference[uid].host_data()).float()
                rocm_ck.testing.assert_close(
                    actual,
                    expected,
                    rtol=3e-2,
                    atol=3e-3,
                    msg=lambda detail: f"Gradient tensor {uid}: {detail}",
                )


def test_nondefault_sdpa_backend_errors_without_native_sdpa(torch_gpu) -> None:
    """A strict SDPA selection rejects a graph that never reaches native SDPA."""
    path, graph_json, tensor_infos = load_graph("sample_conv_fwd.json")
    config = SuiteConfig(
        warmup_iters=1,
        benchmark_iters=2,
        runtime=RuntimeName.PYTORCH,
        pytorch_sdpa_backend=PyTorchSdpaBackendName.MATH,
    )
    result = run_graph(
        path,
        graph_json,
        tensor_infos,
        config,
        Reporter(output=io.StringIO()),
        [pytorch_plan],
    )

    [row] = result.results
    assert row.verdict == "error"
    assert row.ootb.gpu_kernel_stats is None and row.ootb.host_stats is None


def _first_miopen_engine_with_knobs(hipdnn):
    """Pick a sample_conv_fwd engine exposing global.benchmarking and workspace_size_limit."""
    path, graph_json, tensor_infos = load_graph("sample_conv_fwd.json")
    handle = hipdnn.Handle()
    graph_str = json.dumps(graph_json)
    engines = Executor(graph_str, TimingPolicy()).discover_engines(handle)
    for eid in engines:
        ex = Executor(graph_str, TimingPolicy())
        ex._build_through_operation_graph(handle)
        exposed = {k.knob_id: k for k in ex._get_exposed_knobs(eid)}
        if {"global.benchmarking", "global.workspace_size_limit"} <= set(exposed):
            ws_default = int(exposed["global.workspace_size_limit"].default_value)
            return path, graph_json, tensor_infos, eid, ws_default
    pytest.skip(
        "No sample_conv_fwd engine exposes global.benchmarking and workspace_size_limit"
    )


def test_hipdnn_knob_pinning_validates_and_records_typed_knobs(hipdnn) -> None:
    """--knob pins real hipDNN knobs, skips constraint violations, and rejects unknown IDs."""
    path, graph_json, tensor_infos, eid, _ = _first_miopen_engine_with_knobs(hipdnn)
    handle = hipdnn.Handle()
    pinned = {"global.benchmarking": 0, "global.workspace_size_limit": 0}

    result = run_graph(
        path,
        graph_json,
        tensor_infos,
        SuiteConfig(
            warmup_iters=1,
            benchmark_iters=2,
            engine_filter=[eid],
            knobs=pinned,
        ),
        Reporter(output=io.StringIO()),
        [hipdnn_planner(handle)],
    )
    assert result.error is None, result.error
    [row] = result.results
    assert row.status == "success", row.error_message or row.skip_reason
    assert row.knobs == pinned
    row_dict = json.loads(json.dumps(row.to_dict(), allow_nan=False))
    assert row_dict["engine"]["knobs"] == pinned

    # Out-of-range value for IntConstraint{min=0, max=1} produces a skipped row.
    oob = run_graph(
        path,
        graph_json,
        tensor_infos,
        SuiteConfig(
            warmup_iters=1,
            benchmark_iters=2,
            engine_filter=[eid],
            knobs={"global.benchmarking": 99},
        ),
        Reporter(output=io.StringIO()),
        [hipdnn_planner(handle)],
    )
    [oob_row] = oob.results
    assert oob_row.status == "skipped"
    assert oob_row.skip_reason and "global.benchmarking" in oob_row.skip_reason

    # Unknown knob ID raises fatal InvalidKnobError through the real backend.
    with pytest.raises(InvalidKnobError, match="nonexistent.knob"):
        run_graph(
            path,
            graph_json,
            tensor_infos,
            SuiteConfig(
                warmup_iters=1,
                benchmark_iters=2,
                engine_filter=[eid],
                knobs={"nonexistent.knob": 1},
            ),
            Reporter(output=io.StringIO()),
            [hipdnn_planner(handle)],
        )


def test_hipdnn_sweep_knobs_runs_baseline_and_candidates(hipdnn, tmp_path) -> None:
    """--sweep-knobs runs baseline + valid candidates and skips out-of-range candidates."""
    path, graph_json, tensor_infos, eid, ws_default = _first_miopen_engine_with_knobs(
        hipdnn
    )
    ws_alt = max(1, ws_default // 2)
    candidates_path = tmp_path / "candidates.json"
    candidates_path.write_text(
        json.dumps(
            [
                {"id": "ws0", "knobs": {"global.workspace_size_limit": 0}},
                {"id": "ws_alt", "knobs": {"global.workspace_size_limit": ws_alt}},
                {"id": "oob", "knobs": {"global.benchmarking": 99}},
            ]
        )
    )

    result = run_graph(
        path,
        graph_json,
        tensor_infos,
        SuiteConfig(
            warmup_iters=1,
            benchmark_iters=2,
            engine_filter=[eid],
            sweep_knobs=True,
            knob_candidates=candidates_path,
        ),
        Reporter(output=io.StringIO()),
        [hipdnn_planner(hipdnn.Handle())],
    )
    assert result.error is None, result.error
    assert len(result.results) == 4
    base, ws0, ws_alt_row, oob = result.results

    assert base.status == "success" and base.knobs is None
    assert ws0.status == "success"
    assert ws0.engine_name == f"{base.engine_name}[ws0]"
    assert ws0.knobs == {"global.workspace_size_limit": 0}
    assert ws_alt_row.status == "success"
    assert ws_alt_row.engine_name == f"{base.engine_name}[ws_alt]"
    assert ws_alt_row.knobs == {"global.workspace_size_limit": ws_alt}
    assert oob.status == "skipped"
    assert oob.engine_name == f"{base.engine_name}[oob]"
    assert oob.skip_reason

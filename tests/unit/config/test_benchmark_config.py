# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Tests for SuiteConfig, ValidationConfig and TimingPolicy."""

from pathlib import Path

import numpy as np
import pytest

from dnn_benchmarking.cli.config_file import apply_config_file
from dnn_benchmarking.cli.parser import create_parser
from dnn_benchmarking.config import (
    RuntimeName,
    PyTorchSdpaBackendName,
    SuiteConfig,
    TimingPolicy,
    ValidationConfig,
)
from dnn_benchmarking.config.benchmark_config import AiterRows
from dnn_benchmarking.execution.buffer_manager import generate_input_data
from dnn_benchmarking.graph.tensor_info import TensorInfo


def _namespace(argv: list[str]):
    args = create_parser(suppress_defaults=True).parse_args(argv)
    apply_config_file(args)
    return args


class TestFromNamespace:
    """SuiteConfig.from_namespace maps merged CLI/config args onto the config."""

    def test_config_file_and_cli_values_reach_suite_config(
        self, tmp_path: Path
    ) -> None:
        config = tmp_path / "bench.toml"
        config.write_text(
            """
version = 1
warmup = 1
iters = 2
min_time_ms = 5
cache_mode = "cold"
oracle = true
metrics = false
rtol = 1e-3

[[engines]]
id = "MIOPEN_ENGINE"

[[engines]]
id = 1
"""
        )
        args = _namespace(
            ["--config", str(config), "--seed", "7", "--plugin-path", "/plugins"]
        )

        suite = SuiteConfig.from_namespace(args)

        assert suite.timing_policy == TimingPolicy(
            warmup_iters=1, iters=2, min_time_ms=5.0, cache_mode="cold"
        )
        assert suite.seed == 7
        assert suite.engine_filter is None  # --plugin-path replaces the matrix
        assert suite.plugin_paths == [Path("/plugins")]
        assert suite.oracle is True
        assert suite.metrics.basic is False
        assert suite.validation.tolerance_override == (1e-3, 1e-3)

    @pytest.mark.parametrize("source", ["cli", "config_file"])
    def test_inputs_are_reproducible_without_a_seed(
        self, tmp_path: Path, source: str
    ) -> None:
        """Two runs without --seed or a config `seed` get the same inputs.

        Regression: the seed default was None, so every run, and every
        profiling child, drew different random inputs.
        """
        argv = ["-g", "g.json"]
        if source == "config_file":
            config = tmp_path / "bench.toml"
            config.write_text('version = 1\ngraphs = ["g.json"]\n')
            argv = ["--config", str(config)]
        tensor = TensorInfo(
            uid=1,
            name="x",
            dims=[64],
            strides=[1],
            data_type="float",
            is_virtual=False,
            is_output=False,
        )

        first, second = (
            generate_input_data(
                [tensor], SuiteConfig.from_namespace(_namespace(argv)).seed
            )
            for _ in range(2)
        )

        np.testing.assert_array_equal(first[1], second[1])

    def test_shipped_run_defaults(self) -> None:
        """docs/usage.md documents these; default-path trend numbers depend on them."""
        suite = SuiteConfig.from_namespace(_namespace(["-g", "g.json"]))

        policy = suite.timing_policy
        assert (
            policy.warmup_iters,
            policy.iters,
            policy.min_time_ms,
            policy.max_iters,
            policy.cache_mode,
            policy.timing_block,
        ) == (10, 100, 0.0, 10_000, "warm", 1)
        assert suite.metrics.profiling_timeout_s == 600

    def test_hipdnn_without_plugin_path_uses_rocm_path(self, monkeypatch) -> None:
        monkeypatch.setenv("ROCM_PATH", "/opt/rocm-x")
        suite = SuiteConfig.from_namespace(_namespace(["-g", "g.json"]))
        assert suite.plugin_paths == [Path("/opt/rocm-x/lib/hipdnn_plugins/engines")]

    def test_pytorch_runtime_gets_no_default_plugin_path(self, monkeypatch) -> None:
        monkeypatch.setenv("ROCM_PATH", "/opt/rocm-x")
        suite = SuiteConfig.from_namespace(_namespace(["-r", "pytorch"]))
        assert suite.plugin_paths is None

    def test_pmc_all_with_multipass_reaches_metrics_config(self) -> None:
        args = _namespace(["-g", "g.json", "--pmc", "all", "--pmc-allow-multipass"])
        metrics = SuiteConfig.from_namespace(args).metrics
        assert (metrics.pmc_set, metrics.pmc_allow_multipass) == ("all", True)

    @pytest.mark.parametrize(
        ("argv", "flag"),
        [
            (["-e", "1"], "--engine"),
            (["--plugin-path", "/p"], "--plugin-path"),
            (["--validate", "pytorch"], "--validate pytorch"),
            (["--pmc", "basic"], "--pmc"),
            (["--trace"], "--trace"),
            (["--perf"], "--perf"),
            (["--roofline"], "--roofline"),
            (["--autotune"], "--autotune"),
        ],
    )
    def test_pytorch_runtime_rejects_hipdnn_only_options(
        self, argv: list[str], flag: str
    ) -> None:
        args = _namespace(["-r", "pytorch", *argv])
        with pytest.raises(ValueError, match=f"{flag}.*--runtime pytorch"):
            SuiteConfig.from_namespace(args)

    def test_pytorch_runtime_accepts_oracle(self) -> None:
        """PyTorch rows get their tuned run in a child process."""
        args = _namespace(["-r", "pytorch", "--oracle"])
        assert SuiteConfig.from_namespace(args).oracle is True


class TestSuiteConfigValidation:
    @pytest.mark.parametrize(
        ("kwargs", "flag"),
        [
            ({"warmup_iters": -1}, "--warmup"),
            ({"benchmark_iters": 0}, "--iters"),
            ({"min_time_ms": -1.0}, "--min-time-ms"),
            ({"cache_mode": "hot"}, "--cache-mode"),
            ({"timing_block": 0}, "--timing-block"),
            ({"cache_mode": "cold", "timing_block": 2}, "--timing-block"),
            ({"engine_filter": []}, "--engine"),
            ({"runtime": "pytorch", "excluded_engines": [1]}, "--exclude-engine"),
            ({"runtime": "cudnn", "excluded_engines": [1]}, "--exclude-engine"),
            ({"runtime": "rocke", "excluded_engines": [1]}, "--exclude-engine"),
            ({"runtime": "aiter", "excluded_engines": [1]}, "--exclude-engine"),
            ({"runtime": "tensorflow"}, "--runtime"),
            # --autotune would tune the OOTB plan too: nothing to compare.
            ({"oracle": True, "autotune": True}, "--autotune"),
            ({"pytorch_sdpa_backend": "aotriton"}, "--pytorch-sdpa-backend"),
            (
                {"pytorch_sdpa_backend": "math", "pytorch_rocm_fa_library": "x"},
                "--pytorch-rocm-fa-library",
            ),
        ],
    )
    def test_invalid_values_name_the_flag(self, kwargs: dict, flag: str) -> None:
        with pytest.raises(ValueError, match=flag):
            SuiteConfig(**kwargs)

    @pytest.mark.parametrize(
        ("engines", "knobs"),
        [
            (None, [{"tile": 1}]),
            ([1, 2], [{"tile": 1}]),
            ([1], [{"tile": 1}, None]),
            ([1], []),
        ],
    )
    def test_engine_knob_entries_must_match_engine_count(self, engines, knobs):
        with pytest.raises(ValueError):
            SuiteConfig(engine_filter=engines, engine_knobs=knobs)

    def test_max_iters_below_iters_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="max_iters must be >= iters"):
            TimingPolicy(iters=5, max_iters=4)

    def test_iters_above_the_default_cap_raise_the_cap(self) -> None:
        policy = SuiteConfig(benchmark_iters=20_000).timing_policy
        assert policy.max_iters >= policy.iters == 20_000

    @pytest.mark.parametrize("backend", [b.value for b in PyTorchSdpaBackendName])
    def test_accepts_every_sdpa_backend(self, backend: str) -> None:
        assert SuiteConfig(pytorch_sdpa_backend=backend).pytorch_sdpa_backend.value == (
            backend
        )

    @pytest.mark.parametrize("backend", ["default", "flash", "efficient"])
    def test_rocm_fa_library_is_accepted_for_fused_sdpa(self, backend: str) -> None:
        args = _namespace(
            [
                "-r",
                "pytorch",
                "--pytorch-sdpa-backend",
                backend,
                "--pytorch-rocm-fa-library",
                "ck",
            ]
        )
        config = SuiteConfig.from_namespace(args)
        assert config.pytorch_sdpa_backend.value == backend
        assert config.pytorch_rocm_fa_library == "ck"

    @pytest.mark.parametrize("library", ["", " \t"])
    def test_rocm_fa_library_rejects_blank_values(self, library: str) -> None:
        with pytest.raises(ValueError, match="--pytorch-rocm-fa-library"):
            SuiteConfig.from_namespace(
                _namespace(["-r", "pytorch", "--pytorch-rocm-fa-library", library])
            )

    @pytest.mark.parametrize("backend", ["cudnn", "overrideable"])
    def test_rocm_fa_library_rejects_other_fused_backends(self, backend: str) -> None:
        with pytest.raises(ValueError, match="--pytorch-rocm-fa-library"):
            SuiteConfig(
                runtime="pytorch",
                pytorch_sdpa_backend=backend,
                pytorch_rocm_fa_library="ck",
            )

    def test_runtime_string_is_normalised(self) -> None:
        assert SuiteConfig(runtime="pytorch").runtime is RuntimeName.PYTORCH

    def test_default_runtime_is_hipdnn_alone(self) -> None:
        config = SuiteConfig.from_namespace(_namespace([]))
        assert (config.runtime, config.runtimes) == (
            RuntimeName.HIPDNN,
            (RuntimeName.HIPDNN,),
        )

    def test_runtime_list_runs_hipdnn_first_whatever_the_typed_order(self) -> None:
        """hipDNN binds HIP before torch, and its rows exist before rocKE runs."""
        config = SuiteConfig(runtime="rocke, hipdnn")
        assert config.runtimes == (RuntimeName.HIPDNN, RuntimeName.ROCKE)
        assert config.runtime is RuntimeName.HIPDNN

    @pytest.mark.parametrize(
        "runtime, runtimes, aiter_rows",
        [
            ("aiter", (RuntimeName.AITER,), AiterRows.ALL),
            ("aiter:auto", (RuntimeName.AITER,), AiterRows.AUTO),
            (
                "aiter:auto,hipdnn",
                (RuntimeName.HIPDNN, RuntimeName.AITER),
                AiterRows.AUTO,
            ),
            ("hipdnn", (RuntimeName.HIPDNN,), AiterRows.ALL),
        ],
    )
    def test_aiter_auto_is_the_aiter_runtime_with_only_its_auto_row(
        self, runtime, runtimes, aiter_rows
    ) -> None:
        config = SuiteConfig(runtime=runtime)
        assert (config.runtimes, config.aiter_rows) == (runtimes, aiter_rows)

    @pytest.mark.parametrize(
        "runtime, match",
        [
            ("hipdnn,rocke,hipdnn", "twice"),
            ("aiter,aiter:auto", "twice"),
            ("hipdnn,", "must be one of"),
            ("x", "x"),
            ("aiter:ck", "must be one of: .*aiter:auto"),
        ],
    )
    def test_bad_runtime_list_names_the_flag(self, runtime: str, match: str) -> None:
        with pytest.raises(ValueError, match=f"--runtime .*{match}"):
            SuiteConfig(runtime=runtime)

    @pytest.mark.parametrize(
        "argv",
        [
            ["--oracle", "-e", "MIOPEN_ENGINE"],
            ["--autotune", "--validate", "pytorch"],
        ],
    )
    def test_an_option_one_selected_runtime_honours_is_accepted(
        self, argv: list[str]
    ) -> None:
        """With hipdnn,rocke the hipDNN-only options apply to the hipDNN rows."""
        SuiteConfig.from_namespace(_namespace(["-r", "hipdnn,rocke", *argv]))

    @pytest.mark.parametrize(
        "runtime, argv, flag",
        [
            ("rocke", ["--oracle"], "--oracle"),
            ("pytorch,rocke", ["--autotune"], "--autotune"),
            # AITER rows read no hipDNN plugins.
            ("aiter", ["--plugin-path", "/plugins"], "--plugin-path"),
            # The reference row would time the pytorch runtime's graph again.
            ("hipdnn,pytorch", ["--validate", "pytorch"], "--validate pytorch"),
        ],
    )
    def test_an_option_no_selected_runtime_honours_is_rejected(
        self, runtime: str, argv: list[str], flag: str
    ) -> None:
        args = _namespace(["-r", runtime, *argv])
        with pytest.raises(ValueError, match=f"{flag} not supported with --runtime"):
            SuiteConfig.from_namespace(args)

    def test_aiter_alone_reads_no_plugin_path(self) -> None:
        """Only hipDNN and rocKE fall back to the ROCm plugin directory."""
        config = SuiteConfig.from_namespace(_namespace(["-r", "aiter"]))
        assert (config.runtimes, config.plugin_paths) == ((RuntimeName.AITER,), None)


class TestFast:
    """--fast runs one engine in this process; it rejects what needs more."""

    _BASE = ["--fast", "-e", "MIOPEN_ENGINE", "--plugin-path", "/p/libmiopen.so"]

    def test_one_engine_and_one_plugin_file_is_accepted_with_selection_options(
        self,
    ) -> None:
        argv = [*self._BASE, "--autotune", "--benchmark-work-dir", "/w"]
        config = SuiteConfig.from_namespace(_namespace(argv))
        assert (config.fast, config.autotune, config.benchmark_work_dir) == (
            True,
            True,
            str(Path("/w")),
        )

    @pytest.mark.parametrize(
        "argv, flag",
        [
            (["--validate", "pytorch"], "--validate"),
            (["--exclude-engine", "7"], "--exclude-engine"),
            (["--oracle"], "--oracle"),
            (["--pmc", "basic"], "--pmc"),
            (["--trace"], "--trace"),
            (["--perf"], "--perf"),
            (["--roofline"], "--roofline"),
            (["-r", "hipdnn,rocke"], "--runtime other than hipdnn"),
        ],
    )
    def test_rejects_what_one_process_cannot_do(self, argv, flag) -> None:
        with pytest.raises(ValueError, match=f"{flag} not supported with --fast"):
            SuiteConfig.from_namespace(_namespace([*self._BASE, *argv]))

    @pytest.mark.parametrize(
        "argv",
        [
            ["--fast", "--plugin-path", "/p/libmiopen.so"],
            ["--fast", "-e", "1,2", "--plugin-path", "/p/libmiopen.so"],
        ],
        ids=["no-engine", "two-engines"],
    )
    def test_requires_exactly_one_engine(self, argv) -> None:
        with pytest.raises(ValueError, match="--fast requires exactly one --engine"):
            SuiteConfig.from_namespace(_namespace(argv))


class TestSuiteConfigPluginPaths:
    """Tests for SuiteConfig engine/plugin path selection."""

    def test_single_plugin_path_applies_to_all_engines(self) -> None:
        config = SuiteConfig(engine_filter=[1, 2], plugin_paths=[Path("/plugins/a")])
        selections = config.engine_selections_for([1, 2])

        assert [s.plugin_path for s in selections] == [Path("/plugins/a")] * 2
        assert config.plugin_path == Path("/plugins/a")

    @pytest.mark.parametrize(
        "engines, paths", [([1, 1], ["a", "b"]), ([2, 1], ["b", "a"])]
    )
    def test_plugin_paths_pair_with_engines_in_caller_order(
        self, engines: list[int], paths: list[str]
    ) -> None:
        plugin_paths = [Path("/plugins") / p for p in paths]
        config = SuiteConfig(engine_filter=engines, plugin_paths=plugin_paths)

        selections = config.engine_selections_for(engines)

        assert [s.engine_id for s in selections] == engines
        assert [s.plugin_path for s in selections] == plugin_paths
        assert config.plugin_path is None

    def test_multiple_plugin_paths_require_engine_filter(self) -> None:
        with pytest.raises(ValueError, match="requires --engine"):
            SuiteConfig(plugin_paths=[Path("/plugins/a"), Path("/plugins/b")])

    def test_plugin_path_count_must_match_engine_count(self) -> None:
        with pytest.raises(ValueError, match="entry count"):
            SuiteConfig(
                engine_filter=[1, 2, 3],
                plugin_paths=[Path("/plugins/a"), Path("/plugins/b")],
            )


class TestValidationConfig:
    def test_both_tolerances_override_dtype_defaults(self) -> None:
        assert ValidationConfig(rtol=1e-3, atol=1e-4).tolerance_override == (1e-3, 1e-4)

    def test_single_tolerance_applies_to_both_values(self) -> None:
        assert ValidationConfig(rtol=1e-3).tolerance_override == (1e-3, 1e-3)
        assert ValidationConfig(atol=1e-4).tolerance_override == (1e-4, 1e-4)

    def test_enabled_tracks_provider(self) -> None:
        assert ValidationConfig(provider="none").enabled is False
        assert ValidationConfig(provider="pytorch").enabled is True

    @pytest.mark.parametrize(
        ("kwargs", "flag"),
        [
            ({"provider": "invalid"}, "--validate"),
            ({"rtol": -1e-5}, "--rtol"),
            ({"atol": -1e-8}, "--atol"),
            ({"precision": "float32"}, "--reference-precision"),
        ],
    )
    def test_invalid_values_name_the_flag(self, kwargs: dict, flag: str) -> None:
        with pytest.raises(ValueError, match=flag):
            ValidationConfig(**kwargs)

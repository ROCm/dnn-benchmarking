# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""The hipDNN CLI loads bindings before PyTorch and preloads before timing."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from dnn_benchmarking.common.rocm_runtime import profiler_child_env

_REPO = Path(__file__).resolve().parents[3]

pytest.importorskip("torch")


def _run_with_fake_frontend(
    tmp_path: Path, *extra_args: str, import_error: str | None = None
) -> tuple[subprocess.CompletedProcess[str], Path]:
    fake = tmp_path / "fake" / "hipdnn_frontend"
    fake.mkdir(parents=True)
    record = tmp_path / "torch_load_order.txt"
    code = textwrap.dedent(
        f"""
        import sys
        from pathlib import Path

        Path({str(record)!r}).write_text(str("torch" in sys.modules))

        class PluginLoadingMode:
            ABSOLUTE = "absolute"

        def set_engine_plugin_paths(paths, mode):
            pass

        class Handle:
            def __init__(self):
                path = Path({str(record)!r})
                path.write_text(path.read_text() + "\\n" + str("torch" in sys.modules))
                raise RuntimeError("synthetic handle has no GPU")
        """
    )
    if import_error:
        code += f"raise ImportError({import_error!r})\n"
    (fake / "__init__.py").write_text(code)

    if "--fast" in extra_args:
        plugin_path = tmp_path / "libmiopen_plugin.so"
        plugin_path.touch()
    else:
        plugin_path = tmp_path / "plugins"
        plugin_path.mkdir()
    # The PyTorch-only runtime rejects hipDNN-specific plugin flags.
    plugin_args = (
        []
        if extra_args == ("--runtime", "pytorch")
        else ["--plugin-path", str(plugin_path)]
    )
    env = profiler_child_env()
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(fake.parent), str(_REPO / "src"), env.get("PYTHONPATH")) if p
    )
    env["DNN_BENCH_WORKSPACE"] = str(tmp_path / "workspace")
    env["ROCM_PATH"] = str(tmp_path / "other-rocm")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "dnn_benchmarking",
            "--graph",
            str(_REPO / "graphs" / "sample_relu.json"),
            *plugin_args,
            "--warmup",
            "1",
            "--iters",
            "2",
            *extra_args,
        ],
        cwd=_REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    return result, record


@pytest.mark.parametrize(
    "extra_args",
    [(), ("--validate", "pytorch")],
    ids=("hipdnn", "hipdnn-with-pytorch-reference"),
)
def test_hipdnn_bindings_load_first_and_torch_loads_before_handle_creation(
    tmp_path: Path, extra_args: tuple[str, ...]
) -> None:
    result, record = _run_with_fake_frontend(tmp_path, *extra_args)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "hipDNN handle creation failed: synthetic handle has no GPU" in (
        result.stdout + result.stderr
    )
    assert record.read_text().splitlines() == ["False", "True"]


def test_fast_does_not_import_torch_during_startup(tmp_path: Path) -> None:
    result, record = _run_with_fake_frontend(
        tmp_path, "--fast", "--engine", "MIOPEN_ENGINE"
    )
    assert result.returncode == 1, result.stderr
    assert record.read_text().splitlines() == ["False", "False"]


def test_pytorch_runtime_imports_torch_before_optional_hip_timer(
    tmp_path: Path,
) -> None:
    result, record = _run_with_fake_frontend(tmp_path, "--runtime", "pytorch")
    if result.returncode:
        assert result.returncode == 1, result.stdout + result.stderr
        assert "--runtime pytorch: PyTorch sees no GPU" in (
            result.stdout + result.stderr
        )
        assert not record.exists()  # CPU-only torch stops before GPU timing.
    else:
        assert "Summary: 1 graph(s)" in result.stdout
        if record.exists():
            # ROCm can use hipDNN's HIP event timer after loading torch.
            assert record.read_text() == "True"


def test_native_binding_import_error_is_reported(tmp_path: Path) -> None:
    symbol = "undefined symbol: hipdnnGetEngineNameById_ext"
    result, record = _run_with_fake_frontend(
        tmp_path, "--validate", "pytorch", import_error=symbol
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert symbol in result.stdout + result.stderr
    assert record.read_text() == "False"

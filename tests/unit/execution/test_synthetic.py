# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import builtins
from contextlib import ExitStack
import ctypes as ct
from dataclasses import replace
import itertools
import json
from math import prod
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from hypothesis import given, settings, strategies as st
import pytest

from dnn_benchmarking.cli import runtimes
from dnn_benchmarking.cli.main import main
from dnn_benchmarking.common.exceptions import ExecutionError
from dnn_benchmarking.execution import pytorch_dispatch
from dnn_benchmarking.execution import synthetic_driver as driver
from dnn_benchmarking.execution import synthetic_executor as executor
from dnn_benchmarking.execution.synthetic_kernels import (
    CATALOG,
    KERNEL_SOURCE,
    parse_filter,
    select_specs,
)


OPS = ("conv", "matmul", "sdpa", "norm", "batchnorm")
SIZES = ("small", "large")


@given(st.lists(st.sampled_from(OPS)), st.lists(st.sampled_from(SIZES)))
def test_filters_keep_catalog_order(ops, sizes):
    op_filter = parse_filter(" , ".join(ops), OPS) if ops else ()
    size_filter = parse_filter(",".join(sizes), SIZES) if sizes else ()
    assert [(s.op, s.size) for s in select_specs(op_filter, size_filter)] == [
        key
        for key in itertools.product(OPS, SIZES)
        if key[0] in (ops or OPS) and key[1] in (sizes or SIZES)
    ]


@given(
    st.one_of(
        st.just(""), st.text(min_size=1).filter(lambda token: token.strip() not in OPS)
    )
)
def test_filter_rejects_invalid_component(token):
    with pytest.raises(ValueError):
        parse_filter(f"conv,{token},matmul", OPS)


@given(
    st.sampled_from(CATALOG), st.binary(min_size=1, max_size=100), st.integers(1, 1000)
)
def test_version_includes_source_and_geometry(spec, suffix, delta):
    version = spec.version(KERNEL_SOURCE)
    assert len(version) == 12 and 0 <= int(version, 16) < 2**48
    assert replace(spec).version(bytes(bytearray(KERNEL_SOURCE))) == version
    assert spec.version(KERNEL_SOURCE + suffix) != version
    assert (
        replace(spec, grid=(spec.grid[0] + delta, *spec.grid[1:])).version(
            KERNEL_SOURCE
        )
        != version
    )


@given(st.sampled_from(CATALOG))
def test_launch_geometry_covers_output_once(spec):
    assert 0 < prod(spec.block) <= 256
    assert 0 < spec.grid[0] < 2**31
    assert all(0 < count <= 65535 for count in spec.grid[1:])
    assert all(0 < n < 2**31 for n in spec.buffers)
    columns = {"conv": 4, "matmul": 4, "sdpa": 2, "batchnorm": 4}
    per_thread = spec.shape[1] // 256 if spec.op == "norm" else columns[spec.op]
    assert prod(spec.grid) * prod(spec.block) * per_thread == spec.buffers[-1]
    if spec.op == "conv":
        assert spec.shape[-2] % 8 == 0 and spec.shape[-1] % 16 == 0
    if spec.op == "matmul":
        assert all(d % 32 == 0 for d in spec.shape)
    if spec.op == "sdpa":
        assert spec.shape[1] % 16 == 0 and spec.shape[2] == 32
    if spec.op == "batchnorm":
        assert prod(spec.shape[-2:]) == 1024


@pytest.mark.parametrize(
    "options",
    [
        ["--validate", "pytorch"],
        ["--oracle"],
        ["--autotune"],
        ["--fast"],
        ["--graph", "missing.json"],
        ["--tag", "op=conv"],
        ["--synthetic-op", "gemm"],
        ["--synthetic-size", "small,"],
        ["--trace"],
        ["--fresh-state"],
        ["--input-recipe", "zeros"],
    ],
)
def test_cli_rejects_incompatible_options(options):
    assert _exit_code(["--runtime", "synthetic", *options]) == 2


@pytest.mark.parametrize(
    "options",
    [
        ["--runtime", "synthetic,pytorch"],
        ["--runtime", "pytorch", "--synthetic-op", "conv", "-g", "missing.json"],
    ],
)
def test_cli_rejects_runtime_combinations(options):
    assert _exit_code(options) == 2


def _exit_code(options):
    try:
        return main(options)
    except SystemExit as exc:
        return exc.code


class FakeRtc:
    def __init__(self, name):
        self.name = name
        self.compiles = []
        self.programs = set()
        self.binary = b"\x7fELF\0test" if name == "hiprtc" else b".version 8.0\n\0"
        self.fail = False

    def __getattr__(self, name):
        return _symbol(name, self.call, name.removeprefix(self.name))

    def call(self, name, *a):
        binary = "Code" if self.name == "hiprtc" else "PTX"
        if name == "Version":
            a[0]._obj.value, a[1]._obj.value = 12, 3
        elif name == "CreateProgram":
            self.programs.add(17)
            a[0]._obj.value = 17
        elif name == "CompileProgram":
            assert a[0].value in self.programs
            self.compiles.append(tuple(a[2]))
            return 6 if self.fail else 0
        elif name == "DestroyProgram":
            self.programs.remove(a[0]._obj.value)
        elif name == f"Get{binary}Size":
            a[1]._obj.value = len(self.binary)
        elif name == f"Get{binary}":
            a[1].raw = self.binary
        elif name == "GetProgramLogSize":
            a[1]._obj.value = len(b"invalid input\0")
        elif name == "GetProgramLog":
            a[1].raw = b"invalid input\0"
        else:
            raise AssertionError(name)
        return 0


def _symbol(name, call, suffix):
    def func(*args):
        assert len(args) == len(func.argtypes), name
        return call(suffix, *args)

    func.__name__ = name
    return func


class FakeDriver:
    def __init__(self, is_hip):
        self.prefix = "hip" if is_hip else "cu"
        self.handles = itertools.count(4, 4)
        self.allocations = {}
        self.inputs = {}
        self.mapped = {}
        self.modules = {}
        self.functions = {}
        self.events = {}
        self.launches = []
        self.stream = None
        self.clock_ms = 0.0
        self.fail_kernel = None
        self.timeout_once = False
        self.fail_gate_drain = False
        self.image_writes = []

    def __getattr__(self, name):
        return _symbol(name, self.call, name.removeprefix(self.prefix))

    def call(self, name, *a):
        name = name.removesuffix("_v2")
        if name in {"Init", "CtxPushCurrent", "DevicePrimaryCtxRelease"}:
            pass
        elif name in {"GetDevice", "DeviceGet"}:
            a[0]._obj.value = 0
        elif name == "GetDevicePropertiesR0600":
            props = a[0]._obj
            props.name = b"AMD test GPU"
            props.gcnArchName = b"gfx950:sramecc+:xnack-"
            props.canMapHostMemory = 1
            props.l2CacheSize = 32 << 20
        elif name == "DeviceGetName":
            a[0].value = b"NVIDIA test GPU"
        elif name == "DeviceGetAttribute":
            a[0]._obj.value = {75: 9, 76: 0, 38: 50 << 20, 19: 1, 10017: 100000}[a[1]]
        elif name in {"DevicePrimaryCtxRetain", "CtxPopCurrent"}:
            a[0]._obj.value = 7
        elif name in {"StreamCreate", "StreamCreateWithFlags"}:
            self.stream = a[0]._obj.value = next(self.handles)
        elif name == "StreamDestroy":
            assert a[0] == self.stream
            self.stream = None
        elif name == "StreamSynchronize":
            assert a[0] == self.stream
            if self.fail_gate_drain and any(words[0] for words in self.mapped.values()):
                return 719
        elif name in {"ModuleLoadData", "ModuleLoadDataEx"}:
            handle = a[0]._obj.value = next(self.handles)
            self.modules[handle] = a[1]
            self.image_writes.append(a[1])
        elif name == "ModuleUnload":
            del self.modules[a[0]]
        elif name == "ModuleGetFunction":
            assert a[1] in self.modules
            self.functions[a[0]._obj.value or next(self.handles)] = a[2].decode()
            a[0]._obj.value = next(reversed(self.functions))
        elif name in {"Malloc", "MemAlloc"}:
            address = a[0]._obj.value = 0x100000000 * next(self.handles)
            self.allocations[address] = a[1]
        elif name in {"Free", "MemFree"}:
            del self.allocations[a[0]]
            self.inputs.pop(a[0], None)
        elif name in {"HostMalloc", "MemHostAlloc"}:
            words = (ct.c_uint32 * 2)()
            self.mapped[ct.addressof(words)] = words
            a[0]._obj.value = ct.addressof(words)
        elif name in {"HostGetDevicePointer", "MemHostGetDevicePointer"}:
            assert a[1] in self.mapped
            a[0]._obj.value = a[1]
        elif name in {"HostFree", "MemFreeHost"}:
            del self.mapped[a[0]]
        elif name in {"EventCreate", "EventCreateWithFlags"}:
            handle = a[0]._obj.value = next(self.handles)
            self.events[handle] = None
        elif name == "EventDestroy":
            del self.events[a[0]]
        elif name == "EventRecord":
            assert a[1] == self.stream
            self.events[a[0]] = self.clock_ms
        elif name == "EventSynchronize":
            assert self.events[a[0]] is not None
            assert all(words[0] for words in self.mapped.values())
        elif name == "EventElapsedTime":
            a[0]._obj.value = self.events[a[2]] - self.events[a[1]]
        elif name == "MemGetInfo":
            a[0]._obj.value = a[1]._obj.value = 1 << 30
        elif name in {"MemsetAsync", "MemsetD32Async"}:
            nbytes = a[2] if self.prefix == "hip" else a[2] * 4
            assert self.allocations[a[0]] == nbytes and a[3] == self.stream
        elif name in {"MemcpyAsync", "MemcpyDtoDAsync"}:
            dst, src, size, *kind, stream = a
            assert stream == self.stream
            assert kind == ([3] if self.prefix == "hip" else [])
            assert size == self.inputs[src][0] < self.allocations[dst]
            self.inputs[dst] = self.inputs[src]
        elif name in {"LaunchKernel", "ModuleLaunchKernel"}:
            assert a[8] == self.stream
            kernel = self.functions[a[0]]
            address = ct.c_uint64.from_address(a[9][0]).value
            self.launches.append((kernel, address, tuple(a[1:7])))
            if kernel in {"benchmark_gate", "synthetic_gate"}:
                assert self.mapped[address][0] == 0
                self.mapped[address][1] = self.timeout_once
                self.timeout_once = False
                if self.fail_gate_drain:
                    return 719
            else:
                assert address in self.allocations
                if kernel == "synthetic_fill":
                    words = ct.c_int.from_address(a[9][1]).value
                    self.inputs[address] = (words * 4, address)
                elif kernel != "synthetic_sweep":
                    assert address in self.inputs
                if kernel == self.fail_kernel:
                    return 719
                self.clock_ms += 0.25
        else:
            raise AssertionError(name)
        return 0


def _install(monkeypatch, backend):
    rtc = FakeRtc(backend)
    native = FakeDriver(backend == "hiprtc")
    libs = {backend: rtc, "amdhip64" if backend == "hiprtc" else "cuda": native}

    def load(name, *paths):
        if name not in libs:
            raise OSError(name)
        return libs[name]

    monkeypatch.setattr(driver, "_load", load)
    monkeypatch.setattr(driver, "_nvrtc_paths", lambda: ())
    return rtc, native


def _result(path, *args):
    rc = main(
        [
            "--runtime",
            "synthetic",
            "--quiet",
            "--warmup",
            "2",
            "--iters",
            "3",
            "-o",
            str(path),
            *args,
        ]
    )
    return rc, json.loads(path.read_text())


@pytest.mark.parametrize(
    "backend,target,timer",
    [
        ("hiprtc", "gfx950:sramecc+:xnack-", "hip"),
        ("nvrtc", "compute_90", "cuda"),
    ],
)
def test_native_cli_catalog_and_compile_cache(
    tmp_path, monkeypatch, backend, target, timer
):
    real_import = builtins.__import__

    def import_without_frameworks(name, *args, **kwargs):
        if name.split(".")[0] in {"torch", "hipdnn_frontend"}:
            raise AssertionError(f"unexpected framework import: {name}")
        return real_import(name, *args, **kwargs)

    def reject_kernel_capture(*args, **kwargs):
        pytest.fail("synthetic runtime must not start Torch or Kineto")

    monkeypatch.setattr(runtimes, "preload_torch", reject_kernel_capture)
    monkeypatch.setattr(pytorch_dispatch, "profile_launch", reject_kernel_capture)
    monkeypatch.setattr(builtins, "__import__", import_without_frameworks)
    rtc, native = _install(monkeypatch, backend)
    path = tmp_path / "results.json"
    flags = ["--benchmark-work-dir", str(tmp_path / "work")]
    rc, doc = _result(path, *flags)
    assert rc == 0 and doc["run"]["complete"]
    assert doc["schema_version"] == 3 and doc["summary"]["unchecked"] == 10
    assert [g["graph_id"] for g in doc["graphs"]] == [
        f"synthetic:{op}:{size}" for op, size in itertools.product(OPS, SIZES)
    ]
    versions = set()
    for graph in doc["graphs"]:
        _, op, size = graph["graph_id"].split(":")
        assert graph["operation"] == op
        assert graph["graph_path"] is None
        (row,) = graph["results"]
        name = f"synthetic_{op}_{size}_fp32"
        assert row["role"] == "engine" and row["runtime"] == "synthetic"
        assert row["status"] == "success" and row["oracle"] is None
        assert row["engine"]["id"] == f"synthetic:{backend}"
        assert row["engine"]["name"] == f"SYNTHETIC_{backend.upper()}"
        assert row["engine"]["plan_name"] == name
        versions.add(row["engine"]["version"])
        ootb = row["ootb"]
        assert ootb["kernel"]["median_ms"] == 0.25 and ootb["timing"]["samples"] == 3
        assert ootb["timing"]["mode"] == "staged" and ootb["timing"]["timer"] == timer
        assert ootb["workspace_bytes"] == 0 and ootb["correctness"] is None
        assert ootb["dispatch"] == {
            "sdpa_backend": None,
            "fa_library": None,
            "kernels": [name],
        }
    assert len(versions) == 10
    matmul = doc["graphs"][2]["results"][0]
    assert matmul["metrics"]["flops"] == 2 * 384**3
    assert matmul["metrics"]["io_bytes"] == 3 * 4 * 384**2
    assert matmul["ootb"]["tflops"] == pytest.approx(2 * 384**3 / 250_000_000, rel=1e-5)
    assert matmul["ootb"]["gbps"] == pytest.approx(3 * 4 * 384**2 / 250_000, rel=1e-5)
    assert rtc.compiles == [(b"--std=c++14", f"--gpu-architecture={target}".encode())]
    (compiled,) = (tmp_path / "work" / "cache" / "synthetic").glob("*/module.bin")
    assert compiled.read_bytes() == rtc.binary
    rc, _ = _result(
        path,
        *flags,
        "--synthetic-op",
        "conv",
        "--synthetic-size",
        "small",
        "--pytorch-dispatch",
    )
    assert rc == 0
    assert len(rtc.compiles) == 1
    assert not any(
        (native.allocations, native.events, native.modules, native.mapped, rtc.programs)
    )
    assert native.image_writes.count(rtc.binary) == 2
    assert native.stream is None


@given(st.lists(st.sampled_from(OPS), min_size=1, max_size=8), st.sampled_from(SIZES))
@settings(max_examples=12)
def test_filtered_schema_round_trip(ops, size):
    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as monkeypatch:
        _install(monkeypatch, "hiprtc")
        path = Path(root) / "results.json"
        rc, doc = _result(
            path, "--synthetic-op", ",".join(ops), "--synthetic-size", size
        )
        assert rc == 0
        assert [g["graph_id"] for g in doc["graphs"]] == [
            f"synthetic:{op}:{size}" for op in OPS if op in ops
        ]
        assert doc["run"]["config"]["synthetic_op"] == list(dict.fromkeys(ops))
        assert doc["run"]["config"]["synthetic_size"] == [size]


@pytest.mark.parametrize("sizes", [[], ["small"]])
def test_config_filters_replace_with_cli(tmp_path, monkeypatch, sizes):
    _install(monkeypatch, "hiprtc")
    config = tmp_path / "synthetic.toml"
    config.write_text(
        'runtime = "synthetic"\nsynthetic_op = ["norm,sdpa", "matmul"]\n'
        f"synthetic_size = {json.dumps(sizes)}\n"
    )
    rc, doc = _result(
        tmp_path / "report.json",
        "--config",
        str(config),
        "--synthetic-op",
        "batchnorm",
        "--synthetic-op",
        "conv",
    )
    assert rc == 0
    assert [g["graph_id"] for g in doc["graphs"]] == [
        f"synthetic:{op}:{size}"
        for op in ("conv", "batchnorm")
        for size in (sizes or SIZES)
    ]


@pytest.mark.parametrize("backend", ["hiprtc", "nvrtc"])
def test_native_cold_and_rotate_timing(tmp_path, monkeypatch, backend):
    _, native = _install(monkeypatch, backend)
    path = tmp_path / "report.json"
    flags = ["--synthetic-op", "conv", "--synthetic-size", "small", "--warmup-ms", "0"]
    rc, cold = _result(path, *flags, "--cache-mode", "cold", "--min-time-ms", "1.25")
    assert rc == 0
    plan = cold["graphs"][0]["results"][0]["ootb"]
    assert plan["kernel"]["median_ms"] == 0.25
    assert (
        plan["timing"]["samples"] == 5
        and plan["timing"]["flush_method"] == "read_sweep"
    )
    names = [name for name, _, _ in native.launches]
    assert names.count("synthetic_sweep") == 6
    native.launches.clear()
    rc, rotated = _result(
        path,
        *flags,
        "--cache-mode",
        "rotate",
        "--rotate-buffers",
        "3",
        "--timing-block",
        "2",
    )
    assert rc == 0
    plan = rotated["graphs"][0]["results"][0]["ootb"]
    assert plan["timing"]["mode"] == "block" and plan["timing"]["rotated_buffers"] == 3
    assert plan["kernel"]["median_ms"] == 0.25
    assert sum(name == "synthetic_fill" for name, _, _ in native.launches) == 1
    calls = [
        address
        for name, address, _ in native.launches
        if name == "synthetic_conv_small_fp32"
    ]
    assert len(calls) == 17 and len(set(calls[:3])) == 3 and calls[:3] == calls[3:6]


def test_timeout_discards_staged_samples_and_launch_error_isolated(
    tmp_path, monkeypatch
):
    _, native = _install(monkeypatch, "hiprtc")
    native.timeout_once = True
    native.fail_kernel = "synthetic_norm_small_fp32"
    rc, doc = _result(
        tmp_path / "report.json",
        "--synthetic-op",
        "conv,norm,batchnorm",
        "--synthetic-size",
        "small",
    )
    conv, norm, bn = (g["results"][0] for g in doc["graphs"])
    assert rc == 1 and doc["run"]["complete"]
    assert (
        conv["ootb"]["timing"]["mode"] == "events"
        and conv["ootb"]["timing"]["fallback_reason"]
    )
    assert conv["ootb"]["timing"]["samples"] == 3
    assert norm["status"] == "error" and norm["ootb"] is None
    assert bn["status"] == "success" and bn["ootb"]["timing"]["mode"] == "staged"
    assert not native.allocations and not native.events and not native.mapped


def test_native_gate_rejects_rearm_before_drain(monkeypatch):
    _, native = _install(monkeypatch, "hiprtc")
    with ExitStack() as resources:
        session = driver.open_driver(resources)
        gate = session.gate(session.load(b"fake image", resources), resources)
        gate.arm()
        gate.release()
        try:
            with pytest.raises(ExecutionError):
                gate.arm()
            (words,) = native.mapped.values()
            assert words[0] == 1
        finally:
            gate.close()
        gate.arm()
        gate.close()


@pytest.mark.parametrize("backend", ["hiprtc", "nvrtc"])
def test_failed_gate_drain_keeps_signal_and_module(tmp_path, monkeypatch, backend):
    _, native = _install(monkeypatch, backend)
    native.fail_gate_drain = True
    with pytest.raises(ExecutionError, match="StreamSynchronize"):
        _result(tmp_path / "report.json", "--synthetic-op", "conv")
    (words,) = native.mapped.values()
    assert words[0] == 1
    gate_image = native.image_writes[-1]
    assert gate_image in native.modules.values()


def test_compiler_error_is_reported_and_not_cached(tmp_path, monkeypatch, capsys):
    rtc, native = _install(monkeypatch, "nvrtc")
    rtc.fail = True
    assert main(["--runtime", "synthetic", "--benchmark-work-dir", str(tmp_path)]) == 1
    assert "invalid input" in capsys.readouterr().err
    assert not rtc.programs and not native.image_writes and native.stream is None
    assert not list(tmp_path.rglob("module.bin"))


def test_compile_cache_separates_architecture_and_source(tmp_path, monkeypatch):
    rtc = FakeRtc("nvrtc")
    compiler = driver.RtcCompiler("nvrtc", rtc)
    assert executor._compiled_image(compiler, "compute_90", tmp_path) == rtc.binary
    rtc.binary = b".version 8.1\n\0"
    assert executor._compiled_image(compiler, "compute_80", tmp_path) == rtc.binary
    monkeypatch.setattr(executor, "SOURCE_SHA12", "000000000000")
    rtc.binary = b".version 8.2\n\0"
    assert executor._compiled_image(compiler, "compute_90", tmp_path) == rtc.binary
    assert len(list(tmp_path.rglob("module.bin"))) == 3


@pytest.mark.parametrize("use_sdk", [False, True])
def test_native_rocm_prefers_configured_install_over_system(
    tmp_path, monkeypatch, use_sdk
):
    prefix = tmp_path / "prefix"
    sdk = tmp_path / "_rocm_sdk_core"
    lib = (sdk if use_sdk else prefix) / "lib"
    lib.mkdir(parents=True)
    hip = FakeDriver(True)
    rtc = FakeRtc("hiprtc")
    stale = FakeDriver(True)
    stale.hipInit = _symbol("hipInit", lambda *_: 100, "Init")
    libraries = {"libamdhip64.so.7": hip, "libhiprtc.so.7": rtc}
    for name in libraries:
        (lib / name).touch()
    monkeypatch.setenv("ROCM_PATH", str(prefix))
    monkeypatch.setattr(
        driver,
        "find_spec",
        lambda name: (
            SimpleNamespace(submodule_search_locations=[str(sdk)])
            if use_sdk and name == "_rocm_sdk_core"
            else None
        ),
    )
    monkeypatch.setattr(driver, "find_library", lambda name: f"lib{name}.so.7")

    def cdll(path):
        if Path(path).parent == lib:
            return libraries[Path(path).name]
        if path.startswith("libamdhip64.so"):
            return stale
        if path.startswith("libhiprtc.so"):
            return rtc
        raise OSError(path)

    monkeypatch.setattr(driver.ct, "CDLL", cdll)
    rc, doc = _result(tmp_path / "result.json", "--synthetic-size", "small")
    assert rc == 0
    assert doc["summary"]["unchecked"] == 5
    assert doc["environment"]["gpu_arch"] == "gfx950"


@given(
    major=st.integers(min_value=1, max_value=99),
    minor=st.integers(min_value=0, max_value=99),
    patch=st.integers(min_value=0, max_value=99),
)
@settings(max_examples=30)
def test_nvrtc_builtins_prefers_matching_version(major, minor, patch):
    with TemporaryDirectory() as directory:
        libdir = Path(directory)
        match = libdir / f"libnvrtc-builtins.so.{major}.{minor}.{patch}"
        match.touch()
        (libdir / f"libnvrtc-builtins.so.{major}.{minor + 100}").touch()
        loaded = []
        original = driver.ct.CDLL
        try:
            driver.ct.CDLL = lambda path: loaded.append(path) or object()
            result = driver._load_nvrtc_builtins(
                SimpleNamespace(_name=str(libdir / f"libnvrtc.so.{major}")),
                major,
                minor,
            )
        finally:
            driver.ct.CDLL = original
        assert result is not None
        assert loaded == [str(match)]


@pytest.mark.parametrize("layout", ["symlink", "full", "fallback", "absent"])
def test_nvrtc_builtins_discovery(tmp_path, monkeypatch, layout):
    libdir = tmp_path / "wheel"
    libdir.mkdir()
    if layout == "symlink":
        match = libdir / "libnvrtc-builtins.so.13.0"
        (libdir / "libnvrtc-builtins.so.13.0.99").touch()
        match.symlink_to("libnvrtc-builtins.so.13.0.99")
    elif layout == "full":
        match = libdir / "libnvrtc-builtins.so.13.0.99"
        match.touch()
    elif layout == "fallback":
        match = libdir / "libnvrtc-builtins.so"
        match.touch()
    else:
        match = None
    handle = object()
    loaded = []
    monkeypatch.setattr(driver.ct, "CDLL", lambda path: loaded.append(path) or handle)
    lib = SimpleNamespace(_name=str(libdir / "libnvrtc.so.13"))
    assert driver._load_nvrtc_builtins(lib, 13, 0) is (handle if match else None)
    assert loaded == ([str(match)] if match else [])
    assert (
        driver._load_nvrtc_builtins(SimpleNamespace(_name="libnvrtc.so.13"), 13, 0)
        is None
    )


def test_nvrtc_builtins_failure_does_not_prevent_compiler(tmp_path, monkeypatch):
    (tmp_path / "libnvrtc-builtins.so.12.3").touch()
    rtc = FakeRtc("nvrtc")
    rtc._name = str(tmp_path / "libnvrtc.so.12")

    def reject(path):
        raise OSError(path)

    monkeypatch.setattr(driver.ct, "CDLL", reject)
    compiler = driver.RtcCompiler("nvrtc", rtc)
    assert compiler.compile(b"source", "compute_90") == rtc.binary


def test_nvrtc_builtins_tries_next_matching_file(tmp_path, monkeypatch):
    first = tmp_path / "libnvrtc-builtins.so.13.0"
    second = tmp_path / "libnvrtc-builtins.so.13.0.99"
    first.touch()
    second.touch()
    handle = object()
    loaded = []

    def load(path):
        loaded.append(path)
        if path == str(first):
            raise OSError(path)
        return handle

    monkeypatch.setattr(driver.ct, "CDLL", load)
    lib = SimpleNamespace(_name=str(tmp_path / "libnvrtc.so.13"))
    assert driver._load_nvrtc_builtins(lib, 13, 0) is handle
    assert loaded == [str(first), str(second)]


def test_nvrtc_builtins_does_not_choose_ambiguous_versions(tmp_path, monkeypatch):
    (tmp_path / "libnvrtc-builtins.so.12.1").touch()
    (tmp_path / "libnvrtc-builtins.so.12.2").touch()

    def reject(path):
        pytest.fail(f"unexpected library load: {path}")

    monkeypatch.setattr(driver.ct, "CDLL", reject)
    lib = SimpleNamespace(_name=str(tmp_path / "libnvrtc.so.13"))
    assert driver._load_nvrtc_builtins(lib, 13, 0) is None


@pytest.mark.skipif(sys.platform != "linux", reason="requires the Linux dynamic loader")
@pytest.mark.parametrize("layout", ["symlink", "full"])
def test_nvrtc_builtins_real_dlopen(tmp_path, layout):
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("requires a C compiler")
    libdir = tmp_path / "nvidia" / "cu13" / "lib"
    libdir.mkdir(parents=True)
    builtins = libdir / "libnvrtc-builtins.so.13.0.99"
    subprocess.run(
        [
            compiler,
            "-shared",
            "-fPIC",
            "-x",
            "c",
            "-",
            "-Wl,-soname,libnvrtc-builtins.so.13.0",
            "-o",
            str(builtins),
        ],
        input="int builtin_value(void) { return 42; }\n",
        text=True,
        check=True,
        capture_output=True,
    )
    if layout == "symlink":
        (libdir / "libnvrtc-builtins.so.13.0").symlink_to(builtins.name)
    nvrtc = libdir / "libnvrtc.so.13"
    source = """
    #include <dlfcn.h>
    int nvrtcVersion(int *major, int *minor) { *major = 13; *minor = 0; return 0; }
    int nvrtcCreateProgram(void) { return 0; }
    int nvrtcDestroyProgram(void) { return 0; }
    int nvrtcGetProgramLogSize(void) { return 0; }
    int nvrtcGetProgramLog(void) { return 0; }
    int nvrtcGetPTXSize(void) { return 0; }
    int nvrtcGetPTX(void) { return 0; }
    int nvrtcCompileProgram(void) {
        void *h = dlopen("libnvrtc-builtins.so.13.0", RTLD_NOW);
        if (!h) return 7;
        int (*value)(void) = dlsym(h, "builtin_value");
        return value ? value() : 8;
    }
    """
    subprocess.run(
        [compiler, "-shared", "-fPIC", "-x", "c", "-", "-o", str(nvrtc), "-ldl"],
        input=source,
        text=True,
        check=True,
        capture_output=True,
    )
    script = """
import gc
import sys
from dnn_benchmarking.execution.synthetic_driver import RtcCompiler, _load
lib = _load("nvrtc", sys.argv[1])
if sys.argv[2] == "fixed":
    compiler = RtcCompiler("nvrtc", lib)
    gc.collect()
    print(compiler.compile_program(None, 0, None))
else:
    print(lib.nvrtcCompileProgram())
"""
    env = os.environ.copy()
    search_paths = [
        entry
        for entry in env.get("LD_LIBRARY_PATH", "").split(os.pathsep)
        if entry
        and Path(entry).resolve() != libdir.resolve()
        and "nvidia" not in Path(entry).parts
        and not any(part.startswith("cuda") for part in Path(entry).parts)
    ]
    env["LD_LIBRARY_PATH"] = os.pathsep.join(search_paths)
    assert libdir.resolve() not in (Path(entry).resolve() for entry in search_paths)
    for mode, expected in (("unfixed", "7"), ("fixed", "42")):
        result = subprocess.run(
            [sys.executable, "-c", script, str(nvrtc), mode],
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == expected

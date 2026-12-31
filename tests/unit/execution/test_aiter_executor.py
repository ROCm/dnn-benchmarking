# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""AITER executor: the JIT directory and toolchain set before ``import aiter``,
and the arguments of each AITER entry point."""

import importlib.machinery
import importlib.util
import os
import sys
import types
from contextlib import nullcontext
from dataclasses import replace

import pytest

from dnn_benchmarking.execution import aiter_executor
from dnn_benchmarking.execution.aiter_sdpa import AiterBackend
from dnn_benchmarking.execution.sdpa_graph import DenseSdpa


def _executable(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n")
    path.chmod(0o755)
    return path


@pytest.fixture
def venv(tmp_path, monkeypatch):
    """A venv interpreter whose bin holds the pip ROCm SDK's hipcc, plus a
    system hipcc first on PATH and an expanded _rocm_sdk_devel package."""
    prefix = tmp_path / "venv"
    python = _executable(prefix / "bin" / "python")
    _executable(prefix / "bin" / "hipcc")
    system_bin = _executable(tmp_path / "opt" / "bin" / "hipcc").parent
    devel = tmp_path / "site" / "_rocm_sdk_devel"
    _executable(devel / "bin" / "hipconfig")

    monkeypatch.setattr(sys, "prefix", str(prefix))
    monkeypatch.setattr(sys, "base_prefix", str(tmp_path / "base"))
    monkeypatch.setattr(sys, "executable", str(python))
    monkeypatch.setenv("PATH", str(system_bin))
    for var in ("AITER_JIT_DIR", "ROCM_HOME"):
        # setenv first so that teardown removes what the function sets.
        monkeypatch.setenv(var, "")
        monkeypatch.delenv(var)
    real_find_spec = importlib.util.find_spec
    devel_spec = importlib.machinery.ModuleSpec(
        "_rocm_sdk_devel", None, is_package=True
    )
    devel_spec.submodule_search_locations = [str(devel)]
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: (
            devel_spec if name == "_rocm_sdk_devel" else real_find_spec(name, *a)
        ),
    )
    return prefix, devel


def test_venv_sdk_compiles_and_the_jit_dir_is_per_venv(venv) -> None:
    prefix, devel = venv
    aiter_executor.prepare_aiter_environment()
    # Without these, AITER links against the hipDNN prefix, which has no
    # libamdhip64, or loads modules that another torch built.
    assert os.environ["ROCM_HOME"] == str(devel)
    assert os.environ["PATH"].split(os.pathsep)[0] == str(prefix / "bin")
    assert os.environ["AITER_JIT_DIR"] == str(prefix / "aiter-jit")


def test_user_settings_win(venv, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("AITER_JIT_DIR", str(tmp_path / "jit"))
    monkeypatch.setenv("ROCM_HOME", str(tmp_path / "rocm"))
    aiter_executor.prepare_aiter_environment()
    assert os.environ["AITER_JIT_DIR"] == str(tmp_path / "jit")
    assert os.environ["ROCM_HOME"] == str(tmp_path / "rocm")


def test_outside_a_venv_aiter_keeps_its_default_jit_dir(venv, monkeypatch) -> None:
    monkeypatch.setattr(sys, "base_prefix", sys.prefix)
    aiter_executor.prepare_aiter_environment()
    assert "AITER_JIT_DIR" not in os.environ


def test_unexpanded_sdk_changes_no_toolchain(venv, monkeypatch) -> None:
    _, devel = venv
    (devel / "bin" / "hipconfig").unlink()
    path = os.environ["PATH"]
    aiter_executor.prepare_aiter_environment()
    assert "ROCM_HOME" not in os.environ
    assert os.environ["PATH"] == path


@pytest.fixture
def fake_aiter(monkeypatch):
    """``aiter.ops.mha`` and the Triton MHA module, recording each call."""
    calls = []

    def entry(name):
        return lambda *args, **kwargs: calls.append((name, args, kwargs))

    mha = types.ModuleType("aiter.ops.mha")
    for name in (
        "flash_attn_func",
        "_mha_fwd_ck",
        "fmha_v3_fwd",
        "fmha_fwd_bf16_opus_fwd",
        "mha_fwd_native_splitkv",
    ):
        setattr(mha, name, entry(name))
    triton_mha = types.ModuleType("aiter.ops.triton.attention.mha")
    triton_mha.flash_attn_func = entry("triton.flash_attn_func")
    flydsl = types.ModuleType("aiter.ops.flydsl.fmha_kernels")
    flydsl.flydsl_mha_fwd = entry("flydsl_mha_fwd")
    ops = types.ModuleType("aiter.ops")
    ops.mha = mha
    for name, module in (
        ("aiter", types.ModuleType("aiter")),
        ("aiter.ops", ops),
        ("aiter.ops.mha", mha),
        ("aiter.ops.flydsl", types.ModuleType("aiter.ops.flydsl")),
        ("aiter.ops.flydsl.fmha_kernels", flydsl),
        ("aiter.ops.triton", types.ModuleType("aiter.ops.triton")),
        ("aiter.ops.triton.attention", types.ModuleType("aiter.ops.triton.attention")),
        ("aiter.ops.triton.attention.mha", triton_mha),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return calls


@pytest.mark.parametrize(
    "before, after",
    [(None, None), ("/aiter/hsa/", None), ("/mine", "/mine")],
    ids=["unset", "left-by-import", "caller"],
)
def test_aiter_asm_dir_is_set_only_while_aiter_runs(monkeypatch, before, after):
    # ROCm PyTorch's own AITER build reads AITER_ASM_DIR. Left set, its flash
    # attention loads the checkout's kernels and can fault the GPU.
    core = types.ModuleType("aiter.jit.core")
    core.AITER_ASM_DIR = "/aiter/hsa/"
    for name in ("aiter", "aiter.jit"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "aiter.jit.core", core)
    # setenv first so that teardown removes what the function sets.
    monkeypatch.setenv("AITER_ASM_DIR", before or "")
    if before is None:
        monkeypatch.delenv("AITER_ASM_DIR")

    with pytest.raises(RuntimeError), aiter_executor._aiter_asm_dir():
        assert os.environ["AITER_ASM_DIR"] == "/aiter/hsa/"
        raise RuntimeError("an AITER launch failed")
    assert os.environ.get("AITER_ASM_DIR") == after


def _problem(causal, bottom_right):
    return DenseSdpa(
        data_type="bfloat16",
        batch=1,
        num_query_heads=8,
        num_kv_heads=8,
        seqlen_q=128,
        seqlen_kv=128,
        head_size_qk=128,
        head_size_v=128,
        causal=causal,
        bottom_right=bottom_right,
        scale=0.125,
        q_uid=1,
        k_uid=2,
        v_uid=3,
        o_uid=4,
    )


#: Each backend: the entry point it calls, the keyword that carries the mask,
#: and whether it writes the graph's output tensor.
_ENTRY_POINTS = {
    "auto": ("flash_attn_func", "causal", False),
    "ck": ("_mha_fwd_ck", "is_causal", True),
    "flydsl": ("flydsl_mha_fwd", "causal", True),
    "asm_v3": ("fmha_v3_fwd", "is_causal", True),
    "opus": ("fmha_fwd_bf16_opus_fwd", "causal", True),
    "native_splitkv": ("mha_fwd_native_splitkv", "causal", True),
    "triton": ("triton.flash_attn_func", "causal", False),
    "gluon": ("triton.flash_attn_func", "causal", False),
}


@pytest.mark.parametrize("backend", sorted(_ENTRY_POINTS))
@pytest.mark.parametrize(
    "causal, bottom_right, expected",
    [(False, False, False), (True, False, True), (False, True, True)],
    ids=["no-mask", "top-left", "bottom-right"],
)
def test_each_entry_point_gets_the_mask_scale_and_output(
    fake_aiter, backend, causal, bottom_right, expected
) -> None:
    q, k, v, o = object(), object(), object(), object()
    splits = 4 if backend == "native_splitkv" else 0
    launch = aiter_executor._launch_for(
        AiterBackend(backend, splits), _problem(causal, bottom_right), q, k, v, o
    )
    launch()

    entry, mask_key, writes_output = _ENTRY_POINTS[backend]
    [(name, args, kwargs)] = fake_aiter
    assert name == entry
    assert args == (q, k, v)
    assert kwargs[mask_key] is expected
    assert kwargs["softmax_scale"] == 0.125
    assert (kwargs.get("out") is o) == writes_output
    if backend == "native_splitkv":
        assert kwargs["num_splits"] == 4
    if backend in ("triton", "gluon"):
        assert kwargs["backend"] == backend


@pytest.fixture
def cpu_executor(fake_aiter, monkeypatch):
    torch = pytest.importorskip("torch")
    stream = types.SimpleNamespace(synchronize=lambda: None, cuda_stream=0)
    monkeypatch.setattr(torch.cuda, "default_stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(torch.cuda, "stream", nullcontext)
    monkeypatch.setattr(aiter_executor, "_aiter_asm_dir", nullcontext)
    monkeypatch.setattr(aiter_executor.torch_support, "is_rocm_build", lambda: False)
    problem = replace(
        _problem(True, False),
        stats_uid=5,
        num_query_heads=4,
        num_kv_heads=2,
        seqlen_q=3,
        seqlen_kv=3,
        head_size_qk=8,
        head_size_v=8,
    )
    tensors = {
        uid: torch.full((1, 3, h, 8), uid, dtype=torch.bfloat16).transpose(1, 2)
        for uid, h in ((1, 4), (2, 2), (3, 2), (4, 4), (6, 4), (7, 4), (8, 2), (9, 2))
    }
    tensors[5] = torch.full((1, 4, 3, 1), 5.0)
    return sys.modules["aiter.ops.mha"], problem, tensors


@pytest.mark.parametrize("name", ["auto", "ck"])
def test_lse_and_output_copies_only_on_untimed_launch(cpu_executor, monkeypatch, name):
    mha, problem, tensors = cpu_executor
    executor = aiter_executor.AiterExecutor(AiterBackend(name), problem, None)
    calls = []

    def forward(q, k, v, **kw):
        calls.append(kw)
        out = kw["out"].fill_(12) if name == "ck" else q.new_full(q.shape, 12)
        lse = tensors[5].new_full((1, 4, 3), 13)
        return [out, lse, None, None] if name == "ck" else (out, lse)

    mha.flash_attn_func = mha._mha_fwd_ck = forward
    executor.prepare(tensors)
    assert calls[0]["return_lse" if name == "auto" else "return_softmax_lse"]
    assert (tensors[4] == 12).all() and (tensors[5] == 13).all()
    tensors[5].zero_()

    def measure(fn, **kwargs):
        assert "lse_allocated" in kwargs["timed_work_notes"]
        fn()

    def profile(fn, sync):
        fn()
        return {"kernels": ["attention"]}

    monkeypatch.setattr(aiter_executor, "measure", measure)
    monkeypatch.setattr(aiter_executor, "capture_plan_kernels", profile)
    executor.benchmark()
    assert executor.capture_dispatch()["kernels"] == ["attention"]
    assert len(calls) == 3 and (tensors[5] == 0).all()
    executor.execute_once()
    assert (tensors[5] == 13).all()


def test_forward_refuses_broadcastable_lse(cpu_executor):
    mha, problem, tensors = cpu_executor
    mha.flash_attn_func = lambda q, *a, **kw: (q, tensors[5].new_zeros(3))
    executor = aiter_executor.AiterExecutor(AiterBackend("auto"), problem, None)
    with pytest.raises(aiter_executor.ExecutionError, match="invalid training"):
        executor.prepare(tensors)


@pytest.mark.parametrize("name", ["auto", "ck"])
def test_backward_uses_supplied_inputs_and_rotates_gradients(
    cpu_executor, monkeypatch, name
):
    mha, problem, tensors = cpu_executor
    problem = replace(problem, do_uid=6, dq_uid=7, dk_uid=8, dv_uid=9)
    executor = aiter_executor.AiterExecutor(AiterBackend(name), problem, None)
    mha._use_dense_flydsl = lambda: True

    def backward(do, q, k, v, out, lse, *grads, **kw):
        assert lse.shape == (1, 4, 3)
        assert kw["softmax_scale"] == 0.125 and kw["deterministic"]
        if name == "auto":
            assert kw["causal"] and kw["use_flydsl"]
            assert kw["rng_state"].shape == (2,)
            dq, dk, dv = grads
        else:
            assert kw["is_causal"]
            dq, dk, dv = kw["dq"], kw["dk"], kw["dv"]
        dq.copy_(do)
        dk.copy_(out[:, :, :2])
        dv.fill_(lse[0, 0, 0])

    if name == "auto":
        mha._flash_attn_backward = backward
    else:
        mha._mha_bwd_ck = backward
    executor.prepare(tensors)
    second = {uid: value.clone().add_(10) for uid, value in tensors.items()}
    for pack in (tensors, second):
        for uid in (7, 8, 9):
            pack[uid].zero_()

    def measure(fn, **kw):
        assert "gqa_kv_gradient_reduction" in kw["timed_work_notes"]
        assert "output_allocated" not in kw["timed_work_notes"]
        fn()
        fn()

    monkeypatch.setattr(aiter_executor, "measure", measure)
    executor.benchmark(tensors_ring=[tensors, second])
    for pack, offset in ((tensors, 0), (second, 10)):
        for uid, source in ((7, 6), (8, 4), (9, 5)):
            assert (pack[uid] == source + offset).all()
            assert (pack[source] == source + offset).all()

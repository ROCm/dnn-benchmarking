# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""AITER runtime on a live GPU: real AITER launches, timed and validated."""

import io
from pathlib import Path

import pytest

from dnn_benchmarking.common.exceptions import UnsupportedGraphError
from dnn_benchmarking.config.benchmark_config import SuiteConfig, ValidationConfig
from dnn_benchmarking.graph.loader import GraphLoader
from dnn_benchmarking.reporting.reporter import Reporter
from tests.rocke_graphs import sdpa_graph, sdpa_training_graph

pytestmark = pytest.mark.gpu


@pytest.fixture
def aiter_session(torch_gpu):
    """The AITER session on a GPU that --runtime aiter supports, or skip."""
    from dnn_benchmarking.common.torch_support import device_arch
    from dnn_benchmarking.execution.aiter_executor import prepare_aiter_environment
    from dnn_benchmarking.execution.aiter_sdpa import AITER_ARCHES
    from dnn_benchmarking.execution.suite_runner import aiter_session

    prepare_aiter_environment()  # import aiter compiles its core module
    pytest.importorskip("aiter.ops.mha")

    arch = device_arch(torch_gpu.device("cuda"))
    if arch not in AITER_ARCHES:
        pytest.skip(f"--runtime aiter does not run on {arch}")
    return aiter_session()


_BF16_BOTTOM_RIGHT = dict(
    dtype="bfloat16", causal_mask=False, causal_mask_bottom_right=True
)


_AUTO_AND_CK = {"aiter:auto", "aiter:ck"}


@pytest.mark.parametrize(
    "shape, expected",
    [
        pytest.param(
            dict(b=2, hq=16, hkv=4, s=512, d=128, dtype="bfloat16"),
            _AUTO_AND_CK,
            id="bf16-gqa-causal-d128",
        ),
        pytest.param(
            dict(b=2, hq=16, hkv=2, s=256, s_kv=1024, d=192, d_v=128),
            _AUTO_AND_CK,
            id="bf16-bottom-right-d192-v128",
        ),
        pytest.param(
            dict(b=1, hq=8, hkv=8, s=128, s_kv=4096, d=64),
            _AUTO_AND_CK,
            id="bf16-bottom-right-split-kv-d64",
        ),
        pytest.param(
            dict(
                b=1, hq=8, hkv=8, s=128, s_kv=4096, d=64, causal_mask_bottom_right=False
            ),
            _AUTO_AND_CK,
            id="bf16-no-mask-split-kv-d64",
        ),
        # Above 256 only the Triton entry point runs (gfx942, gfx950).
        pytest.param(
            dict(b=1, hq=4, hkv=4, s=256, d=512, dtype="half"),
            set(),
            id="fp16-bottom-right-d512",
        ),
    ],
)
def test_every_planned_aiter_row_runs_and_matches_pytorch(
    aiter_session, shape, expected
):
    """Each backend that the selection plans runs the graph and matches the
    reference: a backend check that admits a shape the kernel cannot run
    fails here."""
    from dnn_benchmarking.execution.aiter_sdpa import aiter_problem, backend_rows

    graph = sdpa_graph(**{**_BF16_BOTTOM_RIGHT, **shape})
    infos = GraphLoader().extract_tensor_info(graph)
    try:
        planned = [
            b.row_name
            for b in backend_rows(aiter_problem(graph, infos), aiter_session.device)
        ]
    except UnsupportedGraphError:
        planned = []
    if not planned and not expected:
        pytest.skip(f"no AITER row runs this shape on {aiter_session.device.arch}")

    rows = _validated_rows(aiter_session, graph, infos)
    assert [r.engine_name for r in rows] == planned
    assert planned and expected <= set(planned)


@pytest.mark.parametrize("dtype", ["half", "bfloat16"])
def test_training_forward_matches_pytorch_and_records_kernels(aiter_session, dtype):
    graph = sdpa_training_graph(b=2, hq=16, hkv=4, s=256, d=128, dtype=dtype)
    infos = GraphLoader().extract_tensor_info(graph)
    rows = _validated_rows(aiter_session, graph, infos)
    assert [r.engine_name for r in rows] == ["aiter:auto", "aiter:ck"]
    for row in rows:
        assert row.ootb.dispatch and row.ootb.dispatch["kernels"], row.warnings


@pytest.mark.parametrize("dtype", ["half", "bfloat16"])
@pytest.mark.parametrize("backend", ["auto", "ck"])
def test_backward_matches_aiter_autograd(aiter_session, backend, dtype):
    """The supplied O, LSE and dO give the gradients of AITER's own backward.

    The bound ignores kernel rounding, which can exceed the element-wise
    tolerance of ``--validate``, but not a wrong mask, scale or gradient port.
    """
    import torch
    from aiter.ops import mha

    from dnn_benchmarking.execution.aiter_executor import AiterExecutor, _aiter_asm_dir
    from dnn_benchmarking.execution.aiter_sdpa import AiterBackend, aiter_problem

    graph = sdpa_training_graph(True, b=2, hq=16, hkv=4, s=256, d=128, dtype=dtype)
    problem = aiter_problem(graph, GraphLoader().extract_tensor_info(graph))
    torch.manual_seed(0)
    q, k, v, do = (
        torch.randn(2, 256, h, 128, device="cuda").to(getattr(torch, dtype))
        for h in (16, 4, 4, 16)
    )
    leaves = [x.clone().requires_grad_() for x in (q, k, v)]
    with _aiter_asm_dir():
        o, lse = mha.flash_attn_func(
            *leaves,
            dropout_p=0.0,
            softmax_scale=problem.scale,
            causal=True,
            return_lse=True,
        )
        o.backward(do)

    grads = [torch.full_like(x, 7) for x in (q, k, v)]
    uids = (1, 2, 3, 4, 6, 7, 8, 9)
    tensors = {
        uid: x.detach().transpose(1, 2)
        for uid, x in zip(uids, (q, k, v, o, do, *grads))
    }
    tensors[5] = lse.detach().unsqueeze(-1)
    executor = AiterExecutor(
        AiterBackend(backend), problem, SuiteConfig().timing_policy
    )
    executor.prepare(tensors)

    for got, leaf in zip(grads, leaves):
        want = leaf.grad.float()
        assert (got.float() - want).norm() < 0.02 * want.norm()
    assert executor.capture_dispatch()["kernels"]


def _validated_rows(session, graph, infos):
    """Run every AITER row of ``graph``; each must match the PyTorch reference."""
    from dnn_benchmarking.execution.suite_runner import aiter_planner, run_graph

    config = SuiteConfig(
        runtime="aiter",
        warmup_iters=1,
        benchmark_iters=3,
        validation=ValidationConfig(provider="pytorch"),
    )
    result = run_graph(
        Path("aiter.json"),
        graph,
        infos,
        config,
        Reporter(output=io.StringIO()),
        [aiter_planner(session)],
    )

    rows = [r for r in result.results if r.role == "engine"]
    for row in rows:
        assert row.verdict == "passed", (
            row.engine_name,
            row.error_message,
            row.ootb.correctness,
        )
        assert row.ootb.gpu_kernel_stats.median_ms > 0
    return rows

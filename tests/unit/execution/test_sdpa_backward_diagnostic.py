# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import math
from types import SimpleNamespace

import pytest

from dnn_benchmarking.config.benchmark_config import SuiteConfig, ValidationConfig
from dnn_benchmarking.execution import sdpa_backward_diagnostic as diagnostic
from dnn_benchmarking.execution.sdpa_graph import dense_sdpa
from dnn_benchmarking.execution.suite_runner import _validate_row
from dnn_benchmarking.graph.loader import GraphLoader
from dnn_benchmarking.reporting.suite_results import ProviderEngineResult
from dnn_benchmarking.validation import ReferenceOutput
from tests.rocke_graphs import sdpa_training_graph

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("mask", ["none", "top_left", "bottom_right"])
def test_tiled_grouped_gradients_match_autograd(monkeypatch, mask):
    monkeypatch.setattr(diagnostic, "_TILE", 3)
    graph = sdpa_training_graph(
        True,
        b=2,
        hq=4,
        hkv=2,
        s=7,
        s_kv=5,
        d=4,
        d_v=3,
        causal_mask=mask == "top_left",
        causal_mask_bottom_right=mask == "bottom_right",
        attn_scale_value=0.37,
    )
    infos = GraphLoader().extract_tensor_info(graph)
    problem = dense_sdpa(graph, infos, "test", allow_training=True)
    generator = torch.Generator().manual_seed(81)
    data = {
        t.uid: torch.randn(t.dims, dtype=torch.double, generator=generator)
        for t in infos
    }
    q, k, v = (data[i].requires_grad_() for i in (1, 2, 3))
    scores = (q @ k.repeat_interleave(2, 1).transpose(-1, -2)) * 0.37
    if mask != "none":
        keep = torch.ones(7, 5, dtype=torch.bool).tril(
            -2 if mask == "bottom_right" else 0
        )
        scores = scores.masked_fill(~keep, -torch.inf)
    data[5] = scores.logsumexp(-1, keepdim=True).detach()
    probs = scores.softmax(-1).nan_to_num()
    output = probs @ v.repeat_interleave(2, 1)
    data[4] = output.detach()
    data[7], data[8], data[9] = torch.autograd.grad(output, (q, k, v), data[6])
    with torch.no_grad():
        errors = diagnostic._errors(torch, problem, data.__getitem__)
    for maximum, squared, norm in errors:
        assert maximum < 1e-13 and squared / norm < 1e-26


def test_saved_o_and_lse_and_independent_verdict(monkeypatch):
    from dnn_benchmarking.execution.pytorch_buffer_manager import (
        PyTorchCudaBufferManager,
    )

    graph = sdpa_training_graph(True, b=1, hq=1, hkv=1, s=1, d=1, causal_mask=False)
    infos = GraphLoader().extract_tensor_info(graph)
    with PyTorchCudaBufferManager(infos, device="cpu") as bm:
        # Score=2, supplied LSE=2+log(2) gives P=1/2; supplied O=1 differs
        # from V=3. With dO=2 the gradients are 4, 2, 1 (not 0, 0, 2).
        bm.allocate_all()

        for uid, value in enumerate((1, 2, 3, 1, 2 + math.log(2), 2, 4, 2, 0), 1):
            bm.get_output_tensor(uid).fill_(value)
        ctx = SimpleNamespace(
            graph_json=graph,
            tensor_infos=infos,
            philox=(),
            validation_skip_reason=None,
            config=SuiteConfig(validation=ValidationConfig(provider="pytorch")),
            reference_outputs={
                uid: ReferenceOutput(None, uid, bm.get_output_tensor(uid).clone())
                for uid in (7, 8, 9)
            },
        )
        row = ProviderEngineResult("aiter", 1, "success")
        monkeypatch.delenv("DNN_BENCH_SDPA_BWD_FP64", raising=False)
        _validate_row(row, ctx, bm)
        verdict = row.ootb.correctness
        assert verdict.tolerance_match and not row.warnings
        monkeypatch.setenv("DNN_BENCH_SDPA_BWD_FP64", "1")
        _validate_row(row, ctx, bm)
        assert row.ootb.correctness == verdict
        for name, message, expected in zip(
            ("dQ", "dK", "dV"), row.warnings, (0, 0, 1), strict=True
        ):
            assert name in message
            assert float(message.split("max_abs=")[1].split()[0]) == pytest.approx(
                expected, abs=1e-6
            )
        assert row.warnings[-1].endswith("rel_l2=1")
        ref = ProviderEngineResult("pytorch", None, "success", role="reference")
        diagnostic.diagnose_backward(
            ref, ctx, bm, lambda: bm.get_output_tensor(9).fill_(1)
        )
        assert float(ref.warnings[-1].split("rel_l2=")[1]) < 1e-6
        assert ref.ootb.correctness is None


@pytest.mark.parametrize(
    "feature",
    [
        "dropout_probability",
        "alibi_mask",
        "left_bound",
        "sink_token_tensor_uid",
        "dsink_token_tensor_uid",
    ],
)
def test_unsupported_graph_skips_before_execution(monkeypatch, feature):
    monkeypatch.setenv("DNN_BENCH_SDPA_BWD_FP64", "1")
    graph = sdpa_training_graph(True)
    infos = GraphLoader().extract_tensor_info(graph)
    node = graph["nodes"][0]
    section = "attributes"
    if feature.endswith("_uid"):
        section = "outputs" if feature.startswith("d") else "inputs"
    node[section][feature] = 1
    row = ProviderEngineResult("pytorch", None, "success")
    ctx = SimpleNamespace(graph_json=graph, tensor_infos=infos)
    diagnostic.diagnose_backward(row, ctx, None, lambda: pytest.fail("unsupported"))
    assert "skipped" in row.warnings[0]

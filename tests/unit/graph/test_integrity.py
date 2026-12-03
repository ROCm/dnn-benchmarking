# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Unit tests for canonical duplicate-graph and MIOpen DB key injectivity checks."""

from __future__ import annotations

import copy
import json
import runpy
from pathlib import Path

import pytest

from dnn_benchmarking.graph.integrity import (
    audit_graphs,
    canonical_graph_key,
    miopen_batchnorm_db_key,
    miopen_conv_db_key,
)

_REPO = Path(__file__).resolve().parents[3]


def _conv_graph(
    *,
    name: str = "conv",
    node_name: str = "conv_node",
    x_name: str = "x",
    w_name: str = "w",
    y_name: str = "y",
    uids: tuple[int, int, int] = (1, 2, 3),
    dims: tuple[list[int], list[int], list[int]] = (
        [1, 32, 16, 16],
        [64, 32, 3, 3],
        [1, 64, 16, 16],
    ),
    strides: tuple[list[int], list[int], list[int]] = (
        [8192, 256, 16, 1],
        [288, 9, 3, 1],
        [16384, 256, 16, 1],
    ),
    io_dtype: str = "bfloat16",
    interm_dtype: str = "float",
    compute_dtype: str = "float",
    pre_padding: list[int] | None = None,
    post_padding: list[int] | None = None,
    stride: list[int] | None = None,
    dilation: list[int] | None = None,
    conv_mode: str = "CROSS_CORRELATION",
    node_type: str = "ConvolutionFwdAttributes",
) -> dict:
    x_uid, w_uid, y_uid = uids
    if node_type == "ConvolutionFwdAttributes":
        inputs = {"x_tensor_uid": x_uid, "w_tensor_uid": w_uid}
        outputs = {"y_tensor_uid": y_uid}
    elif node_type == "ConvolutionBwdAttributes":
        inputs = {"dy_tensor_uid": y_uid, "w_tensor_uid": w_uid}
        outputs = {"dx_tensor_uid": x_uid}
    else:
        inputs = {"x_tensor_uid": x_uid, "dy_tensor_uid": y_uid}
        outputs = {"dw_tensor_uid": w_uid}

    return {
        "name": name,
        "compute_data_type": compute_dtype,
        "intermediate_data_type": interm_dtype,
        "io_data_type": io_dtype,
        "tensors": [
            {
                "uid": x_uid,
                "name": x_name,
                "dims": dims[0],
                "strides": strides[0],
                "data_type": io_dtype,
            },
            {
                "uid": w_uid,
                "name": w_name,
                "dims": dims[1],
                "strides": strides[1],
                "data_type": io_dtype,
            },
            {
                "uid": y_uid,
                "name": y_name,
                "dims": dims[2],
                "strides": strides[2],
                "data_type": io_dtype,
            },
        ],
        "nodes": [
            {
                "name": node_name,
                "type": node_type,
                "compute_data_type": compute_dtype,
                "inputs": inputs,
                "outputs": outputs,
                "parameters": {
                    "conv_mode": conv_mode,
                    "pre_padding": pre_padding if pre_padding is not None else [1, 1],
                    "post_padding": (
                        post_padding if post_padding is not None else [1, 1]
                    ),
                    "stride": stride if stride is not None else [1, 1],
                    "dilation": dilation if dilation is not None else [1, 1],
                },
            }
        ],
    }


def _fused_conv_bias_relu() -> dict:
    base = _conv_graph(name="conv_bias_relu", io_dtype="half", interm_dtype="half")
    base["tensors"][2]["virtual"] = True
    base["tensors"].extend(
        [
            {
                "uid": 4,
                "name": "bias",
                "dims": [1, 64, 1, 1],
                "strides": [64, 1, 1, 1],
                "data_type": "half",
            },
            {
                "uid": 5,
                "name": "after_bias",
                "dims": [1, 64, 16, 16],
                "strides": [16384, 256, 16, 1],
                "data_type": "half",
                "virtual": True,
            },
            {
                "uid": 6,
                "name": "out",
                "dims": [1, 64, 16, 16],
                "strides": [16384, 256, 16, 1],
                "data_type": "half",
            },
        ]
    )
    base["nodes"].extend(
        [
            {
                "name": "bias_add",
                "type": "PointwiseAttributes",
                "compute_data_type": "float",
                "inputs": {"in_0_tensor_uid": 3, "in_1_tensor_uid": 4},
                "outputs": {"out_0_tensor_uid": 5},
                "parameters": {"operation": "ADD"},
            },
            {
                "name": "relu",
                "type": "PointwiseAttributes",
                "compute_data_type": "float",
                "inputs": {"in_0_tensor_uid": 5},
                "outputs": {"out_0_tensor_uid": 6},
                "parameters": {"operation": "RELU_FWD"},
            },
        ]
    )
    return base


def test_canonical_key_catches_name_uid_and_unused_single_node_interm_dtype() -> None:
    a = _conv_graph(
        name="a",
        node_name="conv_fprop_node",
        x_name="input",
        w_name="weight",
        y_name="output",
        uids=(10, 20, 30),
        interm_dtype="bfloat16",
    )
    b = _conv_graph(
        name="b",
        node_name="conv_node",
        x_name="x_tensor",
        w_name="weight_w",
        y_name="y_tensor",
        uids=(1, 2, 0),
        interm_dtype="float",
    )
    assert canonical_graph_key(a) == canonical_graph_key(b)

    report = audit_graphs([("a.json", a), ("b.json", b)])
    assert report.has_errors()
    assert len(report.canonical_duplicates) == 1
    assert len(report.miopen_conv_collisions) == 1
    assert report.miopen_conv_collisions[0].kind == "canonical_duplicate"


def test_multi_node_graphs_differing_in_intermediate_dtype_are_distinct() -> None:
    a = _fused_conv_bias_relu()
    b = copy.deepcopy(a)
    b["intermediate_data_type"] = "float"

    assert canonical_graph_key(a) != canonical_graph_key(b)


def test_miopen_conv_semantic_collision_caught_even_when_canonical_keys_differ() -> (
    None
):
    a = _conv_graph(name="cross_corr", conv_mode="CROSS_CORRELATION")
    b = _conv_graph(name="true_conv", conv_mode="CONVOLUTION")
    assert canonical_graph_key(a) != canonical_graph_key(b)

    report = audit_graphs([("a.json", a), ("b.json", b)])
    assert report.has_errors()
    assert not report.canonical_duplicates
    assert len(report.miopen_conv_collisions) == 1
    collision = report.miopen_conv_collisions[0]
    assert collision.kind == "semantic_collision"
    assert "different_conv_mode" in collision.reasons


def test_miopen_conv_key_distinguishes_direction_layout_padding_stride_groups() -> None:
    fwd = _conv_graph(node_type="ConvolutionFwdAttributes")
    bwd = _conv_graph(node_type="ConvolutionBwdAttributes")
    wrw = _conv_graph(node_type="ConvolutionWrwAttributes")
    nhwc = _conv_graph(
        strides=(
            [8192, 1, 512, 32],
            [288, 1, 96, 32],
            [16384, 1, 1024, 64],
        )
    )
    pad2 = _conv_graph(pre_padding=[2, 2], post_padding=[2, 2])
    grouped = _conv_graph(
        dims=([1, 32, 16, 16], [64, 16, 3, 3], [1, 64, 16, 16]),
        strides=([8192, 256, 16, 1], [144, 9, 3, 1], [16384, 256, 16, 1]),
    )

    graphs = [
        ("fwd.json", fwd),
        ("bwd.json", bwd),
        ("wrw.json", wrw),
        ("nhwc.json", nhwc),
        ("pad2.json", pad2),
        ("grouped.json", grouped),
    ]
    keys = [miopen_conv_db_key(g, g["nodes"][0]).miopen_key for _, g in graphs]
    assert len(set(keys)) == len(graphs)
    assert keys[0].endswith("-NCHW-BF16-F")
    assert keys[1].endswith("-NCHW-BF16-B")
    assert keys[2].endswith("-NCHW-BF16-W")
    assert "-NHWC-NHWC-NHWC-BF16-F" in keys[3]
    assert keys[5].endswith("_g2")

    report = audit_graphs(graphs)
    assert not report.has_errors()
    assert report.unique_standalone_conv_keys == len(graphs)


def test_standalone_vs_fused_conv_overlap_is_informational_unless_strict() -> None:
    standalone = _conv_graph(name="standalone", io_dtype="half", interm_dtype="float")
    fused = _fused_conv_bias_relu()

    report = audit_graphs([("standalone.json", standalone), ("fused.json", fused)])
    assert not report.has_errors(strict_fusion_overlap=False)
    assert report.has_errors(strict_fusion_overlap=True)
    assert not report.miopen_conv_collisions
    assert len(report.miopen_conv_fusion_overlaps) == 1
    assert report.miopen_conv_fusion_overlaps[0].kind == "standalone_vs_fused"


def test_batchnorm_variants_with_same_shape_do_not_collide() -> None:
    bn_inf = json.loads((_REPO / "graphs/sample_batchnorm_inference.json").read_text())
    bn_var = json.loads(
        (_REPO / "graphs/sample_batchnorm_inference_variance.json").read_text()
    )
    assert miopen_batchnorm_db_key(bn_inf, bn_inf["nodes"][0]) != (
        miopen_batchnorm_db_key(bn_var, bn_var["nodes"][0])
    )
    report = audit_graphs([("inf.json", bn_inf), ("var.json", bn_var)])
    assert not report.has_errors()


def test_checked_in_repo_graphs_pass_integrity_cli(tmp_path: Path) -> None:
    cli = runpy.run_path(str(_REPO / "tools/check_graph_integrity.py"))["main"]
    json_out = tmp_path / "report.json"
    md_out = tmp_path / "summary.md"

    rc = cli(
        [
            str(_REPO / "graphs"),
            "--json-out",
            str(json_out),
            "--markdown-summary",
            str(md_out),
        ]
    )
    assert rc == 0
    payload = json.loads(json_out.read_text())
    assert payload["total_graphs"] >= 20
    assert payload["canonical_duplicates"] == []
    assert payload["miopen_conv_collisions"] == []
    assert payload["miopen_bn_collisions"] == []
    assert "PASSED" in md_out.read_text()


def test_integrity_cli_returns_1_on_duplicate_and_supports_strict_fusion(
    tmp_path: Path,
) -> None:
    cli = runpy.run_path(str(_REPO / "tools/check_graph_integrity.py"))["main"]

    dup_dir = tmp_path / "dups"
    dup_dir.mkdir()
    (dup_dir / "a.json").write_text(json.dumps(_conv_graph(name="a", x_name="in_a")))
    (dup_dir / "b.json").write_text(json.dumps(_conv_graph(name="b", x_name="in_b")))
    assert cli([str(dup_dir)]) == 1

    fuse_dir = tmp_path / "fuse"
    fuse_dir.mkdir()
    (fuse_dir / "standalone.json").write_text(
        json.dumps(_conv_graph(name="s", io_dtype="half"))
    )
    (fuse_dir / "fused.json").write_text(json.dumps(_fused_conv_bias_relu()))
    assert cli([str(fuse_dir)]) == 0
    assert cli([str(fuse_dir), "--strict-fusion-overlap"]) == 1


def test_upload_graphs_rejects_batch_with_canonical_duplicates(tmp_path: Path) -> None:
    pytest.importorskip("boto3")
    mod = runpy.run_path(str(_REPO / "tools/upload_graphs.py"))
    load_inputs = mod["load_inputs"]

    meta = {
        "operation": ["convolution"],
        "dtype": ["bfloat16"],
        "workload": ["microbench"],
        "notes": {},
    }
    a = {**_conv_graph(name="a", x_name="input_a"), "metadata": meta}
    b = {**_conv_graph(name="b", x_name="input_b"), "metadata": meta}
    fa = tmp_path / "a.json"
    fb = tmp_path / "b.json"
    fa.write_text(json.dumps(a))
    fb.write_text(json.dumps(b))

    with pytest.raises(
        ValueError, match="canonical duplicates or MIOpen DB collisions"
    ):
        load_inputs([fa, fb])


def test_audit_and_cli_skip_tombstone_files(tmp_path: Path) -> None:
    from dnn_benchmarking.graph import store

    tomb = tmp_path / "retired.json"
    real = tmp_path / "real.json"
    tomb.write_bytes(store.TOMBSTONE_BYTES)
    real.write_text(json.dumps(_conv_graph(name="real")))

    report = audit_graphs(
        [("retired.json", {"tombstone": True}), ("real.json", _conv_graph(name="real"))]
    )
    assert report.total_graphs == 1
    assert not report.has_errors()

    cli = runpy.run_path(str(_REPO / "tools/check_graph_integrity.py"))["main"]
    assert cli([str(tmp_path)]) == 0


def test_upload_graphs_refuses_to_overwrite_tombstoned_key() -> None:
    boto3 = pytest.importorskip("boto3")
    from io import BytesIO
    from botocore.response import StreamingBody
    from botocore.stub import Stubber
    from dnn_benchmarking.graph import store

    mod = runpy.run_path(str(_REPO / "tools/upload_graphs.py"))
    upload_graph = mod["upload_graph"]

    g = {
        **_conv_graph(name="a"),
        "metadata": {
            "operation": ["convolution"],
            "dtype": ["bfloat16"],
            "workload": ["microbench"],
            "notes": {},
        },
    }
    key = store.geometry_key(g)
    s3 = boto3.client(
        "s3",
        region_name="us-east-1",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )
    with Stubber(s3) as stub:
        stub.add_response(
            "get_object",
            {
                "Body": StreamingBody(
                    BytesIO(store.TOMBSTONE_BYTES), len(store.TOMBSTONE_BYTES)
                ),
                "ETag": '"tomb"',
            },
            {"Bucket": "therock-dvc", "Key": f"dnn-benchmarking-graphs/{key}"},
        )
        with pytest.raises(ValueError, match="tombstoned"):
            upload_graph(s3, "therock-dvc", "dnn-benchmarking-graphs/", key, g, False)


def test_cli_resolve_graphs_skips_local_tombstone_files(tmp_path: Path) -> None:
    import argparse
    import io
    from dnn_benchmarking.cli.main import _resolve_graphs
    from dnn_benchmarking.graph import store
    from dnn_benchmarking.reporting.reporter import Reporter

    real = tmp_path / "real.json"
    tomb = tmp_path / "tomb.json"
    real.write_text(json.dumps(_conv_graph(name="real")))
    tomb.write_bytes(store.TOMBSTONE_BYTES)

    args = argparse.Namespace(
        graph=[str(tmp_path)],
        tag=[],
        benchmark_work_dir=str(tmp_path / "work"),
    )
    tmpdirs, files, _ = _resolve_graphs(args, Reporter(output=io.StringIO()))
    assert tmpdirs == []
    assert files == [str(real)]

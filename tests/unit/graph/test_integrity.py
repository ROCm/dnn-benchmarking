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


def test_canonical_key_ignores_graph_level_defaults_when_elements_are_explicit() -> (
    None
):
    # Multi-node graph with explicit tensor/node types: changing top-level
    # (cache_ignore) defaults does not split the key.
    fused_a = _fused_conv_bias_relu()
    fused_b = copy.deepcopy(fused_a)
    fused_b["intermediate_data_type"] = "float"
    assert canonical_graph_key(fused_a) == canonical_graph_key(fused_b)

    # When a virtual tensor leaves data_type unset, intermediate_data_type fills it.
    fused_unset_a = copy.deepcopy(fused_a)
    fused_unset_a["tensors"][2]["data_type"] = "unset"
    fused_unset_b = copy.deepcopy(fused_unset_a)
    fused_unset_b["intermediate_data_type"] = "float"
    assert canonical_graph_key(fused_unset_a) != canonical_graph_key(fused_unset_b)

    # Sample matmul with explicit float tensors/node: top-level defaults are cache_ignore.
    mm_a = json.loads((_REPO / "graphs/sample_matmul.json").read_text(encoding="utf-8"))
    mm_b = copy.deepcopy(mm_a)
    mm_b["io_data_type"] = "half"
    mm_b["compute_data_type"] = "half"
    assert canonical_graph_key(mm_a) == canonical_graph_key(mm_b)

    # Unset physical tensor or node compute_data_type inherits graph-level default.
    mm_unset_a = copy.deepcopy(mm_a)
    mm_unset_a["tensors"][0]["data_type"] = "unset"
    mm_unset_b = copy.deepcopy(mm_unset_a)
    mm_unset_b["io_data_type"] = "half"
    assert canonical_graph_key(mm_unset_a) != canonical_graph_key(mm_unset_b)

    mm_node_unset_a = copy.deepcopy(mm_a)
    mm_node_unset_a["nodes"][0]["compute_data_type"] = "unset"
    mm_node_unset_b = copy.deepcopy(mm_node_unset_a)
    mm_node_unset_b["compute_data_type"] = "half"
    assert canonical_graph_key(mm_node_unset_a) != canonical_graph_key(mm_node_unset_b)


def test_batchnorm_non_packed_strides_collide_with_different_strides_reason() -> None:
    bn_a = json.loads(
        (_REPO / "graphs/sample_batchnorm_inference.json").read_text(encoding="utf-8")
    )
    bn_b = copy.deepcopy(bn_a)
    x_uid = bn_a["nodes"][0]["inputs"]["x_tensor_uid"]
    y_uid = bn_a["nodes"][0]["outputs"]["y_tensor_uid"]
    for t in bn_a["tensors"]:
        if t["uid"] in (x_uid, y_uid):
            t["strides"] = [55, 16, 4, 1]
    for t in bn_b["tensors"]:
        if t["uid"] in (x_uid, y_uid):
            t["strides"] = [103, 16, 4, 1]

    assert miopen_batchnorm_db_key(bn_a, bn_a["nodes"][0]) == miopen_batchnorm_db_key(
        bn_b, bn_b["nodes"][0]
    )
    report = audit_graphs([("bn_a.json", bn_a), ("bn_b.json", bn_b)])
    assert report.has_errors()
    assert len(report.miopen_bn_collisions) == 1
    collision = report.miopen_bn_collisions[0]
    assert collision.kind == "semantic_collision"
    assert "different_strides" in collision.reasons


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


def test_canonical_key_preserves_axis_tensor_uid_and_remaps_ragged_offset_uid() -> None:
    def _gen_index(axis: int) -> dict:
        return {
            "name": f"gen_idx_{axis}",
            "compute_data_type": "float",
            "io_data_type": "float",
            "tensors": [
                {
                    "uid": 1,
                    "name": "in",
                    "dims": [2, 4],
                    "strides": [4, 1],
                    "data_type": "float",
                },
                {
                    "uid": 2,
                    "name": "out",
                    "dims": [2, 4],
                    "strides": [4, 1],
                    "data_type": "float",
                },
            ],
            "nodes": [
                {
                    "name": "pw",
                    "type": "PointwiseAttributes",
                    "inputs": {"in_0_tensor_uid": 1, "axis_tensor_uid": axis},
                    "outputs": {"out_0_tensor_uid": 2},
                    "parameters": {"operation": "gen_index"},
                }
            ],
        }

    assert canonical_graph_key(_gen_index(0)) != canonical_graph_key(_gen_index(1))

    def _ragged(uid_q: int, uid_off: int, uid_o: int) -> dict:
        return {
            "name": "ragged",
            "compute_data_type": "float",
            "io_data_type": "bfloat16",
            "tensors": [
                {
                    "uid": uid_off,
                    "name": "off",
                    "dims": [3],
                    "strides": [1],
                    "data_type": "int32",
                },
                {
                    "uid": uid_q,
                    "name": "q",
                    "dims": [2, 4, 8, 16],
                    "strides": [512, 128, 16, 1],
                    "data_type": "bfloat16",
                    "ragged_offset_tensor_uid": uid_off,
                },
                {
                    "uid": uid_o,
                    "name": "o",
                    "dims": [2, 4, 8, 16],
                    "strides": [512, 128, 16, 1],
                    "data_type": "bfloat16",
                },
            ],
            "nodes": [
                {
                    "name": "op",
                    "type": "PointwiseAttributes",
                    "inputs": {"in_0_tensor_uid": uid_q},
                    "outputs": {"out_0_tensor_uid": uid_o},
                }
            ],
        }

    assert canonical_graph_key(_ragged(10, 99, 20)) == canonical_graph_key(
        _ragged(1, 2, 3)
    )


def test_miopen_conv_key_bwd_wrw_1d_unset_dtype_and_joint_layout() -> None:
    # BwdData (B) with C=64 != K=128 and H_in=32 != H_out=16: MIOpen puts dy first, dx fourth.
    bwd = {
        "name": "bwd",
        "compute_data_type": "float",
        "io_data_type": "bfloat16",
        "tensors": [
            {
                "uid": 1,
                "dims": [4, 128, 16, 16],
                "strides": [32768, 256, 16, 1],
                "data_type": "bfloat16",
            },
            {
                "uid": 2,
                "dims": [128, 32, 3, 3],
                "strides": [288, 9, 3, 1],
                "data_type": "bfloat16",
            },
            {
                "uid": 3,
                "dims": [4, 64, 32, 32],
                "strides": [65536, 1024, 32, 1],
                "data_type": "float",
            },
        ],
        "nodes": [
            {
                "name": "bwd",
                "type": "ConvolutionBwdAttributes",
                "inputs": {"dy_tensor_uid": 1, "w_tensor_uid": 2},
                "outputs": {"dx_tensor_uid": 3},
                "parameters": {
                    "pre_padding": [1, 1],
                    "post_padding": [1, 1],
                    "stride": [2, 2],
                    "dilation": [1, 1],
                },
            }
        ],
    }
    bwd_key = miopen_conv_db_key(bwd, bwd["nodes"][0])
    assert bwd_key is not None
    assert (
        bwd_key.miopen_key
        == "128-16-16-3x3-64-32-32-4-1x1-2x2-1x1-0-NCHW-BF16BF16FP32-B_g2"
    )

    # WrW (W): MIOpen puts dy first, x fourth.
    wrw = {
        "name": "wrw",
        "compute_data_type": "float",
        "io_data_type": "bfloat16",
        "tensors": [
            {
                "uid": 1,
                "dims": [4, 64, 32, 32],
                "strides": [65536, 1024, 32, 1],
                "data_type": "unset",
            },
            {
                "uid": 2,
                "dims": [4, 128, 16, 16],
                "strides": [32768, 256, 16, 1],
                "data_type": "unset",
            },
            {
                "uid": 3,
                "dims": [128, 32, 3, 3],
                "strides": [288, 9, 3, 1],
                "data_type": "unset",
            },
        ],
        "nodes": [
            {
                "name": "wrw",
                "type": "ConvolutionWrwAttributes",
                "inputs": {"x_tensor_uid": 1, "dy_tensor_uid": 2},
                "outputs": {"dw_tensor_uid": 3},
                "parameters": {
                    "pre_padding": [1, 1],
                    "post_padding": [1, 1],
                    "stride": [2, 2],
                    "dilation": [1, 1],
                },
            }
        ],
    }
    wrw_key = miopen_conv_db_key(wrw, wrw["nodes"][0])
    assert wrw_key is not None
    assert wrw_key.miopen_key == "128-16-16-3x3-64-32-32-4-1x1-2x2-1x1-0-NCHW-BF16-W_g2"

    # 1D convolution pads [N, C, L] -> [N, C, L, 1], pad->[p,0], stride/dil->[s,1].
    conv1d = {
        "name": "conv1d",
        "compute_data_type": "float",
        "io_data_type": "bfloat16",
        "tensors": [
            {
                "uid": 1,
                "dims": [2, 64, 32],
                "strides": [2048, 32, 1],
                "data_type": "bfloat16",
            },
            {
                "uid": 2,
                "dims": [128, 64, 3],
                "strides": [192, 3, 1],
                "data_type": "bfloat16",
            },
            {
                "uid": 3,
                "dims": [2, 128, 16],
                "strides": [2048, 16, 1],
                "data_type": "bfloat16",
            },
        ],
        "nodes": [
            {
                "name": "conv1d",
                "type": "ConvolutionFwdAttributes",
                "inputs": {"x_tensor_uid": 1, "w_tensor_uid": 2},
                "outputs": {"y_tensor_uid": 3},
                "parameters": {
                    "pre_padding": [1],
                    "post_padding": [1],
                    "stride": [2],
                    "dilation": [1],
                },
            }
        ],
    }
    k1d = miopen_conv_db_key(conv1d, conv1d["nodes"][0])
    assert k1d is not None
    assert k1d.miopen_key == "64-32-1-3x1-128-16-1-2-1x0-2x1-1x1-0-NCHW-BF16-F"

    # Joint HeuristicUpdateLayouts on 1x1 NHWC weights: [C,1,1,1] vs [C,1,C,C] collide as NHWC.
    def _nhwc_1x1(w_strides: list[int]) -> dict:
        return {
            "name": "nhwc_1x1",
            "compute_data_type": "float",
            "io_data_type": "half",
            "tensors": [
                {
                    "uid": 1,
                    "dims": [1, 64, 8, 8],
                    "strides": [4096, 1, 512, 64],
                    "data_type": "half",
                },
                {
                    "uid": 2,
                    "dims": [128, 64, 1, 1],
                    "strides": w_strides,
                    "data_type": "half",
                },
                {
                    "uid": 3,
                    "dims": [1, 128, 8, 8],
                    "strides": [8192, 1, 1024, 128],
                    "data_type": "half",
                },
            ],
            "nodes": [
                {
                    "name": "c",
                    "type": "ConvolutionFwdAttributes",
                    "inputs": {"x_tensor_uid": 1, "w_tensor_uid": 2},
                    "outputs": {"y_tensor_uid": 3},
                    "parameters": {
                        "pre_padding": [0, 0],
                        "post_padding": [0, 0],
                        "stride": [1, 1],
                        "dilation": [1, 1],
                    },
                }
            ],
        }

    ka = miopen_conv_db_key(
        _nhwc_1x1([64, 1, 1, 1]), _nhwc_1x1([64, 1, 1, 1])["nodes"][0]
    )
    kb = miopen_conv_db_key(
        _nhwc_1x1([64, 1, 64, 64]), _nhwc_1x1([64, 1, 64, 64])["nodes"][0]
    )
    assert ka is not None and kb is not None
    assert ka.miopen_key == kb.miopen_key
    assert "NHWC-NHWC-NHWC" in ka.miopen_key
    assert "_s" not in ka.miopen_key


def test_miopen_batchnorm_key_distinguishes_optional_tensors_and_output_dtypes() -> (
    None
):
    bn_train_full = json.loads(
        (_REPO / "graphs/sample_batchnorm_training.json").read_text()
    )
    bn_train_no_running = json.loads(json.dumps(bn_train_full))
    for k in (
        "prev_running_mean_tensor_uid",
        "prev_running_variance_tensor_uid",
        "momentum_tensor_uid",
    ):
        bn_train_no_running["nodes"][0]["inputs"].pop(k, None)
    for k in ("next_running_mean_tensor_uid", "next_running_variance_tensor_uid"):
        bn_train_no_running["nodes"][0]["outputs"].pop(k, None)

    bn_train_no_save = json.loads(json.dumps(bn_train_full))
    bn_train_no_save["nodes"][0]["outputs"].pop("mean_tensor_uid", None)
    bn_train_no_save["nodes"][0]["outputs"].pop("inv_variance_tensor_uid", None)

    bn_train_half_y = json.loads(json.dumps(bn_train_full))
    y_uid = bn_train_half_y["nodes"][0]["outputs"]["y_tensor_uid"]
    for t in bn_train_half_y["tensors"]:
        if t["uid"] == y_uid:
            t["data_type"] = "half"

    bn_bwd_saved = json.loads(
        (_REPO / "graphs/sample_batchnorm_backward.json").read_text()
    )
    bn_bwd_no_saved = json.loads(json.dumps(bn_bwd_saved))
    bn_bwd_no_saved["nodes"][0]["inputs"].pop("mean_tensor_uid", None)
    bn_bwd_no_saved["nodes"][0]["inputs"].pop("inv_variance_tensor_uid", None)

    report = audit_graphs(
        [
            ("train_full.json", bn_train_full),
            ("train_no_running.json", bn_train_no_running),
            ("train_no_save.json", bn_train_no_save),
            ("train_half_y.json", bn_train_half_y),
            ("bwd_saved.json", bn_bwd_saved),
            ("bwd_no_saved.json", bn_bwd_no_saved),
        ]
    )
    assert not report.has_errors()
    assert report.unique_batchnorm_keys == 6


def test_classify_conv_collision_mixed_standalone_group_not_mislabeled_as_fused() -> (
    None
):
    a = _conv_graph(name="a")
    b = _conv_graph(name="b")
    c = _conv_graph(name="c")
    # Differ in a non-MIOpen-key graph attribute not in {compute_dtype, conv_mode, post_padding}.
    c["extra_attr"] = "different"

    report = audit_graphs([("a.json", a), ("b.json", b), ("c.json", c)])
    assert len(report.miopen_conv_collisions) == 1
    coll = report.miopen_conv_collisions[0]
    assert coll.kind == "semantic_collision"
    assert "canonical_duplicate" in coll.reasons
    assert "different_graph_attributes" in coll.reasons


def test_integrity_cli_exit_code_2_and_strict_markdown_heading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dnn_benchmarking.common.exceptions import GraphLoadError
    from dnn_benchmarking.graph import store

    cli = runpy.run_path(str(_REPO / "tools/check_graph_integrity.py"))["main"]

    # Missing path -> exit 2
    assert cli([str(tmp_path / "does_not_exist.json")]) == 2

    # Invalid JSON -> exit 2
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    assert cli([str(bad_json)]) == 2

    # Non-object JSON -> exit 2
    arr_json = tmp_path / "arr.json"
    arr_json.write_text("[1, 2, 3]", encoding="utf-8")
    assert cli([str(arr_json)]) == 2

    # Store GraphLoadError -> exit 2
    monkeypatch.setattr(
        store,
        "sync",
        lambda url, root: (_ for _ in ()).throw(GraphLoadError("offline")),
    )
    assert cli(["s3://bucket/prefix/"]) == 2

    # Empty S3 prefix (no graphs and no tombstones) -> exit 2
    monkeypatch.setattr(store, "sync", lambda url, root: store.SyncResult(paths=[]))
    assert cli(["s3://bucket/prefix/"]) == 2

    # S3 store with rejected objects -> exit 2
    monkeypatch.setattr(
        store,
        "sync",
        lambda url, root: store.SyncResult(paths=[], rejected=["bad_key.json"]),
    )
    assert cli(["s3://bucket/prefix/"]) == 2

    # Strict fusion overlap markdown heading says (FAILED), not (informational)
    fuse_dir = tmp_path / "fuse_md"
    fuse_dir.mkdir()
    (fuse_dir / "standalone.json").write_text(
        json.dumps(_conv_graph(name="s", io_dtype="half")), encoding="utf-8"
    )
    (fuse_dir / "fused.json").write_text(
        json.dumps(_fused_conv_bias_relu()), encoding="utf-8"
    )
    md_out = tmp_path / "strict.md"
    assert (
        cli(
            [
                str(fuse_dir),
                "--strict-fusion-overlap",
                "--markdown-summary",
                str(md_out),
            ]
        )
        == 1
    )
    md_text = md_out.read_text(encoding="utf-8")
    assert "(FAILED)" in md_text
    assert "(informational)" not in md_text

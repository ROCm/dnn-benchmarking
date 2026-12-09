# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

import json
import runpy
from io import BytesIO
from pathlib import Path

import pytest

boto3 = pytest.importorskip("boto3")
from botocore import UNSIGNED
from botocore.response import StreamingBody
from botocore.stub import Stubber

from dnn_benchmarking.graph import store

_REPO = Path(__file__).resolve().parents[2]
_APPLY = ["--apply", "--profile", "graph-writer"]


@pytest.fixture
def graph():
    obj = json.loads((_REPO / "graphs/sample_sdpa.json").read_text(encoding="utf-8"))
    obj["metadata"] = {
        "operation": ["sdpa"],
        "dtype": ["bfloat16"],
        "workload": ["headline"],
        "model": ["old", "synthetic"],
        "notes": {
            "observed_failures": [
                {"run_id": "not-for-preview", "cause": "out_of_memory"},
                {"run_id": "keep", "cause": "unsupported"},
            ],
            "sets": ["headline/attn"],
        },
    }
    return obj


@pytest.fixture
def s3(monkeypatch):
    client = boto3.client(
        "s3",
        region_name="us-east-1",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )

    def session(profile_name):
        class Session:
            def client(self, service, config):
                assert service == "s3"
                if profile_name is None:
                    assert config.signature_version == UNSIGNED
                else:
                    assert profile_name == "graph-writer"
                    assert config.signature_version != UNSIGNED
                return client

        return Session()

    monkeypatch.setattr(boto3, "Session", session)
    with Stubber(client) as stub:
        yield stub
        stub.assert_no_pending_responses()


@pytest.fixture
def cli(tmp_path):
    main = runpy.run_path(str(_REPO / "tools/replace_graph_metadata.py"))["main"]

    def run(edits, *args):
        file = tmp_path / "edits.json"
        file.write_text(json.dumps(edits), encoding="utf-8")
        return main([str(file), *args])

    return run


def object_args(key):
    return {"Bucket": "therock-dvc", "Key": f"dnn-benchmarking-graphs/{key}"}


def queue_read(s3, key, graph):
    body = store.object_bytes(graph)
    s3.add_response(
        "get_object",
        {"Body": StreamingBody(BytesIO(body), len(body)), "ETag": '"old"'},
        object_args(key),
    )


def put_args(key, graph):
    return {
        **object_args(key),
        "Body": store.object_bytes(graph),
        "IfMatch": '"old"',
        "ContentType": "application/json",
    }


@pytest.mark.parametrize("args", [[], _APPLY], ids=["preview", "apply"])
def test_corrects_only_requested_metadata(s3, cli, graph, capsys, args):
    graph["metadata"]["workload"] = ["invalid"]
    key = store.geometry_key(graph)
    edits = {
        key: {
            "name": {"from": graph["name"], "to": "corrected"},
            "tags": {
                "model": {"from": ["old", "synthetic"], "to": ["new", "synthetic"]}
            },
            "remove_notes": [["observed_failures", 0, "run_id"]],
        }
    }
    queue_read(s3, key, graph)
    graph["name"] = "corrected"
    graph["metadata"]["model"] = ["new", "synthetic"]
    del graph["metadata"]["notes"]["observed_failures"][0]["run_id"]
    assert store.geometry_key(graph) == key
    if args:
        s3.add_response("put_object", {}, put_args(key, graph))

    assert cli(edits, *args) == 0
    out = capsys.readouterr().out
    assert key in out
    assert '"corrected"' in out
    assert '["observed_failures"][0]["run_id"]' in out
    assert "not-for-preview" not in out
    assert "1 tag changes, 1 name changes, 1 notes field removals" in out


def test_apply_without_profile_refuses_before_read(s3, cli, graph):
    rename = {"name": {"from": graph["name"], "to": "new"}}
    with pytest.raises(SystemExit) as exc:
        cli({store.geometry_key(graph): rename}, "--apply")
    assert exc.value.code == 2


def test_etag_conflict_stops_before_next_key(s3, cli, graph):
    key = store.geometry_key(graph)
    rename = {"name": {"from": graph["name"], "to": "new"}}
    queue_read(s3, key, graph)
    s3.add_client_error(
        "put_object",
        service_error_code="PreconditionFailed",
        http_status_code=412,
        expected_params=put_args(key, {**graph, "name": "new"}),
    )
    assert cli({key: rename, "0" * 64 + ".json": rename}, *_APPLY) == 1


@pytest.mark.parametrize(
    ("workload", "tag", "before", "after"),
    [
        (["headline"], "workload", ["headline"], ["invalid"]),
        (["invalid"], "model", ["old", "synthetic"], ["invalid token"]),
        (["headline", "invalid"], "model", ["old", "synthetic"], ["new"]),
        (["invalid"], "dtype", ["bfloat16"], ["float32"]),
    ],
)
def test_invalid_result_refuses_write(s3, cli, graph, workload, tag, before, after):
    graph["metadata"]["workload"] = workload
    key = store.geometry_key(graph)
    queue_read(s3, key, graph)
    assert cli({key: {"tags": {tag: {"from": before, "to": after}}}}, *_APPLY) == 1


@pytest.mark.parametrize(
    "stored", ["missing", "tombstone", "wrong_geometry", "stale_name"]
)
def test_refuses_missing_tombstoned_or_stale_objects(s3, cli, graph, stored):
    key = store.geometry_key(graph)
    edit = {"name": {"from": graph["name"], "to": "new"}}
    if stored == "missing":
        s3.add_client_error(
            "get_object",
            service_error_code="NoSuchKey",
            http_status_code=404,
            expected_params=object_args(key),
        )
    else:
        if stored == "tombstone":
            graph = {"tombstone": True}
        elif stored == "wrong_geometry":
            graph["nodes"] = []
        else:
            graph["name"] = "renamed since the change file was made"
        queue_read(s3, key, graph)
    assert cli({key: edit}, *_APPLY) == 1

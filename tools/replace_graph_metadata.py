#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Preview or apply metadata corrections to existing S3 graph objects."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import boto3
from botocore import UNSIGNED
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from dnn_benchmarking.graph import store

DEFAULT_STORE = "s3://therock-dvc/dnn-benchmarking-graphs/"


def unique_members(members: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in members:
        if key in result:
            raise ValueError(f"duplicate JSON member {key!r}")
        result[key] = value
    return result


def tag_array_or_null(value: object) -> bool:
    return value is None or (
        isinstance(value, list) and all(isinstance(item, str) for item in value)
    )


def validate_pair(pair: object, valid, field: str) -> None:
    if (
        not isinstance(pair, dict)
        or pair.keys() != {"from", "to"}
        or not all(valid(value) for value in pair.values())
        or pair["from"] == pair["to"]
    ):
        raise ValueError(f"{field} needs distinct, valid 'from' and 'to' values")


def validate_edit(edit: object) -> None:
    fields = {"name", "tags", "remove_notes"}
    if not isinstance(edit, dict) or not edit or edit.keys() - fields:
        raise ValueError("expected an edit with name, tags, or remove_notes")
    if "name" in edit:
        validate_pair(edit["name"], lambda value: isinstance(value, str), "name")
    if "tags" in edit:
        tags = edit["tags"]
        if not isinstance(tags, dict) or not tags or "notes" in tags:
            raise ValueError("tags must be a nonempty object without a 'notes' entry")
        for tag, pair in tags.items():
            validate_pair(pair, tag_array_or_null, f"tag {tag!r}")
    if "remove_notes" in edit:
        paths = edit["remove_notes"]
        if not isinstance(paths, list) or not paths:
            raise ValueError("remove_notes must be a nonempty array of paths")
        for path in paths:
            if (
                not isinstance(path, list)
                or not path
                or not isinstance(path[-1], str)
                or not all(
                    isinstance(part, str) or (type(part) is int and part >= 0)
                    for part in path
                )
            ):
                raise ValueError(
                    "a notes path must use field names and nonnegative indices, "
                    "and end with a field name"
                )


def load_edits(path: Path) -> dict:
    edits = json.loads(path.read_bytes(), object_pairs_hook=unique_members)
    if not isinstance(edits, dict) or not edits:
        raise ValueError("expected a nonempty JSON object keyed by geometry key")
    for key, edit in edits.items():
        if not store.KEY.fullmatch(key):
            raise ValueError(f"invalid geometry key {key!r}")
        try:
            validate_edit(edit)
        except ValueError as exc:
            raise ValueError(f"{key}: {exc}") from exc
    return edits


def remove_note(notes: dict, path: list[str | int]) -> str:
    parent = notes
    field = "metadata.notes" + "".join(f"[{json.dumps(part)}]" for part in path)
    try:
        for part in path[:-1]:
            if isinstance(part, str) and isinstance(parent, dict):
                parent = parent[part]
            elif isinstance(part, int) and isinstance(parent, list):
                parent = parent[part]
            else:
                raise KeyError(part)
        if not isinstance(parent, dict):
            raise KeyError(path[-1])
        del parent[path[-1]]
    except (IndexError, KeyError) as exc:
        raise ValueError(f"missing notes field {field}") from exc
    return field


def change_graph(key: str, graph: dict, edit: dict) -> list[str]:
    if store.is_tombstone(graph):
        raise ValueError("object is tombstoned")
    if store.geometry_key(graph) != key:
        raise ValueError("stored object does not match its geometry key")
    metadata = graph.get("metadata")
    if not isinstance(metadata, dict) or not isinstance(metadata.get("notes"), dict):
        raise ValueError("metadata or metadata.notes is not an object")

    diff = []
    if "name" in edit:
        before, after = edit["name"]["from"], edit["name"]["to"]
        if graph.get("name") != before:
            raise ValueError("stored name does not match 'from'")
        graph["name"] = after
        diff.append(f"name: {json.dumps(before)} -> {json.dumps(after)}")
    tags = edit.get("tags", {})
    for tag, pair in tags.items():
        before, after = pair["from"], pair["to"]
        matches = tag not in metadata if before is None else metadata.get(tag) == before
        if not matches:
            raise ValueError(f"stored tag {tag!r} does not match 'from'")
        if after is None:
            del metadata[tag]
        else:
            metadata[tag] = after
        diff.append(f"metadata.{tag}: {json.dumps(before)} -> {json.dumps(after)}")
    for path in edit.get("remove_notes", []):
        diff.append(f"remove {remove_note(metadata['notes'], path)}")

    validation_graph = graph
    if metadata.get("workload") == ["invalid"] and "workload" not in tags:
        validation_metadata = metadata.copy()
        del validation_metadata["workload"]
        validation_graph = {**graph, "metadata": validation_metadata}
    problems = store.validate_object(key, validation_graph)
    if problems:
        raise ValueError("; ".join(problems))
    dtype = store.DTYPES.get(graph.get("io_data_type"))
    if dtype is None or metadata.get("dtype") != [dtype]:
        raise ValueError("metadata.dtype must match io_data_type")
    return diff


def replace_object(
    s3, bucket: str, prefix: str, key: str, edit: dict, apply: bool
) -> list[str]:
    object_args = {"Bucket": bucket, "Key": prefix + key}
    response = s3.get_object(**object_args)
    with response["Body"] as body:
        graph = json.load(body)
    if not isinstance(graph, dict):
        raise ValueError("expected a graph JSON object")
    diff = change_graph(key, graph, edit)
    payload = store.object_bytes(graph)
    etag = response.get("ETag")
    if not etag:
        raise ValueError("S3 did not return an ETag for the existing graph")
    if apply:
        try:
            s3.put_object(
                **object_args,
                Body=payload,
                ContentType="application/json",
                IfMatch=etag,
            )
        except ClientError as exc:
            if exc.response["Error"]["Code"] in {
                "PreconditionFailed",
                "ConditionalRequestConflict",
            }:
                raise RuntimeError(
                    "S3 object changed; rerun the preview before retrying"
                ) from exc
            raise
    return diff


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("changes", type=Path, help="JSON change file")
    parser.add_argument("--store", default=DEFAULT_STORE, help="destination S3 URL")
    parser.add_argument("--profile", help="named AWS credential profile for --apply")
    parser.add_argument(
        "--apply", action="store_true", help="write instead of previewing"
    )
    args = parser.parse_args(argv)
    if args.apply and (not args.profile or not args.profile.strip()):
        parser.error("--apply requires --profile")
    if args.profile is not None and not args.apply:
        parser.error("--profile requires --apply; preview reads anonymously")
    try:
        bucket, prefix = store.split_store_url(args.store)
        edits = load_edits(args.changes)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    try:
        session = boto3.Session(profile_name=args.profile)
        config = (
            Config(retries={"total_max_attempts": 1})
            if args.apply
            else Config(signature_version=UNSIGNED)
        )
        s3 = session.client("s3", config=config)
    except (BotoCoreError, ClientError) as exc:
        print(exc, file=sys.stderr)
        return 1

    totals = Counter()
    action = "Replaced" if args.apply else "Would replace"
    for key, edit in edits.items():
        try:
            diff = replace_object(s3, bucket, prefix, key, edit, args.apply)
        except (
            BotoCoreError,
            ClientError,
            OSError,
            TypeError,
            ValueError,
            RuntimeError,
        ) as exc:
            print(f"{key}: {exc}", file=sys.stderr)
            return 1
        print(f"{action} {key}: {'; '.join(diff)}")
        totals["names"] += "name" in edit
        totals["tags"] += len(edit.get("tags", {}))
        totals["notes"] += len(edit.get("remove_notes", []))
    print(
        f"{action} {len(edits)} objects: {totals['tags']} tag changes, "
        f"{totals['names']} name changes, {totals['notes']} notes field removals"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

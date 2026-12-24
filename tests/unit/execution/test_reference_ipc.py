# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import json
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from dnn_benchmarking.config.benchmark_config import SuiteConfig, ValidationConfig
from dnn_benchmarking.execution import reference_transfer, tuned_validation
from dnn_benchmarking.execution.gpu_ipc import IpcDescriptor, IpcUnavailable
from dnn_benchmarking.execution.oracle import _set_tuned_correctness
from dnn_benchmarking.execution.pytorch_worker import PyTorchWorker
from dnn_benchmarking.reporting.suite_results import (
    CorrectnessResult,
    OracleResult,
    ProviderEngineResult,
)
from dnn_benchmarking.validation import ReferenceOutput


_HANDLE = "ab" * 64
_IPC = IpcDescriptor("hip", 0, _HANDLE, "float32", (1,), (1,), 0, 4)


@settings(derandomize=True)
@given(
    st.lists(st.tuples(st.integers(1, 7), st.integers(0, 15)), max_size=5),
    st.integers(0, 8),
)
def test_ipc_descriptor_round_trip_and_bounds(dimensions, offset):
    shape = tuple(size for size, _ in dimensions)
    strides = tuple(stride for _, stride in dimensions)
    end = offset + sum((size - 1) * stride for size, stride in dimensions)
    spec = replace(
        _IPC, shape=shape, strides=strides, offset=offset, nbytes=4 * (end + 1)
    )
    assert IpcDescriptor(**json.loads(json.dumps(asdict(spec)))) == spec
    with pytest.raises(ValueError):
        replace(spec, nbytes=spec.nbytes - 1)


@pytest.mark.parametrize(
    "changes",
    [
        {"backend": "cpu"},
        {"handle": "ab" * 63},
        {"handle": "xx" * 64},
        {"dtype": "foreign"},
        {"device": -1},
        {"offset": -1},
        {"strides": (-1,)},
        {"shape": (0,)},
        {"strides": (1, 1)},
    ],
)
def test_invalid_ipc_descriptor(changes):
    with pytest.raises(ValueError):
        replace(_IPC, **changes)


@settings(derandomize=True)
@given(
    st.booleans(),
    st.lists(
        st.sampled_from(["cpu", "gpu", "ragged", "unavailable"]), min_size=1, max_size=8
    ),
)
def test_reference_transfer_only_stages_host_fallbacks(enabled, routes):
    @contextmanager
    def export(tensor):
        if tensor == "unavailable":
            raise IpcUnavailable("no exporter")
        yield _IPC, tensor

    @contextmanager
    def open_ipc(descriptor):
        assert descriptor == _IPC
        yield "imported"

    host_uids = {i for i, route in enumerate(routes) if route == "ragged"}
    refs = {
        i: ReferenceOutput(np.array([i]), i, None if route == "cpu" else route)
        for i, route in enumerate(routes)
    }
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory)
        patch.setattr(reference_transfer, "ipc_enabled", lambda: enabled)
        patch.setattr(reference_transfer, "export_tensor", export)
        patch.setattr(reference_transfer, "open_tensor", open_ipc)
        with ExitStack() as exports, ExitStack() as imports:
            specs = reference_transfer.stage_references(
                exports, root, refs, host_uids=host_uids
            )
            imported = reference_transfer.open_references(imports, root, specs)
            for uid, route in enumerate(routes):
                ipc = enabled and route == "gpu"
                assert (root / f"ref_{uid}.npy").exists() is not ipc
                if ipc:
                    assert imported[uid].device_data == "imported"
                else:
                    assert imported[uid].host_data().item() == uid


def test_mapped_host_reference_releases_file_after_another_cleanup_fails(tmp_path):
    path = tmp_path / "ref_7.npy"
    np.save(path, np.array([42.0]))
    failure = RuntimeError("another reference failed to close")

    def fail_close():
        raise failure

    with pytest.raises(RuntimeError) as caught, ExitStack() as stack:
        refs = reference_transfer.open_references(
            stack, tmp_path, {"7": {"precision": "float64"}}, mmap_mode="r"
        )
        ref = refs[7]
        data = ref.data
        assert data.item() == 42.0
        stack.callback(fail_close)

    assert caught.value is failure
    assert ref.data is None
    assert data._mmap.closed
    path.unlink()


@settings(derandomize=True)
@given(
    st.lists(
        st.sampled_from(["reference", "philox", "release", "exit"]),
        min_size=1,
        max_size=10,
    )
)
def test_worker_never_releases_an_export_with_open_views(operations):
    with tempfile_worker() as worker, pytest.MonkeyPatch.context() as patch:
        mapped = exported = False
        views = []

        @contextmanager
        def open_ipc(descriptor):
            nonlocal mapped
            assert descriptor == _IPC and exported and not mapped
            mapped = True
            try:
                yield object()
            finally:
                mapped = False

        def request(payload, timeout):
            nonlocal exported
            op = payload["op"]
            if op == "release_references":
                assert exported and not mapped
                exported = False
                return {}
            assert not exported and not mapped
            if op == "philox":
                np.save(Path(payload["root"]) / "ref_7.npy", np.array([7]))
                return {"references": {"7": {"precision": "native"}}}
            assert op == "reference"
            exported = True
            return {"references": {"7": {"precision": "float64", "ipc": asdict(_IPC)}}}

        patch.setattr(reference_transfer, "open_tensor", open_ipc)
        patch.setattr(worker.process, "request", request)
        patch.setattr(worker.process, "request_if_running", request)
        for op in operations:
            if op == "exit":
                break
            if op == "release":
                worker.release_references()
            else:
                reply = worker.run(op, Path("graph.json"), SuiteConfig())
                output = reply["outputs"][7]
                if op == "reference":
                    assert output.device_data is not None
                    views.append(output)
                else:
                    assert output.host_data().item() == 7
            assert all(view.device_data is None for view in views[:-1])
            assert mapped is exported is (op == "reference")
        worker.release_references()
        assert not mapped and not exported
        assert all(view.device_data is None for view in views)


@contextmanager
def tempfile_worker():
    worker = PyTorchWorker(SuiteConfig())
    try:
        yield worker
    finally:
        worker.close()


def test_tuned_child_retries_open_failure_with_host_references(tmp_path, monkeypatch):
    refs = {7: reference_transfer.SharedReference(None, 7, object(), "float64", _IPC)}
    attempts = []

    @contextmanager
    def unavailable(descriptor):
        raise IpcUnavailable("cannot map GPU memory")
        yield

    monkeypatch.setattr(reference_transfer, "ipc_enabled", lambda: True)
    monkeypatch.setattr(reference_transfer, "open_tensor", unavailable)
    monkeypatch.setattr(
        reference_transfer.SharedReference, "host_data", lambda self: np.array([42.0])
    )

    def run():
        attempts.append((tmp_path / "ref_7.npy").exists())
        with ExitStack() as stack:
            try:
                validation = tuned_validation.load_validation(stack, tmp_path)
            except tuned_validation.ReferenceIpcUnavailable:
                (tmp_path / "failure.json").touch()
                raise
            assert not (tmp_path / "failure.json").exists()
            ref = validation.references[7]
            return ref.precision, ref.host_data().item()

    result = tuned_validation.run_with_references(
        run, tmp_path, ValidationConfig(provider="pytorch"), refs, (), "failure.json"
    )
    assert attempts == [False, True]
    assert result == ("float64", 42.0)


@settings(derandomize=True)
@given(
    st.builds(
        CorrectnessResult,
        tolerance_match=st.one_of(st.none(), st.booleans()),
        rtol=st.floats(min_value=0, max_value=1),
        atol=st.floats(min_value=0, max_value=1),
        max_abs_diff=st.one_of(st.none(), st.floats(min_value=0, max_value=1e6)),
        max_rel_diff=st.one_of(st.none(), st.floats(min_value=0, max_value=1e6)),
        error_message=st.one_of(st.none(), st.text(max_size=20)),
        n_mismatch=st.one_of(st.none(), st.integers(min_value=0)),
        n_total=st.one_of(st.none(), st.integers(min_value=0)),
        worst_output_uid=st.one_of(st.none(), st.integers(min_value=0)),
        reference_precision=st.sampled_from([None, "native", "float64"]),
    )
)
def test_tuned_verdict_retains_every_field_over_json(verdict):
    result = json.loads(json.dumps({"correctness": asdict(verdict)}))
    oracle = OracleResult(tuning_available=True)
    row = ProviderEngineResult("hipdnn", 1, "success")
    _set_tuned_correctness(row, oracle, result, {}, None, None, SuiteConfig())
    assert oracle.correctness == verdict

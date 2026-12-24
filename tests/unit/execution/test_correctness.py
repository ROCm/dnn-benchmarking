# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Tests for execution.correctness (per-engine output comparison)."""

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from dnn_benchmarking.config.benchmark_config import SuiteConfig, ValidationConfig
from dnn_benchmarking.execution.correctness import (
    check_correctness,
    check_rng_dump,
    tolerance_for,
)
from dnn_benchmarking.graph.loader import GraphLoader
from dnn_benchmarking.graph.tensor_info import TensorInfo, VarlenLayout
from dnn_benchmarking.graph.varlen import resolve_varlen_layouts
from dnn_benchmarking.validation import ReferenceOutput
from tests.rocke_graphs import bshd_tensor, sdpa_graph


def _out(uid, data_type="float"):
    return TensorInfo(
        uid=uid,
        name=f"t{uid}",
        dims=[4],
        strides=[1],
        data_type=data_type,
        is_virtual=False,
        is_output=True,
    )


class _HostBM:
    """Buffer manager whose outputs live on the host only."""

    def __init__(self, outputs):
        self._outputs = outputs

    def get_output_tensor(self, uid):
        return None

    def get_output_data(self, uid):
        return self._outputs.get(uid)


def _config(rtol=None, atol=None):
    return SuiteConfig(
        validation=ValidationConfig(provider="pytorch", rtol=rtol, atol=atol)
    )


def _ref(data):
    return ReferenceOutput(data=np.asarray(data, dtype=np.float32), tensor_uid=0)


@pytest.mark.parametrize(
    "data_type, rtol, atol, expected",
    [
        ("bfloat16", None, None, (3e-2, 1e-3)),
        ("half", None, None, (1e-3, 1e-3)),
        ("float", None, None, (1e-5, 1e-6)),
        ("bfloat16", 0.5, None, (0.5, 0.5)),  # one explicit value sets both
    ],
)
def test_tolerance_by_dtype_and_override(data_type, rtol, atol, expected):
    assert tolerance_for(_config(rtol, atol), _out(1, data_type)) == expected


@pytest.mark.parametrize(
    "data_type, one_ulp_up",
    [
        ("fp8_e4m3", [1.125, 2.25, 0.5625, 4.5]),
        ("fp8_e4m3_fnuz", [1.125, 2.25, 0.5625, 4.5]),
        ("fp8_e5m2", [1.25, 2.5, 0.625, 5.0]),
        ("fp8_e5m2_fnuz", [1.25, 2.5, 0.625, 5.0]),
        ("fp8_e8m0", [2.0, 4.0, 1.0, 8.0]),
    ],
)
def test_fp8_output_one_ulp_apart_passes(data_type, one_ulp_up):
    """The two sides round different fp32 accumulators to fp8; one element
    landing on the neighbouring fp8 value is not a defect."""
    ref = {1: _ref([1.0, 2.0, 0.5, 4.0])}
    bm = _HostBM({1: np.array(one_ulp_up, np.float32)})

    c = check_correctness(bm, [_out(1, data_type)], ref, "pytorch", _config())

    assert c.tolerance_match is True


@pytest.mark.parametrize(
    "data_type, actual",
    [
        # Two ULP up from each reference element.
        ("fp8_e4m3", [1.25, 2.5, 0.625, 5.0]),
        ("fp8_e4m3_fnuz", [1.25, 2.5, 0.625, 5.0]),
        ("fp8_e5m2", [1.5, 3.0, 0.75, 6.0]),
        ("fp8_e5m2_fnuz", [1.5, 3.0, 0.75, 6.0]),
        # Two code steps down (4x smaller) and up (4x larger).
        ("fp8_e8m0", [0.25, 0.5, 0.125, 1.0]),
        ("fp8_e8m0", [4.0, 8.0, 2.0, 16.0]),
    ],
)
def test_fp8_output_two_ulp_apart_fails(data_type, actual):
    ref = {1: _ref([1.0, 2.0, 0.5, 4.0])}
    bm = _HostBM({1: np.array(actual, np.float32)})

    c = check_correctness(bm, [_out(1, data_type)], ref, "pytorch", _config())

    assert c.tolerance_match is False
    assert c.n_mismatch == 4


@pytest.mark.parametrize(
    "data_type, smallest_subnormal",
    [
        ("fp8_e4m3", 2**-9),
        ("fp8_e4m3_fnuz", 2**-10),
        ("fp8_e5m2", 2**-16),
        ("fp8_e5m2_fnuz", 2**-17),
    ],
)
def test_fp8_zero_reference_accepts_only_the_smallest_subnormal(
    data_type, smallest_subnormal
):
    ref = {1: _ref([0.0, 0.0, 0.0, 0.0])}
    actual = [smallest_subnormal, -smallest_subnormal, 2 * smallest_subnormal, 0.0]
    bm = _HostBM({1: np.array(actual, np.float32)})

    c = check_correctness(bm, [_out(1, data_type)], ref, "pytorch", _config())

    assert c.n_mismatch == 1


def _graph_outputs(node_type, data_type="half"):
    """Output TensorInfo of a one-node graph, through the loader."""
    graph = {
        "tensors": [
            {
                "uid": 1,
                "name": "y",
                "dims": [4],
                "strides": [1],
                "data_type": data_type,
                "virtual": False,
            }
        ],
        "nodes": [{"type": node_type, "inputs": {}, "outputs": {"y_tensor_uid": 1}}],
    }
    return GraphLoader().extract_tensor_info(graph)


@pytest.mark.parametrize(
    "node_type, actual, passes",
    [
        # fp16 ULP at 1024 is 1: SDPA backward gradients may land 2 ULP apart.
        ("SdpaBackwardAttributes", [1026, 1024, 1022, 1024], True),
        ("SdpaBackwardAttributes", [1040, 1024, 1024, 1024], False),
        ("PointwiseAttributes", [1026, 1024, 1022, 1024], False),
    ],
)
def test_fp16_sdpa_backward_tolerates_two_ulp(node_type, actual, passes):
    ref = {1: _ref([1024, 1024, 1024, 1024])}
    bm = _HostBM({1: np.array(actual, np.float32)})

    c = check_correctness(bm, _graph_outputs(node_type), ref, "pytorch", _config())

    assert c.tolerance_match is passes


@pytest.mark.parametrize(
    "node_type, actual, passes",
    [
        # A near-zero bf16 dQ element 1.22e-3 off: the gfx950 FlyDSL engines
        # round dS to bf16 before the dQ product.
        ("SdpaBackwardAttributes", [1.22e-3, 0.0, 0.0, 0.0], True),
        ("SdpaBackwardAttributes", [2.5e-3, 0.0, 0.0, 0.0], False),
        ("PointwiseAttributes", [1.22e-3, 0.0, 0.0, 0.0], False),
    ],
)
def test_bf16_sdpa_backward_tolerates_near_zero_rounding(node_type, actual, passes):
    ref = {1: _ref([0.0, 0.0, 0.0, 0.0])}
    bm = _HostBM({1: np.array(actual, np.float32)})

    c = check_correctness(
        bm, _graph_outputs(node_type, "bfloat16"), ref, "pytorch", _config()
    )

    assert c.tolerance_match is passes


def test_explicit_tolerance_wins_over_the_sdpa_backward_default():
    (out,) = _graph_outputs("SdpaBackwardAttributes")
    assert tolerance_for(_config(1e-3, 1e-3), out) == (1e-3, 1e-3)


@pytest.mark.parametrize(
    "dtype, expected",
    [
        ("BFLOAT16", (0.0, 4e-3)),
        ("HALF", (1e-3, 1e-3)),
        ("FLOAT", (1e-5, 1e-6)),
    ],
)
@given(
    q_low=st.booleans(),
    k_low=st.booleans(),
    unset=st.booleans(),
    offset=st.floats(min_value=3.5e-5, max_value=4e-5),
)
def test_float_sdpa_stats_tolerance_follows_q_or_k(
    dtype, expected, q_low, k_low, unset, offset
):
    graph = sdpa_graph(b=1, hq=1, hkv=1, s=4, d=8, dtype=dtype)
    for i, low in enumerate((q_low, k_low)):
        graph["tensors"][i]["data_type"] = (
            ("unset" if unset else dtype) if low else "FLOAT"
        )
    graph["tensors"][3]["data_type"] = "FLOAT"
    graph["tensors"].append(bshd_tensor(5, "stats", 1, 1, 4, 1, "FLOAT"))
    graph["nodes"][0]["outputs"]["stats_tensor_uid"] = 5
    infos = resolve_varlen_layouts(GraphLoader().extract_tensor_info(graph), graph, {})
    output, stats = infos[-2:]

    use_operand_tolerance = q_low or k_low
    assert tolerance_for(_config(), stats) == (
        expected if use_operand_tolerance else (1e-5, 1e-6)
    )
    assert tolerance_for(_config(), output) == (1e-5, 1e-6)
    ref = {5: _ref([2.7])}
    bm = _HostBM({5: np.array([2.7 + offset], dtype=np.float32)})
    result = check_correctness(bm, [stats], ref, "pytorch", _config())
    assert result.tolerance_match is (dtype != "FLOAT" and use_operand_tolerance)
    strict = check_correctness(bm, [stats], ref, "pytorch", _config(1e-5, 1e-6))
    assert strict.tolerance_match is False


@pytest.mark.parametrize(
    "actual,passes",
    [
        (np.log(4096) - 0.00314, True),
        (np.log(4096) - 0.00401, False),
        (np.log(4096 - 64), False),
    ],
    ids=["measured-roundoff", "above-tolerance", "missing-one-in-64"],
)
def test_bf16_sdpa_stats_reject_missing_keys_and_excess_error(actual, passes):
    graph = sdpa_graph(b=1, hq=1, hkv=1, s=1, s_kv=4096, d=8, dtype="BFLOAT16")
    graph["tensors"].append(bshd_tensor(5, "stats", 1, 1, 1, 1, "FLOAT"))
    graph["nodes"][0]["outputs"]["stats_tensor_uid"] = 5
    infos = GraphLoader().extract_tensor_info(graph)
    stats = resolve_varlen_layouts(infos, graph, {})[-1]
    ref = {5: _ref([np.log(4096)])}
    bm = _HostBM({5: np.array([actual], dtype=np.float32)})

    c = check_correctness(bm, [stats], ref, "pytorch", _config())

    assert c.tolerance_match is passes


def test_aggregates_over_outputs_and_names_the_failing_output():
    ref = {1: _ref([1, 2, 3, 4]), 2: _ref([1, 1, 1, 1])}
    bm = _HostBM(
        {
            1: np.array([1, 2, 3, 5], np.float32),
            2: np.array([1, 1, 9, 5], np.float32),
        }
    )

    c = check_correctness(bm, [_out(1), _out(2)], ref, "pytorch", _config())

    assert c.tolerance_match is False
    assert (c.n_mismatch, c.n_total) == (3, 8)
    assert c.worst_output_uid == 2
    assert c.max_abs_diff == pytest.approx(8.0)
    assert "output 2" in c.error_message


def test_failing_output_outranks_a_passing_output_with_a_larger_diff():
    # SDPA-like mix: a bf16 O passes at a large diff, a float stat fails at a
    # small one. The verdict must name the failing output, not the largest diff.
    ref = {1: _ref([100, 100, 100, 100]), 2: _ref([1, 1, 1, 1])}
    bm = _HostBM(
        {
            1: np.array([100.5, 100, 100, 100], np.float32),
            2: np.array([1.01, 1, 1, 1], np.float32),
        }
    )

    c = check_correctness(bm, [_out(1, "bfloat16"), _out(2)], ref, "pytorch", _config())

    assert c.tolerance_match is False
    assert c.worst_output_uid == 2
    assert c.error_message.startswith("output 2:")
    assert c.max_abs_diff == pytest.approx(0.5)
    assert (c.rtol, c.atol) == (3e-2, 1e-3)


def test_passing_outputs_report_diffs_without_message():
    ref = {1: _ref([1, 2, 3, 4])}
    bm = _HostBM({1: np.array([1, 2, 3, 4.00001], np.float32)})

    c = check_correctness(bm, [_out(1)], ref, "pytorch", _config(rtol=1e-3))

    assert c.passed
    assert c.n_mismatch == 0 and c.n_total == 4
    assert c.error_message is None


@pytest.mark.parametrize(
    "refs, outputs, reason",
    [
        ({}, {1: np.zeros(4, np.float32)}, "did not produce output tensor UID 1"),
        ({1: _ref([0, 0, 0, 0])}, {}, "Engine did not produce output tensor UID 1"),
    ],
)
def test_missing_side_is_a_failure_not_a_pass(refs, outputs, reason):
    config = _config(rtol=0.1, atol=0.2)
    c = check_correctness(_HostBM(outputs), [_out(1)], refs, "pytorch", config)

    assert c.explicitly_failed
    assert reason in c.error_message
    # The verdict reports the --rtol/--atol the run asked for.
    assert (c.rtol, c.atol) == (0.1, 0.2)


def test_read_failure_is_a_failure_not_a_crash():
    class FailingBM:
        def get_output_data(self, uid):
            raise RuntimeError("hipMemcpy failed")

    c = check_correctness(FailingBM(), [_out(1)], {1: _ref([0])}, "pytorch", _config())

    assert c.explicitly_failed
    assert c.error_message == "hipMemcpy failed"


def test_device_reference_is_compared_without_host_copy():
    torch = pytest.importorskip("torch")

    class DeviceBM:
        def get_output_tensor(self, uid):
            return torch.ones(4)

        def get_output_data(self, uid):
            raise AssertionError("host copy made despite a device reference")

    ref = {
        1: ReferenceOutput(
            data=np.ones(4, np.float32), tensor_uid=1, device_data=torch.ones(4)
        )
    }

    assert check_correctness(DeviceBM(), [_out(1)], ref, "pytorch", _config()).passed


def test_device_e8m0_compares_code_steps():
    torch = pytest.importorskip("torch")
    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    if e8m0 is None:
        pytest.skip("torch has no float8_e8m0fnu")
    expected = [1.0, 2.0, 0.5, 4.0]

    class DeviceBM:
        def get_output_tensor(self, uid):
            # One step down on two elements, two steps down on the others.
            return torch.tensor([0.5, 1.0, 0.125, 1.0]).to(e8m0)

    ref = {
        1: ReferenceOutput(
            data=np.asarray(expected, np.float32),
            tensor_uid=1,
            device_data=torch.tensor(expected).to(e8m0),
        )
    }

    c = check_correctness(DeviceBM(), [_out(1, "fp8_e8m0")], ref, "pytorch", _config())

    assert c.n_mismatch == 2


def test_device_compare_out_of_memory_falls_back_to_host(monkeypatch):
    """An OOM in the device compare is not a verdict: the host data decides,
    with the host copy taken from a device-only reference."""
    torch = pytest.importorskip("torch")
    from dnn_benchmarking.execution import correctness

    host_compare = correctness.compare

    def compare(actual, expected, **kw):
        if isinstance(actual, torch.Tensor):
            raise torch.cuda.OutOfMemoryError("device compare")
        return host_compare(actual, expected, **kw)

    monkeypatch.setattr(correctness, "compare", compare)

    class DeviceBM:
        def get_output_tensor(self, uid):
            return torch.zeros(4)

        def get_output_data(self, uid):
            return np.ones(4, np.float32)

    ref = {
        1: ReferenceOutput(
            data=None, tensor_uid=1, device_data=torch.ones(4, dtype=torch.bfloat16)
        )
    }

    assert check_correctness(DeviceBM(), [_out(1)], ref, "pytorch", _config()).passed


def _dump(ones, n, seed=0):
    """A float32 0/1 dump [1, 1, 1, n] with ``ones`` ones at shuffled places."""
    values = np.zeros(n, np.float32)
    values[:ones] = 1.0
    np.random.default_rng(seed).shuffle(values)
    return values.reshape(1, 1, 1, n)


_P = 0.1
_N = 1000


@pytest.mark.parametrize(
    "value, passes",
    [
        (0.5, False),
        (2.0, False),
        (np.nan, False),
        (np.inf, False),
        (-0.0, True),
        (1.0, True),
    ],
)
def test_rng_dump_rejects_values_outside_0_1(value, passes):
    values = _dump(900, _N)
    values.reshape(-1)[437] = value
    values.reshape(-1)[800] = value

    c = check_rng_dump(values, _P, _config(), runtime="hipdnn")

    if passes:
        assert c is None
    else:
        assert c is not None and c.explicitly_failed
        assert "437" in c.error_message  # The first bad index, not the last.


@pytest.mark.parametrize(
    "n, ones, passes",
    [
        (_N, 900, True),
        (_N, 100, False),
        (_N, 500, False),
        (_N, 843, True),
        (_N, 842, False),
        (_N, 957, True),
        (_N, 958, False),
        (0, 0, True),
    ],
    ids=[
        "rate_0.9",
        "swapped_probability",
        "rate_0.5",
        "low_edge",
        "below_low_edge",
        "high_edge",
        "above_high_edge",
        "empty",
    ],
)
def test_rng_dump_keep_rate_bound(n, ones, passes):
    c = check_rng_dump(_dump(ones, n), _P, _config(), runtime="hipdnn")

    if passes:
        assert c is None
    else:
        assert c is not None and c.explicitly_failed


def test_hipdnn_rng_dump_rejects_all_ones_at_small_nonzero_probability():
    values = np.ones(4_000_000, np.float32)
    c = check_rng_dump(values, 1 / 256, _config(), runtime="hipdnn")
    assert c is not None and c.explicitly_failed


def test_rng_dump_keep_rate_allows_eight_bit_quantization_only_for_cudnn():
    n = 4_000_000
    drift = _dump(round(0.896 * n), n)
    c = check_rng_dump(drift, _P, _config(), runtime="hipdnn")
    assert c is not None and c.explicitly_failed
    assert check_rng_dump(drift, _P, _config(), runtime="cudnn") is None
    quantized = _dump(230 * (n // 256), n)
    assert check_rng_dump(quantized, _P, _config(), runtime="cudnn") is None


@settings(max_examples=20, derandomize=True)
@given(steps=st.integers(2, 254), direction=st.sampled_from([-1, 1]))
def test_rng_dump_accepts_eight_bit_rounding_but_rejects_extra_bias(steps, direction):
    n = 1 << 20
    keep = (steps + direction * 7 / 8) / 256
    values = _dump(steps * (n // 256), n)
    assert check_rng_dump(values, 1 - keep, _config(), runtime="cudnn") is None
    biased_steps = steps - 2 * direction
    result = check_rng_dump(
        _dump(biased_steps * (n // 256), n), 1 - keep, _config(), runtime="cudnn"
    )
    assert result is not None and result.explicitly_failed


@given(steps=st.integers(16, 64), rate_is_high=st.booleans())
def test_rng_dump_rejects_swapped_dropout_and_keep_rates(steps, rate_is_high):
    n = 4096
    p = (256 - steps if rate_is_high else steps) / 256
    result = check_rng_dump(_dump(round(p * n), n), p, _config(), runtime="hipdnn")
    assert result is not None and result.explicitly_failed


@given(n=st.integers(256, 4096), zeros=st.integers(0, 8))
def test_rng_dump_at_p_zero_allows_only_one_zero(n, zeros):
    result = check_rng_dump(_dump(n - zeros, n), 0.0, _config(), runtime="hipdnn")
    if zeros <= 1:
        assert result is None
    else:
        assert result is not None and result.explicitly_failed


@given(index=st.integers(0, _N - 1), value=st.sampled_from([np.nan, 0.5]))
def test_rng_dump_rejects_nonbinary_values_at_a_valid_keep_rate(index, value):
    values = _dump(900, _N)
    values.reshape(-1)[index] = value
    result = check_rng_dump(values, _P, _config(), runtime="hipdnn")
    assert result is not None and result.explicitly_failed


@pytest.mark.parametrize("n, passes", [(1, True), (2, False), (1000, False)])
def test_rng_dump_all_zero_at_p_zero_fails(n, passes):
    """At p = 0 the count-form bound is exactly 1, so an all-zero dump
    passes only at n = 1. hipDNN's own rate form allows the same single
    element in real arithmetic, but rounds it away at larger n."""
    c = check_rng_dump(_dump(0, n), 0.0, _config(), runtime="hipdnn")

    if passes:
        assert c is None
    else:
        assert c is not None and c.explicitly_failed


@pytest.mark.parametrize("n", [3, 7, 42, 81, 100])
def test_rng_dump_one_zero_at_p_zero_passes(n):
    """At p = 0 the count bound is exact (``abs(ones - n) <= 1``), so one
    zero in an all-ones dump passes. A rate comparison instead rounds one
    ULP past the bound and rejects it for most n, including these five."""
    c = check_rng_dump(_dump(n - 1, n), 0.0, _config(), runtime="hipdnn")
    assert c is None


@pytest.mark.parametrize("n", [3, 7, 42, 81, 100])
def test_rng_dump_two_zeros_at_p_zero_fails(n):
    c = check_rng_dump(_dump(n - 2, n), 0.0, _config(), runtime="hipdnn")
    assert c is not None and c.explicitly_failed


@pytest.mark.parametrize("p", [1.5, -0.1, 1.0, np.nan])
def test_rng_dump_with_probability_outside_0_1_fails(p):
    """The handler accepts p in [0, 1) only. The dump check fails such a row
    by its probability, whatever the dump holds."""
    c = check_rng_dump(_dump(0, _N), p, _config(), runtime="hipdnn")

    assert c is not None and c.explicitly_failed
    assert "dropout_probability" in c.error_message


@pytest.mark.parametrize(
    "refs",
    [{1: _ref([1, 2, 3, 4])}, {1: _ref([1, 2, 3, 4]), 2: _ref([0, 0, 0, 0])}],
    ids=["no_reference", "differing_reference"],
)
def test_check_correctness_ignores_the_listed_uids(refs):
    bm = _HostBM(
        {
            1: np.array([1, 2, 3, 4], np.float32),
            2: np.array([1, 0, 1, 1], np.float32),
        }
    )
    outputs = [_out(1), _out(2)]

    ignored = check_correctness(
        bm, outputs, refs, "pytorch", _config(), ignore_uids={2}
    )
    compared = check_correctness(bm, outputs, refs, "pytorch", _config())

    assert ignored.passed
    assert ignored.n_total == 4
    assert compared.explicitly_failed


def _varlen_out(uid, lengths, data_type="float", ragged=True):
    """A ``[2, 1, 3, 2]`` output with per-batch ``lengths``; ragged batches
    start at their offsets, padded ones at ``b * strides[0]``."""
    starts = (0, lengths[0] * 2) if ragged else None
    end = sum(lengths) * 2 if ragged else None
    return TensorInfo(
        uid=uid,
        name=f"t{uid}",
        dims=[2, 1, 3, 2],
        strides=[6, 6, 2, 1],
        data_type=data_type,
        is_virtual=False,
        is_output=True,
        ragged_offset_tensor_uid=9 if ragged else None,
        varlen=VarlenLayout(lengths=lengths, starts=starts, end=end),
    )


def test_ragged_output_ignores_padding_and_counts_valid_elements():
    expected = np.ones((2, 1, 3, 2), np.float32)
    actual = expected.copy()
    actual[0, :, 2:, :] = np.nan  # past batch 0's length of 2
    actual[1, :, 3:, :] = 99.0  # empty slice: batch 1 is full
    ref = {1: _ref(expected)}

    c = check_correctness(
        _HostBM({1: actual}), [_varlen_out(1, (2, 3))], ref, "pytorch", _config()
    )

    assert c.tolerance_match is True
    assert c.n_total == (2 + 3) * 2


def test_padded_output_compares_its_padding():
    # hipDNN defines the rows past a length (O = 0, zero gradients), so an
    # engine that leaves garbage there fails.
    expected = np.ones((2, 1, 3, 2), np.float32)
    expected[0, :, 2:, :] = 0.0
    actual = expected.copy()
    actual[0, :, 2:, :] = 5.0  # past batch 0's length of 2
    ref = {1: _ref(expected)}
    out = _varlen_out(1, (2, 3), ragged=False)

    c = check_correctness(_HostBM({1: actual}), [out], ref, "pytorch", _config())

    assert c.tolerance_match is False
    assert c.n_mismatch == 2
    assert c.n_total == 2 * 3 * 2


def test_varlen_output_fails_on_a_wrong_valid_value():
    expected = np.ones((2, 1, 3, 2), np.float32)
    actual = expected.copy()
    actual[0, 0, 1, 0] = 2.0
    ref = {1: _ref(expected)}

    c = check_correctness(
        _HostBM({1: actual}), [_varlen_out(1, (2, 3))], ref, "pytorch", _config()
    )

    assert c.tolerance_match is False
    assert c.n_mismatch == 1


def test_ragged_device_output_ignores_padding():
    torch = pytest.importorskip("torch")
    expected = torch.ones(2, 1, 3, 2)
    actual = expected.clone()
    actual[0, :, 2:, :] = float("nan")

    class DeviceBM:
        def get_output_tensor(self, uid):
            return actual

    ref = {
        1: ReferenceOutput(
            data=expected.numpy(), tensor_uid=1, device_data=expected.clone()
        )
    }

    c = check_correctness(
        DeviceBM(), [_varlen_out(1, (2, 3))], ref, "pytorch", _config()
    )

    assert c.tolerance_match is True


_SDPA_GRAPH = {
    "nodes": [
        {
            "type": "SdpaAttributes",
            "inputs": {"q_tensor_uid": 10},
            "outputs": {"o_tensor_uid": 2, "stats_tensor_uid": 1},
        }
    ]
}


def _sdpa_output(uid):
    """Output ``uid`` of ``_SDPA_GRAPH`` with the fields the graph decides."""
    (info,) = resolve_varlen_layouts([_out(uid)], _SDPA_GRAPH, {})
    return info


def test_sdpa_stats_output_matches_negative_infinity():
    """A row with no live key has a log-sum-exp of -inf on both sides."""
    values = np.array([0.5, -np.inf, 1.0, 2.0], np.float32)
    ref = {1: _ref(values)}
    bm = _HostBM({1: values.copy()})

    resolved = check_correctness(bm, [_sdpa_output(1)], ref, "pytorch", _config())
    unresolved = check_correctness(bm, [_out(1)], ref, "pytorch", _config())

    assert resolved.tolerance_match is True
    assert unresolved.tolerance_match is False


def test_infinity_in_a_non_stats_output_still_fails():
    values = np.array([0.5, -np.inf, 1.0, 2.0], np.float32)
    ref = {2: _ref(values)}
    bm = _HostBM({2: values.copy()})

    c = check_correctness(bm, [_sdpa_output(2)], ref, "pytorch", _config())

    assert c.tolerance_match is False

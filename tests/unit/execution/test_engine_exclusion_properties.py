# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Property tests for hipDNN engine exclusions."""

from unittest.mock import patch

import pytest

pytest.importorskip("hypothesis")
from hypothesis import HealthCheck, given, settings, strategies as st

from dnn_benchmarking.cli.parser import create_parser
from dnn_benchmarking.config.benchmark_config import MetricsConfig, SuiteConfig
from dnn_benchmarking.execution import suite_runner
from dnn_benchmarking.metrics import profiling_orchestrator
from tests.unit.execution.test_suite_runner import _run, fake as fake


engine_ids = st.one_of(
    st.integers(min_value=-4, max_value=4),
    st.sampled_from([-(2**63), 2**63 - 1]),
    st.integers(min_value=-(2**63), max_value=2**63 - 1),
)


@settings(
    max_examples=50,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    available=st.sets(engine_ids, max_size=8),
    groups=st.lists(st.lists(engine_ids, min_size=1, max_size=4), max_size=4),
)
def test_excluded_engines_never_build_run_tune_or_profile(fake, available, groups):
    flattened = [engine for group in groups for engine in group]
    excluded = set(flattened)
    grouped = [f"--exclude-engine={','.join(map(str, group))}" for group in groups]
    canonical = (
        [f"--exclude-engine={','.join(map(str, sorted(excluded)))}"] if excluded else []
    )
    for argv, order in ((grouped, flattened), (canonical, sorted(excluded))):
        fake.__init__()
        args = create_parser().parse_args(argv)
        config = SuiteConfig(excluded_engines=args.exclude_engine)
        assert (config.excluded_engines or []) == list(dict.fromkeys(order))
        fake.discovered = sorted(available)
        fake.stall = excluded
        primed, prepared, profiled = [], [], []
        executor = suite_runner.Executor
        prime, prepare = executor.prime, executor.prepare

        def record_prime(self, handle, engine_id):
            primed.append(engine_id)
            return prime(self, handle, engine_id)

        def record_prepare(self, handle, engine_id=None, knobs=None):
            prepared.append(engine_id)
            return prepare(self, handle, engine_id, knobs)

        def profile(**kwargs):
            profiled.append(kwargs["engine_id"])
            return {}

        with (
            patch.object(executor, "prime", record_prime),
            patch.object(executor, "prepare", record_prepare),
            patch.object(profiling_orchestrator, "run_profiling_passes", profile),
        ):
            graph, _ = _run(
                excluded_engines=config.excluded_engines,
                oracle=True,
                metrics=MetricsConfig(perf=True),
            )

        expected = sorted(available - excluded)
        assert graph.engine_ids == expected
        assert [row.engine_id for row in graph.results] == expected
        assert primed == prepared == profiled == expected
        assert [
            event[1]
            for event in fake.events
            if isinstance(event, tuple) and event[0] == "benchmark"
        ] == expected
        assert [call["engine_id"] for call in fake.tuned] == expected
        assert all(row.ootb.timing.mode == "staged" for row in graph.results)


@settings(deadline=None)
@given(selected=st.sets(engine_ids, min_size=1), excluded=st.sets(engine_ids))
def test_explicit_engine_overlap_is_rejected(selected, excluded):
    kwargs = dict(engine_filter=sorted(selected), excluded_engines=sorted(excluded))
    if selected & excluded:
        with pytest.raises(ValueError, match="--engine and --exclude-engine"):
            SuiteConfig(**kwargs)
    else:
        SuiteConfig(**kwargs)

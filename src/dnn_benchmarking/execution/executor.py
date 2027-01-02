# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""hipDNN graph build and timed execution."""

import json
import re
from typing import Any, Dict, List, Optional, Sequence

from ..common.exceptions import ExecutionError, UnsupportedGraphError
from ..config.benchmark_config import TimingPolicy
from ..reporting.suite_results import engine_id_hex
from .knob_sweep import validate_knobs_strict
from .pytorch_dispatch import capture_plan_kernels, try_capture_dispatch
from .sdpa_dropout import rng_dump_pass
from .timing import Measurement, StallFallbackError, Timer, device_sync, measure

GRAPH_CAPTURE_NOT_ADVERTISED = (
    "engine does not advertise SUPPORTS_GRAPH_CAPTURE; GPU times may include "
    "host launch gaps and are not directly comparable with stall-gated times"
)
GRAPH_CAPTURE_QUERY_FAILED_PREFIX = (
    "could not query SUPPORTS_GRAPH_CAPTURE; GPU times may include host launch gaps"
)
_FLYDSL_RNG_DUMP_WRITER = re.compile(r"sdpa_dropout_mask_kernel(?:_[0-9]+)?")


def is_graph_capture_opt_out(reason: Optional[str]) -> bool:
    """Return True when a hipDNN row opted out of staging before arming a gate."""
    return reason == GRAPH_CAPTURE_NOT_ADVERTISED or (
        reason is not None and reason.startswith(GRAPH_CAPTURE_QUERY_FAILED_PREFIX)
    )


def _get_handle_stream(handle: Any) -> int:
    """Return a hipDNN handle's HIP stream pointer encoded as an integer."""
    get_stream = getattr(handle, "get_stream", None)
    if callable(get_stream):
        return int(get_stream())
    return 0


class Executor:
    """Builds a hipDNN graph for one engine and times it with ``measure``."""

    def __init__(self, graph_json_str: str, policy: TimingPolicy) -> None:
        """Initialize executor with graph JSON and timing policy.

        Args:
            graph_json_str: The graph as a JSON string.
            policy: How ``benchmark`` warms up and samples.
        """
        self._graph_json_str = graph_json_str
        self._policy = policy
        self._execution_stream: Optional[int] = None
        self._graph: Any = None
        self._workspace: Any = None
        self._workspace_ptr: int = 0
        self._workspace_size: int = 0
        self._build_time_ms: float = 0.0
        self._plan_name: Optional[str] = None
        self._validated_knobs: Optional[Dict[str, Any]] = None

    def _build_through_operation_graph(self, handle: Any) -> Any:
        """Create the hipdnn graph and run it up to ``build_operation_graph``.

        Shared by ``discover_engines`` and ``prepare``. Configures only the
        data-type attributes that are explicitly present in the graph JSON
        (other types are left for hipDNN inference). Engine selection happens
        afterwards: ``prepare`` hard-selects a forced engine once the operation
        graph is built, and ``discover_engines`` queries the ranked list.

        Args:
            handle: hipdnn.Handle instance.

        Returns:
            The hipdnn module (so callers can keep using its enums/types
            without re-importing).

        Raises:
            ExecutionError: If hipdnn_frontend is unavailable or any of the
                graph-build steps fail.
        """
        try:
            import hipdnn_frontend as hipdnn
        except ImportError as e:
            raise ExecutionError(
                "hipdnn_frontend not available. Install hipDNN Python bindings."
            ) from e

        self._graph = hipdnn.Graph()

        try:
            graph_dict = json.loads(self._graph_json_str)
        except (json.JSONDecodeError, TypeError):
            graph_dict = {}

        # Configure only the data types the JSON states; unknown names are
        # left for hipDNN inference.
        for key in ("io_data_type", "intermediate_data_type", "compute_data_type"):
            if key in graph_dict:
                data_type = getattr(hipdnn.DataType, str(graph_dict[key]).upper(), None)
                if data_type is not None:
                    getattr(self._graph, f"set_{key}")(data_type)

        # Normalise node compute_data_type: from_json rejects "unset", which
        # hipDNN emits when the caller leaves the field unset. Promote to the
        # graph-level compute type so the serialised form round-trips cleanly.
        if graph_dict.get("nodes"):
            graph_cdt = graph_dict.get("compute_data_type", "float")
            changed = False
            for node in graph_dict["nodes"]:
                if node.get("compute_data_type", "").lower() == "unset":
                    node["compute_data_type"] = graph_cdt
                    changed = True
            if changed:
                self._graph_json_str = json.dumps(graph_dict)

        result = self._graph.from_json(self._graph_json_str)
        if result.is_bad():
            raise ExecutionError(f"Failed to deserialize graph: {result.get_message()}")

        result = self._graph.validate()
        if result.is_bad():
            raise ExecutionError(f"Graph validation failed: {result.get_message()}")

        result = self._graph.build_operation_graph(handle)
        if result.is_bad():
            raise ExecutionError(
                f"Failed to build operation graph: {result.get_message()}"
            )

        return hipdnn

    def discover_engines(self, handle: Any) -> List[int]:
        """Build the operation graph and return ranked engine IDs.

        Runs the same setup as ``prepare`` up to ``build_operation_graph``,
        then queries ``get_ranked_engine_ids``. Does not allocate a workspace
        or set a preferred engine; callers iterate the returned IDs and create
        a fresh Executor per engine for execution.

        Args:
            handle: hipdnn.Handle instance.

        Returns:
            List of int engine IDs ranked by the backend's heuristics.

        Raises:
            ExecutionError: If any graph-build step fails.
        """
        self._build_through_operation_graph(handle)
        try:
            return [int(eid) for eid in self._graph.get_ranked_engine_ids()]
        except RuntimeError as e:
            raise UnsupportedGraphError(str(e)) from e

    def prime(self, handle: Any, engine_id: Optional[int]) -> None:
        """Build this engine's OOTB plan once, untimed, and discard it.

        The first plan build of an engine in a process also pays one-time
        costs: provider setup and, on a cold page cache, reading the plugin
        and kernel files. Whichever build comes first absorbs them, so call
        this before the timed OOTB ``prepare`` to keep the OOTB and tuned
        build times comparable. The plan is never executed, so no provider
        tuning (MIOpen find, kernel sampling) runs.

        Raises:
            ExecutionError: If graph building fails.
            UnsupportedGraphError: If the engine cannot build this graph.
        """
        hipdnn = self._build_through_operation_graph(handle)
        self._build_plan(hipdnn, engine_id, None)
        self._graph = None

    def _get_exposed_knobs(self, engine_id: int) -> Any:
        """Query knobs for ``engine_id``, mapping inapplicable engines to ``UnsupportedGraphError``."""
        try:
            return self._graph.get_knobs_for_engine(engine_id)
        except RuntimeError as e:
            raise UnsupportedGraphError(
                f"Forced engine {engine_id_hex(engine_id)} not applicable "
                f"to this graph: {e}"
            ) from e

    def validate_knobs(
        self, handle: Any, engine_id: int, knobs: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Validate ``knobs`` against ``engine_id`` without priming or building a plan."""
        if not knobs:
            return {}
        self._build_through_operation_graph(handle)
        try:
            exposed = self._get_exposed_knobs(engine_id)
            return validate_knobs_strict(exposed, knobs)
        finally:
            self._graph = None

    def _build_plan(
        self,
        hipdnn: Any,
        engine_id: Optional[int],
        knobs: Optional[Dict[str, Any]],
        *,
        strict_knobs: bool = False,
    ) -> None:
        """Create, support-check, and compile the execution plan."""
        if engine_id is not None:
            # Hard engine selection: build the plan for exactly this engine.
            # create_execution_plan_ext reports a bad result if the engine is
            # not valid/applicable, so it can never silently fall back to a
            # different engine the way the soft preferred-engine path could.
            effective_knobs = knobs or {}
            if strict_knobs and effective_knobs:
                exposed = self._get_exposed_knobs(engine_id)
                effective_knobs = validate_knobs_strict(exposed, effective_knobs)
            self._validated_knobs = dict(effective_knobs) if effective_knobs else None
            settings = [
                hipdnn.KnobSetting(knob_id, value)
                for knob_id, value in effective_knobs.items()
            ]
            result = self._graph.create_execution_plan_ext(engine_id, settings)
            if result.is_bad():
                raise UnsupportedGraphError(
                    f"Forced engine {engine_id_hex(engine_id)} not applicable "
                    f"to this graph: {result.get_message()}"
                )
        else:
            self._validated_knobs = None
            result = self._graph.create_execution_plans()
            if result.is_bad():
                # No applicable engine is a skip, as in discover_engines().
                unsupported = result.get_code() == hipdnn.ErrorCode.GRAPH_NOT_SUPPORTED
                raise (UnsupportedGraphError if unsupported else ExecutionError)(
                    f"Failed to create execution plans: {result.get_message()}"
                )

        result = self._graph.check_support()
        if result.is_bad():
            raise UnsupportedGraphError(
                f"Backend support check failed: {result.get_message()}"
            )

        result = self._graph.build_plans()
        if result.is_bad():
            raise ExecutionError(f"Failed to build plans: {result.get_message()}")

    def prepare(
        self,
        handle: Any,
        engine_id: Optional[int] = None,
        knobs: Optional[Dict[str, Any]] = None,
        *,
        strict_knobs: bool = False,
    ) -> None:
        """Build the operation graph and one execution plan.

        ``build_time_ms`` times only the plan build: create, support check
        and compile. Graph setup and workspace allocation are not timed.

        Args:
            handle: hipdnn.Handle instance.
            engine_id: Build the plan for exactly this engine. When None, the
                backend heuristic picks the engine.
            knobs: Knob settings for the ``engine_id`` plan, keyed by knob id.
                With ``strict_knobs=True``, unknown or out-of-domain knobs
                raise ``UnsupportedGraphError`` instead of being dropped.
            strict_knobs: Enforce strict knob validation before plan creation.

        Raises:
            ValueError: If ``knobs`` is given without ``engine_id``.
            ExecutionError: If graph building fails.
            UnsupportedGraphError: If no engine applies, or strict knob
                validation or support fails.
        """
        if knobs and engine_id is None:
            raise ValueError("knobs require an explicit engine_id")
        self._execution_stream = _get_handle_stream(handle)
        hipdnn = self._build_through_operation_graph(handle)

        with Timer() as build_timer:
            self._build_plan(hipdnn, engine_id, knobs, strict_knobs=strict_knobs)
        self._build_time_ms = build_timer.elapsed_ms

        self._check_selected_engine(engine_id)
        get_plan_name = getattr(self._graph, "get_plan_name", None)
        if callable(get_plan_name):
            try:
                name = get_plan_name()
                self._plan_name = str(name) if name else None
            except Exception:
                self._plan_name = None

        workspace_size = self._graph.get_workspace_size()
        self._workspace_size = int(workspace_size)
        if workspace_size > 0:
            self._workspace = hipdnn.DeviceBuffer(workspace_size)
            self._workspace_ptr = self._workspace.ptr()

    def engine_knob_ids(self, engine_id: int) -> List[str]:
        """Knob ids the engine exposes for this graph. Call after prepare()."""
        if self._graph is None:
            raise ExecutionError("Graph not prepared. Call prepare() first.")
        return [str(k.knob_id) for k in self._graph.get_knobs_for_engine(engine_id)]

    @property
    def active_engine_id(self) -> int:
        """Read the built plan's engine, never the first ranked candidate."""
        try:
            return int(self._graph.get_execution_plan_engine_id())
        except (AttributeError, RuntimeError, TypeError, ValueError) as e:
            raise ExecutionError(f"Cannot identify active hipDNN engine: {e}") from e

    def _check_selected_engine(self, requested_engine_id: Optional[int]) -> None:
        """Reject a plan backed by an engine other than the forced one.

        ``get_execution_plan_engine_id`` is the authoritative source for the
        engine that will run. A mismatch should be impossible on the
        hard-select path, so it is treated as an unsupported-graph skip
        rather than mislabeled timings.
        """
        if requested_engine_id is None:
            return
        actual = self.active_engine_id
        if actual != requested_engine_id:
            raise UnsupportedGraphError(
                f"Forced engine {engine_id_hex(requested_engine_id)} was not "
                f"selected; the backend ran engine {engine_id_hex(actual)} "
                f"(silent fallback). Skipping to avoid mislabeled results."
            )

    def _get_execution_stream(self, handle: Any) -> int:
        """Return the prepared hipDNN handle stream and reject stream drift."""
        stream = _get_handle_stream(handle)
        if self._execution_stream is None:
            self._execution_stream = stream
        elif stream != self._execution_stream:
            raise ExecutionError(
                "hipDNN handle stream changed after prepare: "
                f"prepared stream {self._execution_stream}, current stream {stream}"
            )
        return stream

    def execute_once(self, handle: Any, variant_pack: Dict[int, int]) -> None:
        """Execute the prepared graph once without collecting timings."""
        if self._graph is None:
            raise ExecutionError("Graph not prepared. Call prepare() first.")
        if self._workspace is not None:
            self._workspace.zeros()

        self._get_execution_stream(handle)
        self.enqueue(handle, variant_pack)
        try:
            device_sync("hip")
        except RuntimeError as e:
            raise ExecutionError(str(e)) from e

    def capture_dispatch(
        self, handle: Any, variant_pack: Dict[int, int]
    ) -> Dict[str, Any]:
        self._get_execution_stream(handle)
        return capture_plan_kernels(
            lambda: self.enqueue(handle, variant_pack), lambda: device_sync("hip")
        )

    def enqueue(self, handle: Any, variant_pack: Dict[int, int]) -> None:
        """Submit one graph execution: no workspace reset, no device sync."""
        result = self._graph.execute(handle, variant_pack, self._workspace_ptr)
        if result.is_bad():
            raise ExecutionError(f"Graph execution failed: {result.get_message()}")

    def _graph_capture_unavailable_reason(self) -> Optional[str]:
        """Return why the engine backing the active plan cannot opt in."""
        try:
            from hipdnn_frontend import BehaviorNote

            notes = self._graph.get_behavior_notes_for_engine(self.active_engine_id)
            if BehaviorNote.SUPPORTS_GRAPH_CAPTURE not in notes:
                return GRAPH_CAPTURE_NOT_ADVERTISED
            return None
        except (ImportError, AttributeError, RuntimeError, ExecutionError) as e:
            return f"{GRAPH_CAPTURE_QUERY_FAILED_PREFIX} ({e})"

    def benchmark(
        self,
        handle: Any,
        variant_pack: Dict[int, int],
        *,
        variant_packs: Optional[Sequence[Dict[int, int]]] = None,
        rotated_bytes: Optional[int] = None,
    ) -> Measurement:
        """Prime and time the prepared graph per the executor's policy.

        When ``variant_packs`` supplies multiple independent I/O buffer sets
        (``--cache-mode rotate``), each launch advances to the next buffer set
        with no extra dispatches between launches.
        """
        if self._graph is None:
            raise ExecutionError("Graph not prepared. Call prepare() first.")
        stream = self._get_execution_stream(handle)
        if variant_packs and len(variant_packs) > 1:
            packs = tuple(variant_packs)
            idx = 0

            def enqueue_rotating() -> None:
                nonlocal idx
                vp = packs[idx]
                idx = (idx + 1) % len(packs)
                self.enqueue(handle, vp)

            enqueue_fn = enqueue_rotating
            n_rot = len(packs)
        else:
            enqueue_fn = lambda: self.enqueue(handle, variant_pack)
            n_rot = 1
        try:
            return measure(
                enqueue_fn,
                stream=stream,
                policy=self._policy,
                timer="hip",
                rotated_buffers=n_rot,
                rotated_bytes=rotated_bytes if n_rot > 1 else None,
                hip_staging_unavailable_reason=self._graph_capture_unavailable_reason,
            )
        except StallFallbackError:
            raise
        except RuntimeError as e:
            raise ExecutionError(str(e)) from e

    @property
    def plan_name(self) -> Optional[str]:
        """Resolved plan/descriptor name reported by hipDNN, if available."""
        return self._plan_name

    @property
    def validated_knobs(self) -> Optional[Dict[str, Any]]:
        """Validated, type-coerced knobs applied during ``prepare()``."""
        return self._validated_knobs

    @property
    def build_time_ms(self) -> float:
        """Plan create, support check and compile time in milliseconds."""
        return self._build_time_ms

    @property
    def workspace_size(self) -> int:
        """Bytes hipDNN reserved for the operation graph workspace.

        Zero before :meth:`prepare` runs. Surfaced so the suite runner
        can record it as an always-on metric without re-querying the
        graph object.
        """
        return self._workspace_size


def _replay_kernel_names(kernels: Sequence[str]) -> tuple[str, ...]:
    return tuple(
        name for name in kernels if not _FLYDSL_RNG_DUMP_WRITER.fullmatch(name)
    )


def hipdnn_rng_dump_pass(
    graph,
    infos,
    inputs,
    dump_uids,
    policy,
    handle,
    engine_id,
    knobs,
    device,
    *,
    expected_kernels: Optional[Sequence[str]] = None,
):
    from .buffer_manager import BufferManager

    if expected_kernels is not None:
        expected_kernels = _replay_kernel_names(expected_kernels)
        if not expected_kernels:
            raise UnsupportedGraphError("cannot identify the timed Philox kernel")

    executor = Executor(json.dumps(graph), policy)
    executor.prepare(handle, engine_id=engine_id, knobs=knobs)

    def verify_winner(buffers):
        buffers.zero_outputs()
        pack = buffers.create_variant_pack()
        executor.execute_once(handle, pack)
        dispatch, warning = try_capture_dispatch(
            lambda: executor.capture_dispatch(handle, pack)
        )
        if warning is not None:
            raise UnsupportedGraphError(
                f"cannot identify the Philox replay kernel: {warning}"
            )
        if _replay_kernel_names(dispatch["kernels"]) != expected_kernels:
            raise UnsupportedGraphError(
                "Philox replay did not dispatch the timed kernels"
            )

    return rng_dump_pass(
        lambda: BufferManager(infos, device=device),
        inputs,
        dump_uids,
        lambda buffers: executor.execute_once(handle, buffers.create_variant_pack()),
        prepare=verify_winner if expected_kernels is not None else None,
    )

# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Run the cuDNN heuristic plan or empirically select one ranked candidate."""

import math
from dataclasses import replace
from statistics import median

from ..common.exceptions import ExecutionError, UnsupportedGraphError
from .cudnn_graph import translate
from .pytorch_dispatch import capture_plan_kernels
from .sdpa_dropout import rng_dump_pass
from .timing import MixedModeFallbackError, Timer, measure
from .tuned_cleanup import is_gpu_failure


def require_cuda_frontend():
    import torch

    if not torch.version.cuda or torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError(
            "cuDNN Frontend requires a CUDA build of PyTorch and an NVIDIA GPU"
        )
    import cudnn

    # 1.33's Python plan list and selected index are aligned. Do not report
    # rank 0 if the Frontend walked past a declined candidate.
    if cudnn.__version__ != "1.33.0":
        raise RuntimeError("install nvidia-cudnn-frontend==1.33.0")
    torch.cuda.init()
    return cudnn


class CudnnExecutor:
    def __init__(self, graph_json, policy, frontend, handle, tensor_infos=()):
        import torch

        self._torch = torch
        self._fe = frontend
        self._handle = handle
        self.device = torch.device("cuda", torch.cuda.current_device())
        self._stream = torch.cuda.Stream(device=self.device)
        frontend.set_stream(handle, self._stream.cuda_stream)
        self._ragged = any(info.is_ragged for info in tensor_infos)
        fp8_defaults = {}
        self.graph = translate(
            graph_json, frontend, handle, tensor_infos, fp8_defaults=fp8_defaults
        )
        self._fp8_scales = {}
        if fp8_defaults:
            with torch.cuda.stream(self._stream):
                self._fp8_scales = {
                    uid: torch.full(
                        (1, 1, 1, 1), value, dtype=torch.float32, device=self.device
                    )
                    for uid, value in fp8_defaults.items()
                }
        self._policy = policy
        self._scalars = {
            t["uid"]: t["value"]
            for t in graph_json["tensors"]
            if t.get("value") is not None
        }
        self._declines = (frontend.cudnnGraphNotSupportedError, NotImplementedError)
        self.build_time_ms = None
        self.workspace_size = None
        self.selection = None
        self._workspace = None
        self._pack = None

    @property
    def buffer_manager(self):
        if self._ragged:
            from .cudnn_buffer_manager import CudnnPackedBufferManager

            return CudnnPackedBufferManager
        from .pytorch_buffer_manager import PyTorchCudaBufferManager

        return PyTorchCudaBufferManager

    def _plan(self):
        self.graph.validate()
        self.graph.build_operation_graph()
        self.graph.create_execution_plans()

    def _select(self, index, workspace_bytes, source, **metadata):
        graph = self.graph
        engine_id, knobs = graph.get_engine_and_knobs_at_index(index)
        self.selection = {
            "source": source,
            "plan_name": graph.get_plan_name_at_index(index),
            "plan_index": index,
            "plan_count": graph.get_execution_plan_count(),
            "provider": "frontend" if graph.selected_engine is not None else "backend",
            "engine_id": engine_id,
            "knobs": {k.name: int(v) for k, v in knobs.items()},
            **metadata,
        }
        self.workspace_size = workspace_bytes

    def build(self):
        """Build the Frontend's own out-of-the-box choice."""
        try:
            with Timer() as timer:
                self._plan()
                self.graph.check_support()
                self.graph.build_plans(self._fe.build_plan_policy.HEURISTICS_CHOICE)
            self.build_time_ms = timer.elapsed_ms
            self._select(
                self.graph._plan_index, self.graph.get_workspace_size(), "heuristic"
            )
        except self._declines as e:
            raise UnsupportedGraphError(str(e)) from e

    def _bind(self, tensors):
        # Use the actual host address for pass-by-value tensors. The bound
        # torch tensors stay alive for all launches (including the host scalars).
        bound = {
            uid: (
                self._torch.tensor(
                    [self._scalars[uid]], dtype=t.dtype, device="cpu"
                ).reshape(t.shape)
                if uid in self._scalars
                else t
            )
            for uid, t in tensors.items()
        }
        bound.update(self._fp8_scales)
        return bound

    def _allocate_workspace(self, size):
        return (
            self._torch.empty(size, dtype=self._torch.uint8, device=self.device)
            if size
            else None
        )

    def prepare(self, tensors):
        self._pack = self._bind(tensors)
        self._workspace = self._allocate_workspace(self.workspace_size)

    def _enqueue(self, pack, workspace):
        self.graph.execute(pack, workspace, handle=self._handle)

    def _run_measure(self, enqueue, policy, **kwargs):
        with (
            self._torch.cuda.device(self.device),
            self._torch.cuda.stream(self._stream),
        ):
            try:
                return measure(
                    enqueue,
                    stream=self._stream.cuda_stream,
                    torch_stream=self._stream,
                    policy=policy,
                    timer="torch",
                    **kwargs,
                )
            except BaseException:
                # Keep inputs and workspace alive until work submitted before
                # the failure completes. The timing gate has already released.
                self._stream.synchronize()
                raise

    def benchmark(self, tensors_ring=None, rotated_bytes=None):
        packs = [self._pack] + [self._bind(t) for t in (tensors_ring or ())[1:]]
        index = 0

        def enqueue():
            nonlocal index
            self._enqueue(packs[index], self._workspace)
            index = (index + 1) % len(packs)

        self._stream.wait_stream(self._torch.cuda.current_stream(self.device))
        return self._run_measure(
            enqueue,
            self._policy,
            rotated_buffers=len(packs),
            rotated_bytes=rotated_bytes,
        )

    def execute_once(self):
        self._stream.wait_stream(self._torch.cuda.current_stream(self.device))
        with (
            self._torch.cuda.device(self.device),
            self._torch.cuda.stream(self._stream),
        ):
            try:
                self._enqueue(self._pack, self._workspace)
            finally:
                self._stream.synchronize()

    def capture_dispatch(self):
        with (
            self._torch.cuda.device(self.device),
            self._torch.cuda.stream(self._stream),
        ):
            return capture_plan_kernels(
                lambda: self._enqueue(self._pack, self._workspace),
                self._torch.cuda.synchronize,
            )

    def tune(self, load_ring, rotated_bytes=None, validate=None, *, decline_oom=True):
        """Time runnable candidates and select the lowest valid median.

        The same timing path measures every candidate. When staging falls
        back for one candidate, rerun the graph, including the search, in
        events mode rather than rank unlike spans.
        """
        graph = self.graph
        with Timer() as planning:
            self._plan()
        build_ms = planning.elapsed_ms
        modes = set()
        candidates = []
        packs = None
        input_ms = 0.0
        timed = declined = 0
        search_policy = replace(
            self._policy, warmup_iters=3, iters=5, min_time_ms=0, max_iters=5
        )
        with Timer() as search:
            for index in range(graph.get_execution_plan_count()):
                try:
                    with Timer() as build:
                        graph.build_plan_at_index(index)
                        size = graph.get_workspace_size()
                except self._declines as e:
                    if is_gpu_failure(str(e)):
                        raise
                    declined += 1
                    continue
                finally:
                    build_ms += build.elapsed_ms
                if packs is None:
                    with Timer() as inputs:
                        packs = [self._bind(tensors) for tensors in load_ring()]
                        self._stream.wait_stream(
                            self._torch.cuda.current_stream(self.device)
                        )
                    input_ms = inputs.elapsed_ms
                try:
                    workspace = self._allocate_workspace(size)
                except self._torch.cuda.OutOfMemoryError:
                    if not decline_oom:
                        raise
                    declined += 1
                    continue
                next_pack = 0

                def enqueue(workspace=workspace):
                    nonlocal next_pack
                    self._enqueue(packs[next_pack], workspace)
                    next_pack = (next_pack + 1) % len(packs)

                try:
                    m = self._run_measure(
                        enqueue,
                        search_policy,
                        rotated_buffers=len(packs),
                        rotated_bytes=rotated_bytes,
                    )
                except self._declines as e:
                    if is_gpu_failure(str(e)):
                        raise
                    declined += 1
                    continue
                finally:
                    del enqueue, workspace
                modes.add(m.mode)
                if {"events", "staged"} <= modes:
                    raise MixedModeFallbackError(
                        "cuDNN tuning candidates need different timing modes"
                    )
                latency = median(m.kernel_ms)
                if not math.isfinite(latency) or latency <= 0:
                    raise ExecutionError(
                        f"cuDNN plan {index} produced invalid search samples"
                    )
                timed += 1
                candidates.append((latency, index, size))
        if not candidates:
            raise ExecutionError("no cuDNN candidate completed the tuning search")
        self._pack = packs[0]
        rejected = 0
        with Timer() as validation_timer:
            for _, index, size in sorted(candidates):
                with Timer() as select:
                    graph.build_plan_at_index(index)
                build_ms += select.elapsed_ms
                self._workspace = self._allocate_workspace(size)
                if validate is None or validate():
                    break
                self._workspace = None
                rejected += 1
            else:
                raise ExecutionError(
                    f"all {rejected} timed cuDNN candidates failed reference validation"
                )
        self.build_time_ms = build_ms
        self._select(
            index,
            size,
            "search",
            candidates_timed=timed,
            candidates_declined=declined,
            candidates_invalid=rejected,
            search_ms=search.elapsed_ms + validation_timer.elapsed_ms - input_ms,
            search_timing_mode=m.mode,
        )

    def rng_dump_pass(self, graph, infos, inputs, dump_uids):
        engine_id, knobs = self.graph.get_engine_and_knobs_at_index(
            self.selection["plan_index"]
        )
        self._pack = self._workspace = None
        try:
            replay = CudnnExecutor(graph, self._policy, self._fe, self._handle, infos)
            replay.graph.validate()
            replay.graph.build_operation_graph()
            replay.graph.create_execution_plan(engine_id, knobs)
            replay.graph.build_plan_at_index(0)
            replay.workspace_size = replay.graph.get_workspace_size()
        except (*self._declines, ValueError) as e:
            raise UnsupportedGraphError(str(e)) from e

        def execute(buffers):
            replay.prepare(buffers.get_tensors())
            replay.execute_once()

        return rng_dump_pass(
            lambda: replay.buffer_manager(infos, device=replay.device),
            inputs,
            dump_uids,
            execute,
        )

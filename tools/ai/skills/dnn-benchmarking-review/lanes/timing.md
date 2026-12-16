# Lane: timing (`TIMING`)

This lane judges whether every timed row measures only the work a user of that runtime pays per call, under the same protocol as the rows it is ranked against. It answers: what runs inside `execution/timing.measure` for each runtime, does the row stay in `staged` mode, is the event stream the work stream, is every one-time cost outside the span, do warmup and cache policy match, and does the JSON say what was timed. DB-1's "A second timed loop" bullet stays in DB-1 (`CONTRACT`); this lane proves it (DB-25).

Runs code: proof for the static checks. GPU measurements are yes-GPU: they run on the GPU host only after the user approves the exact run (one run per approval). Mutants of timing code use fakes and run per `environment.md` (the run host for someone else's PR). The lane itself never runs code; it writes the candidates plus the exact recipe or mutant table into `r<k>/lanes/TIMING-run/` (phase A). The orchestrator runs it (phase B), and `TIMING-f1` turns the results into verdicts. Trigger: see `## Trigger`. When the trigger does not hold, the lane returns only `N/A: <reason>`.

Read first: `lanes/common.md`.

Evidence tags used below: `untested recipe` = a measurement recipe nobody has run yet. A reviewer who runs one for the first time says so in the finding.

## Trigger

The lane runs when the diff changes any of these paths (repo-relative), or any hunk matches a pattern below.

Paths:

- `src/dnn_benchmarking/execution/timing.py`, `src/dnn_benchmarking/execution/cuda_stall_gate.py`
- `src/dnn_benchmarking/execution/{executor,pytorch_executor,rocke_executor,aiter_executor,cudnn_executor,knob_sweep,oracle}.py`
- `src/dnn_benchmarking/execution/{rocke_sdpa,aiter_sdpa,cudnn_graph,pytorch_dispatch}.py`
- `src/dnn_benchmarking/execution/pytorch_ops/**` (handlers run inside the timed closure)
- `src/dnn_benchmarking/execution/suite_runner.py` (hunks in `_measure_row`, `_run_*_row`, `_with_stall_fallback`, `_rotate_count`, mode unification)
- `src/dnn_benchmarking/execution/{buffer_manager,pytorch_buffer_manager}.py` (ring)
- `src/dnn_benchmarking/cli/{hipdnn,pytorch,cudnn}_tuned_child.py`, `src/dnn_benchmarking/cli/internal_profiling.py`
- `src/dnn_benchmarking/cli/parser.py` hunks naming `warmup|iters|min-time|timing-block|cache-mode|rotate|stall`
- `src/dnn_benchmarking/common/pytorch_tuning.py`
- `src/dnn_benchmarking/execution/pytorch_worker.py`, `src/dnn_benchmarking/cli/pytorch_worker_child.py`
- `src/dnn_benchmarking/config/benchmark_config.py` hunks in `TimingPolicy` or the timing fields of `SuiteConfig`
- `src/dnn_benchmarking/reporting/{statistics,compare,reporter,suite_results}.py` hunks touching `timing`, `kernel`, `host`, mode, `launch_mode`, `_GATED`
- `src/dnn_benchmarking/metrics/gpu_smi.py` (`sample_during`)
- `docs/methodology.md`, `docs/results-schema.md` (timing sections), `docs/usage.md` hunks on `timed_work_notes`, AITER or rocKE
- `tests/unit/execution/test_timing.py`, `tests/unit/test_perf_integrity.py` (timing tests), `tests/integration/{test_pytorch_benchmark,test_rocke_benchmark,test_aiter_benchmark,test_gpu_timing_cuda}.py`
- the `aiter` gitlink or `rocm-pin.json` bumps (run the `VERIFIED_AITER_COMMIT` check; an AITER or rocKE upgrade can change what a launch does)

Code patterns (any file under `src/`):

- `measure(`, `Measurement(`, `StallFallbackError`, `stall_gate`, `device_sync`, `hip_device_synchronize`, `\.synchronize\(`, `set_sync_debug_mode`
- `HipEvent`, `torch\.cuda\.Event`, `torch\.cuda\.Stream`, `LaunchConfig\(`, `stream=`, `no_fence`, `use_graph`, `perf_counter`, `Timer\(`
- `\.item\(`, `\.tolist\(`, `\.cpu\(` inside a handler
- `repeat_interleave|torch\.zeros|zeros_like|empty_like|\.clone\(|\.contiguous\(|\.copy_\(` inside a handler
- `cache_mode|rotate|flush`
- `warmup_iters|first_call_ms|timed_work_notes|launch_mode|fallback_reason`
- a new consumer or serializer of `TimingPolicy` (`asdict(`, `TimingPolicy(**`)

Cold-sweep calibration sizes, the `rotate` VRAM clamp and `input_recipe` are shared with `INPUTS`. This lane keeps only the timing consequence: flush and ring stay outside the span, provenance, gating.

## Timed region map

All cites name a path and a symbol. A reviewer locates each at the pinned head (`git show <head>:<path>`); the structure is the claim, not any position in the file.

Common machinery, `src/dnn_benchmarking/execution/timing.py` (the only loop; `AGENTS.md`, "Time every row with `timing.measure`. Do not add a second timed loop."):

| Step | Where | In span? |
|---|---|---|
| Prime: `enqueue()` + `device_sync`, wall-timed as `first_call_ms` | `timing.py`, `measure` | no |
| `after_iteration` / `post_first_call` hooks | `timing.py`, `measure` | no |
| Torch-driven only: second prime `enqueue` under `set_sync_debug_mode("error")` (+1 unchecked rerun if it syncs), `device_sync` | `timing.py`, `_probe_host_sync` | no |
| Warmup `range(primed, warmup_iters)` through the same flush and gate | `timing.py`, `measure` | discarded |
| Cold: `_flush_cache` (read sweep, then `device_sync`) before each warmup and timed iteration | `timing.py`, `_flush_cache` | no |
| Staged: arm gate, `start.record`, `t0`, `enqueue()`, `t1`, `stop.record`, release, `stop.synchronize`, `timed_out` check | `timing.py`, staged measure (HIP and CUDA variants) | start to stop |
| Events (fallback): `start.record`, `t0`, `enqueue()`, `t1`, `stop.record`, `elapsed_ms()` | `timing.py`, `measure` | includes host gaps |
| `after_iteration()` after each sample | `timing.py`, `measure` | no |
| Block (`--timing-block N>1`): per sample `warmup_iters` untimed enqueues + `device_sync`, then N enqueues between one event pair; first sample dropped; no gate | `timing.py`, `_measure_blocks` | span / N |
| Stop rule: `len>=iters and sum(kernel)>=min_time_ms`, cap `max_iters` | `timing.py`, `measure` and `_measure_blocks` | n/a |

`kernel_ms` is the device event span. `host_ms` is `perf_counter` around `enqueue()` only (`timing.py`).

What the `enqueue` closure holds, per runtime:

| Runtime | Timed closure | Timer / stream | Outside the closure | Cite |
|---|---|---|---|---|
| hipDNN engine | `Executor.enqueue` = `graph.execute(handle, variant_pack, workspace_ptr)` only; rotating variant adds `idx` bookkeeping | `hip`; handle stream, drift guard raises "stream changed" | plan build (`Timer` only around `_build_plan`), workspace alloc + `zeros()` (`execute_once` only), output zeroing, `prime()` | `executor.py` |
| hipDNN tuned child | same `Executor.benchmark`; `BENCHMARKING_KNOB=1` puts the tuning search in the first call | `hip` | prime before prepare; child env set by parent | `hipdnn_tuned_child.py` |
| PyTorch eager | `_execute_graph(ReplayTensors)`: `use_pytorch_sdpa_backend` ctx + `compiled.execute(tensors)`; `ReplayTensors` memoizes host reads and derived setup | `hip` on ROCm torch with hipdnn_frontend, else `torch`; `torch.cuda.default_stream` | `compile_graph`, ring priming (`post_first_call`), reference outputs, `capture_dispatch` | `pytorch_executor.py`; `pytorch_ops/_common.py` |
| PyTorch tuned child | identical to eager; child sets `cudnn.benchmark=True`, then runs the normal CLI `main(tuned_child=True)` | same | exhaustive search runs in the priming call, so it lands in `first_call_ms` | `pytorch_tuned_child.py`; `oracle.py` |
| PyTorch OOTB worker | identical to PyTorch eager; the row runs in the persistent worker (`_dispatch` op `engine` -> `_run_pytorch_row`), same `timing.measure` and the parent's `TimingPolicy` (sent as `asdict(config.timing_policy)`) | same as eager | request round trip, JSON and `.npy` transfer, `--oracle-timeout` (covers the whole request, not the span); the first request also pays import and CUDA init | `cli/pytorch_worker_child.py`; `execution/pytorch_worker.py`; `suite_runner.py` |
| rocKE catalog | `variant.launcher(values, config=LaunchConfig(stream=...))` under `no_fence()` | `hip`/`torch`, `torch.cuda.default_stream` | kpack read + module load (`build_time_ms`) | `rocke_executor.py` |
| rocKE auto | `run_unified_attention_torch(..., backend="tiled"/"3d", stream=, use_graph=False if supported)` | same | compile in the first launch of `prepare` (`build_time_ms` includes it) | `rocke_executor.py` |
| rocKE (all) | `after_iteration=_release_retained` (outside span); eager 3D scratch is allocated per launch, so allocation is inside the call for 3D | | | `rocke_executor.py` |
| AITER | `launch()` under `no_grad` + `torch.cuda.stream`; `auto`/`triton`/`gluon` allocate output inside the call (triton also zero-fills O and LSE; gluon does not); the copy to the graph O is not timed | `hip`/`torch`, default stream | JIT compile (setup `prebuild`); `o.copy_(out)` in `_run_once` only | `aiter_executor.py` |
| cuDNN | `graph.execute(pack, workspace, handle)` on a dedicated `torch.cuda.Stream` (`wait_stream` on current first); `timer="torch"` always | CUDA events + CUDA gate | plan build; workspace alloc (`_allocate_workspace`) | `cudnn_executor.py`; `timing.py` |
| cuDNN tune | each candidate through `measure` with `search_policy(warmup=3, iters=5, min_time=0)`; winner = lowest median of 5; mixed staged/events across candidates raises `MixedModeFallbackError` | | candidate plan build in `Timer`s | `cudnn_executor.py` |
| Profiling child | not `measure()`: `warmup+iters` plain `executor.enqueue` with `vps[idx % n_rot]`, one drain; must keep the same submissions as the timed loop (no workspace reset) | | | `cli/internal_profiling.py` |

The worker adds no timed loop; `AGENTS.md` "one timed loop" still holds. It changes which process times PyTorch rows: hipDNN and PyTorch run in separate processes, so check same-device conditions across the two.

Around the loop: `_measure_row` wraps `benchmark()` in `GpuSmiProbe.sample_during()`, an in-process Python thread polling amdsmi every 100 ms during the timed loop (`suite_runner._measure_row`; `gpu_smi.py`, `sample_during`). `_with_stall_fallback` reruns the whole graph unstalled on `StallFallbackError` (`suite_runner._with_stall_fallback`). Graph-level mode unification in `suite_runner.py` covers only `ootb`, plus `oracle` on CUDA torch; it is skipped when `timing_block != 1`, and only rows with `status == success` take part.

A reviewer adds a "timing process" column and a "policy delivery" column to this map for each changed row: which process times the row, and how the exact `TimingPolicy` reaches it.

## Checks

### DB-25: Timed-closure census

**Applies when:** the diff touches `execution/pytorch_ops/**`, `pytorch_executor.py`, `aiter_executor.py`, `aiter_sdpa.py` (`_launch_for`, `backend_rows`, `VERIFIED_AITER_COMMIT`, a pin bump), `rocke_executor.py`, `rocke_sdpa.py`, `Executor.enqueue`/`benchmark`, `cudnn_executor._enqueue`, the `cli/internal_profiling.py` loop, any `ReplayTensors.derived`/`note`/`timed_work_note` call site, or a handler adds one of `torch.zeros|zeros_like|empty_like|\.contiguous\(|\.clone\(|\.copy_\(|repeat_interleave|\.expand\(.*\.reshape|F\.pad|torch\.cat|\.to\(` on its per-call path. Also applies to any new second timed loop (DB-1 bullet).

**Look for:** a launch closure (handler, executor, backend launcher) that does work a user of that runtime would not pay per call (copy, expand, fill, allocation, forward conv), or a runtime whose own extra work is not disclosed. No error is raised; the ratios between runtimes are just wrong. Typical shapes: a GQA handler that expands K/V with `repeat_interleave` and recomputes logsumexp every iteration, which favors the other runtime in every ratio; a dgrad handler that times a clone, a forward conv or a `torch.zeros` built for asymmetric padding; a per-batch copy in a varlen path. Also check that `Executor.enqueue` stays launch-only (`executor.py`), that `aiter_executor._timed_work_notes` (hard-coded by backend name) matches what each backend allocates or fills (triton zero-fills O and LSE, gluon does not), and that rocKE, which passes no `timed_work_notes` although its 3D path allocates and retains scratch per call (`rocke_executor.py`), is not left undisclosed. rocKE has no census test either. Second timed loop: any loop that records events or `perf_counter` around enqueues outside `timing.measure` is a finding (`AGENTS.md`).

**Prove it:** three layers.

1. Aten census (needs torch, so the run host). Prime once on `ReplayTensors`, run a second `_execute_graph` under `torch.profiler`, and assert the op counter equals the expected set. The repo pattern is the PyTorch handler unit tests and `test_conv_backward_iteration_runs_only_the_backward_conv` (tests/integration/test_pytorch_benchmark.py). Mutant: add `out = out.contiguous()` or `x.clone()` to a handler; the census must go red. Green means the census does not cover that handler. Existing-test gap: that census profiles CPU activity only and `execute_once`, not the `enqueue_fn` closure, so a Triton or HIP kernel launched outside aten does not appear.
2. GPU kernel census (GPU host, `untested recipe` for rocKE, AITER and cuDNN, which have none). Reuse `pytorch_dispatch.profile_launch`/`kernel_names` (`pytorch_executor.py`) on one primed untimed launch of each runtime. Expected: exactly the named attention or conv kernels; `aiter:triton` shows 2 fill kernels, `aiter:gluon` 0, matching the note list.
3. External oracle (GPU host, `untested recipe`): `rocprofv3 --kernel-trace` of a `-i 20 -w 3` run. Count dispatches per sample against `warmup_iters + samples + 1`-ish times kernels per launch. Surplus kernel names are timed work.

Disclosure check (local, no torch): for each backend name in the `aiter_executor` output-allocation and fill sets, its `timed_work_notes` entry must appear in the row JSON. `_timed_work_notes` is pure Python. rocKE `3d` rows need the layer-2 census to decide whether a note is owed.

**Tier:** BLOCKING when the extra work is in one runtime's closure and not noted (it flips a headline ratio). IMPORTANT when the work is real but undisclosed in `timed_work_notes`. SUGGESTION for a missing census test on a pre-existing runtime.

### DB-26: Host sync in the enqueue; the row stays staged

**Applies when:** a handler or launch closure gains `.item(`, `.tolist(`, `.cpu(`, `.numpy(`, `int(tensor)`, `float(tensor)`, `torch.nonzero`, `torch.unique`, `.synchronize(`, `device_sync`, `hip_device_synchronize` or `wait_stream_and_release`; `no_fence` is removed; or new runtime wiring calls `measure(...)` without `torch_stream` (that skips the sync probe). Also applies when the mode decision or fallback logic changes: `timing.py` mode selection, `StallFallbackError`, `MixedModeFallbackError`, `fallback_reason`, `stall_gate`, `STALL_RERUN_REASON`, `suite_runner._with_stall_fallback`, `oracle.py` child argv, `compare.py _GATED`, the reporter `mixed-timing` verdict, or a new `plan.rows(ctx)` runtime planner.

**Look for:** a blocking call inside the enqueue either deadlocks a stalled stream (the watchdog trips after 2 s and the whole graph reruns unstalled) or silently demotes the row to `events` mode, where the span includes host gaps (the events reading of a short kernel can be more than twice its staged reading). A host read of a device-resident value inside the stalled region (for example paged-attention sequence lengths) hangs the row, and a profiling child that syncs can deadlock against the stall gate. Detection is only `_probe_host_sync`: on the second priming enqueue, for torch-driven closures only, and only as good as torch's sync-debug mode, which "does not catch every sync" (`timing.py`). rocKE must run under `no_fence()`. Second hazard: rows of one graph, or the OOTB and tuned plans of one row (for example a tuned child with a different stall state), end up in different modes and are ranked against each other, or `fallback_reason` records a different reason than the true one (a CUDA `stall_gate=False` rerun must not overwrite the row's own `host sync` reason; `suite_runner.py` unifies only `ootb`, `oracle` only if `is_cuda_torch()`, skips block mode, only `status == success`). A declined arm or a watchdog trip reruns all rows unstalled.

**Prove it:**

- Staged row on ROCm (GPU host, after approval): run each sample graph for the changed runtime and assert `m.mode == "staged"` and `fallback_reason is None`.
- **Caution:** the existing assertion is too weak. tests/integration/test_pytorch_benchmark.py asserts `m.mode == "staged" or m.fallback_reason`, so a new sync passes as "events with a reason". Mutant: add `float(t.sum())` to a handler's per-call path. Expected: the weak assertion stays green, a strict `staged`-only assertion goes red, and the fake-based `test_host_sync_during_priming_selects_events_mode` (tests/unit/execution/test_pytorch_executor.py) cannot see real handlers. A finding on a changed test of this shape is a test-gap, and the fix is the strict assertion.
- Also run with `torch.cuda.set_sync_debug_mode("error")` around 3 consecutive primed iterations, not only the second, to catch data-dependent syncs the probe misses (GPU host, `untested recipe`).
- Mode mixing: (i) unit tests with fakes exist and run locally (tests/unit/execution/test_timing.py; `test_per_graph_mode_unification_reruns_with_mixed_mode_reason` in tests/unit/test_perf_integrity.py). (ii) GPU recipe: a throwaway hook forces a stall in one runtime row of `sample_conv_fwd` and `sample_matmul`. Expect every plan of the graph `events`, `fallback_reason == MIXED_MODE_RERUN_REASON` only on rows that did not fail their own probe, and the speedup still reported. (iii) Mutants run locally: drop `and r.status == "success"` or change the `modes` set composition, and expect `test_per_graph_mode_unification...` red; move `if cuda and not policy.stall_gate` outside `if reason is None`, and expect `test_cuda_unstalled_rerun_keeps_host_sync_diagnostic` (tests/unit/execution/test_timing.py) red.

**Tier:** BLOCKING for a new sync in a default-path closure (it changes the timing mode of every row of that runtime), and BLOCKING when two rows the report ranks against each other can differ in mode with no flag. IMPORTANT if the sync only applies to an opt-in feature, or for provenance-text defects.

### DB-27: Stream identity

**Applies when:** a new `measure(...)` call site appears, or a diff changes `stream=`, `torch_stream=`, `LaunchConfig(stream=`, `set_stream`, creates a `torch.cuda.Stream`, removes a `with torch.cuda.stream` context, or adds a launcher that takes an explicit stream argument.

**Look for:** events and gate on stream A while the closure launches on stream B (or a runtime ignores the current-stream context). The gate then holds nothing, the span covers about nothing or a different kernel, and no error is raised. Known wiring: hipDNN uses the handle stream with a drift guard (`executor.py`); PyTorch, rocKE and AITER use `torch.cuda.default_stream` (`pytorch_executor.py`, `rocke_executor.py`, `aiter_executor.py`) and rely on `torch.cuda.stream(...)` or an explicit `stream=`; cuDNN uses its own stream (`cudnn_executor.py`). Only hipDNN has a guard and tests for this; the hazard for the other runtimes is the same. The flush sweep runs on `stream` (HIP) or the current torch stream (torch), then `device_sync` (`_flush_cache` in `timing.py`).

**Prove it:** two steps.

1. Local: a fake that asserts the recorded stream ids for every `measure` call site. Patterns: `test_benchmark_times_on_the_handle_stream` and `test_handle_stream_change_after_prepare_raises` (tests/unit/execution/test_executor_benchmark.py), `test_rocm_benchmark_is_staged_on_the_torch_stream` (tests/unit/execution/test_pytorch_executor.py). rocKE, AITER and cuDNN have no such test.
2. GPU host, `untested recipe`: submit a sleep kernel (for example `torch.cuda._sleep(cycles)` calibrated well above the event floor `docs/methodology.md` documents) through the executor's own enqueue path (patch the launch closure to a sleep launch on the stream the runtime would use) and run `measure`. Expect median about the sleep duration, within that event floor. Mutant: launch the sleep on a second stream. Expect median about 0 or a `timer resolution` warning; green means the check cannot see a stream mismatch.

**Tier:** BLOCKING for a new call site (silent, orders-of-magnitude error). SUGGESTION to add the missing per-runtime stream tests when only pre-existing code changes.

### DB-28: One-time cost placement (priming, ring slots, build-time region)

**Applies when:** a diff changes `Executor.prepare`/`prime`, `_build_plan`, `compile_graph`, rocKE `prepare*`/`load_variant`, AITER `prepare`/`prebuild`, `post_first_call`, the default `warmup_iters`, `rotate_buffers` auto-size, any `Timer()` region, `prime` removal, `--fresh-state` or work-dir caches that affect first-use cost, or adds lazy init on a launch path (`@lru_cache`, `if self._x is None:`, module-global caches).

**Look for:** compile, kernel-cache first use, autotune, module load, or the first use of a buffer set after priming. Priming is exactly one enqueue (plus one probe enqueue for torch); everything else relies on `warmup_iters` (`TimingPolicy` default, `range(primed, warmup)` in `measure`), so a first-call cost lands in a timed sample whenever warmup is small. A first-call compile inside a stalled region never drains, so zero warmup must still prime before the first gated enqueue (`test_zero_warmup_still_primes_before_first_gated_enqueue`, tests/unit/execution/test_timing.py). Setup belongs in priming so `first_call_ms` holds it and `kernel_med` does not; every row follows one protocol: compile and load everything before the timed loop. Ring slots: PyTorch primes slots 1..N-1 through `post_first_call` (`test_pytorch_rotate_primes_ring_after_first_call_without_hiding_setup`, tests/unit/test_perf_integrity.py); hipDNN, rocKE, AITER and cuDNN do not. Build-time number (`cpu_build_time_ms`): `Timer` must wrap `_build_plan` only, not graph setup or workspace allocation. rocKE auto `build_time_ms` includes the first launch and compile; a rocKE variant's value is the first load only and later rows reuse it; cuDNN `build_ms` sums planning, per-candidate builds and selection. AITER JIT must stay in setup `prebuild` (`aiter_executor.py`). `AGENTS.md` states the `prepare`/`prime` rule.

**Prove it:**

- First-call visibility (GPU host, `untested recipe`): in an in-process script call `measure()` with `--fresh-state` state and compare `kernel_ms[0:5]` to the median (the JSON keeps only p25/median/p75, so use `Measurement`). Expect `first_call_ms` much greater than `kernel.median_ms`, and no `OUTLIER` warning from `noise_warnings` (`reporting/statistics.py`) for the timed samples.
- Ring (GPU host, `untested recipe`): `--cache-mode rotate --rotate-buffers 64 --warmup 2`; compare samples of lap 1 (the first N) with lap 2 per runtime. Expect medians within the row's IQR; red means unprimed slots.
- `rocprofv3 --hip-trace` (GPU host, `untested recipe`): no module-load, `hiprtc` or JIT activity inside timed samples. Mutant: change the `warmup_iters` default to 1; a first-lap outlier should appear for torch-based or lazy runtimes, which shows the dependence.
- Build-time region (local, fake): assert the call order `setup -> Timer start -> create/check/build -> Timer stop -> workspace alloc`, extending the `tests/unit/execution/test_executor_forced_engine.py` pattern. Mutant: move `_build_through_operation_graph` inside the `Timer`; an order test should go red.
- GPU: build time of one engine with warm against `--fresh-state` caches differs as expected, and `prime` keeps provider cold start out of OOTB build time.

**Tier:** BLOCKING if the change moves build, load or search into the loop or removes priming. IMPORTANT for new lazy init on the launch path without priming. For `build_time_ms`, SUGGESTION unless the PR changes the region (then IMPORTANT).

### DB-29: Warmup, stop-rule and default drift

**Applies when:** a diff edits `measure` or `_measure_blocks`, `TimingPolicy` (config/benchmark_config.py), or the defaults or semantics of `--warmup`, `--iters`, `--min-time-ms`, `--timing-block`, or `max_iters`.

**Look for:** a change to warmup count semantics, the stop rule, block-mode per-sample warmup or first-sample discard, or policy defaults. These shift every historical result (clock-ramp samples, bimodality) with no schema signal: running warmup through the timed path changes default timing on every architecture, run-to-run CV, and which mode a bimodal row (for example `conv_dgrad`) lands in (`docs/methodology.md`). Block timing reports the upper median. Warmup runs through the timed path in `measure`; block mode is `_measure_blocks`; cold plus block is refused in `benchmark_config.py`; compare `Measurement.warmup_iters` against `requested_warmup_iters`.

**Prove it:**

- Local mutants (fakes): `range(primed, warmup)` to `range(warmup)`; flip `or` to `and` in the stop rule; drop `discard_first`. Expect the enqueue-count and ordering tests red: `test_warmups_run_the_timed_path_and_are_discarded`, `test_zero_warmup...`, `test_max_iters_caps...`, and the block tests (all in tests/unit/execution/test_timing.py).
- GPU (GPU host, after approval): before and after runs on every `graphs/*.json`, both runtimes, 2 repeats on one GPU. For a PR that claims no behavior change, `dnn-benchmark compare` (default threshold) must report every pair within noise. For warmup semantics, run the CV experiment (back-to-back warmup against timed-path warmup).

**Tier:** IMPORTANT. BLOCKING if the PR claims no behavior change and `dnn-benchmark compare` reports a regression beyond noise that repeats across runs.

### DB-30: Cache-mode correctness and comparability

**Applies when:** a diff touches the `timing.py` flush code, `_FLUSH_BYTES_BY_ARCH`, `buffer_manager` ring code, `--cache-mode`, `--rotate-buffers`, `release_flush_buffers`, `_rotate_count` (`suite_runner.py`), or `compare._GATED`.

**Look for:** a flush inside the span, a flush not drained, a flushed priming call, a zero-fill labeled as a read sweep, a ring too small to evict, a flush buffer still held when the tuned child starts, or two result files with different `rotate_buffers` or flush size compared as equal. Facts: `_flush_cache` in `timing.py`; per-arch flush sizes and the fallback in `_FLUSH_BYTES_BY_ARCH` (`timing.py`); provenance `flush_method`/`flush_bytes`/`rotated_buffers`; `compare` gates `cache_mode` only (`compare.py`, `_GATED = (cache_mode, timing_block, input_recipe)`), not `rotate_buffers` or `flush_bytes`.

**Prove it:**

- Ordering tests exist (local): `test_cold_flushes_before_every_events_mode_iteration` (tests/unit/execution/test_timing.py) and `test_warmups_run_the_timed_path...` pin the order `flush, device_sync, arm`; `test_released_flush_buffer_is_freed_and_reallocated`; `test_cold_flush_truthfully_labels_zero_fill_fallback` (tests/unit/test_perf_integrity.py); the `detect_arch` fallback test. Mutant: move `_flush_cache` after `staged.measure`, or remove the trailing `device_sync` inside it; both should turn tests red.
- Physical proof for a new or edited size (GPU host, `untested recipe`): on the target arch time a known L2-resident kernel warm, cold and rotate. Cold must exceed warm by the expected factor, and `rocprofv3 --pmc TCC_HIT/TCC_MISS` (L2 hit rate) must drop for `cold` and `rotate`.
- Gate gap: compare a `rotate N=3` result file against `N=40`. Expect exit 2 if `rotate_buffers` were gated; today it is not.

**Tier:** IMPORTANT. BLOCKING if a flush lands inside the span or priming is flushed.

### DB-31: Cross-runtime measurement parity

**Applies when:** a diff adds a runtime planner or row type, makes `measure(...)` kwargs differ between runtimes, changes `launch_mode`, `_measure_row`, `sample_during`, runtime ordering (`RuntimeName`, reference row first, in `suite_runner.py`), `compare._GATED` or the mode gate (`compare._timing_meta`), or reporter ranking.

**Look for:** hipDNN, PyTorch, rocKE, AITER and cuDNN rows measured differently, so a ratio reflects the measurement. Sources: `events` and `block` spans include Python dispatch (PyTorch, rocKE and AITER closures are heavier than `graph.execute`), so a short kernel in block mode is host-bound and reads a multiple of its device time; `launch_mode` (`raw` against `graph_replay` when rocKE lacks `use_graph`; rocKE runs `use_graph=False` so auto matches the other runtimes); `timer` (hip against torch); a dedicated stream (cuDNN) against the default stream; the telemetry thread contending in-process (`suite_runner._measure_row`); row order and thermal clock drift between runtimes of a sweep; different `timed_work_notes`; compare must gate mode and `launch_mode`, and reporter vs-best must refuse across modes.

**Prove it:** all on the GPU host after approval, `untested recipe` unless stated.

1. Identical-config control on gfx950: hipDNN engine `Gfx950AttentionDense` against the rocKE `bm256_bn64` variant on at least 3 attention graphs. Expect `dnn-benchmark compare` to report every pair within noise. The spread this control shows is the noise floor for judging the change.
2. Telemetry A/B: `--metrics off` against default in `events` mode (and `--timing-block 50`) on `sample_conv_fwd`, 3 interleaved runs. Expect medians equal within IQR; a gap means the sampler thread perturbs the span.
3. Stage order: repeat the runtime list in reverse order. Expect identical medians within IQR.
4. `rocprofv3` kernel-trace durations against the row median: within the event floor.

**Tier:** IMPORTANT. BLOCKING when a new runtime row is added whose `mode` or `launch_mode` can differ from the hipDNN row without a gate or legend.

Related: DB-5, DB-21.

**Look also for:** a process-boundary change, where rows are timed in different processes. Check per-process flush and ring sizing against free VRAM that includes the other process. Check for an idle second process that holds the GPU during timing. Use the DB-58 boundary inventory (`lanes/process.md`).

### DB-32: Tuned and oracle child timing parity

**Applies when:** a diff touches `oracle.py`, `cli/{hipdnn,pytorch,cudnn}_tuned_child.py`, `cudnn_executor.tune`, `common/pytorch_tuning.py`, `apply_pytorch_environment`, or anything that changes child argv, child env or `TimingPolicy` forwarding.

**Look for:** the tuned plan timed under a different mode, flush state or env than the OOTB plan; the tuning search leaking into samples; a cuDNN winner chosen from the small-sample median `cudnn_executor.tune` takes, or a faster plan chosen that is out of tolerance against the reference (for example FP32 matmul plans), so selection must be validated against the reference. Facts: `release_flush_buffers()` in `oracle.py` (several sites); `--no-stall-gate` forwarding, so a tuned PyTorch child does not use another stall state; child failure files re-raise `StallFallbackError` and `MixedModeFallbackError` (`oracle.py`); hipDNN tuned child prime then prepare with `BENCHMARKING_KNOB=1` then benchmark (`hipdnn_tuned_child.py`); `cudnn_executor.tune` uses `search_policy` and a median over few samples, and `search_timing_mode=m.mode` reads the last candidate's `m`, safe only because mixed modes raise earlier in the same function. One child per row: a batched tuned child deadlocks MIOpen searches; `--oracle-timeout` (default in the CLI parser) bounds each child. `PYTORCH_TUNABLEOP_*` is preserved in the tuned child and off for OOTB. Also `AGENTS.md` "run every tuned run in a child process".

**Prove it:**

- GPU (GPU host, after approval, `untested recipe` for the extra comparisons): `--oracle` on `sample_conv_fwd` and `sample_matmul`. Expect OOTB and tuned `timing.mode` equal and `verdict != mixed-timing`. OOTB medians with and without `--oracle` equal within noise over 3 interleaved runs. Tuned `first_call_ms` much greater than the tuned median (the search is captured in priming) and tuned sample CV comparable to OOTB.
- cuDNN selection stability (an NVIDIA host): repeat `tune` 10 times on one graph and count distinct winners.
- Mutant (local): drop the `--no-stall-gate` forwarding or `release_flush_buffers()`. Expect the oracle tests (`tests/unit/execution/test_oracle.py`) red.

**Tier:** IMPORTANT. BLOCKING if OOTB and tuned of one row can differ in mode silently.

**Look also for:** policy delivery to a child. The exact `TimingPolicy` must arrive, with every field the parent set. A test must read the policy back inside the child; a test that only checks the argv is not enough. Use the DB-58 boundary inventory (`lanes/process.md`).

### DB-33: Timing provenance fidelity

**Applies when:** a closure changes (see DB-25) and the diff does not update the matching `timed_work_notes`, `launch_mode`, `warmup_iters` or `flush_*`; or a diff edits the `timing` object keys, the `docs/methodology.md` timed-region prose, or the `docs/usage.md` AITER and rocKE notes.

**Look for:** the JSON says one thing and the loop did another, or a doc claim about the timed region goes stale. Facts: `Measurement`/`TimingInfo` (`timing.py`; `reporting/statistics.py`); `aiter_executor._timed_work_notes` hard-coded by backend name; `ReplayTensors.timed_work_note` (`pytorch_ops/_common.py`); `pytorch_executor.benchmark` copies the notes; rocKE has none; `docs/results-schema.md`; the AITER pin gate `VERIFIED_AITER_COMMIT` (`aiter_sdpa.py`, tests/unit/execution/test_aiter_sdpa.py).

**Prove it:** local. For each `timed_work_notes` entry, a unit test that builds the executor with a fake backend and asserts the note matches the DB-25 layer-2 census; a diff of doc claims against code. Mutant: add a backend name to the output-allocation set without a note. Expect red only if such a test exists; `_timed_work_notes` has no direct unit test in tests/unit/execution/test_aiter_executor.py.

**Tier:** IMPORTANT.

### DB-34: Timing statistics, units and keys

**Applies when:** a diff touches `reporting/statistics.py`, `TimingInfo`, `Measurement` fields, the `suite_results.py` key tuples, `docs/results-schema.md`, `compare.py` statistics, or adds `mean(`, `np.mean`, `min(` over `kernel_ms` for a headline.

**Look for:** a wrong statistic or unit. Block mode divides the device span by N, must divide host time too, and counts `kernel * block` toward `min_time_ms` (`timing.py`). The headline is the upper median, `np.sort(arr)[arr.size // 2]` (`statistics.py`). Units are ms, quantized to the event timer's resolution. TFLOP/s and GB/s divide by the median. The schema keeps only `p25_ms`, `median_ms`, `p75_ms`. `noise_warnings` (the `NOISY_IQR` and `OUTLIER_RATIO` thresholds and the timer-resolution check) and `host_bound_warnings` (`HOST_BOUND`) live in `statistics.py`; a change to those thresholds is a change to the tool's noise definition and needs the matching `docs/methodology.md` update. A zero-sample input must emit the timer-resolution warning (`test_zero_sample_emits_timer_resolution_warning`, tests/unit/test_perf_integrity.py) and a non-finite IQR must not crash. Every result key must always be present (`AGENTS.md`; `docs/results-schema.md`).

**Prove it:** local (numpy). Known samples through `BenchmarkStats.from_timings` (even n gives the upper median); `Measurement([...], block=N)` with `FakeClock` (pattern in tests/unit/execution/test_timing.py); a diff of schema keys against the doc. Mutants: `sorted(t)[(n-1)//2]` or `np.median` should turn the statistics tests red (tests/unit/reporting/test_statistics.py); `kernel` not divided by block should turn the block test red.

**Tier:** IMPORTANT. BLOCKING if the headline statistic or unit changes without a schema-version bump.

## Not checks

These hazards were examined and not kept. Do not re-raise them without new evidence.

- Output and workspace zeroing excluded from the timed loop: `execute_once` zeroes the workspace and `enqueue` does not (`executor.py`; tests/unit/execution/test_executor_benchmark.py). It is documented and intentional ("A validation run must not read workspace left over"). No engine in this repo needs per-launch zeroing. Revisit if an engine does.
- Event clock against wall clock: one design (`staged` events plus `perf_counter` host), consistent across runtimes. Covered by DB-26 and DB-31.
- Outlier and statistic choice: samples are never trimmed (`docs/methodology.md`). Covered by DB-34.

## Method

For each changed timed closure, the reviewer names, before judging:

1. the runtime (hipDNN engine, hipDNN tuned, PyTorch, PyTorch tuned, rocKE catalog or auto, AITER backend, cuDNN, profiling child);
2. the mode its row will report on the target arch (`staged`, `events`, `block`) and why;
3. the staged or events consequence: what the span would include if the row fell back to `events`, and which other rows it is ranked against.

Start from `## Timed region map`: re-check each cited line at the pinned head, then place the diff on the map. Static findings need the cite plus a recipe. Do not request GPU runs for them. A GPU run needs an approval request (exact command, node class, expected duration) in the lane report's Approval requests section; phase B runs it only after the user approves.

Report one line per check in `Checked, no finding`: `DB-25: no finding <evidence>` through `DB-34`, or `DB-n: N/A <reason>`.

## Follow-up `TIMING-f1`

After an approved GPU run, turn the measurements into verdicts with the repo's own noise definitions: `dnn-benchmark compare` (within noise or regression), the row's IQR, and the `noise_warnings` and `host_bound_warnings` flags (`reporting/statistics.py`). A result that fails its expectation is a finding; one that meets it is evidence for the `DB-n: no finding` line.

- Identical-config control (DB-31 step 1): every pair within noise. Otherwise the measurement setup, not the change, is suspect first.
- No-behavior-change claim (DB-29): every pair within noise. A repeated regression beyond noise on a PR that claims no change is BLOCKING.
- First sample (DB-28): no `OUTLIER` warning on the timed samples.
- Staged rows (DB-26): every default-path row `staged` with `fallback_reason is None` on ROCm.
- Telemetry A/B and runtime-order reversal (DB-31): medians equal within IQR.
- Ring laps (DB-28): lap 1 and lap 2 medians within the row's IQR.

Mark each recipe that had never been run before as `untested recipe` in the verdict, with the observed numbers, so a later review can read them. Do not turn one run's numbers into a threshold: thresholds come from `docs/methodology.md`, `reporting/statistics.py` and `dnn-benchmark compare`.

# Measurement methodology

This page defines what each number means and how the tool measures it.
CLI options: `dnn-benchmark --help`. Code: `src/dnn_benchmarking/execution/timing.py`
(`measure`), `reporting/statistics.py`, `execution/suite_runner.py`.

## Summary

- The headline number is `kernel_med`: the median device time of one launch
  of the graph. It is in the table and in `ootb.kernel.median_ms`.
- One loop (`timing.measure`) times hipDNN engines, cuDNN, PyTorch, rocKE, AITER and
  the synthetic runtime. All share the warmup, stop rule, cache mode and statistics.
- rocKE rows launch with `rocke.runtime.no_fence`. A fenced rocKE launch
  syncs the host after each call. AITER rows launch on the torch default stream.
- Each plan records its method in `timing`: mode, timer, cache mode, warmup
  count, first-call cost, cap and fallback reason.
- TFLOP/s and GB/s use the median. The tool reports the spread (IQR, CV) and
  flags noise. It never removes samples.

## What `kernel_med` measures

The default mode is `staged`, when available. Each timed iteration:

1. Arms a stall gate. The stream stops at the gate.
2. Records the start event.
3. Reads the host clock, calls `enqueue()` (one launch), reads the clock again.
4. Records the stop event.
5. Releases the gate. The device runs start event, graph and stop event back to back.
6. Waits for the stop event.

The span is device time of one launch. The host enqueues all work before the
gate opens, so no host launch gap falls inside a multi-kernel graph.

Requirements for `staged`:

- **ROCm:** the HIP timer, the `HipStallGate` binding with watchdog state (`timed_out`),
  and device support for `hipStreamWaitValue32`.
- **NVIDIA:** PyTorch CUDA events and a one-thread CUDA gate kernel before the start
  event. The gate polls mapped host memory and exits on release or after 250 ms of device
  time. It needs compute capability 7.0 or later, host memory mapping and `cuda-bindings`.
- **Synthetic runtime:** native HIP or CUDA events and a polling GPU gate with the same
  250 ms limit. No framework bindings.
- **hipDNN:** the engine must also advertise `SUPPORTS_GRAPH_CAPTURE`. The note tells
  whether the engine can queue work on a stalled stream. The tool captures no graph.

Otherwise the tool uses `events` mode and records the reason in `timing.fallback_reason`:

| Reason | Cause |
|---|---|
| `staged timing requires the hip timer` | No usable HIP timer and no NVIDIA CUDA stream. |
| `CUDA stall gate unavailable: ...` | CUDA bindings, capability, module loading or signal allocation are unavailable. |
| `hipdnn_frontend is missing staging bindings: ...` | Old `hipdnn_frontend` (for example, without `HipStallGate.timed_out`). |
| `device does not support hipStreamWaitValue32` | Device or driver has no stream wait-value support. |
| `engine does not advertise SUPPORTS_GRAPH_CAPTURE; ...` | The hipDNN engine does not report the note. |
| `could not query SUPPORTS_GRAPH_CAPTURE; ...` | The hipDNN binding cannot read the engine's notes. |
| `host sync in enqueue: ...` | The PyTorch graph reads a device value on the host. A stalled stream would never complete. |
| `stall gate failed in this graph; every row remeasured unstalled` | Watchdog rule (below). |
| `another row in this graph fell back to events; every row remeasured in events mode` | Mixed-row rule (below). |

**Fallback rules:**

- **Watchdog.** If the gate cannot arm or be created, or the watchdog releases
  it before the enqueue finishes, the sample includes host gaps and is invalid.
  The tool discards every row of the graph and remeasures the whole graph in
  `events` mode. A warning on stderr gives the cause.
- **Mixed rows.** A per-row fallback (for example `host sync in enqueue: ...` on a
  PyTorch or rocKE row) would leave `staged` and `events` rows in one graph. The
  tool then discards the partial graph and remeasures every row in `events` mode.
  Rows that did not fail their own probe record the second reason in the table above.

**Modes can still differ across rows:**

- A hipDNN engine without a readable `SUPPORTS_GRAPH_CAPTURE` note uses `events` and does
  not force a rerun of the other rows. The tool warns about host launch gaps and does not
  rank these rows against staged rows. `compare --by best` also excludes such graphs for
  the kernel metric. Use `compare --by engine`.
- On ROCm, the tuned child of `--oracle` can use another mode than the OOTB plan. The
  oracle label is then `mixed-timing` (see [Oracle](usage.md#oracle)). On CUDA, the whole
  graph reruns in `events` mode, including the tuned search.
- `--timing-block N` (N > 1) times every row of the run in `block` mode.

Read `timing.mode` and `timing.launch_mode` of each row before you compare rows.

In `events` mode each iteration records the start event, calls `enqueue()`,
records the stop event and waits. The start event is recorded before the enqueue
finishes. The span therefore includes host submit time and any host launch gap
inside the graph. The modes agree only when device time is much longer than host
submit time. For short kernels, or graphs with many short kernels, `events` reads higher.

## Submit time

`host` (table column `submit`) is the host time of the `enqueue()` call only.
In `staged` mode the device is held at the gate during the call, so the value is
the pure host submit cost. A `submit` value below `kernel_med` is normal.

## Priming and `first_call_ms`

Before warmup, `measure()` always primes the engine:

1. Runs the first `enqueue()` and a full device sync. Records the wall time as
   `first_call_ms`. This includes one-time costs: kernel compile, MIOpen find and
   lazy allocation. The console shows it as `setup` and `first call`.
2. For the PyTorch runtime, runs one more `enqueue()` with
   `torch.cuda.set_sync_debug_mode("error")`, then a device sync. If this call
   syncs with the host, the loop uses `events` mode.

Priming launches are not timed and are never flushed.

## PyTorch SDPA setup

The PyTorch runtime builds SDPA setup from the inputs of the first `enqueue()`.
`first_call_ms` includes this setup. `kernel_med` does not.

- **K/V head counts.** GQA and MQA with equal K and V head counts call
  `F.scaled_dot_product_attention(..., enable_gqa=True)` on K and V at their real
  head count. This applies with the default backend and with `flash`. It needs
  PyTorch 2.5 or later. Otherwise the tool expands K and V to the query head count
  once, before the timed loop. This applies when K and V head counts differ, and
  with `math`, `efficient`, `cudnn` or `overrideable`. Those strict backends can
  reject `enable_gqa`.
- **Masks and paged layout.** Diagonal band masks, including forward-looking and
  bottom-right bounds, are built once when a graph needs one.
  The dense per-sequence K and V of paged graphs are also built once. A timed paged
  iteration does one SDPA call per sequence. A packed Q (one batch row for all
  sequences) gets one `torch.cat` along the query axis. A Q with one batch row per
  sequence gets a scatter of each sequence's rows into a zeroed per-batch output.
  RFC 0014 limitation 9 covers ragged Q/O over a non-ragged paged K/V cache.
- **Variable length.** A variable-length forward graph (`seq_len`, `cu_seq_len` or
  ragged tensors, without a page table) does one SDPA call per batch. The call reads
  the first `lq` query and first `lkv` key positions of the batch. Every mask,
  including bottom-right causal alignment, uses these live lengths.
- **Dead rows.** A row with no visible key keeps `O = 0`. Its `stats` is `-inf`, or
  the sink logit when the graph has sink tokens. Dead rows are the leading rows of a
  bottom-right mask when `lq > lkv`. They are the trailing rows of a top-left window
  when `lq >= lkv + w` (`w` = window size). A row past `lq` keeps `stats = -inf`,
  also with sink tokens.
- **Read once.** The tool reads the lengths once, before the timed loop. The timed
  region does the slices, the SDPA calls and the copy into the output.
- **`stats` (log-sum-exp).** `stats` comes from the fused kernel, as in a PyTorch
  training step. Q, K and V enter the call with `requires_grad`. The tool reads the
  log-sum-exp that the kernel saves for backward.
  - The math backend saves none. The tool then computes `stats` with a separate
    score matmul, which is timed. Its fp32 operands are built once.
  - If the kernel saves none under another selection, the tool does the same and the
    row gets a warning. The timed region then includes that matmul.
- **Attention sinks.** Sinks have no PyTorch SDPA input. These graphs run separate
  fp32 ops: score matmul, softmax with the sinks, output matmul. The fp32 copies of
  Q, K and V, the K/V expansion, the mask and the sink logits are built once. The
  softmax denominator is also the `stats` output.
- **CPU reference.** It computes dense `stats` from the FP32 scores. It does not use the
  fused kernel's saved log-sum-exp.
- **Unsupported GQA rows.** With the default backend, a GQA call that neither Flash
  nor memory-efficient accepts would use math. That backend copies K and V to the
  query head count inside the call. The tool skips these rows and does not time them.
  On ROCm, Flash rejects any `attn_mask`, and memory-efficient rejects GQA. Skipped
  rows are GQA graphs that need a mask tensor:
  - a sliding window (any `left_bound` or positive `right_bound`);
  - bottom-right causal with query length above 1 that differs from KV length;
  - an explicit `attn_mask` input;
  - causal (top-left) with query and KV lengths that differ.

  Bounds that equal a native form need no mask and are timed: bottom-right causal with
  one query (decode), or with equal query and KV lengths. On MI210 (gfx90a), fp32 GQA
  graphs are skipped too. Other architectures can differ, because the result depends
  on the torch build.
  Paged and variable-length graphs run one SDPA call per sequence. When such a GQA
  call would use math, the tool tries K and V expanded to the query head count, built
  once before the timed loop. If a fused kernel accepts the expanded call, the row is
  timed with it. The row is skipped only when the expanded call also needs math. On
  MI308X (gfx942), memory-efficient accepts the expanded top-left causal call with
  unequal query and KV lengths.
- **Dynamic inputs.** Setup assumes inputs do not change between iterations. When a
  graph node computes an SDPA input, the tool skips the PyTorch row instead of timing
  the setup.
- **Workarounds.** The timing includes these, and the row gets a reference warning:
  - Paged KV: one SDPA call per sequence, then `torch.cat` or scatter into a zeroed output.
  - Variable-length lengths: one SDPA call per batch.
  - Sliding window, or bottom-right causal with query length above 1 that differs from
    KV length: the kernel reads an additive mask tensor.
  - Attention sinks: separate fp32 ops.
  - Explicit dropout mask (`dropout_mask`, `dropout_scale`): separate fp32 ops. PyTorch
    SDPA takes no dropout mask. Setup is built once.
  - Different K and V head counts: the kernel reads K and V expanded to the query head count.
  - ALiBi (`alibi_mask`, top-left causal, or top-left sliding window): the tool builds
    the bias `(j - i) * slope(h)` once in setup. `i` is the query position, `j` the key
    position and `h` the query head. The timed kernel reads it as one additive mask
    tensor in the graph data type, so fp16 and bf16 round the bias. hipDNN computes the
    same bias inside its kernel, so the cost falls in a different place. Slopes follow
    the cuDNN schedule and use the query head count. The timed row keeps the kernel's
    `stats`. The reference recomputes `stats` from the float32 bias.
  - Explicit `attn_mask` bias with a causal mask, sliding window or bottom-right
    alignment: the tool adds the bias first and applies the band second. The kernel
    reads the sum as one additive mask tensor.

## FP8 SDPA forward

- The PyTorch reference and timed row convert Q, K and V to FP32 and apply each supplied
  descale first. Descales are scalar or per batch and KV head; paged K and V need scalar
  ones. Paged and variable-length paths read only live rows.
- Weights are `exp(logit - row maximum)`. With `scale_s` or `descale_s`, they are
  quantized in the query's FP8 format. The product with V is divided by the sum of the
  unquantized weights. The sink joins the maximum and the sum, not the product. An
  omitted scale or descale is 1.
- `amax_s` is the largest key weight before `scale_s`. `amax_o` is the FP32 output before
  `scale_o` and the output cast. Neither scale changes `stats`.
- PyTorch declines active dropout with weight or output scaling or with amax outputs.
  cuDNN declines active dropout on the full FP8 path.
- The input generator uses different non-unit powers of two for the Q, K and V descales,
  cycling through four values per head. A generated weight scale pair is `scale_s = 128`,
  `descale_s = 1/128`. Embedded scalar values take precedence.
- Tolerances (rtol, atol): E4M3 (0.125, 2^-9), E5M2 (0.25, 2^-16); FNUZ formats use half
  the atol. FP32 `amax_s` and `amax_o` use (1e-5, 1e-6). BF16 and FP16 outputs use their
  dtype tolerance.
- cuDNN Frontend 1.33 uses `sdpa_fp8` for full FP8 graphs, which need scalar descales.
  The tool supplies a reciprocal probability scale pair when both ports are absent. cuDNN
  can use a running maximum across key tiles, so with several tiles its weights can round
  to different FP8 values than the PyTorch path.
- The cuDNN runtime stores ragged tensors at the graph's element offsets, and validation
  copies only valid rows.
- The half-precision cuDNN `sdpa` builder reads FP8 K and V but has no descale ports, so
  KV descales add pointwise conversions to the timed graph.
- `SdpaBackwardAttributes` has no FP8 backward scale ports. cuDNN and PyTorch decline FP8
  backward graphs.

## PyTorch SDPA backward

A timed SDPA backward iteration calls the fused backward kernel of a PyTorch
training step: `aten::_scaled_dot_product_flash_attention_backward` or
`aten::_scaled_dot_product_efficient_attention_backward`. On ROCm these run AOTriton
or CK. The call reads the graph's O and `stats` inputs, as the hipDNN kernel does.
Autograd cannot do this, because it keeps its own saved output and log-sum-exp.

**Setup (once, before the timed loop):**

1. Run the forward once with the current `--pytorch-sdpa-backend` selection. Use
   `requires_grad` inputs and the graph's mask, bounds and scale. GQA and MQA use
   `enable_gqa` on real-size K and V. If this forward does not run Flash, expand K and
   V to the query head count and run the forward again.
2. Read from the autograd node which fused kernel ran, and its saved scalars.
3. Copy `stats` into the log-sum-exp layout of that kernel.
4. Copy O into the memory layout of the forward output. For O in `[B, H, S, D]` memory
   order, the memory-efficient backward (AOTriton) of PyTorch 2.9.1 and of the 2.14
   nightly on gfx90a gives wrong dK and dV (ALMIOPEN-3256). A training step also passes
   the forward output in this layout.

Setup reads Q, K, V, O, dO, `stats` and the mask once. If an earlier node of the graph
computes one of these inputs, the row does not run. Its setup could not stay outside
the timed region.

**Timed iteration.** One backward kernel call. With `enable_gqa`, Flash backward writes
dK and dV at the K/V head count. With expanded K and V, the iteration also sums dK and dV
over each head group.

For Flash, PyTorch pads the Q, K and V head dims to multiples of 8. Setup reuses the padded
tensors of the forward probe and pads O and dO once per input set before timing. The
gradients are sliced back as views, with no added kernel launch.

- Default selection: the backward kernel is the one the forward dispatches to. If
  default dispatch picks neither Flash nor memory-efficient (math, or cuDNN on CUDA),
  the row runs a manual fp32 backward formula and gets a warning.
- `--pytorch-sdpa-backend flash` and `efficient` select that kernel. Flash takes no mask
  tensor. It fails sliding-window and `attn_mask` graphs, bottom-right causal graphs with
  `Sq > 1` and `Sq != Skv`, and top-left causal graphs with `Sq != Skv`.
  `--pytorch-rocm-fa-library` applies to the timed backward call too. The tool binds no
  backward for `math`, `cudnn` or `overrideable`, so the row is an error.
- The validation reference uses the manual fp32 formula on both CPU and GPU. For one
  query row, it accumulates dK and dV in place, without a temporary outer product.
- PyTorch 2.13 and 2.14 run `bmm` with inner dimension 1 in a Triton kernel with 32-bit
  offsets, which large outputs overflow
  ([PyTorch issue 202202](https://github.com/pytorch/pytorch/issues/202202)). The tool
  disables this override at PyTorch load. CUDA `bmm` then uses cuBLAS.
- Backward attention sinks use the manual formula. The probabilities use the saved
  log-sum-exp, which includes the sink. The optional sink gradient is
  `-P_sink * sum(dO * O)`, summed over batches and query rows per query head. A
  non-default PyTorch backend cannot time this graph.
- The timed backward gets the same mask as the forward of setup step 1. A sliding
  window, a bottom-right band with `Sq != Skv` and a bias reach the kernel as one
  additive mask tensor. ALiBi graphs use the manual fp32 formula. The backward has no
  static warning for the additive mask. Only the run-time fallback to the manual formula
  is warned.
- A variable-length backward graph (`seq_len` or ragged tensors, without a page table)
  uses the manual fp32 formula, one batch at a time. It reads the first `lq` query rows
  and the first `lkv` keys of each batch. The fused kernels take no lengths. With `flash`
  or `efficient` selected, the row is an error. The reference does not support
  variable-length backward with a bottom-right causal band or a sliding window.

**dBias.** A graph with a bias gradient (`dbias_tensor_uid`) needs an `attn_mask` bias.
dBias is the unscaled `dS = P * (dP - D)`, summed over each dimension the bias
broadcasts. It has the bias dims and data type. This is the definition of hipDNN's CPU
reference (`CpuFpReferenceSdpa::backward`, rocm-libraries `4630e167ce1`, #14358), which
the pinned `28f91cf` includes.

- The timed row calls the memory-efficient backward with its bias gradient enabled, then
  sums the score-shaped gradient to the bias dims. A training step with a bias that
  requires a gradient does the same. Flash takes no bias and cannot compute dBias.
- ALiBi graphs and math fallbacks use the manual fp32 formula, which also gives dBias.
- The reference accumulates dBias in fp32 and rounds once to the bias data type, as
  hipDNN's CPU reference does. The timed kernel rounds each score-shaped element first.
  The two differ slightly. The SDPA backward tolerances apply to dBias unchanged.

## PyTorch convolution backward

A timed dgrad (`ConvolutionBwdAttributes`) or wgrad (`ConvolutionWrwAttributes`)
iteration calls `aten::convolution_backward` once. The operand that the call does not
differentiate is needed only for shape and memory layout. The tool passes an
uninitialized tensor, dense in the graph layout of the output. The call therefore does
not copy that operand.

`convolution_backward` has no asymmetric padding (`pre_padding` differs from
`post_padding`). For these graphs:

- dgrad computes the gradient of the padded input. The output is a view of the unpadded
  part. The view adds no kernel.
- wgrad pads x with `F.pad` inside the timed region, as the forward conv does.

## Warmup

`--warmup N` (default 10) is a launch count, not a time budget. Priming launches count
toward N. The remaining `N - 1` launches (`N - 2` for the PyTorch runtime) run through
the timed-iteration path. They use the same mode (`staged` or `events`), the same
per-iteration sync and, in `cold` mode, the same flush. The tool discards their samples.

This brings GPU clocks and caches to the timed-loop state before the first sample.
Back-to-back warmup does not: the timed loop syncs after each launch, so clocks can
change when the loop starts. On MI210 (`sample_conv_fwd`, 100 iterations), back-to-back
warmup gave a kernel CV of 9.7 %. Warmup through the timed path gave 0.95 %. The median
did not change.

- `timing.warmup_iters` is the number of untimed launches that ran inside `measure()`.
  Outside block mode it is `max(priming launches, --warmup)`. Priming is 1 launch for
  hipDNN, and 2 for torch-driven runtimes (PyTorch, rocKE and AITER: first call plus
  host-sync probe). It is 3 when the probe finds a host sync and runs the launch again.
- `timing.requested_warmup_iters` records the requested `--warmup`.
- In block mode, `warmup_iters` is the priming launches plus `--warmup` for every sample.
  The discarded first sample is included.

## Event-span overhead

`kernel_med` is a **device event span** (stop event minus start event). It is not a
profiler dispatch sum. On ROCm, even an empty or busy-wait staged span includes a fixed
event/dispatch floor: about 7.8 µs on MI210, 3.1 to 3.7 µs on MI325X and 3.6 to 4.1 µs
on MI355X. For kernels shorter than 50 µs, this common offset compresses cross-runtime
latency ratios toward 1.0x. Do not subtract a universal constant across workloads. To
isolate device busy time below about 20 µs, use dispatch sums from a profiler trace.

## Cache modes

| Mode | Behavior |
|---|---|
| `warm` (default) | No flush. Inputs, outputs and workspace stay in L2 and MALL between iterations if they fit. |
| `cold` | Before each warmup and timed iteration: run a coalesced, read-only capacity sweep over unrelated device memory on the benchmark stream, then drain the device. Calibrated defaults: 24 MiB on `gfx90a`, 640 MiB on `gfx942`/`gfx950`, 512 MiB on unlisted or unknown architectures. |
| `rotate` | Allocate `N` independent copies of the graph I/O buffers (`--rotate-buffers`; default auto-sized from the active GPU's cache eviction target, capped at 60 % of free VRAM). Advance to the next copy on every launch, with no extra dispatches between launches. Works with all four runtimes and with per-launch and `--timing-block N` timing. |

- The `cold` sweep and drain run outside the timed span. Priming launches are never flushed.
- `timing.flush_method` records `read_sweep`, or `zero_fill` after a runtime fallback
  (never relabeled). `timing.flush_bytes` records the exact byte size.
- The read-only sweep leaves no dirty lines in L2/MALL for the timed kernel to write
  back. The legacy zero-fill flush did leave them.
- The flush buffer is allocated once per process and freed before `--oracle` child
  processes start.
- Neither `cold` nor `rotate` resets the instruction cache or guarantees an empty
  hardware cache. They empirically evict benchmark data.
- `--cache-mode cold` requires `--timing-block 1`. Use `--cache-mode rotate` for cold
  block timing. A flush before a block leaves only its first launch cold.

`dnn-benchmark compare` refuses files with different `cache_mode`, `timing_block` or
`input_recipe` unless you pass `--allow-mismatch`.

## Input-value recipes

Input distributions change power draw, clock frequency and throughput, even when the
kernel is unchanged. `--input-recipe` selects a named, seeded, versioned recipe
(`run.config.input_recipe` and `graph.input_fingerprint`).

| Recipe | Distribution |
|---|---|
| `centered` (default) | Seeded `N(0, 1)` for unconstrained float operands (GEMM, activations). `N(0, d^-0.25)` for SDPA Q/K, which keeps `Q @ K^T` unit-variance, also when `attn_scale_value` is omitted and hipDNN uses `scale = 1.0`. `U[0, 1)` for SDPA V, which keeps `O` centered near 0.5 instead of cancelling near zero under bf16 tolerance. Signed `U[-1, 1)` for fp16-output convolutions. `U[0, 1)` for fp32/fp64-output convolutions, which avoids near-zero cancellation against the float64 reference's fixed `atol`. Strictly positive `U[0.5, 1.5)` for normalization variances, inverse variances, inverse RMS, scales and epsilons. |
| `llm` | Role-aware heavy-tailed distributions fitted to measured LLM checkpoints. Student-t weights (`std ~ 0.03`), heavy-tailed activations and Q/K, Laplace V, positive norm gains centered near `1.0`. |
| `heavy_tail` | 99 % `N(0, 0.8^2)` + 1 % `N(0, 6^2)`, clipped to `±16`. |
| `legacy` | `U[0, 1)` (with `U[-1, 1)` for fp16 conv). |
| `zeros` | Zero fill where the data type can represent zero. Positive norm values and E8M0 scales stay at `1.0`. |

For MoE grouped matrix multiplication, the tool divides routed rows evenly among expert
groups, and generates valid `GATHER` token indices and unique `SCATTER` output slots.
These routing values do not change with `--input-recipe`.

Recipe version 2:

- The host draws one table of 65,536 samples per recipe, data type and operand role.
  Philox-4x32-10 selects the entry from the seed, tensor ID and element index.
- GPU and CPU fills give the same bytes. The GPU fills the buffers when its runtime
  compiler is available. Child processes regenerate them from the version, seed and
  control values.
- The GPU fills independent regions with the same element width in one launch. It
  preserves the write order for overlapping regions.
- Control values (lengths, offset tables, page tables, scalars) stay on the host.
- Versions 1 and 2 give different values for the same seed.

## Stop rule

The loop stops when both conditions hold:

- Sample count is `--iters` or more (default 100).
- Sum of kernel times is `--min-time-ms` or more (default 0).

With `--iteration-budget-ms MS` above zero, the count requirement can end early
after 30 samples and MS of summed device time. The minimum time still applies.
Warmup gets a separate MS budget and can end early after 10 total launches.
Priming counts as warmup but its duration does not consume the budget. Neither
phase uses host setup time. Block timing does not support this option.
The run records `iteration_budget_ms` when enabled. Compare actual sample counts
and spread: slower engines can have fewer observations.

With both time settings at zero, the loop runs exactly `--iters` iterations. A hard cap of
`max(10000, --iters)` samples (`TimingPolicy.max_iters`) stops the loop in all cases.
If the cap ends the loop before the time budget, `timing.capped` is `true` and the row
gets the warning `capped at max_iters`.

Use `--min-time-ms` for short kernels. A 10 µs kernel with `--iters 100` gives 1 ms of
samples. With `--min-time-ms 100` it gives about 10000 samples.

## Block timing

`--timing-block N` (N > 1) uses the rocKE block protocol (`time_launches`, Solera
`measure()`). It sets `timing.mode = block`:

1. Run the priming launch (timed as `first_call_ms`).
2. For each sample: run `--warmup` untimed launches, then drain the device.
3. Time `N` back-to-back launches in one event pair. Record `elapsed / N`.
4. Discard the first sample.

The stall gate is not used. `N` gated launches can fill the HIP queue and block the
host before the gate opens. Block timing hides the launch gap between back-to-back
kernels, so it reads lower than per-launch modes for short kernels. Compare runs only
with the same `timing_block`.

A PyTorch graph that reads a device value on the host inside `enqueue()` sets the reason
`host sync in enqueue: ...` in `timing.fallback_reason`, also in block mode. The row
warning is then `block timing: <reason>`.

## Statistics

For `kernel` and `host` the result file stores `p25_ms`, `median_ms` and `p75_ms`. The
sample count `n` is `timing.samples`.

- IQR = `p75_ms - p25_ms`.
- `median_ms` is the upper median `sorted(t)[n // 2]` (the rocKE / Solera definition).
  It is always an observed sample.
- Quartiles use linear interpolation.
- The verbose console also shows mean, std (ddof 1), min, p95 (below 20 samples it
  shows `-`) and max.

The tool does not remove outliers. It adds warnings to the row:

| Warning | Condition |
|---|---|
| `noisy: IQR x% of median` | `iqr_ms / median_ms` above 5 % and 10 or more samples. The table marks `kernel_med` with `*`. |
| `outlier: max Nx median` | Maximum above 2 x median. The table marks `kernel_med` with `*` and shows the warning in `note`. |
| `timer resolution: zero or nonpositive sample(s)` | One or more samples are `<= 0` ms. |
| `host-bound: submit is x% of kernel_med in <mode> timing; ...` | Block or events timing only. Median host submit is 90 % or more of the median span. The span likely measures host launch overhead, not device time. |

The noise flag uses IQR/median, not CV. CV is `std / mean`, but the console does not
print it. The median is the headline. One slow iteration moves the mean and the standard
deviation, not the median. Bimodal kernels (CV 0.1 to 0.3) can have a median that moves
between the two modes from one measurement to the next. Compare the mean and the CV of
such a row before you report a change.

## Input data for variable-length SDPA

An SDPA node is variable-length when a side has a length source: `seq_len_q_tensor_uid`,
`seq_len_kv_tensor_uid`, `cu_seq_len_q_tensor_uid` or `cu_seq_len_kv_tensor_uid`. A
tensor is ragged when it sets `ragged_offset_tensor_uid` (with the optional
`ragged_offset_multiplier`, default 1). The tool draws these integer tensors from the
seed. They are not uniform floats.

- **Lengths** are in `1..S_max`, where `S_max` is the sequence dim of the operands.
  Lengths vary between batches. With two or more batches, one batch is padded (shorter
  than `S_max`) and one batch is full.
- **Paged KV lengths** stay within the page allocation: `page_table` width times page
  size, capped by `max_seq_len_kv` when the graph sets it. The width is the product of
  the table dims after the first. hipDNN tables are `[B, 1, max_blocks_per_seq, 1]`.
- **Offset tables** have `B + 1` entries and start with 0. Entry `b + 1` is the start of
  batch `b`, plus its length and its gap, in the unit of the table.
  - Only a group with a `seq_len` gets gaps. A gap is padding after the live tokens of a
    batch. The length excludes it.
  - With two or more batches, some batch starts after a gap. Exception: when no batch
    before the last has room for one. Then every length is the aligned sequence length,
    or the capacity holds one aligned block per batch.
  - Each entry is stored in the table unit: token start times sequence stride, divided
    by `ragged_offset_multiplier`.
- **Head-major ragged tensors** (for example `[H, T, D]`) store the token range in the
  head stride. Its capacity limits the lengths and gaps. The tool reduces them to fit.
  It keeps one gap before one batch other than the last, when capacity allows. A graph that
  cannot fit one aligned block per batch is not served.
- **`cu_seq_len`** tensors hold running totals: `0, l0, l0 + l1, ...`, `B + 1` entries, in
  the tensor dtype. A side uses `seq_len` or `cu_seq_len`, not both. The two sides can
  differ. Key names follow rocm-libraries PR #14560 (forward `SdpaAttributes` only;
  ALMIOPEN-2935). hipDNN has not decided whether an engine reads `cu_seq_len` as batch
  starts (as FlashAttention does) or as lengths. A group whose only length source is
  `cu_seq_len` therefore gets no gaps. Its batch starts equal `cu_seq_len`, and both
  readings are correct.
- Tensors that share one length or offset tensor get one set of values. For example,
  self-attention can use one offset table for Q and K.
- Lengths and offsets come from a separate random stream that the seed also sets. Float
  inputs do not change when the graph has these tensors.

The reference keeps every tensor logical (shaped by its dims). Graph layout (offsets,
strides) applies only when inputs are written to device storage and outputs are read
back. A ragged tensor stores each batch at its offset. Padding (past each length and
between batches) holds generated values. This matches the padding of a non-ragged tensor
(for example the BSHD view of AITER graphs) and the hipDNN golden data. An engine must
ignore these values.

## Paged SDPA inputs

A paged SDPA graph gives K and V as a block container `[num_blocks, H_kv, page_size, D]`.
The page tables are int32 `[B, 1, max_blocks_per_seq, 1]`, as hipDNN and cuDNN require.
The tool also reads rank-2 `[B, max_blocks_per_seq]` tables. It fills the tables with
block ids 0, 1, 2, ... in sequence order. No two sequences share a block when the
container has at least `B * max_blocks_per_seq` blocks. A smaller container wraps the ids
around its block count. Sequence lengths follow
[Input data for variable-length SDPA](#input-data-for-variable-length-sdpa).

## TFLOP/s and GB/s

`tflops` and `gbps` are **graph-normalized rates**. They are not hardware compute
utilization and not measured HBM bandwidth.

- `tflops = flops / (kernel.median_ms * 1e9)` (decimal 10^12 FLOP/s).
- `gbps = io_bytes / (kernel.median_ms * 1e6)` (decimal 10^9 bytes/s).
- `flops` is an analytical count from the graph JSON (`FMA = 2 FLOPs`). The formula
  version is `metrics.flops_formula_version`.
  - Convolution uses the standard dense-equivalent count: every tap at every output
    position, including padded boundary positions.
  - Normalization, reduction, pointwise and pooling ops use fixed per-element proxy
    multipliers, not instruction counts.
  - SDPA counts only the QK and PV contractions (no softmax).
  - If any node has no formula or lacks required dims, `flops` and `tflops` are `null`.
    This includes packed paged SDPA with a diagonal mask and no sequence lengths.
- Every runtime row on a graph shares the same numerator. This holds even when one
  runtime runs extra padding, fill or copy kernels in its timed call
  (`timing.timed_work_notes` where known).
- `io_bytes` is the **graph tensor footprint** over non-virtual tensors. It is not a
  lower bound on HBM traffic:
  - strided spans include unreferenced holes;
  - non-ragged paged K, V, Q and O containers count their full storage;
  - non-ragged padded outputs may still be written in full;
  - variable-length tensors count only their valid elements.
- In `warm` mode, working sets that fit in L2/MALL can report `gbps` above HBM bandwidth.
  Use `--cache-mode cold` or `rotate` to evict benchmark data.

## GPU telemetry

With `--metrics` (default) and amdsmi available on the mapped HIP PCI device, the runner
samples GPU clocks, power, hotspot temperature and throttle status during the timed loop.
It samples once more right after the loop (`metrics.clocks_after`). The row gets the
warning `throttled` when either the post-loop `throttle_status` is nonzero or
`throttle_any` is `true`. The tool does not set or lock clocks.

## Dispatch record

hipDNN, cuDNN, AITER and PyTorch plans record their GPU kernel names by default in the plan's
`dispatch` object (see [results-schema.md](results-schema.md#dispatch)). PyTorch plans also
record the SDPA backend and the Flash Attention library. `--fast` records nothing and does
not load PyTorch. If PyTorch cannot use the GPU, hipDNN still runs and the row gets a
warning.

On ROCm, an empty profiler session registers Kineto before hipDNN creates a handle, so
that Kineto sees the kernel names when GPU code loads. After the timed loop, the tool
records one launch with `torch.profiler`:

1. Synchronize the device. No input-fill, warmup or flush kernel is then in the trace.
2. Launch the same built plan with the inputs that the timed loop primed. The first-call
   setup does not run again.
3. Synchronize the GPU work and stop the profiler.

The launch is not timed and gives no sample. `elapsed_s` of the row includes it. The
first profiler start in a process can take about one second.

- `kernels` holds the `kernel` events of the trace. Copies and fills are not kernels.
- `sdpa_backend` comes from the ATen SDPA op the launch called, for example
  `aten::_scaled_dot_product_flash_attention`.
- On a reference row, the launch uses the timed backend selection, not the MATH
  selection of the reference output pass.
- With `--oracle`, the tuned child records its own launch. `oracle.dispatch` then shows
  the kernels that tuning selected.
- The tool sets `KINETO_LOG_LEVEL=6` when unset, so the profiler writes no stderr lines.
  A failed capture gives a row warning.
- If a `torch.profiler` session is already active in the process, the tool starts no
  second one. Kineto runs one session at a time, and a second one stops the first. The
  row then has no `dispatch` and gets a warning. The check detects a session on the same
  thread. It detects a session on another thread only through the private flag
  `torch.autograd.profiler._is_profiler_enabled`. To profile a caller of the Python API,
  run the benchmark in a separate process.

## Profiling child process

`--pmc`, `--trace`, `--perf` and `--roofline` do not change the parent's buffer backend
or overwrite timed samples. After all OOTB rows of a graph complete (and GPU reference
tensors are released), the tool starts one child process per pass:

```text
python -m dnn_benchmarking --internal-profiling-run --graph G --engine E \
    --warmup W --iters 5 --seed S [--plugin-path P] [--input-recipe R] [--cache-mode rotate --rotate-buffers N] [--knobs-json JSON]
```

The child builds one engine and fills the inputs with the same seed and recipe as the
timed run. It runs `W + 5` plain graph executes. With `--cache-mode rotate`, it rotates
the same `N` buffer sets, so L2/MALL counters match rotated timings without extra flush
kernels. Submissions match the timed loop, with no workspace reset and no sync between
them. The child then drains the device once. It does not use the timed loop, for two reasons:

- `rocprofv3 --pmc` serializes dispatches. A stalled stream would then never start, and
  the stall gate would deadlock.
- A profiler scopes its counters to a process. A new process gives a clean process tree
  and address space.

The child uses the selection state of the timed row. Before each child starts, the parent
frees the engine buffers, so the child has the same free VRAM as the timed run. Counter
values come from this child, not from the timed loop.

A graph can launch more than one kernel. Use the kernel name and
`pmc.per_kernel[...].dispatches` to find the engine kernel:

- Raw traces and counter databases can include the input-fill kernels
  `dnn_benchmark_fill{1,2,4,8}`. The reported counters exclude them.
- For an SDPA backward graph, input setup computes O and `stats` with PyTorch (see
  [SDPA backward inputs](#sdpa-backward-inputs)). The report includes its matmul, `exp`
  and `logsumexp` kernels.

## Fast mode

`--fast` keeps the hipDNN handle, plugin and selection state across graphs (see
[usage.md](usage.md#fast-mode---fast)). This changes what some numbers include:

- `build_ms`: a normal run primes before every graph, so each `build_ms` is the second
  build of that graph. A `--fast` run primes before the first graph only. Its `build_ms`
  is a second build. Every later graph's `build_ms` is the first build of that problem on
  a warm engine. It can include per-problem first-build costs, for example reading that
  problem's kernel files.
- `first_call_ms` (`setup`) can be smaller. The MIOpen kernel cache of the handle and the
  find records of earlier graphs and commands carry over. A graph with a known
  convolution problem skips the compile and the find.
- `kernel_med` measures the same kernel as a normal run when the selection is the same.
  With `--autotune`, a problem that an earlier graph or command searched reuses that
  search result.

Graph order can change `build_ms` and `first_call_ms`. Do not compare them between a
`--fast` run and a run without it. Do not compare the first graph of a `--fast` run with
the later ones.

## Kept selection state

MIOpen stores find results in the user database. A convolution's first call runs the find
when the database has no record for the problem. The find can take minutes per problem.
One gfx1151 host took 475 s for 7 convolution graphs on an empty database, and 46 s on the
database of an earlier run.

The work directory keeps separate `ootb` and `tuned` selection states, each split by
runtime and by MIOpen Find settings (see
[Work directory](usage.md#work-directory---benchmark-work-dir)). No tuned run writes to
the OOTB state. hipDNN never uses the PyTorch Find database.

Find results and rankings of earlier commands remove that setup work. In such a warm run:

- `first_call_ms` and the run's wall time are smaller. Do not compare them with a run on
  an empty state.
- `kernel_med` measures the kernel the stored result selects. It compares with a cold run
  when both select the same kernel.

Tuned hipDNN and ROCm PyTorch rows use a fresh process for each graph, because consecutive
MIOpen searches in one process can deadlock. With kept state, CUDA PyTorch can reuse
in-memory tuning results within a suite. cuDNN reuses its process but searches candidate
plans for each row.

Use `--fresh-state` for cold first-run numbers. Each OOTB runtime then starts on an empty
state, which its graphs share. Each tuned hipDNN or PyTorch row gets its own empty state.

## Dropout validation

`--validate pytorch` follows the hipDNN CPU reference for SDPA dropout. `*` is the
element-wise product and `@` is the matrix product. `P` is the softmax of the scores
before dropout, `M` is the dropout mask and `s` is the dropout scale.

- Forward with an explicit mask: `O = (P * M * s) @ V`. `M` is the `dropout_mask` input,
  with values as given. A mask dimension of size 1 applies to all batches or heads. The
  head index of `M` is the query head. `stats` (log-sum-exp) comes from the softmax
  before dropout. With attention sinks, the sink joins the softmax before the mask applies.
- Forward with Philox: same formula, with the engine row's `rng_dump` as `M`.
  `s = 1 / (1 - p)` in float32, where `p` is `dropout_probability`. At `p = 0` the dump
  applies as is, with `s = 1`. `seed` and `offset` values are not read. For hipDNN and
  cuDNN, a dense graph without `rng_dump` gets a packed FLOAT dump for one validation
  launch. The timed graph does not change.
- Backward with an explicit mask: `inv` is the `dropout_scale_inv` input, or 1 when
  absent. `O` is the forward output the graph gives.
  - `D = rowsum(dO * O) * inv`
  - `dP = (dO @ V^T) * M` (mask applies, scale does not)
  - `dS = s * P * (dP - D)`
  - `dV = (P * M * s)^T @ dO`
  - `dQ` and `dK` come from `dS`, as without dropout. `inv` changes only `D`, so only
    `dQ`, `dK` and dBias show a wrong `inv`.
  - dBias is the `dS` above. `dP` and `D` already carry `M` and `inv`. dBias is taken
    before the attention scale and summed over the bias's broadcast dims.

Dropout combines with causal masks, sliding windows, an additive bias, ALiBi and attention
sinks, where the reference supports that mask. The reference declines:

- a mask or scale together with `dropout_probability`, `seed`, `offset` or `rng_dump`;
- a mask without a scale, or a scale without a mask;
- a mask that is not FLOAT with dims `[B or 1, Hq or 1, Sq, Skv]`, or a scale that is not
  one FLOAT element;
- a `dropout_scale_inv` without a mask, or one that is not one FLOAT element;
- `seed`, `offset` or `rng_dump` without `dropout_probability`;
- an `rng_dump` with `dropout_probability` but without `seed` or `offset`;
- a `dropout_probability` that is NaN, below 0, or 1 or more;
- an `rng_dump` that is not FLOAT or does not have dims `[B, Hq, Sq, Skv]`.

Backward node: `dropout_probability` 0 without a mask, `dropout_scale` or
`dropout_scale_inv` counts as no dropout, with or without `seed` or `offset`
(rocm-libraries #15643). Gradients are then those without dropout.

The backward graph API has no `rng_dump` (rocm-libraries #14358), so no reference can
replay the Philox mask of a backward graph. With `--validate pytorch`, its default and
tuned plans get `unchecked`.

The Philox mask differs per row. The tool builds each engine row's reference from that
row's dump. The graph has no `reference` row. All outputs are compared except the dump.

Before the reference is built, the tool checks the dump. `n` is the element count, `ones`
is the count of ones, and `keep = 1 - p` in double precision from float32 `p`:

1. Each value must be 0 or 1. -0.0 counts as 0. NaN fails; the message names the first bad index.
2. `|ones - keep*n| <= q + 6*sqrt(keep*(1-keep)*n) + 1`. An empty dump passes.

`q = n / 256` for cuDNN with `p > 0`, because its 8-bit threshold can shift the keep rate
by `1 / 256`. Otherwise `q = 0`. hipDNN uses a 32-bit Philox threshold.

The tool fills the dump with NaN before the validation run. An engine that does not write
the dump fails step 1 for all `n` and `p`. Without the fill, zeros can pass step 2 for
small `n` and high `p` (for example `p = 0.9`, `n = 256`).

When hipDNN benchmarks kernels (`--oracle`, `--autotune`), a graph copy with a new
`rng_dump` can select a different kernel. The tool lets the copy finish its search, then
records the kernel names, ignoring the FlyDSL dump writer. If the names are unavailable
or differ from the timed plan, the plan gets `unchecked`. If they match, the tool fills
the dump with NaN and runs the selected plan again.

The tool does not regenerate the Philox stream from `seed` and `offset`. Neither do the
hipDNN references, which decline a Philox graph without `rng_dump`. The check shows two things only:

- the dump is a 0/1 mask at the expected keep rate;
- the outputs match a reference built from that dump, within the output data type tolerance.

The tolerance limits the second result. With bf16 outputs and thousands of keys, the
tolerance cannot tell the dumped mask from another mask. It also cannot catch an engine
that does not apply the scale `1 / (1 - p)`, or one that normalizes the softmax again
after the mask. Such an engine has outputs about `p` too small. It passes when `p` is
below about the output relative tolerance: 0.03 for bf16, 0.001 for fp16.

A FLOAT `stats` output uses (rtol 0, atol 0.004) when Q or K is bf16, and otherwise the
fp16 tolerance when Q or K is fp16. `--rtol` and `--atol` take precedence. The bf16 value
covers rounding the QK product to bf16 before the scale. PyTorch 2.16.0 on CPU (seed 0,
256 normal queries of size 128, 64 to 4096 keys, scale `1/sqrt(128)`) gave a maximum
log-sum-exp error against float64 of 3.14e-3 with bf16 products and 8.2e-7 with float32
products. With equal scores, losing the last 1/64 of the keys changes log-sum-exp by
about 0.0158.

## SDPA backward inputs

An SDPA backward node reads Q, K, V, the forward output O, the incoming gradient dO and
the forward log-sum-exp `stats`.

- The input recipe generates Q, K, V and dO. The tool then scales dO
  (see [dO scaling](#do-scaling)).
- It computes O and `stats` as the float32 forward of Q, K and V, with the graph's
  scale, mask, bounds, additive bias, ALiBi and GQA layout. The forward runs in PyTorch on
  the GPU, else on the CPU. The two can differ slightly for the same operands.
- O is rounded to its graph type. Both runtimes and the reference read these values.
- The forward adds host time to input generation. The time is proportional to the
  attention FLOPs of the graph. It has no dropout, so O of a dropout graph is the forward
  without dropout.
- The GPU path batches query heads and sequences with the same live lengths. It limits
  score scratch space and reads the peak dV once per backward node.
- In rotate mode, the tool fills the first buffer set and copies its inputs to the other
  sets on the device. It resets the outputs of each set independently.
- Compatible in-process rows reuse the read-only SDPA backward inputs of the first set.
  Tuned and profiling children prepare their own inputs.
- Forward-consistent inputs and scaled dO start at tool version 0.4.0. Do not compare
  SDPA backward results across that version.

Independent random O and `stats` do not describe a forward pass. On gfx942 (ALMIOPEN-2976),
random values gave gradients of 1e4 to 1e5 and fp16 overflow. The ASM SDPA engine then
failed validation on every graph. An upper bound for `stats` without a forward kept
gradients finite, but between 4e-6 and 0.13. The tolerances could not detect an error
there. With forward values, gradients were 1 to 7, and the engine passed every bf16 graph.
Kernel times differed by under 1 % for the three input forms.

### dO scaling

With many keys per query, dV and dK elements can all be below 1e-3, even with forward
values. Example: one query and 4,096 keys without GQA, where dK reaches 2e-4 and dV reaches
5e-4. The fixed `atol` of 1e-3 would then accept an engine that never writes dK or dV.

Every gradient is linear in dO. The tool therefore scales dO like AMP loss scaling:

- When the largest element of `dV = P^T dO` is below 0.5, dO is multiplied by the power
  of two that puts that element in [0.5, 1).
- The scale is at most 2^14, so fp16 dO stays finite.
- A power of two keeps dO exact at its graph type.
- The other gradients scale by the same factor.
- A square shape with Sq = Skv = 1,024 gets no scale, because dV is already near 1. Its
  dQ stays below 1e-2.

### Reference for variable-length graphs

With `--validate pytorch`, the SDPA backward reference is the manual fp32 formula, on a GPU
or on the host. It reads the graph's O and `stats`. The reference pass does not call the
fused PyTorch backward kernel. Only the timed PyTorch row does (see
[PyTorch SDPA backward](#pytorch-sdpa-backward)).

A graph with sequence lengths (`seq_len_q` and `seq_len_kv`, or ragged tensors) gets the
forward of each batch on its first `lq` query rows over its first `lkv` keys, with the
generated lengths (see [Input data for variable-length SDPA](#input-data-for-variable-length-sdpa)).
The engines and the reference read these rows. A bottom-right band follows the live
lengths. The GPU path computes O and `stats` for live rows only. The dO scale uses the
largest dV element of the per-batch forwards.

## SDPA backward engines

| Engine | Architectures | Data types |
|---|---|---|
| `hipkernel:flydsl_sdpa_bwd_split` | gfx950, gfx942, gfx90a, gfx11 (`gfx11-generic`) | bf16, fp16, fp32 |
| `hipkernel:flydsl_sdpa_bwd_merged` | gfx950 | bf16, fp16 |
| `ASM_SDPA_ENGINE` | gfx942 | bf16, fp16 |

- The split engine runs three launches (prep; dK and dV; dQ). The merged engine runs one launch.
- Both engines are deterministic. They use no atomic additions. On gfx950, three runs gave
  bitwise identical gradients on a GQA graph, a dBias graph and an fp32 graph.
- hipDNN cannot serialize their plans. hipDNN ranks split before merged. Merged therefore
  runs by default only when split declines a graph. The tool times every applicable engine.
- hipDNN logs each decline cause at `HIPDNN_LOG_LEVEL=info`.

**Tolerances** (source: `OP_TOLERANCES` in `src/dnn_benchmarking/execution/correctness.py`):

- fp16 SDPA backward: `rtol` 4e-3 (about 4 ULP), instead of the fp16 default of 1e-3.
  dQ, dK and dV sum over every key or query row. On gfx942, the ASM engine and AOTriton
  differed by 2 ULP on 1 in 10,000 to 1 in 50,000 elements. So 1e-3 failed two correct kernels.
- bf16 SDPA backward: `atol` 2e-3, instead of the bf16 default of 1e-3. `rtol` stays at
  3e-2. gfx950 FlyDSL engines round dS to bf16 before the dQ product. With `atol` 1e-3,
  correct bf16 corpus graphs failed on one or two elements.
- fp32 SDPA backward: default tolerances (1e-5, 1e-6).

## Parity with other harnesses

`--runtime rocke` does not use `time_launches`. It times rocKE launches with
`timing.measure`, so rocKE and hipDNN rows share one protocol. With `--timing-block N`, the
protocol is the block protocol.

| Feature | dnn-benchmarking | rocKE | PyTorch / Triton |
|---|---|---|---|
| Warmup | Fixed count (default 10), through the timed path. Per sample in block mode. | Fixed count (default 5) per sample | `do_bench`: 25 ms budget. Timer: block-size estimate. |
| Iterations | `--iters` floor plus optional `--min-time-ms`; cap `max(10000, --iters)` | Fixed (default 100) | `do_bench`: 100 ms budget. `blocked_autorange`: 0.2 s minimum. |
| Event granularity | One pair per launch, stall-gated. Block: one pair around N launches. | One pair around N launches | `do_bench`: one pair per launch |
| Host launch gaps | Removed (stall gate) | Amortized over N | Amortized (`do_bench`) |
| Cache flush | `--cache-mode cold` (per-arch read-only sweep) | Documented only | `do_bench`: 256 MB zero before each launch |
| Rotating buffers | `--cache-mode rotate` | No | No |
| Graph replay | Raw launches (`launch_mode = raw`) | Yes | `do_bench_cudagraph` |
| Outliers | Flagged, never removed. Block mode discards the first sample. | Discard first run | Timer: IQR warnings |
| Headline | Median | Median over attempts | `do_bench`: mean. Timer: median. |
| Cross-process repeats | No | Yes | No |
| Clock capture | During and after timed loop | Advice: lock clocks | None |

The gate removes the host launch gap. Without it, an event pair per launch reads about two
times too high. Methods that launch back to back (batched, `blocked_autorange`) read lower
for kernels of about 25 µs or less. Those methods start each kernel while the previous one
ends. The tool measures one isolated launch.

## Known limits

- **Reference precision.** `--validate pytorch` computes the reference of convolution
  graphs (convolution and pointwise nodes) in float64. See
  [Reference precision](usage.md#reference-precision). Other graphs (matmul, normalization,
  SDPA) use the graph data types. For fp16 and bf16, the reference then has the precision
  of the result under test, so tolerances must be loose.
- **Large fp16 SDPA backward.** Correct gradients can fail validation on the fp16
  `aotriton_test_perf` graphs (B4, H48, D128, S 1024 to 4096). dK reaches about 440, and a
  few cancelled elements round to opposite fp16 neighbors. Against float64, the engines and
  the reference have the same error. A norm-based tolerance would decide these rows.
- **Sliding-window SDPA backward timing.** PyTorch has no fused window backward. Its row
  uses an explicit mask and can be 140 times slower. Do not use it as a speed baseline.
- **SDPA mask coverage.** The PyTorch reference supports:
  - top-left and bottom-right causal bands;
  - bounded left windows with `right_bound = 0`;
  - attention-sink logits;
  - ALiBi with top-left causal or top-left sliding window;
  - an explicit `attn_mask` bias, combined with a causal band or sliding window.

  Mask resolution follows hipDNN. A deprecated causal boolean acts as `right_bound = 0`, and
  the stored `left_bound` and diagonal alignment still apply. `left_bound = L` keeps `L`
  keys up to and including the diagonal (cuDNN and hipDNN since rocm-libraries #14483). The
  same rule sets the FLOP count and the SDPA backward inputs.
- **Version change at 0.4.0.** Before 0.4.0, `left_bound = L` kept `L + 1` keys. Tool
  versions before 0.4.0 also let the deprecated boolean override bounds and alignment.
  Window graphs and causal-boolean graphs with a bound or `BOTTOM_RIGHT` therefore changed
  FLOP count, PyTorch and rocKE masks, and backward inputs at 0.4.0. Do not compare window
  rows across 0.3.0 and 0.4.0.
- **Declined reference cases.** The reference declines:
  - `left_bound = 0` (hipDNN rejects it);
  - ALiBi with bottom-right alignment, or ALiBi with neither a causal mask nor a sliding window;
  - padding masks;
  - paged or variable-length ALiBi graphs;
  - other masks that hipDNN references decline.

  With `--validate`, the engine rows of these graphs fail, or get `unchecked` when a CPU
  reference does not fit in host memory (see [Validation](usage.md#validation)).
- **Dropout reference coverage.** The reference supports an explicit dropout mask (forward
  and backward), `dropout_probability` 0 in backward, and Philox forward graphs with an
  original or synthesized `rng_dump` output. See [Dropout validation](#dropout-validation).
  It declines:
  - Philox backward graphs (`dropout_probability` above 0, with `seed` or `offset`), which
    get `unchecked`;
  - dropout with paged, ragged or variable-length K/V. This is a limit of this tool. hipDNN
    densifies paged and ragged dropout in its own reference.
- **Per-document masking.** Not supported (`varlen_docmask`). Variable-length SDPA with
  `seq_len`, `cu_seq_len` and ragged tensors is supported. See
  [Input data for variable-length SDPA](#input-data-for-variable-length-sdpa).
- **Two buffer managers.** The hipDNN path (`BufferManager`) and the PyTorch path
  (`PyTorchCudaBufferManager`) allocate and fill buffers with separate code. Both use the
  same timed loop. With a device reference, timed hipDNN buffers come from the PyTorch
  caching allocator, not from `hipMalloc`. The same engine can give slightly different
  numbers with and without `--validate`. `run.config.validate` records the setting. Do not
  compare runs with different values.
- **Single process.** Each engine is timed in one loop in one process. There are no repeats
  across processes (rocKE attempts).
- **Page-table validation.** `graphs/sample_sdpa_paged.json` has one KV page. Every sequence
  reads page 0, so `--validate` cannot catch a kernel that ignores the page table. hipDNN
  rejects a K or V batch size (page count) that differs from the Q batch size
  (`SdpaFwdNode::pre_validate_node`). Unit tests check multi-page tables in the input generator.

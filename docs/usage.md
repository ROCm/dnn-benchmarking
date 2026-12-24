# Usage

Flags and their descriptions: run `dnn-benchmark --help`, `dnn-benchmark compare --help`.
This page covers behavior that `--help` does not state.

## Synopsis

```text
dnn-benchmark -g PATH [PATH ...] [options]
dnn-benchmark --runtime synthetic [options]
dnn-benchmark --config FILE [options]
dnn-benchmark compare A.json B.json [options]
```

`python -m dnn_benchmarking` runs the same command. A `--no-X` form sets a flag to false. Use it to override a config file.

## Graph input

- Graphs run in command-line order.
- Glob, directory, and tarball expansions run sorted.
- A file named twice runs once, at its first position.
- Tarballs (`.tar`, `.tar.gz`, `.tgz`, `.tar.bz2`, `.tar.xz`) extract to a temporary directory. The tool deletes it at the end.
- `--tag KEY=VALUE` matches `metadata.KEY`:
  - AND across keys. OR within a key.
  - The metadata value is an array or a scalar. Matching ignores case.
  - Invalid JSON stays in the list and gives a graph error.
  - No match exits 1.
  - Applies to every `-g` source.

Example:

```bash
dnn-benchmark -g s3://therock-dvc/dnn-benchmarking-graphs/ --tag workload=headline --tag source=bench_cases --tag operation=moe --tag operation=matmul
```

## Graph store

- `-g s3://BUCKET/PREFIX/`. Public store: `s3://therock-dvc/dnn-benchmarking-graphs/`.
- Listing uses anonymous HTTPS. The tool never writes to the store.
- The tool downloads only new or ETag-changed objects into `<work>/graph-store/<bucket>/<prefix>/`.
- The first run downloads all objects, 16 in parallel on kept-alive connections.
- Retries apply to connection errors, timeouts, 429, and 5xx: up to 6 attempts with increasing waits. 403 and 404 do not retry.
- The tool skips, with a warning:
  - Objects whose content does not hash to the key.
  - Names that are not object keys.
- The tool removes cached objects that the store no longer lists.
- `--tag` applies after caching.
- A listing or download error after retries exits 1. Objects that arrived stay cached with their ETags.
- A local directory of store objects works as a normal `-g` directory. `--tag` applies.

See [graph-store.md](graph-store.md) for the store layout and workload tags.

## Run and timing

Defaults and rules. Run `--help` for descriptions.

- `--warmup` default 10. The first launch is timed as `first_call_ms`. Other warmup launches are discarded. At least one launch runs.
- `--iters` default 100, minimum applies.
- `--min-time-ms` 0 gives exactly `--iters` samples. The cap is `max(10000, --iters)`.
- `--cache-mode {warm,cold,rotate}`, default `warm`.
  - `cold`: a calibrated read-only capacity sweep runs before each warmup and each timed iteration.
  - `rotate`: cycles I/O buffer sets within a 60 % free-VRAM budget. Works with `--timing-block`.
- `--rotate-buffers` default 0 (auto, or at least 2).
- `--timing-block` default 1. A value above 1 selects rocKE block timing:
  - Before each sample: `--warmup` untimed launches and a drain.
  - Then N back-to-back launches in one event pair. The sample is `elapsed / N`.
  - The first sample is discarded.
  - Requires `warm` or `rotate`.
- `-s/--seed` default 0. Fixes `seq_len`, `cu_seq_len`, and ragged offset tables.
- `--input-recipe {centered,llm,heavy_tail,legacy,zeros}`, default `centered`:

| Recipe | Values |
|---|---|
| `centered` | Seeded N(0,1), unconstrained. SDPA Q/K: N(0, d^-0.25). SDPA V: U[0,1). fp16 conv: U[-1,1). fp32/fp64 conv: U[0,1). Norm: positive U[0.5,1.5). |
| `legacy` | U[0,1) |
| `zeros` | Diagnostic only |

[methodology.md](methodology.md) explains each value.

## Engine selection

- `-r/--runtime` default `hipdnn`. Values: `hipdnn`, `pytorch` (ROCm or CUDA), `rocke`, `aiter`.
- `aiter:auto` alone runs only the auto row.
- A comma list adds rows: `--runtime hipdnn,rocke`.
- `-e/--engine` default: all discovered engines. Engines run in the order given.
- `--plugin-path` default: `$ROCM_PATH/lib/hipdnn_plugins/engines`. If `ROCM_PATH` is unset, the pip ROCm SDK plugin directory is used. The `setup_env.py` activation sets `ROCM_PATH`.
  - A directory loads all plugins in it. A file loads one plugin.
  - `--runtime rocke` needs a directory.
  - `--fast` needs one library file.
  - Engines per build: [setup.md#extra-cmake-defines](setup.md#extra-cmake-defines).
- `--autotune` sets `HIPDNN_FORCE_BENCHMARKING=1`.

## Several runtimes

- Give `--runtime` a comma list to time several runtimes in one run.
- Each runtime adds its own rows to each graph's table.
- Compare runtimes with `compare --by best` on one result file, or on two files from one host.

## Synthetic runtime

Use `--runtime synthetic` to measure a fixed set of single-precision (FP32)
kernels. Do not give `--graph` or select another runtime.

```bash
dnn-benchmark --runtime synthetic --warmup 2 --iters 10 -o synthetic.json
dnn-benchmark --runtime synthetic --synthetic-op matmul,sdpa --synthetic-size small \
  --benchmark-work-dir /tmp/dnn-work -o small.json
```

The runtime compiles one built-in C++ module through HIP Runtime Compilation
(HIPRTC) on AMD or NVIDIA Runtime Compilation (NVRTC) on NVIDIA.
It needs the runtime compiler and GPU driver libraries, not PyTorch or hipDNN.
On a host with both, the runtime tries HIPRTC first.
For HIPRTC, the runtime checks `ROCM_PATH` and the installed ROCm SDK wheel
before it uses system library names.
It launches one fixed kernel per problem, with no library or solver selection.
The runtime reports the fixed kernel name without starting PyTorch or Kineto.
The seeded input fill runs on the device before timing. The tool does not read
or validate the outputs.

Each operation runs `small` first, then `large`. Filters keep this order.
In a TOML recipe, an empty list for `synthetic_op` or `synthetic_size`
selects all values for that filter.

| Operation | Kernel and shape axes | Small | Large |
|---|---|---|---|
| `conv` | Tiled 3×3 convolution, stride 1 and padding 1; batch, height, width, input channels, output channels | 2 × 32 × 32 × 16 × 32 | 4 × 128 × 128 × 64 × 64 |
| `matmul` | Tiled matrix multiplication; M, N, K | 384 × 384 × 384 | 1536 × 1536 × 1536 |
| `sdpa` | Tiled scaled dot-product attention with online softmax; heads, sequence length, head dimension | 8 × 128 × 32 | 16 × 1024 × 32 |
| `norm` | Two-pass row layer normalization; rows, hidden dimension | 1024 × 512 | 65536 × 1024 |
| `batchnorm` | Inference batch normalization; batch, channels, height, width | 16 × 64 × 32 × 32 | 320 × 128 × 32 × 32 |

Small problems target cache-resident runs. Large problems stress memory
bandwidth or run sustained compute. Times depend on the GPU and its clocks.
The runtime uses the shared device timer, including `--warmup`, `--iters`,
`--min-time-ms`, `--timing-block`, and all three `--cache-mode` values.

`--benchmark-work-dir` enables a cache at
`<work>/cache/synthetic/<arch>-<compiler>-<source_sha12>/`.
Without this option, each run compiles the module again. On NVIDIA, the
cache stores PTX. The driver can still compile PTX when it loads the module.

Synthetic mode does not support graph inputs, `--tag`, `--validate pytorch`,
`--oracle`, `--autotune`, `--fast`, or `--fresh-state`. Engine selection,
profiling passes, PyTorch SDPA options, and non-default input recipes also
return exit code 2. The synthetic input generator uses `--seed`.

The result uses [schema v3](results-schema.md#synthetic-results).

## cuDNN runtime

On an NVIDIA GPU, install CUDA PyTorch and cuDNN Frontend. To collect both
out-of-the-box (OOTB) and tuned results for cuDNN and PyTorch, run:

```bash
dnn-benchmark -g graphs/sample_matmul_batched.json --runtime cudnn \
  --validate pytorch --oracle -o nvidia.json
```

This emits one cuDNN `engine` row and a PyTorch `reference` row when PyTorch
can run the graph. The cuDNN row keeps the Frontend's first buildable
heuristic plan in `ootb` and the tuning winner in `oracle`. The child
searches the Frontend's ranked plan list, not every possible engine knob
combination. Each candidate gets warmups and five timed samples. When a
reference is available, the child tries candidates in median-time order
and selects the first whose outputs pass the reference check. Otherwise,
the lowest median wins. The child measures the winner again with the full
timing policy. The child validates non-Philox outputs and returns the
verdict to the parent. For Philox dropout, the parent validates the saved
outputs.

To benchmark both runtimes without correctness checks, use
`--runtime pytorch,cudnn --oracle` and omit `--validate pytorch`.

The translator preserves graph operations, data types and tensor layouts.
It skips operations and attributes that it cannot map, such as resampling,
variance-based batch normalization, or a ragged layout. The backend can
decline additional graphs on a specific GPU or software version.

## PyTorch runtime

- `--runtime pytorch` runs the graph through PyTorch SDPA on ROCm or CUDA.
- `--pytorch-sdpa-backend {default,flash,math,efficient,cudnn,overrideable}`, default `default`.
  - A non-default value is strict. The run fails if that backend cannot run the graph.
  - GQA/MQA `enable_gqa` applies to `default` and `flash` only. Other backends expand K/V once before timing.
  - Backward categories: `default`, `flash`, `efficient`.
- `--pytorch-rocm-fa-library LIBRARY` (for example `aotriton`) requires `--pytorch-sdpa-backend flash`.
  - The value passes unchanged to PyTorch as `preferred_rocm_fa_library`.
  - PyTorch rejects an unknown library.
  - PyTorch can use a different Flash implementation when the preferred one does not support an input.
  - Recorded as `preferred_rocm_fa_library`.

### PyTorch dispatch record

`--pytorch-dispatch` adds `dispatch` lines with the GPU kernels to the `-v` output. See [methodology.md#pytorch-dispatch-record](methodology.md#pytorch-dispatch-record).

### PyTorch kernel selection

The PyTorch row reports the SDPA backend it ran. Backward setup: [methodology.md#pytorch-sdpa-setup](methodology.md#pytorch-sdpa-setup) and [methodology.md#pytorch-sdpa-backward](methodology.md#pytorch-sdpa-backward).

## rocKE runtime

`--runtime rocke` launches rocKE SDPA forward kernels without hipDNN. It compares rocKE with hipDNN on the same graphs. The rows use the same inputs, timed loop, FLOP count, and result schema as hipDNN rows.

Rows per graph (`runtime = "rocke"`; the row name is also `engine.id`):

| Row | Kernel |
|---|---|
| `rocke:<variant>` | One row per hipDNN-shipped `hipkernel:Gfx950AttentionDense` variant that runs the graph. `<variant>` is the hipDNN kernel descriptor name. |
| `rocke:auto:<kernel>` | The kernel that rocKE's `dispatch_attention` selects. At the pinned `rocm-libraries` commit: unified 2D or 3D attention. |

How variant rows get the hipDNN kernel:

1. The tool reads descriptor files (`*.ued.json` and `*.kdp.json`, any depth) under `<plugin path>/arch_content/hip-kernel-provider/<arch>/rocKE/`. Each variant gives its problem fields, tile (`block_m`, `block_n`), code object location (kpack archive, archive key, symbol), SHA-256, and argument list.
2. The tool builds a rocKE spec from the variant fields and the graph batch and sequence lengths. Variants with a sliding window or ragged layout do not apply. rocKE's checks decide whether a variant runs the graph. rocKE computes the grid and block. The spec sets `qb_minor` block order. The row errors when rocKE's grid differs from hipDNN's (query blocks, query heads, batch).
3. The tool reads the code object with `librocm_kpack`, then launches it through rocKE's runtime. It does not compile. Each argument receives the value that hipDNN passes. Each code object loads once per run. When several `--plugin-path` directories ship a variant, the first one gives its row.

Row errors:

- The code object SHA-256 differs from the descriptor.
- rocKE's argument list differs from the recorded one.
- The recorded list has an argument that hipDNN does not bind.

Reading the rows:

- Variant row with the hipDNN-selected tile: parity check. Medians must agree within noise. A difference is the cost of the hipDNN launch path.
- Fastest variant row minus hipDNN row: loss from hipDNN tile selection.
- Auto row minus fastest variant row: loss from kernels hipDNN does not ship.

Requirements and limits:

- ROCm build of PyTorch, and the rocKE packages (`rocke`, `kernels`, `builders`, `dispatch`). `setup_env.py` installs them on Linux from the `rocm-libraries` checkout.
- Graph form: one `SdpaAttributes` forward node, fp16 or bf16, packed BSHD Q/K/V/O. No mask tensor, dropout, statistics output, paging, or sliding window.
- Causal masks (top-left or bottom-right) need `seqlen_q == seqlen_kv`.
- The deprecated `causal_mask` flag acts as `right_bound = 0`. It keeps `left_bound` and `diagonal_alignment`.
- `left_bound = 0` is unsupported.
- Absent `attn_scale_value` is 1.0.
- Variant rows need gfx950. The auto row needs gfx942, gfx950, or gfx1250 and a causal graph. The auto row is verified on gfx942 and gfx950 only.
- A graph no rocKE kernel runs reports `no engines applicable` with reasons. In a runtime list, it gets no rocKE rows.
- `build_ms`:
  - Variant row: kpack read and module load. A row that reuses a loaded module reports the first load time.
  - Auto row: also includes compile and first launch.
- Ragged graphs (a tensor sets `ragged_offset_tensor_uid`) do not apply. Graphs with `seq_len` or `cu_seq_len` inputs do not apply either.
- With `--runtime rocke` alone, these stop the run with exit 2: `--engine`, `--oracle`, `--pmc`, `--trace`, `--perf`, `--roofline`, `--autotune`.

Example:

```bash
dnn-benchmark -g s3://therock-dvc/dnn-benchmarking-graphs/ --tag source=rocke --tag operation=sdpa --runtime hipdnn,rocke -e hipkernel:Gfx950AttentionDense --timing-block 50 -o both.json
```

`-e` selects the hipDNN engine only. Every applicable rocKE row still runs. `compare --by best` pairs the fastest rocKE row with the hipDNN row. `--by engine` does not pair them, because the row key includes the runtime.

## AITER runtime

`--runtime aiter` launches AITER SDPA forward kernels without hipDNN and without PyTorch SDPA dispatch. The rows use the same inputs, timed loop, FLOP count, and result schema as hipDNN rows. AITER comes from the `aiter` submodule, at its pinned commit.

Rows per graph (`runtime = "aiter"`; the row name is also `engine.id`):

| Row | AITER entry point | Runs on |
|---|---|---|
| `aiter:auto` | `aiter.flash_attn_func` (AITER selects the backend) | gfx90a, gfx942, gfx950; head sizes up to 256 after padding to a multiple of 8 |
| `aiter:ck` | `aiter.mha_fwd` (CK tile) | head sizes divisible by 8, up to 256 |
| `aiter:asm_v3` | `aiter.fmha_v3_fwd` (assembly) | gfx942, gfx950; bf16; head sizes 128/128 or 192/128 |
| `aiter:opus` | `aiter.fmha_fwd_bf16_opus_fwd` | gfx950; bf16; head sizes 128/128 or 192/128 |
| `aiter:native_splitkv` | `aiter.mha_fwd_native_splitkv` | gfx942; bf16; head size 64; when AITER's split-KV heuristic splits the KV |
| `aiter:triton` | `aiter.ops.triton.attention.mha.flash_attn_func` | gfx942, gfx950 |
| `aiter:gluon` | Same function with `backend="gluon"` | gfx950; Triton 3.6 or later |

Selection rules:

- The tool repeats AITER's internal backend checks for graphs this runtime accepts (`execution/aiter_sdpa.py`). They follow the pinned AITER commit. A submodule bump must check them again.
- `aiter:auto` order: native split-KV, OPUS (192/128 only), assembly when `seqlen_q > 128`, then CK.
- `aiter:auto` pads head sizes that are not a multiple of 8 inside the timed call.
- `aiter:opus` also runs 128/128. `aiter:auto` uses that case only with `AITER_ENABLE_FMHA_OPUS=1`.

Reading the rows:

- `aiter:auto` is the result a user gets from the public API.
- Staged timing (default): fastest backend row minus `aiter:auto` is the loss from AITER's selection.
- Block or events timing: a short kernel's row measures host launch cost. The row gets a `host-bound` warning. Compare such rows in staged timing.
- `aiter:auto`, `aiter:triton`, and `aiter:gluon` allocate output inside the timed call.
  - Triton zero-fills output and LSE on every call. `aiter:triton` includes two fill kernels.
  - Gluon allocates output without a fill and skips the LSE buffer. `aiter:gluon` includes no fill.
  - Other rows write the graph output tensor.
- The tool picks no best AITER row. Take the fastest from the JSON, or use `compare --by best`.

`--runtime aiter:auto` runs only `aiter:auto` for each graph. It combines with other runtimes (for example `--runtime hipdnn,aiter:auto`). `run.config.aiter_rows` records `auto`, or `all` for `--runtime aiter`.

Requirements and limits:

- ROCm build of PyTorch and the `aiter` package. On Linux with ROCm torch, `setup_env.py` fetches and installs the pinned submodule. See [setup.md](setup.md).
- AITER JIT-compiles each backend host module on first use in an install.
  - ROCm root: `ROCM_HOME`, else `ROCM_PATH`.
  - Compiler: first `hipcc` on `PATH`.
  - `setup_env.py` sets `ROCM_PATH` to the hipDNN prefix, which has no HIP runtime to link. With the pip ROCm SDK, the tool sets `ROCM_HOME` to the SDK devel package (unless set) and puts the venv `bin` first on `PATH`.
  - Compiled modules stay in `aiter-jit` in the venv (`AITER_JIT_DIR`, unless set). `--clean` removes them. Each venv compiles against its own torch.
- `build_ms` is the first launch of the row: compile on a cold JIT cache (minutes for a CK module), module load otherwise. Triton compiles each kernel once per process.
- Graph form: same as rocKE. V and O may have a different head size from Q and K (for example 192/128).
  - AITER aligns causal masks to the bottom right. A top-left causal mask needs `seqlen_q == seqlen_kv`. A bottom-right causal mask runs on any shape.
  - Deprecated causal flags follow the rocKE rule. Absent `attn_scale_value` is 1.0.
- Other arches report `no engines applicable`.
- With `--runtime aiter` alone, these stop the run with exit 2: `--engine`, `--plugin-path`, `--oracle`, `--pmc`, `--trace`, `--perf`, `--roofline`, `--autotune`, `--fast`.
- gfx1250 assembly and FlyDSL forward kernels, FP8, and varlen entry points have no row.

Example:

```bash
dnn-benchmark -g s3://therock-dvc/dnn-benchmarking-graphs/ --tag workload=microbench --tag source=aiter --runtime hipdnn,aiter --validate pytorch -o both.json
```

## Work directory (`--benchmark-work-dir`)

Default: `$DNN_BENCH_WORKSPACE/work`, else `$XDG_CACHE_HOME/dnn-benchmark/work`, else `<system temp>/dnn-benchmark-<user>/work`. The tool records it as `run.config.benchmark_work_dir`.

```text
<work>/
  cache/            compile caches: xdg/, miopen-kernels/, comgr/
  ootb/             OOTB selection state
    hipdnn-cache/   HIPDNN_CACHE_DIR
    miopen-user-db/ MIOPEN_USER_DB_PATH
  tuned/            tuned selection state (same layout as ootb/)
  graph-store/<bucket>/<prefix>/
```

Rules:

- Tuned state is written by `--autotune`, by the tuned runs of `--oracle`, and by runs with `HIPDNN_FORCE_BENCHMARKING` set to a true value.
- Every other run uses `ootb/`. This includes `--fast` and the OOTB plans of `--oracle`. No tuned run writes to `ootb/`, so no tuned ranking can change its kernel selection.
- Later commands reuse saved hipDNN rankings and MIOpen find results.
- `--fresh-state` replaces `ootb/` and `tuned/` for one command. The command gets a new empty state in the system temp directory (prefix `dnn-bench-state-`). The tool removes it at the end. Oracle tuned runs still use `tuned/`. Use it for cold first-run numbers (`first_call_ms`, wall time). Recorded as `run.config.fresh_state`.
- A profiling child runs on its parent's state and creates none.
- Selection state replaces inherited `HIPDNN_CACHE_DIR` and `MIOPEN_USER_DB_PATH`. Compile caches fill only unset variables. They replace inherited values when `--benchmark-work-dir` is given.
- An unwritable work directory exits 2.
- Stderr states the selection state, for example `selection state: hipDNN cache <work>/ootb/hipdnn-cache, ...`.

## Kernel selection (`--autotune`)

| Mode | Behavior |
|---|---|
| Default (heuristic) | Engine uses the rank-0 kernel of its heuristic. |
| `--autotune` | Each plan benchmarks every candidate on first execute and caches the winner. |

- Stderr with the hipDNN backend: `kernel selection: heuristic; cache: <work>/ootb/hipdnn-cache`. This is an info line. `-q` hides it.
- `--autotune` uses the tuned state. Earlier saved rankings serve the run without a new search. Stderr says so.
- Use `--fresh-state` to search again.
- Warning: `HIPDNN_FORCE_BENCHMARKING` set to a true value without `--autotune`.

```bash
dnn-benchmark -g 'graphs/*.json' --autotune --fresh-state
```

## Fast mode (`--fast`)

`--fast` runs every graph through one engine in one process. Engine state stays between graphs.

```bash
dnn-benchmark -g 'graphs/*.json' --fast -e MIOPEN_ENGINE --plugin-path "$ROCM_PATH/lib/hipdnn_plugins/engines/libmiopen_plugin.so"
```

What it does:

1. Loads only the plugin library that `--plugin-path` names. A plugin that provides several engines still sets up its provider for all of them.
2. Creates one hipDNN handle for the run. The plugin, provider handle, and in-memory caches stay loaded.
3. Primes the engine before the first graph only. Each graph still builds its plan. `build_ms` is that build.
4. Uses OOTB state. With `--autotune`, uses tuned state. Find results carry over between graphs and earlier commands.
   - MIOpen find dominates the first convolution call. On one gfx1151 host, 7 convolution graphs took 475 s with an empty database and 46 s with the database of an earlier run.
   - In a warm run, `first_call_ms` and wall time are not comparable with a cold run. `kernel_med` is comparable when the find selects the same kernel.
   - Use `--fresh-state` for a cold `--fast` run.
5. With `--autotune`, earlier saved rankings can serve the run. Each problem is searched at most once per work directory.
6. After each graph, frees the plan, workspace, and input and output buffers. The handle, plugin, and MIOpen caches stay.

Requirements and limits:

- Exactly one `--engine`, and a `--plugin-path` that names one plugin library file. A directory, two engines, or no engine exits 2.
- hipDNN runtime only. These exit 2: `--validate`, `--oracle`, `--pmc`, `--trace`, `--perf`, `--roofline`, and any `--runtime` other than `hipdnn`.
- `--autotune`, `--fresh-state`, and `--benchmark-work-dir` work.
- Timing settings (`--warmup`, `--iters`, stall gate) and GPU clock samples stay as configured.
- A crash ends the run. Only the last periodic write survives (at most every 10 s, after a graph ends), with `run.complete = false`. Graphs finished after that write are not in the file.
- `run.config.fast` records `--fast`.
- A graph's numbers can depend on graphs that ran before it. Do not compare `--fast` runs with runs without it. See [methodology.md#fast-mode](methodology.md#fast-mode).

## Oracle

`--oracle` compares the OOTB plan with the tuned plan of the same engine. Without it, only OOTB is timed.

- Build path: `create_execution_plan_ext(engine_id, knobs)`, `check_support()`, `build_plans()`.
- Tuned plan: knob `global.benchmarking=1`, set in a child process.
- Build time covers only these three calls. JSON fields: `ootb.build_ms` and `oracle.build_ms`.
- An untimed OOTB build runs before the timed one on every run. The first build in a process pays provider setup and cold-cache reads.
- Tuned runs reuse rankings and MIOpen finds. For a from-scratch search, use a new `--benchmark-work-dir`.
- Warning when `HIPDNN_FORCE_BENCHMARKING` is set. Both plans receive it.
- `--autotune` sets that variable, so `--oracle --autotune` is rejected.
- `environment.selection_env` records relevant variables.

```bash
dnn-benchmark -g graphs/sample_conv_fwd.json --oracle -v -o oracle.json
```

Result fields: [results-schema.md#oracle](results-schema.md#oracle).

## Validation

- `--validate {none,pytorch}`. `pytorch` adds a timed `reference` row, except for Philox forward.
- `--rtol` and `--atol` are dtype-aware. Giving one sets both.
- The timed `reference` row uses the `--pytorch-sdpa-backend` backend.
- Output grading always uses a separate MATH SDPA pass. MATH can exhaust device memory on large graphs.
  - On output-pass failure, the row says `Reference output pass failed` and keeps its timings. A CPU reference is tried.
  - An unavailable explicit backend has no CPU fallback.
- Pass rule: `|actual - expected| <= atol + rtol * |expected|`.
- Dtype tolerances (rtol, atol):

| Dtype | rtol | atol |
|---|---|---|
| bf16 | 3e-2 | 1e-3 |
| fp16 | 1e-3 | 1e-3 |
| fp8 e4m3 | 2^-3 | 2^-9 |
| fp8 e4m3 fnuz | 2^-3 | 2^-10 |
| fp8 e5m2 | 2^-2 | 2^-16 |
| fp8 e5m2 fnuz | 2^-2 | 2^-17 |
| other | 1e-5 | 1e-6 |

- fp8: rtol is one ULP at the bottom of the binade of |expected|. atol is the smallest subnormal.
- e8m0 compares log2 values within (0, 1). `--rtol` and `--atol` apply to those.
- SDPA backward outputs use their own tolerances. fp16: rtol 4e-3, atol 1e-3. bf16: rtol 3e-2, atol 2e-3.

### Reference precision

`--reference-precision {float64,native}`, default `float64`.

- Float64 applies to graphs with a conv node (forward, backward weights). Other graphs use pointwise float64.
- Inputs round to the graph dtype, then widen to float64.
- Fallback: `float64 reference not used (<reason>)`. The reference then uses graph dtypes.
- Recorded as `correctness.reference_precision`.
- Cost: 8 bytes per element. gfx950: 0.09-0.32 s for seven conv graphs. Largest fp32 wgrad peak: 1.45 to 1.83 GiB. Host RSS: +0.06 to 0.2 GiB.
- Tolerances do not change. The reference is not timed.

### SDPA dropout

Dropout validation method: see [methodology.md#sdpa-backward-inputs](methodology.md#sdpa-backward-inputs). Backward setup: [methodology.md#pytorch-sdpa-backward](methodology.md#pytorch-sdpa-backward).

## Config files

`--config FILE` reads a TOML recipe. Precedence: defaults, then the config file, then explicit CLI flags. Relative paths in the file are relative to the file's directory.

```bash
dnn-benchmark --config sample_configs/basic.toml.example -g graphs/sample_conv_fwd.json
dnn-benchmark --config sample_configs/config.toml.example --iters 500
```

Key mapping:

| Config key | CLI option |
|---|---|
| Long option name with `_` for `-` | Same option |
| `version` | None. Must be `1` when present. |
| `graphs` (list of paths) | `--graph`. `s3://` entries stay as written. |
| `tags` (list of `"KEY=VALUE"`) | `--tag` |
| `[[engines]]` tables with `id` and optional `plugin_path` | `--engine` and `--plugin-path` |

- `sample_configs/config.toml.example` lists every key.
- Unknown key, wrong type, or value outside choices: exit 2.
- `[[engines]]` rules:
  - `id` is an engine name, a decimal ID, or a `"0x..."` hex ID.
  - If one entry sets `plugin_path`, all entries must. Top-level `plugin_path` must then be unset.
  - `--engine` or `--plugin-path` on the command line replaces the whole list. Top-level `plugin_path` stays when only `--engine` is given.

## Output

### Console

| Stream | Content |
|---|---|
| stdout | Suite header, one table per graph, legend (once), `-v` blocks, summary line, results path, oracle summary |
| stderr | Progress (`[i/n] name`), engine progress, info lines (kernel selection, tarball extraction, profiling passes), `WARNING:` and `ERROR:` lines, one-time `[metrics:<source>]` |

- `> results.txt` keeps only results. `-q` removes progress and info lines.
- Terminal: `  NAME ...` updates in place. Non-terminal: one complete line per engine.
- Warnings never break a progress line.

Table columns:

| Column | Meaning |
|---|---|
| `engine` | Engine name (hipDNN) or `pytorch` |
| `verdict` | `passed`, `unchecked`, `failed`, `reference`, `skipped`, `error` |
| `kernel_med` | Median device time per launch. `*` = noisy row or outlier. |
| `iqr%` | Interquartile range of kernel samples, as percent of median |
| `submit` | Median host enqueue time |
| `tflops` | From median. `-` when the FLOP count is unknown. |
| `gbps` | GB/s (10^9 bytes/s) from median |
| `vs_best` | `1.00x` fastest row. `ref` marks the reference row. |
| `oracle` | Only with `--oracle`. See [Oracle](#oracle). |
| `note` | Skip or error reason, or first warning. `(+N)` = more warnings. |

- Graph title: file stem, then JSON `name` in parentheses when different. If the file stem is the `graph_id`, the title is the `name` only. Brackets hold the first 12 characters of `graph_id`.
- A graph with no applicable engine shows the hipDNN reason.
- `unchecked` means the row ran without validation. It is not a pass.
- `-v` adds, per row: plugin path, costs (build, first call, row total), timing mode, kernel and submit statistics, clocks before and after, FLOPs, I/O and VRAM, correctness, PyTorch SDPA backend and GPU kernels (`dispatch` lines with `--pytorch-dispatch`), oracle and profiling results, all warnings.

### Result files

- `-o results.json`: full result, schema version 3.
- `-o results.csv`: one line per row, main columns.
- Schema: [results-schema.md](results-schema.md).

The tool checks the output path before the first graph. It writes at most every 10 s during the run and once at the end.

After Ctrl-C or SIGTERM, the file holds completed graphs with `run.complete = false`. On Linux, a run that does not finish the last write 30 s after SIGTERM (for example, blocked in a hung GPU kernel) exits 143 without that write. The file then holds the last periodic write.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | All engine rows ran. No engine row failed validation. All rows skipped also exits 0. |
| 1 | Engine row error, graph error, failed final write (failed periodic write alone does not count), no graph files, no graph matches `--tag`, unreadable tarball, graph store listing or read failure, runtime unavailable at startup (hipDNN, PyTorch, rocKE, reference provider). |
| 2 | Usage error: bad flag, `--tag` without `KEY=VALUE`, store URL without bucket, bad config, option unsupported by the runtime, unknown `--engine`, unwritable output or `--profiling-output-dir`, missing profiler tool. |
| 3 | At least one engine row failed validation. |
| 130 | SIGINT |
| 143 | SIGTERM. On Linux, the run ends within 30 s, also when blocked in GPU code. |

- Precedence: 3 over 1, 1 over 0.
- Only `engine` rows count. The `reference` row never changes the exit code.
- Flag values and combinations are checked before graph lookup. A bad combination exits 2 even when no graph file exists.
- The output path, `--profiling-output-dir`, and profiler tools are checked after graph lookup. A missing graph file exits 1 first.

Renamed or removed flags (usage error names the replacement):

| Old flag | Use |
|---|---|
| `--backend`, `-b` | `--runtime`, `-r` |
| `--emit-trace` | `--trace` |
| `--metrics-tier` | `--metrics` or `--no-metrics` |
| `--cache-dir`, `--hipdnn-cache-dir` | `--benchmark-work-dir` |
| `--oracle-mode` | `--oracle`. `plan` and `exhaustive` are removed. |

## compare

`dnn-benchmark compare A.json B.json` compares two JSON result files. It does not read CSV. Options: `compare --help`.

Rules:

- `speedup = A_median / B_median`. Above 1 means B is faster.
- Graphs join on `graph_id` when both files have the same `schema_version`. A graph that did not load has no `graph_id`. It shows as `graph only in A` or `graph only in B`.
- Schema 2 vs schema 3: `graph_id` values differ. Graphs join on `graph_name`. Stderr: `schema 2 and 3 ids differ; joined by graph name`. A renamed graph shows as only-in-A and only-in-B.
- Mixed schema, duplicate `graph_name`: the name is `ambiguous`. It is not paired.
  - `--json` key `ambiguous` with `count_a` and `count_b`.
  - Table: `ambiguous graph name: NAME (A: n, B: m)`.
  - Stderr: `N graph names appear more than once; mixed-schema results cannot be paired by name, so they are not compared`.
  - Ambiguous names are not in `only_in_a` or `only_in_b`. They do not change the exit code.
- Same schema, duplicate `graph_id`: pairs in order of appearance. Unpaired graphs show as only-in-A or only-in-B. `ambiguous` stays empty.
- `--by engine`: compares engine rows only. Use `--by ref` for reference rows. Rows join on runtime, engine ID, and engine name. Duplicate keys pair in order of appearance.
- `--by best` with validation: selects only `passed` rows. `unchecked` rows are excluded. If no row passes but a `failed` row exists, the result reads `A failed` or `B failed`. A nonpositive median never preempts a positive sibling.
- Pairs with different `timing.mode` (`staged`, `events`, `block`) or `timing.launch_mode` (`raw`, `graph_replay`) leave the geometric mean. Labels: `mixed timing (...)`, `mixed launch (...)`. Use `--allow-mismatch` to keep them.
- A `passed` vs `unchecked` pair leaves the geometric mean. Label: `mixed validation (...)`. Use `--allow-mismatch` to keep it.
- A `null` or nonpositive median, or missing `p25_ms` or `p75_ms`, leaves the geometric mean. Labels: `A/B no time`, `unknown spread`.
- Noise band. A pair is `within noise` when the relative change is at most `max(threshold/100, 2*sqrt(r_A^2 + r_B^2))`, where `r = (p75_ms - p25_ms) / median_ms`. `a_rel_iqr` and `b_rel_iqr` appear in `--json` and `--csv`.
  - Slower beyond the band: `REGRESSION`.
  - Faster beyond the band: `faster`.
- Different `run.config` value: stderr warning. Different `cache_mode`, `timing_block`, or `input_recipe`: comparison stops unless `--allow-mismatch`. The error names the keys.
- No pair enters the geometric mean: stderr `warning: no timings were compared`.
- Exit codes: 0 no regression. 1 regression beyond the band, or lost coverage with `--strict-coverage`. 2 usage error, or unreadable or incompatible input.

```bash
dnn-benchmark -g 'graphs/*.json' -o base.json
dnn-benchmark -g 'graphs/*.json' -o new.json
dnn-benchmark compare base.json new.json
```

ROCm vs CUDA: run `--runtime pytorch -o` on each host. Compare both files on one host.

## Profiling

Each requested pass runs this child process under its profiler:

```text
python -m dnn_benchmarking --internal-profiling-run --graph G --engine E --warmup W --iters 5 --seed S [--plugin-path P] [--input-recipe R] [--cache-mode rotate --rotate-buffers N]
```

- The child does not recurse. It prints nothing on success. Why it skips the timed loop: [methodology.md#profiling-child-process](methodology.md#profiling-child-process).
- Pre-check before the first graph: each profiler exists and can write `--profiling-output-dir`. Failure exits 2.
- A failed pass does not stop the run. The row records `skipped`, `returncode`, and `error_tail` in `extra_metrics`.
- If a pass raises an exception, the row keeps its timed values and gets the warning `profiling failed: <error>`.
- Artefacts: `<profiling-output-dir>/<graph-stem>-<hash6>/<engine-name>/<pass>/`.
  - `<graph-stem>-<hash6>/.source` holds the graph path.
  - Parsed values: `extra_metrics.pmc`, `.trace`, `.perf`, `.roofline`. See [results-schema.md#extra_metrics](results-schema.md#extra_metrics).
- Troubleshooting: [troubleshooting.md](troubleshooting.md).

Defaults:

- `--profiling-output-dir`: `./profiling-output/<utc-timestamp>/`.
- `--profiling-timeout`: 600 s. 0 disables.
- `--pmc all` needs `--pmc-allow-multipass`. It can hang for minutes.
- `--roofline` adds about 3 extra runs.

## See also

- Graph store and workload tags: [graph-store.md](graph-store.md)
- Method and measurement definitions: [methodology.md](methodology.md)
- Build and environment: [setup.md](setup.md)
- Result schema: [results-schema.md](results-schema.md)
- Troubleshooting: [troubleshooting.md](troubleshooting.md)

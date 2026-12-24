# Usage

This page is the reference for the `dnn-benchmark` command. `dnn-benchmark
--help` gives the same options with their defaults. `python -m
dnn_benchmarking` is the same command.

```text
dnn-benchmark -g PATH [PATH ...] [options]
dnn-benchmark --runtime synthetic [options]
dnn-benchmark --config FILE [options]
dnn-benchmark compare A.json B.json [options]
```

## Options

The groups below are the groups in `--help`. A flag with a `--no-` form
(for example `--no-autotune`) sets the value to false. Use this form to
override a config file.

### Input

| Option | Default | Description |
|---|---|---|
| `-g`, `--graph PATH [PATH ...]` | required except for `synthetic` | Graph JSON files, directories, globs, tarballs (`.tar`, `.tar.gz`, `.tgz`, `.tar.bz2`, `.tar.xz`) or graph store prefixes (`s3://BUCKET/PREFIX/`). Quote globs so the shell does not expand them. See [Graph store](#graph-store). |
| `--tag KEY=VALUE` | none | Run only the graphs whose `metadata` has this tag. Repeat the option for more terms: the terms of different keys must all match (AND), and one term of a key is sufficient (OR). Applies to every `--graph` source. |
| `--config PATH` | none | TOML recipe. Explicit CLI flags override its values. See [Config files](#config-files). |

Graphs run in command-line order. The files that one argument expands to
(a glob, a directory or a tarball) run in sorted order. A file that you name
two times runs one time, at its first position. The tool extracts a tarball
to a temporary directory and deletes the directory at the end of the run.
All graphs share one execution path: one graph, a glob and a tarball give
the same output format.

`--tag` reads `metadata.<KEY>` of each graph file. A value can be an array
of tokens or one scalar; the comparison ignores case. A file that is not
valid JSON stays in the list, so that the run reports it as a graph error.
When no graph matches, the run stops with exit code 1.

```bash
# Every headline MoE or matmul graph of the bench_cases source
dnn-benchmark -g s3://therock-dvc/dnn-benchmarking-graphs/ \
  --tag workload=headline --tag source=bench_cases \
  --tag operation=moe --tag operation=matmul
```

### Graph store

`-g s3://BUCKET/PREFIX/` reads a graph store: one JSON object for each
graph, with the tags in its `metadata`. [graph-store.md](graph-store.md)
gives the store rules and the tag vocabulary. The public store is
`s3://therock-dvc/dnn-benchmarking-graphs/`.

1. The tool lists the prefix with anonymous HTTPS requests. It needs no
   credentials and no AWS tools, and it never writes to the store.
2. It downloads only the objects that are new, or whose ETag changed since
   the last run, into `<work>/graph-store/<bucket>/<prefix>/` (see
   [Work directory](#work-directory---benchmark-work-dir)). The first run
   downloads every object, 16 in parallel on kept-alive connections. A later
   run reads only the listing.
3. It retries a request that fails with a connection error, a timeout, 429
   or 5xx, up to 6 attempts with an increasing wait. It does not retry other
   errors, for example 403 or 404.
4. It skips, with a warning, each object whose content does not hash to its
   key, and each name under the prefix that is not an object key.
5. It removes the cached objects that the store no longer lists.
6. It warns about [unfamiliar tags](graph-store.md#3-conventional-tags) on new
   or changed objects. These warnings do not skip objects.
7. `--tag` then selects from the objects.

A listing or download error that remains after the retries stops the run
with exit code 1. The objects that arrived stay in the cache with their
ETags, so the next run downloads only the rest. A directory of
store objects (for example the cache folder, or the `--out` folder of
`tools/sdpa_fwd_to_bwd.py`) is a usual `-g` directory: `--tag` applies to it
in the same way.

### Run

| Option | Default | Description |
|---|---|---|
| `-w`, `--warmup N` | 10 | Untimed launches per engine before the timed loop. The first launch is timed separately as `first_call_ms`. The other launches use the timed-iteration path (same mode and cache flush) and are discarded. At least one launch always runs. |
| `-i`, `--iters N` | 100 | Minimum timed iterations per engine. |
| `--min-time-ms MS` | 0 | Continue until the summed kernel time is `MS` or more. `0` gives exactly `--iters` samples. A cap of `max(10000, --iters)` samples applies. |
| `--cache-mode {warm,cold,rotate}` | warm | `cold` runs a calibrated read-only capacity sweep before each warmup and timed iteration. `rotate` cycles independent I/O buffer sets across launches within a 60% free-VRAM budget (works with `--timing-block`). |
| `--rotate-buffers N` | 0 | Number of rotated I/O buffer sets for `--cache-mode rotate` (`0` = auto-size from active GPU cache capacity and free VRAM, or `>= 2`). |
| `--timing-block N` | 1 | Launches per timed sample. `1` times each launch on its own. `N > 1` uses rocKE block timing: before each sample, `--warmup` untimed launches and a drain; then `N` back-to-back launches in one event pair, recorded as `elapsed / N`. The first sample is discarded. Requires `--cache-mode warm` or `rotate`. |
| `-s`, `--seed SEED` | 0 | Random seed for the input data. The lengths (`seq_len`), the cumulative lengths (`cu_seq_len`) and the ragged offset tables of a graph are the same for the same seed. |
| `--input-recipe {centered,llm,heavy_tail,legacy,zeros}` | centered | Named input distribution recipe. `centered` uses seeded `N(0, 1)` for unconstrained operands (SDPA Q/K in `N(0, d^-0.25)`, SDPA V in `U[0, 1)`, fp16 conv in `U[-1, 1)`, fp32/fp64 conv in `U[0, 1)`, positive `U[0.5, 1.5)` for norm variances/inverse RMS/scales). `llm` uses fitted heavy-tailed model-like distributions. `heavy_tail` uses an outlier mixture. `legacy` uses `U[0, 1)`. `zeros` is a diagnostic zero fill. |

[methodology.md](methodology.md) explains each value.

### Runtime/Selection

| Option | Default | Description |
|---|---|---|
| `-r`, `--runtime RUNTIMES` | hipdnn | `hipdnn` runs engine plugins. `pytorch` runs PyTorch on ROCm or CUDA. `cudnn` runs cuDNN Frontend on NVIDIA. `rocke` launches rocKE SDPA kernels. `aiter` launches AITER SDPA kernels; `aiter:auto` runs only AITER's default. `synthetic` runs [built-in FP32 kernels](#synthetic-runtime). |
| `--synthetic-op OP` | all | Select `conv`, `matmul`, `sdpa`, `norm`, or `batchnorm`. Repeat the option or separate values with commas. |
| `--synthetic-size SIZE` | all | Select `small` or `large`. Repeat the option or separate values with commas. |
| `-e`, `--engine ENGINES` | all discovered | Comma list of engine names, IDs or globs. See [Engine selection](#engine-selection). |
| `--exclude-engine ENGINES` | none | Exclude a comma list of hipDNN engine names, IDs or globs. Repeat to add more. See [Engine selection](#engine-selection). |
| `--knob KEY=VAL[,...]` | none | Comma list of explicit hipDNN knob settings (requires `--engine`). Validated strictly against the engine's exposed knobs. |
| `--sweep-knobs`, `--no-sweep-knobs` | off | Run the unpinned baseline plus every exact candidate knob tuple for each `--engine` (uses candidate enumeration or `--knob-candidates`). |
| `--knob-candidates PATH` | none | JSON file listing exact candidate knob-tuple objects for `--sweep-knobs`. |
| `--plugin-path PATHS` | see below | Plugin directory or plugin library file, or a comma list with one path for each `--engine` entry. A directory loads every plugin library in it; a file loads only that plugin. `--runtime rocke` needs directories. `--fast` needs one library file. |
| `--autotune`, `--no-autotune` | off | Sets `HIPDNN_FORCE_BENCHMARKING=1`: each plan benchmarks its candidate kernels on the first execute and caches the winner in the tuned state of the work directory. See [Kernel selection](#kernel-selection---autotune). |
| `--benchmark-work-dir PATH` | `$DNN_BENCH_WORKSPACE/work`, else `$XDG_CACHE_HOME/dnn-benchmark/work`, else `<system temp dir>/dnn-benchmark-<user>/work` | Work directory for the caches and the kernel-selection state. See [Work directory](#work-directory---benchmark-work-dir). Recorded as `run.config.benchmark_work_dir`. |
| `--fresh-state`, `--no-fresh-state` | off | Runs the command (and its `--oracle` tuned children) on a new, empty selection state in the system temporary directory, removed when the command ends. Use it for cold first-run numbers. See [Work directory](#work-directory---benchmark-work-dir). Recorded as `run.config.fresh_state`. |
| `--fast`, `--no-fast` | off | Benchmark one hipDNN engine with a warm handle. Requires one `--engine` and one plugin library `--plugin-path`. See [Fast mode](#fast-mode---fast). |
| `--pytorch-sdpa-backend {default,flash,math,efficient,cudnn,overrideable}` | default | PyTorch SDPA category. A non-default category is strict: the graph fails if PyTorch cannot use it. GQA and MQA graphs use `enable_gqa` with `default` and `flash`. Other categories get K and V expanded once before timing. See [PyTorch SDPA setup](methodology.md#pytorch-sdpa-setup). SDPA backward graphs run the backward kernel of the selected category (`default`, `flash` or `efficient`); see [PyTorch SDPA backward](methodology.md#pytorch-sdpa-backward). |
| `--pytorch-rocm-fa-library LIBRARY` | none | Preferred ROCm Flash Attention library, for example `ck`. Use with `default`, `flash` or `efficient`. With `default`, PyTorch can still run `math`. |
| `--pytorch-dispatch`, `--no-pytorch-dispatch` | no effect | Compatibility options. PyTorch records dispatch by default. See [PyTorch dispatch record](#pytorch-dispatch-record). |

The cuDNN runtime requires FLOAT `sink_token` and `dSink_token` tensors.
This applies to the sink input in both forward and backward SDPA.
For SDPA backward, cuDNN receives `is_deterministic_algorithm` when the
graph specifies it. A request for determinism does not guarantee an
applicable plan.

When `--plugin-path` is not given, the tool uses
`$ROCM_PATH/lib/hipdnn_plugins/engines`. When `ROCM_PATH` is not set, it uses
the plugin directory of the pip ROCm SDK. The `setup_env.py` activation script
sets `ROCM_PATH`. The engines that a setup build installs, and the SDPA
backward engines of each architecture, are in
[setup.md](setup.md#extra-cmake-defines).

### Validation

| Option | Default | Description |
|---|---|---|
| `--validate {none,pytorch}` | none | Compare each engine output with a PyTorch reference. `pytorch` also adds a timed `reference` row, except for a Philox forward graph (see [SDPA dropout](#sdpa-dropout)). |
| `--rtol TOL` | dtype-aware | Relative tolerance. If you give only `--rtol` or only `--atol`, the value sets both. |
| `--atol TOL` | dtype-aware | Absolute tolerance. |
| `--reference-precision {float64,native}` | float64 | Arithmetic of the reference for convolution graphs. `float64` computes it in float64 from the same inputs. `native` uses the graph data types, as before. See [Reference precision](#reference-precision). |

The timed PyTorch `reference` row is timed on the backend
`--pytorch-sdpa-backend` selects. The outputs that grade hipDNN engines come
from a separate MATH SDPA pass, whatever that option says, so a rerun of the
same graph grades against the same numbers. The row's timing does not measure
that MATH pass. MATH can hold a score array for every query and key pair, for
each batch and head. This can exhaust device memory on large graphs. If the
output pass fails, the row says `Reference output pass failed` and keeps its
timings, and the tool tries a CPU reference. An unavailable explicit backend
does not fall back to the CPU.

The dtype-aware defaults (rtol, atol) follow the output dtype: bf16 (3e-2,
1e-3), fp16 (1e-3, 1e-3), fp8 e4m3 (2^-3, 2^-9), fp8 e4m3 fnuz (2^-3,
2^-10), fp8 e5m2 (2^-2, 2^-16), fp8 e5m2 fnuz (2^-2, 2^-17), any other dtype
(1e-5, 1e-6). An element passes when `|actual - expected| <= atol + rtol *
|expected|`. For fp8, rtol is one ULP at the bottom of the binade of
`|expected|` and atol is the smallest subnormal of the format, so an element
that rounds one ULP the other way still passes. fp8 e8m0 holds only powers of
two, so it compares log2 values (the code distance) with (0, 1): at most one
code step either way (2x or 0.5x). `--rtol` and `--atol` also apply to the
log2 values of e8m0 outputs. fp16 outputs of an SDPA backward node use
(4e-3, 1e-3) and bf16 outputs (3e-2, 2e-3); see
[SDPA backward inputs](methodology.md#sdpa-backward-inputs).
FLOAT SDPA `stats` outputs use an absolute tolerance of `0.004` and no
relative tolerance if Q or K is bf16.
If neither is bf16 and either is fp16, they use the fp16 default.
See `tolerance_for()` in `src/dnn_benchmarking/execution/correctness.py`.

Except for a Philox forward graph, the reference comes from the timed PyTorch
`reference` row on the GPU. That row can fail to run, for example with no GPU
or after a GPU out-of-memory error. Then, without a strict
`--pytorch-sdpa-backend`, the tool computes the reference on the CPU. Before
it does, it estimates the host memory of the CPU reference.
If the estimate is more than 80 % of the available host memory, the tool
does not validate the graph. It prints a warning, and the engine rows of the
graph get the verdict `unchecked` with the reason in `correctness.message`.
These rows do not fail validation (no exit code 3).

If the shared PyTorch reference reports a GPU context fault, the tool records
a graph error and stops the suite. It does not try a CPU reference or run
more engine plans on that graph.

The PyTorch reference does not support forward variable-length attention
with Attention with Linear Biases (ALiBi). Successful default and tuned
plans get the verdict `unchecked`.

A Philox forward graph has no `reference` row: each engine row gets its own
reference (see [SDPA dropout](#sdpa-dropout)).

The PyTorch reference supports grouped matrix multiplication for
Mixture-of-Experts (MoE) graphs. The forward operation supports `NONE`,
`GATHER`, and `SCATTER` routing. Data-gradient graphs use this operation
with transposed expert weights. The backward operation computes weight
gradients for each expert. Both operations use the
`first_token_offset_tensor_uid` input to select active rows.

#### SDPA dropout

`--validate pytorch` validates two forms of SDPA dropout:

- Explicit mask: the graph gives the mask as the input `dropout_mask`
  (`dropout_mask_tensor_uid`) and the scale as the input `dropout_scale`
  (`dropout_scale_tensor_uid`). A backward node can also have the input
  `dropout_scale_inv` (`dropout_scale_inv_tensor_uid`).
- Philox: the engine makes the mask from `dropout_probability` and the
  inputs `seed` and `offset` (`seed_tensor_uid`, `offset_tensor_uid`). The
  optional forward output `rng_dump` (`rng_dump_tensor_uid`) holds the mask
  that the engine used.

A `dropout_probability` of `null` counts as absent. A `dropout_probability`
of 0 without `rng_dump`, `dropout_mask` or `dropout_scale` is no dropout. A
backward graph with `dropout_probability` 0 and no `dropout_mask`,
`dropout_scale` or `dropout_scale_inv` is no dropout, with or without
`seed` and `offset`, as in hipDNN's backward references. The formulas of
the reference are in [Dropout validation](methodology.md#dropout-validation).

The tool fills the dropout inputs as follows:

- `dropout_mask` gets exact 0 and 1 values. The default keep rate (the
  fraction of ones) is 0.9.
- `dropout_scale` is `1 / keep rate`. When the graph JSON gives the value
  of `dropout_scale`, the keep rate is `1 / dropout_scale`.
- `dropout_scale_inv` is the keep rate, unless the graph JSON gives its
  value.
- `seed` and `offset` get nonzero values.
- All dropout values follow `--seed`. They come from a separate random
  generator, so the other inputs keep the values that they have without
  the dropout inputs.

A graph JSON can give a `dropout_scale` value with `1 / dropout_scale`
outside (0, 1]. The `hipdnn` and `pytorch` runtimes then give a graph error
(exit code 1, not 3), with or without `--validate`. The graph gets no rows,
and its `error` starts with `Input data generation failed: `.

An explicit-mask graph gets one reference, as other graphs do.

The tool validates a Philox forward graph only through its `rng_dump` output.
For hipDNN and cuDNN, if the graph does not specify `rng_dump`, the tool adds
a packed FLOAT `[B, Hq, Sq, Skv]` output to a copy of the graph. The copy
serves only the validation run. Timed launches use the original graph.
For each engine row, after the timed loop:

1. The tool fills the `rng_dump` buffer with NaN, zeroes the other
   outputs and runs the engine one more time.
2. The tool checks that each dump value is 0 or 1. The count of ones must
   be within six standard deviations of `(1 - dropout_probability) * n`,
   plus one element (`n` is the dump size). For nonzero dropout, only
   cuDNN gets an allowance of `n / 256` for its 8-bit keep threshold.
   The quantization allowance is zero when dropout is disabled.
   A dump that the engine did not write still holds NaN, so it fails.
   A dump that fails the check fails the row.
3. It builds a reference from the inputs and this dump, and compares the
   other outputs (for example `O`) with it. It does not compare the dump.

Each engine row thus has its own reference, and a Philox forward graph has
no `reference` row. The dump check runs in NumPy, so it needs no PyTorch GPU.
The reference of a row runs on the GPU when PyTorch has one. Without a
PyTorch GPU, or after a GPU out-of-memory error, it runs on the CPU. The
host memory rule above applies: a reference that does not fit gives
`unchecked`. A dump that fails the check still fails the row, because the
check comes first.

The NaN fill and the read of the dump use up to three times the size of
the `rng_dump` buffer in host memory. If that is more than 80 % of the
available host memory, the tool does not run the validation step. The row
gets the verdict `unchecked` with the reason (no exit code 3), and
`--oracle` does not validate its tuned plan.

A graph that specifies `rng_dump` writes it in each timed launch. Only
these timings include the dump write.

With `--oracle`, the tuned child adds a missing dump only after timing.
For hipDNN, this rule also applies when `--autotune` benchmarks kernels.
The tool ignores the FlyDSL dump writer when it compares kernel names.
If the other names do not match the timed plan or are not available, the
tool marks validation `unchecked`. Otherwise, it uses the dump to grade
the tuned outputs.

If the tool cannot add a dense dump, the row gets `unchecked`. This occurs
for ragged or variable-length attention. A plan that does not support the
added dump also gets `unchecked`.

The reference declines these graphs. With `--validate pytorch`, their
engine rows fail (exit code 3) and keep their timings:

- A Philox forward graph whose `rng_dump` is not FLOAT. The message names
  `rng_dump`. The tool declines the graph before the NaN fill. The rows thus
  fail also when a CPU reference or the dump would not fit in host memory.
- Dropout with paged, ragged or variable-length K/V in graphs that specify
  a mask or dump: the PyTorch reference does not implement that combination.
- The other dropout combinations that the hipDNN references also decline
  (see [Dropout validation](methodology.md#dropout-validation)).

The last two kinds can get `unchecked` when a CPU reference does not fit in
host memory.

The PyTorch reference cannot replay the Philox mask for a backward graph.
The backward graph API has no `rng_dump` output. Validation marks successful
default and tuned plans `unchecked`, with no exit code 3.

Other runtimes and options:

- `--runtime pytorch` runs an explicit-mask graph as separate fp32 ops,
  without a PyTorch SDPA call. The row gets a reference warning. The
  PyTorch runtime declines Philox graphs.
- `--runtime rocke` does not run dropout graphs (see
  [rocKE runtime](#rocke-runtime)).
- A strict `--pytorch-sdpa-backend` fails the engine rows of an
  explicit-mask graph, as for attention sinks. The timed `reference` row
  makes no native SDPA call, so the selected backend is unavailable, and a
  strict selection has no CPU fallback.
- The tool validates a Philox forward graph with `rng_dump` whatever
  `--pytorch-sdpa-backend` says. Its per-row reference makes no native SDPA
  call.

Variable-length and ragged SDPA graphs (graphs with `seq_len`, `cu_seq_len` or
ragged tensors) follow these rules:

- A ragged output compares valid positions only. A position at or past the
  length of its batch is not compared, so engines can write any value there.
- A padded (non-ragged) output, including a non-ragged paged output,
  compares every element. hipDNN defines the padding: rows at or past
  `seq_len_q` hold O = 0 and `stats = -inf`, and gradients past a length are
  0. A ragged Q/O over a paged K/V cache (RFC 0014 limitation 9) is ragged,
  not paged, for this rule: it compares valid positions only.
- `correctness.n_total` counts the compared elements. For a ragged output
  this is not the tensor size.
- If the tool cannot serve the layout of a graph, it refuses the graph. The
  graph reports the status `no_engines` and the message names the tensor.
  The exit code stays 0. Examples:
  - an offset table that does not have `B + 1` entries;
  - a ragged tensor that is not an operand of any SDPA node;
  - a ragged K or V operand of a paged node: the page pool itself must stay
    non-ragged, even when Q, O or `stats` is ragged over it;
  - an offset or length tensor that a node computes.
- `cu_seq_len_q_tensor_uid` / `cu_seq_len_kv_tensor_uid` need
  `padding_mask = true` (hipDNN rocm-libraries#14560 Rule 6c); without it the
  graph is refused the same way. A paged graph does not take `cu_seq_len` at
  all: it is refused in the same way, naming the tensor.

In the `stats` output of every SDPA forward node, an infinity in both tensors
with the same sign is equal. This holds for dense graphs too, for example a
bottom-right mask with `Sq > Skv`. A row with no visible key has
`stats = -inf`, or the sink logit when the graph has sink tokens.

#### Reference precision

PyTorch on ROCm runs fp16, bf16 and fp32 convolutions with MIOpen, the same
library that the MIOpen engines use. A native reference can thus have the
same error as the engine under test. With `--reference-precision float64`
(the default), the tool computes a second reference for convolution graphs:

1. It rounds each input to its graph dtype, as the engine sees it.
2. It widens the inputs to float64 without loss and runs the graph in
   float64. PyTorch does not use MIOpen for float64 convolutions.
3. It keeps the float64 result. It does not round it to the output dtype:
   PyTorch converts float64 to fp16, bf16 and fp8 through float32, so that
   cast can round twice.

The tolerances do not change. An output that is correctly rounded to its
dtype is at most 0.5 ULP from the float64 result, and every default tolerance
is wider than 0.5 ULP. `max_abs_diff` and `max_rel_diff` then give the
distance from the exact result.

Scope: graphs with at least one convolution node (forward, backward data or
backward weights) and otherwise only pointwise nodes. Other graphs keep the
native reference. The timed `reference` row does not change: it still times
PyTorch in the graph data types, with MIOpen on ROCm. The float64 pass is not
timed, so speedups against PyTorch (`vs_best`) do not change.

The float64 reference runs on the GPU after the timed `reference` row. If the
timed row cannot run, it runs on the CPU when its host memory estimate fits.
If it fails, for example with a GPU out-of-memory error, the native reference
serves. The `reference` row then gets the note `float64 reference not used
(<reason>); using the graph data types`. Each comparison records its reference
in `correctness.reference_precision`.

Cost: the float64 pass holds float64 copies of the inputs and outputs (8
bytes for each element: 4 times an fp16 tensor, 2 times an fp32 tensor) and
the PyTorch workspace. On a gfx950 GPU, it took 0.09 s to 0.32 s for each of
seven fp16, bf16 and fp32 convolution graphs. On the largest one (fp32 wgrad,
16x3x800x800 input, 7x7 filter), the peak PyTorch allocation of the reference
step went from 1.45 GiB to 1.83 GiB. The float64 copies are on the GPU. The
maximum host RSS of the process grew by 0.06 GiB to 0.2 GiB.

### Comparison

| Option | Default | Description |
|---|---|---|
| `--oracle`, `--no-oracle` | off | Also measure tuned hipDNN, PyTorch and cuDNN plans. Cannot be combined with `--autotune`. See [Oracle](#oracle). |
| `--oracle-timeout SECONDS` | 1800 | Wall-clock limit per tuned child or OOTB PyTorch worker request. A tuned timeout sets `oracle_error` for that row. `0` disables the limit. |

### Output

| Option | Default | Description |
|---|---|---|
| `-o`, `--output PATH` | none | Write the results to `PATH`: CSV when `PATH` ends in `.csv`, else JSON. See [results-schema.md](results-schema.md). |
| `--compact-json`, `--no-compact-json` | off | Write the JSON result without whitespace. By default it is indented by one space. CSV output ignores this option. |
| `-v`, `--verbose`, `--no-verbose` | off | Add a detail block for each engine below each table. |
| `-q`, `--quiet`, `--no-quiet` | off | Do not show progress lines and info messages. Tables, the summary, warnings and errors still show. |
| `--metrics`, `--no-metrics` | on | Adds FLOPs, I/O bytes, TFLOP/s, GB/s, workspace, VRAM and GPU clocks. They do not change the timed numbers. `--no-metrics` disables them. |

### Profiling

Each profiling flag runs the workload again, in a child process under a
profiler, after the timed row completes. The timed numbers do not change.

| Option | Default | Description |
|---|---|---|
| `--pmc {basic,memory,flops,all}` | off | Collect hardware counters with `rocprofv3` (about 30 % extra wall time). `all` requires `--pmc-allow-multipass`. |
| `--pmc-allow-multipass`, `--no-pmc-allow-multipass` | off | Allow `--pmc all`. Multi-pass replay can hang for minutes. |
| `--trace`, `--no-trace` | off | Write a Perfetto kernel and memcpy trace with `rocprofv3`. |
| `--perf`, `--no-perf` | off | Collect CPU cycles, instructions and IPC with `perf stat`. |
| `--roofline`, `--no-roofline` | off | Collect HBM and compute ceilings with `rocprof-compute --roof-only` (about 3 extra runs). |
| `--profiling-output-dir DIR` | `./profiling-output/<utc-timestamp>/` | Root directory for profiler artefacts. With a profiling flag, the tool checks at startup that it can create files there. Without one, the option has no effect and the tool shows a warning. |
| `--profiling-timeout SECONDS` | 600 | Wall-clock limit for each profiler process. `0` disables the limit. |

See [Profiling](#profiling) below.

## Engine selection

`--engine` accepts four forms. You can mix them in one list:

| Form | Example | Meaning |
|---|---|---|
| Name | `MIOPEN_ENGINE_DETERMINISTIC` | Case-sensitive engine name. The tool calculates the ID with 64-bit FNV-1a, as hipDNN does. |
| Hex ID | `0xA258541A6DAA1DE3` | The `engine.id` format of the result file. Values above `0x7FFF...` wrap to a negative signed ID. |
| Decimal ID | `-6748551569128940061` | Signed 64-bit ID. |
| Glob | `hipkernel:Gfx*Attention*` | A case-sensitive pattern over loaded engine names. `*` matches zero or more characters, and `?` matches one character. |

The first three examples select the same engine. A list that starts with a negative
decimal ID needs the `=` form, `--engine=-6748551569128940061,0x1A`: argparse
reads `-e -6748551569128940061,0x1A` as an option and rejects it. A single
negative ID (`-e -6748551569128940061`) works without `=`.

The tool keeps list order and exact duplicates. Use exact duplicates to time
the same engine from two plugin builds:

```bash
dnn-benchmark -g graphs/sample_conv_fwd.json \
  -e MIOPEN_ENGINE,MIOPEN_ENGINE \
  --plugin-path /path/to/build_a/engines,/path/to/build_b/engines
```

If no loaded plugin provides an engine in `--engine`, the run stops with exit
code 2 and names the engine. With a comma list in `--plugin-path`, the tool
checks each engine against its own plugin path before the first graph.

Quote glob patterns so the shell does not expand them:

```bash
dnn-benchmark -g 'graphs/*.json' \
  --engine 'hipkernel:flydsl_*' --exclude-engine 'hipkernel:flydsl_rmsnorm*'
dnn-benchmark -g 'graphs/*.json' --engine 'hipkernel:Gfx*Attention*'
```

Each glob expands in engine name order. An inclusion glob with no match
stops the run with exit code 2 and names the pattern. If a glob overlaps
another selection, the tool keeps the first match. If the matches specify
different plugin paths or knob settings, the run stops with exit code 2.
`run.config.engine_filter` records the expanded IDs before exclusions.

To list the engine names and IDs of a plugin directory, run
`hipdnn_list_engines --plugin-dir <dir>`.

`--exclude-engine` accepts the same forms. Repeat it to add more engines.
The tool removes duplicate IDs in first-seen order.
An excluded engine is not built, timed, tuned or profiled. It adds no result
row. Other runtimes are not affected. The run records the IDs in
`run.config.excluded_engines`.

An exclusion glob with no match does nothing. An exact exclusion that no
loaded plugin provides stops the run with exit code 2. With multiple plugin
paths, any one of them can provide the engine.

An engine cannot be in both lists as an exact selector, even if one uses its
name and the other uses its ID. When either match comes from a glob, the
exclusion takes precedence.

```bash
dnn-benchmark -g graphs/sample_conv_fwd.json \
  --exclude-engine MIOPEN_ENGINE_DETERMINISTIC
```

A `--plugin-path` entry can also name one plugin library file, for example
`.../hipdnn_plugins/engines/libmiopen_plugin.so`. hipDNN then loads only that
plugin, and its handle sets up no other plugin. A path that is neither a
directory nor a file stops the run with exit code 2. `--runtime rocke` reads
the kernel descriptors under the plugin directories, so it rejects a file
(exit code 2), before any runtime starts.

The tables show the engine name. `-v` shows `NAME (0xHEX)`.

## Several runtimes

`--runtime` takes one runtime or a comma list. With a list, each runtime adds
its rows to the same graph, in one process and one result file:

```bash
dnn-benchmark -g s3://therock-dvc/dnn-benchmarking-graphs/ \
  --tag source=rocke --tag operation=sdpa --runtime hipdnn,rocke \
  --validate pytorch --timing-block 50 -o results.json
```

- The runtimes run in the order `hipdnn`, `pytorch`, `cudnn`, `rocke`, `aiter`,
  whatever the typed order. hipDNN loads its HIP runtime before torch does,
  and its rows exist before a later runtime can stop the process.
- All runtimes use the same inputs. `--validate pytorch` gives one reference
  row per graph, and every engine row is checked against it. A Philox
  forward graph is different: see [SDPA dropout](#sdpa-dropout).
- A runtime that cannot run a graph adds no rows and does not change the
  graph status. A graph is `no engines applicable` only when no runtime runs
  it. The message then gives the reason of each runtime.
- When the selection of one runtime fails, the graph is an error, and the
  rows of the other runtimes are kept.
- An option is accepted when one selected runtime supports it. It applies to
  the rows of that runtime only. For example, `-e` and `--oracle` with
  `hipdnn,rocke` select and tune hipDNN engines; the rocKE rows do not
  change. `--validate pytorch` is not accepted when the list has `pytorch`:
  the reference row would time the same PyTorch graph again.
- `run.config.runtime` is the first runtime, and `run.config.runtimes` lists
  all of them (see [results-schema.md](results-schema.md)).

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

The suite reuses one tuned cuDNN process while its environment stays the
same. Each request creates its own handle and plans and releases its graph
buffers and reference mappings before the next graph.

To benchmark both runtimes without correctness checks, use
`--runtime pytorch,cudnn --oracle` and omit `--validate pytorch`.

The translator preserves graph operations, data types and tensor layouts.
It skips operations and attributes that it cannot map, such as resampling
and variance-based batch normalization. The backend can decline additional
graphs on a specific GPU or software version.

With cuDNN 9.24.0 or earlier, the tool skips graphs that chain
`MoeGroupedMatmul` operations. The cuDNN heuristics query can crash if
one grouped matmul uses an output of another, directly or through other
operations. The PyTorch reference can still run. The tool does not apply
this limit to single or parallel grouped matmuls.

For ragged scaled dot-product attention (SDPA), cuDNN binds packed buffers
at the element offsets and strides declared in the graph. Validation reads
the live rows into logical batch order. Ragged statistics must use packed
token-major or head-major strides. A head-major stride must cover the packed
query token range. A layout that fails these requirements skips without
changing the strides or the offset table.
The PyTorch backward reference applies diagonal bounds to each batch's live
query and key lengths.

For layer normalization backward, cuDNN requires saved mean and inverse
variance tensors. When both are present, epsilon does not affect the
backward calculation. Graphs without saved statistics are not translated.
The tensor shapes must agree with `normalized_dim_count`.

## PyTorch runtime

`--runtime pytorch` runs each graph through PyTorch and gives one
`runtime = "pytorch"` row per graph. It uses the same timed loop, output
format and result schema as the hipDNN backend. It runs on ROCm and on CUDA.

Layer normalization backward uses saved mean and inverse variance when both
are present. Otherwise, it recomputes both statistics from the input and
epsilon. When epsilon is absent, it uses `1e-5`.

These options are hipDNN-only. With `--runtime pytorch` alone they stop the
run with exit code 2: `--engine`, `--plugin-path`, `--validate pytorch`,
`--pmc`, `--trace`, `--perf`, `--roofline` and `--autotune`. In a runtime
list they apply to the hipDNN rows (see
[Several runtimes](#several-runtimes)).
`--oracle` is accepted: the PyTorch row gets a tuned run (see
[PyTorch kernel selection](#pytorch-kernel-selection)).

The SDPA options (`--pytorch-sdpa-backend`, `--pytorch-rocm-fa-library`) have
an effect only with `--runtime pytorch` or `--validate pytorch`. Otherwise
the tool shows a warning.

```bash
dnn-benchmark -g graphs/sample_sdpa.json --runtime pytorch \
  --pytorch-sdpa-backend flash --pytorch-rocm-fa-library aotriton
```

`--pytorch-rocm-fa-library` passes the value unchanged to PyTorch
(`preferred_rocm_fa_library`). PyTorch rejects an unknown library and
rejects `ck` if the build or GPU does not support it.
PyTorch can use a different library if the preferred library does not
support an input. With `default`, PyTorch can also fall back to `math`.
Select strict `flash` or `efficient` to prevent a fallback to `math`.
If a timed forward falls back to `math`, the row includes a warning.

### PyTorch dispatch record

PyTorch rows record the scaled dot-product attention (SDPA) backend, the
preferred ROCm Flash Attention library, and GPU kernel names by default.
The tool runs one more launch with `torch.profiler` after the timed loop.
This launch gives no sample. See [Dispatch record](methodology.md#dispatch-record).

```bash
dnn-benchmark -g graphs/sample_sdpa.json --runtime pytorch -o result.json
```

This also applies to timed reference rows from `--validate pytorch`.
With `--oracle`, the tuned child records `oracle.dispatch`.
The legacy flags and the `pytorch_dispatch` recipe key are accepted but
do not change this behavior.

### GPU kernel names for hipDNN and cuDNN

The tool records GPU kernel names by default in `ootb.dispatch.kernels`
for hipDNN and cuDNN. With `--oracle`, the tuned child records
`oracle.dispatch.kernels` for its plan.

```bash
dnn-benchmark -g graphs/sample_conv_fwd.json -o result.json
```

If the profiler cannot record the kernels, the tool keeps the timing
results and adds a row warning. See
[Dispatch record](methodology.md#dispatch-record).

### PyTorch kernel selection

When PyTorch runs (`--runtime pytorch` or `--validate pytorch`), the CLI sets
these PyTorch controls so the PyTorch baseline is not handicapped. The CLI
overwrites any value already in the environment, so the command line is the
only control. The tool prints the settings. When it replaces a different
value from the environment, it shows a warning with the variable, the old
value and the new value. `--quiet` does not hide this warning.

| Setting | Why |
|---|---|
| `PYTORCH_MIOPEN_SUGGEST_NHWC=1` | Without it, the PyTorch MIOpen conv path transposes NHWC graphs to NCHW inside the timed region. |
| `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` | Without it, AOTriton rejects architectures that it marks experimental, and SDPA falls back to a slower backend. |

With `--oracle`, every PyTorch row (the `--runtime pytorch`
row and the `--validate pytorch` reference row) also gets a tuned run: MIOpen
exhaustive conv search (`torch.backends.cudnn.benchmark=True`) and TunableOp
GEMM tuning (`PYTORCH_TUNABLEOP_ENABLED=1`, `PYTORCH_TUNABLEOP_TUNING=1`).

- With kept state, CUDA PyTorch reuses a tuned process. Its convolution
  algorithm cache and TunableOp results stay separate from the OOTB process.
- ROCm PyTorch starts a fresh tuned process for each graph. Consecutive
  MIOpen searches in one process can deadlock.
- Each process uses a temporary TunableOp file. MIOpen can reuse its own
  records under `<work>/tuned/pytorch`, separate from tuned hipDNN.
- With `--fresh-state`, every tuned PyTorch row starts in a fresh process.
  No in-memory selection results carry over.
- The child uses the same timing policy as the OOTB row. On a cache miss,
  the search runs in the untimed first launch.
- The tool does not validate tuned PyTorch outputs. PyTorch rows have no plan
  build, so `build_ms` is `null`.
- `tuning_available` is `true` only when the graph has a convolution or
  matmul node. The child searches no other op, so for example SDPA and
  pointwise graphs report `no-search`.
- `--oracle-timeout` bounds each request. A timeout sets `oracle_error` and
  leaves the OOTB result intact. A failed worker is discarded.
- These settings also apply to the `--validate pytorch` reference kernels.

The tool does not set `MIOPEN_FIND_MODE` or `MIOPEN_FIND_ENFORCE`. Both
runtimes read them. Results record both values, and kept state is separate
for each pair of values.

## rocKE runtime

`--runtime rocke` launches rocKE SDPA forward kernels directly, without
hipDNN. Use it to compare rocKE with hipDNN on the same graphs. The rows use
the same inputs, timed loop, FLOP count and result schema as the hipDNN rows.

Each graph gets these `runtime = "rocke"` rows. The row name is also the
row's `engine.id`:

| Row | Kernel |
|---|---|
| `rocke:<variant>` | One row for each variant that hipDNN ships for `hipkernel:Gfx950AttentionDense` and that runs the graph. `<variant>` is the hipDNN kernel descriptor name, for example `attention_dense.fp16_d128_c1_bm256_bn64.gfx950`. |
| `rocke:auto:<kernel>` | The kernel that rocKE's production dispatcher (`dispatch_attention`) selects. At the pinned rocm-libraries commit this is unified 2D or 3D attention. |

How the variant rows get the hipDNN kernel:

1. The tool reads the installed descriptor files of the
   `hipkernel:Gfx950AttentionDense` engine (`*.ued.json` and `*.kdp.json` at
   any depth under `<plugin path>/arch_content/hip-kernel-provider/<arch>/rocKE/`).
   Each variant records its problem fields and tile (`block_m`, `block_n`),
   and where its code object is: the kpack archive, the archive key, the
   symbol, the SHA-256 and the argument list.
2. The tool makes a rocKE spec from the variant's fields and the graph's
   batch and sequence lengths. Variants with a sliding window or a ragged
   layout do not apply. rocKE's own checks decide whether the variant runs
   the graph, and rocKE computes the launch grid and block. The spec sets
   the `qb_minor` block order, because hipDNN launches every variant on that
   grid and the descriptor does not record the order. The row is an error
   when rocKE's grid differs from hipDNN's (query blocks, query heads,
   batch).
3. The tool reads the code object from the kpack archive with ROCm's kpack
   reader (`librocm_kpack`, the reader that the plugin uses) and launches it
   through rocKE's runtime. It does not compile the variant. It passes each
   argument in the variant's recorded argument list with the value that
   hipDNN passes: the Q, K, V and O pointers, the scale, the batch, the
   sequence lengths and, for kernels that read them at runtime, the query
   and KV head counts. The row is an error when the code object does not
   have the recorded SHA-256, when rocKE's argument list is not the recorded
   one, or when the recorded list has an argument that hipDNN does not bind.
   Each code object loads once per run; later rows that use it reuse the
   module. When several `--plugin-path` directories ship a variant, the
   first one gives its row.

Read the rows as follows:

- The variant row with the tile that hipDNN selects is the parity check. It
  runs the same code object with the same grid as the
  `hipkernel:Gfx950AttentionDense` hipDNN row, so their medians must agree
  within noise. A difference is the cost of the hipDNN launch path.
- The fastest variant row minus the hipDNN row is the loss from hipDNN's tile
  selection.
- The auto row minus the fastest variant row is the loss from the kernels
  that hipDNN does not ship.

Requirements and limits:

- A ROCm build of PyTorch and the rocKE Python packages (`rocke`, `kernels`,
  `builders`, `dispatch`). `setup_env.py` installs them on Linux from the `rocm-libraries`
  checkout that it builds the plugins from.
- Graphs with one `SdpaAttributes` forward node, fp16 or bf16, packed BSHD
  Q/K/V/O, no mask tensor, dropout, statistics output, paging or sliding
  window. A causal mask (top-left or bottom-right) needs
  `seqlen_q == seqlen_kv`, where the two alignments give the same mask. As in
  hipDNN, the deprecated `causal_mask` flag acts as `right_bound = 0` and
  keeps `left_bound` and `diagonal_alignment`. `left_bound = 0` is not
  supported, as in hipDNN.
  An absent `attn_scale_value` is 1.0, as in hipDNN.
- Variant rows need gfx950. The auto row needs gfx942, gfx950 or gfx1250 and
  a causal graph. The auto row is verified on gfx942 and gfx950. It is not
  verified on gfx1250. With `--runtime rocke` alone, a graph that no rocKE
  kernel runs reports `no engines applicable` with the reasons. In a runtime
  list it gets no rocKE rows.
- `build_ms` is the time to get and load the kernel. For a variant row this
  is the kpack read and the module load; a row that reuses a loaded module
  reports the time of the first load. For the auto row it also includes the
  compile and the first launch, because rocKE compiles the unified kernel
  inside its launch call.
- Graphs with `seq_len`, `cu_seq_len` or ragged tensors do not apply. A
  graph is a ragged graph when a tensor sets `ragged_offset_tensor_uid`.
  `seq_len` means the `seq_len_q_tensor_uid` and `seq_len_kv_tensor_uid`
  inputs; `cu_seq_len` means the `cu_seq_len_q_tensor_uid` and
  `cu_seq_len_kv_tensor_uid` inputs.
- `--plugin-path` selects the descriptor directory. With `--runtime rocke`
  alone, these options stop the run with exit code 2: `--engine`, `--oracle`,
  `--pmc`, `--trace`, `--perf`, `--roofline` and `--autotune`.

To compare rocKE with hipDNN, run both runtimes in one run:

```bash
dnn-benchmark -g s3://therock-dvc/dnn-benchmarking-graphs/ \
  --tag source=rocke --tag operation=sdpa --runtime hipdnn,rocke \
  -e hipkernel:Gfx950AttentionDense --timing-block 50 -o both.json
```

`-e` selects the hipDNN engine only; every applicable rocKE row still runs.
Each graph's table lists the hipDNN row and the rocKE rows, and `vs_best`
compares them. Two result files, one for each runtime, also work:
`compare --by best` pairs the fastest rocKE row with the hipDNN row.
`--by engine` does not pair them, because the row key includes the runtime.

## AITER runtime

`--runtime aiter` launches AITER SDPA forward kernels directly, without
hipDNN and without PyTorch's SDPA dispatch. Use it to compare AITER with
hipDNN on the same graphs. The rows use the same inputs, timed loop, FLOP
count and result schema as the hipDNN rows. AITER comes from the `aiter`
submodule of this repository, at the commit that it pins.

Each graph gets these `runtime = "aiter"` rows. The row name is also the
row's `engine.id`:

| Row | AITER entry point | Runs on |
|---|---|---|
| `aiter:auto` | `aiter.flash_attn_func`: AITER selects the backend | gfx90a, gfx942, gfx950; head sizes up to 256 after AITER pads them to a multiple of 8 |
| `aiter:ck` | `aiter.mha_fwd` (CK tile) | head sizes divisible by 8, up to 256 |
| `aiter:asm_v3` | `aiter.fmha_v3_fwd` (assembly) | gfx942 and gfx950, bf16, head sizes 128/128 or 192/128 |
| `aiter:opus` | `aiter.fmha_fwd_bf16_opus_fwd` | gfx950, bf16, head sizes 128/128 or 192/128 |
| `aiter:native_splitkv` | `aiter.mha_fwd_native_splitkv` | gfx942, bf16, head size 64, when AITER's split-KV heuristic splits the KV |
| `aiter:triton` | `aiter.ops.triton.attention.mha.flash_attn_func` | gfx942 and gfx950 |
| `aiter:gluon` | the same function with `backend="gluon"` | gfx950 with Triton 3.6 or later |

AITER selects between its compiled backends with checks inside
`_flash_attn_forward` that a caller cannot reach. The tool repeats those
checks for the graphs that this runtime accepts
(`execution/aiter_sdpa.py`). They follow the pinned AITER commit; a
submodule bump must check them again. `aiter:auto` is AITER's own choice.
On this graph form it takes the first of: native split-KV, OPUS (192/128
only), the assembly kernel when `seqlen_q > 128`, and CK. It pads head
sizes that are not a multiple of 8 inside the timed call. The `aiter:opus`
row also runs the 128/128 OPUS kernel, which `aiter:auto` uses only with
`AITER_ENABLE_FMHA_OPUS=1`.

Read the rows as follows:

- `aiter:auto` is what an AITER user gets from the public API.
- In the default staged timing, the fastest backend row minus `aiter:auto`
  is the loss from AITER's own backend selection. In block or events
  timing, a short kernel's row measures the host launch cost of its entry
  point instead, and the row gets a `host-bound` warning. Compare such rows
  in staged timing.
- `aiter:auto`, `aiter:triton` and `aiter:gluon` allocate their output inside
  the timed call, as their entry points do. The Triton forward also
  zero-fills both the output and the LSE buffer on every call, so
  `aiter:triton` includes two fill kernels. The Gluon forward allocates the
  output without a fill and skips the LSE buffer, so `aiter:gluon` includes
  no fill. The other rows write the graph's output tensor.
- Every row is reported on its own, in the table and as one JSON row with
  `runtime = "aiter"` and `engine.name = "aiter:<backend>"`. The tool does
  not pick a best AITER row; take the fastest one from the JSON, or compare
  an AITER result file with `compare --by best`.

`--runtime aiter:auto` runs only `aiter:auto`, AITER's own selection, for
each graph; it combines with other runtimes like `aiter` does (for example
`--runtime hipdnn,aiter:auto`). `run.config.aiter_rows` records `auto`, or
`all` for `--runtime aiter`; the rows keep `runtime = "aiter"`.

Requirements and limits:

- A ROCm build of PyTorch and the `aiter` package. On Linux with ROCm
  torch, `setup_env.py` fetches the pinned `aiter` submodule and installs it
  (see [setup.md](setup.md)).
- AITER compiles a backend's host module (JIT) the first time the backend
  runs in an install. It takes its ROCm root from `ROCM_HOME`, else
  `ROCM_PATH`, and its compiler from the first `hipcc` on `PATH`. The
  `setup_env.py` environment sets `ROCM_PATH` to the hipDNN prefix, which
  has no HIP runtime to link. So, with the pip ROCm SDK installed, the tool
  sets `ROCM_HOME` to the SDK's devel package (unless `ROCM_HOME` is set)
  and puts the venv's `bin` directory, which holds the SDK's `hipcc`, first
  on `PATH`. The compiled modules stay in the `aiter-jit` directory of the
  venv (`AITER_JIT_DIR`, unless it is set). So `--clean` removes them, and
  each venv compiles against its own torch.
  `build_ms` is the first launch of the row: the compile on a cold JIT
  cache (minutes for a CK module), the module load otherwise. Triton
  compiles each kernel once per process.
- The same graph form as the rocKE runtime: one `SdpaAttributes` forward
  node, fp16 or bf16, packed BSHD Q/K/V/O, no mask tensor, dropout,
  statistics output, paging or sliding window. V and O can have a head size
  other than Q and K (for example 192/128). AITER aligns a causal mask to
  the bottom right, so a top-left causal mask needs `seqlen_q ==
  seqlen_kv`; a bottom-right causal mask runs on any shape. The deprecated
  causal flags follow the rocKE rule above. An absent `attn_scale_value` is
  1.0, as in hipDNN.
- Other arches report `no engines applicable`. With `--runtime aiter` alone,
  these options stop the run with exit code 2: `--engine`, `--plugin-path`,
  `--oracle`, `--pmc`, `--trace`, `--perf`, `--roofline`, `--autotune` and
  `--fast`.
- The gfx1250 assembly and FlyDSL forward kernels, FP8 and the varlen entry
  points have no row.

To compare AITER with hipDNN, run both runtimes in one run:

```bash
dnn-benchmark -g s3://therock-dvc/dnn-benchmarking-graphs/ \
  --tag workload=microbench --tag source=aiter --runtime hipdnn,aiter \
  --validate pytorch -o both.json
```

## Work directory (`--benchmark-work-dir`)

The work directory holds the caches and the kernel-selection state:

```text
<work>/
  cache/                 compile caches, kept: xdg/, miopen-kernels/, comgr/
  ootb/                  OOTB selection state, kept across commands
    hipdnn/              hipdnn-cache/ and miopen-user-db/
    pytorch/             hipdnn-cache/ and miopen-user-db/
  tuned/                 tuned selection state, kept across commands
    hipdnn/              hipdnn-cache/ and miopen-user-db/
    pytorch/             hipdnn-cache/ and miopen-user-db/
  graph-store/           local copy of each graph store prefix, kept
    <bucket>/<prefix>/   (see Graph store)
```

- `--autotune` and a true `HIPDNN_FORCE_BENCHMARKING` select `tuned/hipdnn`
  for hipDNN. The tuned runs of `--oracle` use the respective `tuned/` state.
- When hipDNN runs with PyTorch timing or validation, the suite uses one
  PyTorch worker. It sends validation outputs to the suite as host arrays.
  hipDNN runs in the suite process on its own selection state.
- The tool does not load the old shared databases directly under `ootb/`
  and `tuned/`. Explicit Find settings select a separate `find-<hash>`
  subdirectory under the runtime directory.
- hipDNN can reuse its own Find records, including with `--fast`. Installed
  Find records and caller Find settings still apply. Compile caches are shared.
- `--fresh-state` starts the suite process and OOTB PyTorch worker with
  separate empty selection states. Each tuned hipDNN or PyTorch row gets
  its own empty state. Tuned cuDNN searches again for each row.
- A profiling child (see [Profiling](#profiling)) uses the timed row's
  selection state. It creates no new state.
- The selection state replaces inherited `HIPDNN_CACHE_DIR` and
  `MIOPEN_USER_DB_PATH` values. The compile caches only save time. They fill
  unset variables, and replace inherited values when you give
  `--benchmark-work-dir`.
- A work directory that cannot be created stops the run with exit code 2.

The tool reports the suite process's selection state on stderr, for example
`selection state: hipDNN cache <work>/ootb/hipdnn/hipdnn-cache, ...`.

## Kernel selection (`--autotune`)

A hipDNN engine selects a kernel in one of two ways:

- Default (heuristic): the engine uses the rank-0 kernel of its heuristic.
  The table then measures the heuristic.
- `--autotune`: each plan benchmarks every candidate kernel on its first
  execute and caches the winner. The table then measures the best kernel in
  the kernel set.

With the hipDNN backend the tool states the path on stderr, for example
`kernel selection: heuristic; cache: <work>/ootb/hipdnn/hipdnn-cache`.
This is an info line, so `-q` hides it.

`--autotune` runs on the tuned state of the work directory, which outlives
the command. A ranking that an earlier command saved there serves this run
without a new search, and the tool says so on stderr. To search every
problem again, use `--fresh-state`:

```bash
dnn-benchmark -g 'graphs/*.json' --autotune --fresh-state
```

The tool shows a warning when `HIPDNN_FORCE_BENCHMARKING` is set to a true
value in the environment without `--autotune`.

## Fast mode (`--fast`)

`--fast` benchmarks a single engine. It keeps the hipDNN handle and plugin
loaded between graphs, including for `MIOPEN_ENGINE`.
It does not load PyTorch or record GPU kernel names.
The plan's `dispatch` field is `null`, with no capture warning.
For SDPA backward graphs, the tool uses NumPy to prepare the inputs.

```bash
dnn-benchmark -g 'graphs/*.json' --fast -e MIOPEN_ENGINE \
  --plugin-path "$ROCM_PATH/lib/hipdnn_plugins/engines/libmiopen_plugin.so"
```

The tool does the following:

1. It loads only the plugin library that `--plugin-path` names: the plugin
   that provides the selected engine. hipDNN loads no other plugin. A plugin
   that provides several engines (for example `libhip_kernel_provider.so`)
   still sets up its provider for all of them.
2. It creates one hipDNN handle for the whole run and does not destroy it
   between graphs. The plugin, its provider handle (for example the MIOpen
   handle) and their in-memory caches stay loaded.
3. It primes the engine before the first graph only. Every graph still builds
   its own plan, and `build_ms` is that build.
4. It runs on the OOTB state of the work directory (see
   [Work directory](#work-directory---benchmark-work-dir)): the hipDNN cache
   and the MIOpen user database that every graph shares and that later
   commands reuse. With `--autotune`, it runs on the tuned state. Find
   results thus carry over from graph to graph and from earlier commands.
   MIOpen's find dominates the first call of a convolution: on one gfx1151
   host, 7 convolution graphs took 475 s with an empty database and 46 s
   with the database of an earlier run. In such a warm run, `first_call_ms`
   and the wall time are not comparable with a cold run; `kernel_med` is,
   when the find selects the same kernel. Use `--fresh-state` for a cold
   `--fast` run.
5. With `--autotune`, rankings that an earlier `--autotune` command saved can
   serve this run (see [Kernel selection](#kernel-selection---autotune)).
6. After each graph it frees the plan, the workspace and the input and
   output buffers. The tool builds and allocates these for each graph and
   never reuses them for a later row, so keeping them would only hold VRAM.
   The state that makes later graphs faster (the handle, the plugin, the
   MIOpen caches) stays.

Requirements and limits:

- Give one `--engine` selector and a `--plugin-path` that names one plugin
  library file. The selector must match exactly one engine. A directory
  path or a selector with zero or multiple matches gives exit code 2.
- The hipDNN runtime only. These options stop the run with exit code 2:
  `--validate`, `--oracle`, `--pmc`, `--trace`, `--perf`, `--roofline` and a
  `--runtime` other than `hipdnn`. `--autotune`, `--fresh-state` and
  `--benchmark-work-dir` work. With `--autotune`, each problem is searched at
  most once per work directory: not at all when the tuned state already holds
  its winner.
- The timing settings (`--warmup`, `--iters`, the stall gate) and the GPU
  clock samples stay as configured.
- A crash in the suite process ends the run. Only the last periodic result
  write survives (at most every 10 s, after a graph ends), with
  `run.complete = false`.
- `run.config.fast` records `--fast`. A graph's numbers can depend on
  the graphs that ran before it in the same run (see
  [methodology.md](methodology.md#fast-mode)). Do not compare a `--fast`
  run with a run without it.

## Oracle

`--oracle` measures a tuned plan as well as the OOTB plan. For cuDNN, see
[cuDNN runtime](#cudnn-runtime). For PyTorch, see
[PyTorch kernel selection](#pytorch-kernel-selection). For hipDNN the steps
below apply independently to every engine row.

With hipDNN, `--oracle` rejects a true `HIPDNN_FORCE_BENCHMARKING`: it would
tune the OOTB pass too.

The tool builds the OOTB plan through one timed path:
`create_execution_plan_ext(engine_id, knobs)`, then `check_support()`, then
`build_plans()`. The tuned plan uses the same path in a child process.

| Plan | Knobs | Build time in JSON |
|---|---|---|
| OOTB | none (or user `--knob` settings when given) | `ootb.build_ms` |
| Tuned | `global.benchmarking=1` (merged over user `--knob` settings when given) | `oracle.build_ms` |

The build time covers only those three calls. Graph deserialization, the
operation graph build and the workspace allocation are not timed.

1. Before the timed OOTB build, every run (also without `--oracle`)
   builds the OOTB plan of the engine one time, untimed, and discards it. The
   first build of an engine in a process also pays one-time costs: provider
   setup and, on a cold page cache, the read of the plugin and kernel files.
   Without this build, those costs would go into the OOTB build time only.
   The untimed plan is never executed, so no provider tuning runs.
2. The suite times and validates the OOTB plan on its hipDNN selection state.
3. A fresh hipDNN child primes, builds, and times each tuned plan with the
   same timing settings. A fresh process avoids a known MIOpen deadlock on
   consecutive tuning searches. The child never uses OOTB selection state.
   Without `--fresh-state`, the child can reuse kept tuned records.
   The tuned child validates its outputs against the same reference as the
   OOTB plan. For a Philox graph, the parent validates the tuned plan's
   outputs against a reference that uses its own `rng_dump` (see
   [SDPA dropout](#sdpa-dropout)). With `--cache-mode cold`, the suite releases
   its flush buffer before starting the child.
4. `--oracle-timeout` (default 1800 s) bounds each tuned child. A timeout
   sets `oracle_error` for that row and does not stop the suite.
   After Ctrl-C, the partial file keeps finished graphs and their tuned results.
5. When a tuned run fails the stall gate, in the hipDNN or the PyTorch
   child, the tool measures every row of that graph again without the stall
   gate, the tuned runs included. Both children then time without the stall
   gate, as the OOTB rows do.

On Linux, the PyTorch worker and tuned children share supported GPU
references through interprocess communication (IPC). The tool closes the
shared views and releases the references after each graph. If IPC is not
available, the tool transfers references in NumPy files. If GPU comparison
runs out of memory, the tool compares on the host. Set
`DNN_BENCH_DISABLE_GPU_IPC=1` to use the file transfer path.
If IPC is disabled, unavailable on the platform, or cannot export any
reference, the PyTorch worker returns host references. The OOTB hipDNN
run then uses `hipdnn.DeviceBuffer` instead of PyTorch `cuda` storage.
Graphs that need GPU input generation can still use PyTorch storage.

A tuned build prepares every candidate that the provider can sample, so it is
usually slower than the OOTB build. Providers that support the knob (today the
kernel ingestor and MIOpen) sample their candidates in the first launch of
the tuned plan and keep the fastest. That launch is untimed and goes into
`oracle.timing.first_call_ms`, so the MIOpen search cost is there, not in
`oracle.build_ms`. Both plans then get the same `--warmup` launches. Engines
without the knob ignore it and report `tuning_available: false`.

The `oracle` column shows `OOTB median / tuned median`. A value less than
1.00x is a valid result. The column shows a label instead of a speedup when
no speedup applies:

| Label | Meaning |
|---|---|
| `no-search` | The engine exposes no `global.benchmarking` knob, or the PyTorch graph has no conv or matmul node, so the tuned run re-measured the OOTB plan. |
| `mixed-timing` | The two plans were timed in different modes (`timing.mode`), so their medians do not compare. Both tuned children use the stall-gate state of the run, so a stall-gate fallback does not cause this label. |
| `invalid` | The OOTB or the tuned plan failed validation. |
| `failed` | The tuned run did not produce a result (`oracle_error`). |
| `n/a` | No comparison is available. |

The summary shows the geometric mean of the valid speedups of the engine
rows. The result file does not store the speedup. Divide
`ootb.kernel.median_ms` by `oracle.kernel.median_ms`, and exclude rows with a
failed `correctness` on either side, rows with `tuning_available: false` and
`reference` rows from averages. See
[results-schema.md](results-schema.md#oracle).

The tuned runs use the kept tuned state unless `--fresh-state` is set.
The OOTB plans do not reuse the tuned children's in-memory winners.
Later commands can reuse saved tuned results. Use `--fresh-state` for a
fresh tuned search. The tool rejects `--oracle --autotune` because
`--autotune` sets `HIPDNN_FORCE_BENCHMARKING`.
`environment.selection_env` records the relevant variables.

```bash
dnn-benchmark -g graphs/sample_conv_fwd.json --oracle -v -o oracle.json
```

## Config files

`--config FILE` reads a TOML recipe. The precedence is:
defaults, then the config file, then explicit CLI flags. A relative path in
the file is relative to the directory of the file.

```bash
dnn-benchmark --config sample_configs/basic.toml.example -g graphs/sample_conv_fwd.json
dnn-benchmark --config sample_configs/config.toml.example --iters 500
```

The keys are the long option names with `_` in place of `-`, with these
differences:

| Config key | CLI option |
|---|---|
| `version` | none. Must be `1` when present. |
| `graphs` (list of paths) | `--graph`. A `s3://` entry stays as written. |
| `tags` (list of `"KEY=VALUE"` strings) | `--tag` |
| `exclude_engine` (list of engine names, IDs or globs, with optional commas) | `--exclude-engine` |
| `[[engines]]` tables with `id` and optional `plugin_path` and `knobs` | `--engine`, `--plugin-path` and per-entry knob settings |
| `synthetic_op`, `synthetic_size` (lists of strings, with optional commas) | `--synthetic-op`, `--synthetic-size` |

`sample_configs/config.toml.example` lists every key. An unknown key, a
wrong type or a value outside the choices stops the run with exit code 2.

Rules for `[[engines]]`:

- `id` is an engine name, a decimal ID, a `"0x..."` hex ID or a case-sensitive glob.
- If one entry sets `plugin_path`, every entry must set it, and the top-level
  `plugin_path` must be unset.
- An entry applies its `plugin_path` and `knobs` to each engine it matches.
  Use integers, finite floats or strings for knob values. Quote knob names
  that contain dots. CLI `--knob` overrides those settings by knob name.
  Config engine knobs cannot be used with `--sweep-knobs`.
- `--engine` or `--plugin-path` on the command line replaces the whole engine
  list. A top-level `plugin_path` stays when you give only `--engine`.
- `--engine` replaces `exclude_engine` from the config file. An explicit
  `--exclude-engine` still applies.

```toml
exclude_engine = ["hipkernel:flydsl_rmsnorm*"]

[[engines]]
id = "hipkernel:flydsl_*"

[[engines]]
id = "hipkernel:Gfx*Attention*"
```

## Output

### Console

The tool writes results and progress to different streams:

| Stream | Content |
|---|---|
| stdout | Suite header (host, GPU, ROCm or CUDA version, timing settings), one table for each graph, the legend (one time), `-v` detail blocks, the summary line, the results path, the oracle summary. |
| stderr | Graph progress (`[i/n] name`), engine progress lines, info lines (kernel selection, tarball extraction, profiling passes), `WARNING:` and `ERROR:` lines, and one-time `[metrics:<source>]` diagnostics. |

Thus `dnn-benchmark ... > results.txt` keeps only the results. `-q` removes
the progress and info lines.

On a terminal, an engine progress line shows `  NAME ...` while the engine
runs and completes in place. When stderr is not a terminal, the tool writes one
complete line after each engine. A warning never breaks a progress line.

Table columns:

| Column | Meaning |
|---|---|
| `engine` | Engine name (hipDNN) or `pytorch`. |
| `verdict` | Row verdict: `passed`, `unchecked`, `failed`, `reference`, `skipped` or `error`. |
| `kernel_med` | Median device time per launch, in µs, ms or s. `*` marks a noisy row or an outlier. |
| `iqr%` | Interquartile range of the kernel samples, as a percentage of the median. |
| `submit` | Median host time of the enqueue call. |
| `tflops` | TFLOP/s from the median. `-` when the FLOP count is unknown (a node with no formula). |
| `gbps` | GB/s (10^9 bytes/s) from the median. |
| `vs_best` | Best median of the graph divided by the row median. `1.00x` is the fastest row. `ref` marks the reference row. |
| `oracle` | Only with `--oracle`. See [Oracle](#oracle). |
| `note` | The skip or error reason, or the first row warning other than `noisy:`. `(+N)` shows the number of more warnings. |

Example (MI210, `-g graphs/sample_conv_fwd.json graphs/sample_layernorm.json`):

```text
sample_conv_fwd (sample_conv_fwd_16x16x16x16_k16_3x3)  [c6ab89a41cb4]
  engine                       verdict    kernel_med  iqr%    submit  tflops  gbps  vs_best
  MIOPEN_ENGINE                unchecked   25.44 µs    1.9  11.55 µs    0.74  21.0    1.00x
  MIOPEN_ENGINE_DETERMINISTIC  unchecked   25.60 µs    1.3  11.47 µs    0.74  20.8    0.99x
  kernel_med = median device time per launch (staged stall-gate; cache warm); submit = host enqueue time; vs_best = best
  median / row median; * = noisy

sample_layernorm (sample_layernorm_2x3x4)  [a48a45922921]
  no engines applicable: Failed to get ranked engine ids: No engine configurations available for the graph.

Summary: 2 graph(s), 2 row(s): 0 passed, 2 unchecked, 0 failed, 0 skipped, 0 error(s); 1 graph(s) without engines
```

The graph title is the file stem, then the `name` of the graph JSON in
parentheses when it is different. When the file stem is the `graph_id`, the
title is only the `name`. The value in brackets is the first 12 characters
of the `graph_id`.
A graph with no applicable engine shows the reason from hipDNN.
`unchecked` means that the row ran without validation. It is not a pass.

`-v` adds a block for each row with the plugin path, costs (build, first
call, row total), timing mode, a statistics table for kernel and submit time,
clocks before and after the loop, FLOPs, I/O and VRAM, correctness,
dispatch data when available, oracle and profiling results, and all warnings.

### Result files

`-o results.json` writes the full result (schema version 3). `-o results.csv`
writes one line per row with the main columns. See
[results-schema.md](results-schema.md).

The tool checks the output path before the first graph runs. During the run it
writes the file again at most every 10 seconds, and one last time at the end.
After Ctrl-C or SIGTERM the file holds every completed graph and has
`run.complete = false`. On Linux, a run that has not finished this last write
30 seconds after SIGTERM (for example, blocked in a hung GPU kernel) exits
with code 143 without it. The file then holds the last periodic write.

If a graph reports an unrecoverable fault in the suite's GPU context, the
tool stops the suite. The final file includes that graph and has
`run.complete = false`. The diagnostic names the graph and fault.
Start a new process to run the remaining graphs.

A tuned child fault alone does not stop the suite. The tool records
`oracle_error` and stops only if the parent context check also finds an
unrecoverable fault.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | All engine rows ran. No engine row failed validation. A run where every row is skipped also exits 0. |
| 1 | An engine row error, a graph error, an unrecoverable GPU context fault, a failed final result write (a failed periodic write alone does not count), no graph files found, no graph that matches `--tag`, an unreadable tarball or graph store, or a runtime that cannot start. |
| 2 | Usage error: a bad flag (a `--tag` without `KEY=VALUE`, a store URL without a bucket), a bad config file, an option that the runtime does not support, an unknown `--engine`, an unknown `--knob` ID or wrong `--knob` value type, an unreadable or malformed `--knob-candidates` file, an output path or a `--profiling-output-dir` that cannot be written, or a missing profiler tool. If `-o` is set and a fatal `--knob` fails mid-run, the written file holds the graphs finished so far with `run.complete = false`. Per-graph `--knob` domain or range mismatches skip that row instead. |
| 3 | At least one engine row failed validation. |
| 130 | Interrupted by SIGINT (Ctrl-C). |
| 143 | Interrupted by SIGTERM. On Linux the run ends within 30 seconds, also when it is blocked in GPU code. |

When more than one condition applies, 3 wins over 1, and 1 wins over 0.
Only `engine` rows count: the `reference` row that `--validate pytorch` adds
never changes the exit code.

The tool checks flag values and their combinations before it looks for graph
files. A bad option combination thus exits 2 also when no graph file exists.
The output path, `--profiling-output-dir` and the profiler tools are checked
after the graph files are found, so a missing graph file exits 1 first.

These flags were renamed or removed. The usage error names the
replacement:

| Old flag | Use |
|---|---|
| `--backend`, `-b` | `--runtime`, `-r` |
| `--emit-trace` | `--trace` |
| `--metrics-tier` | `--metrics` or `--no-metrics` |
| `--cache-dir`, `--hipdnn-cache-dir` | `--benchmark-work-dir` |
| `--oracle-mode` | `--oracle`. The `plan` and `exhaustive` modes are removed. |

## compare

`dnn-benchmark compare A.json B.json` compares two JSON result files. It
reads JSON only, not CSV.

| Option | Default | Description |
|---|---|---|
| `--by {best,default,ref,engine}` | best | `best`: fastest usable engine. `default`: first-ranked hipDNN or cuDNN. `ref`: PyTorch reference. `engine`: same engine in both files. |
| `--mode {ootb,tuned}` | ootb | Compare the OOTB or tuned plans. |
| `--hipdnn-vs-pytorch` | off | Compare the PyTorch out-of-the-box (OOTB) baseline in A with hipDNN engines in B. `--mode` selects B's plan only. |
| `--metric {kernel,host}` | kernel | Compare kernel medians or submit medians. |
| `--threshold PCT` | 5 | Regression threshold in percent. |
| `--allow-mismatch` | off | Compare also when `run.config` (`cache_mode`, `timing_block`, `input_recipe`), row timing/launch mode, or validation state differs. |
| `--strict-coverage` | off | Exit 1 if validation failures, incompatible modes, unknown spread, or missing graphs/rows reduce comparison coverage. |
| `--csv` | off | Write CSV to stdout. Not with `--json`. |
| `--json` | off | Write JSON to stdout. Not with `--csv`. |

Rules:

- `speedup = A_median / B_median`. A value more than 1 means B is faster.
- Graphs join on `graph_id` when both files have the same `schema_version`.
  A graph that did not load has no `graph_id`, so it shows as
  `graph only in A` or `graph only in B`.
- A schema 2 file and a schema 3 file have different `graph_id` values for
  the same graph. Compare then joins graphs on `graph_name` and prints the
  warning `schema 2 and 3 ids differ; joined by graph name` on stderr. A
  renamed graph shows as `graph only in A` and `graph only in B`.
- In a schema 2 and schema 3 comparison, a `graph_name` that occurs more
  than once in either file can name different graphs. Compare does not pair
  these graphs. It lists each name in the `ambiguous` key of the `--json`
  output, with the count in each file (`count_a`, `count_b`). The table
  shows `ambiguous graph name: NAME (A: n, B: m)`. Stderr gets the warning
  `N graph names appear more than once; mixed-schema results cannot be
  paired by name, so they are not compared`. These graphs are not in
  `only_in_a` or `only_in_b` and cannot change the exit code.
- When a file has more than one graph with the same `graph_id`, the graphs
  pair in order of appearance. A graph with no partner shows as
  `graph only in A` or `graph only in B`. In a same-schema comparison,
  `ambiguous` is always empty.
- In `--by engine` mode, only engine rows are compared; compare reference
  rows with `--by ref`. Rows join on runtime, engine ID and engine name.
  When a file has more than one row with the same key, the rows pair in
  order of appearance.
- Use `--mode tuned` to compare `oracle` plans instead of `ootb`. Missing
  tuned results are not replaced with OOTB data. If no plan can be compared,
  a failed tuning run can appear as `A error` or `B error`.
- When validation ran on a graph (any engine row has verdict `passed` or
  `failed`), `best` selects only `passed` rows and excludes `unchecked` rows.
  When no passing row exists but a `failed` row exists, `best` reports
  `A failed` / `B failed` rather than `no A/B row`. A nonpositive median never
  preempts a positive-median sibling.
- With `--by best --metric kernel`, if eligible rows for a graph in either run
  use different timing or launch modes, `compare` excludes the graph from the
  geometric mean and reports `mixed timing or launch modes within a run`.
  Use `--by engine` for like-for-like pairs or `--allow-mismatch` to override.
- Pairs whose kernel `timing.mode` (`staged` vs `events` vs `block`) or
  `timing.launch_mode` (`raw` vs `graph_replay`) differ are excluded from the
  geometric mean with label `mixed timing (...)` / `mixed launch (...)` unless
  `--allow-mismatch` is given.
- Pairs where one side is `passed` and the other is `unchecked` are excluded
  from the geometric mean with label `mixed validation (...)` unless
  `--allow-mismatch` is given.
- A row with a `null` or nonpositive median, or missing quartile spread
  (`p25_ms`/`p75_ms`), does not enter the geometric mean (`A/B no time` or
  `unknown spread`).
- A pair is `within noise` when the relative change is not more than
  `max(threshold / 100, 2 * sqrt(r_A^2 + r_B^2))` (within floating-point
  tolerance), where `threshold` is the `--threshold` percent and `r` is
  `(p75_ms - p25_ms) / median_ms` of the compared metric in each file
  (`a_rel_iqr`, `b_rel_iqr` in the `--json` and `--csv` output). A slower B
  beyond that limit is a `REGRESSION`. A faster B is `faster`.
- A different `run.config` value gives a warning on stderr. A different
  `cache_mode`, `timing_block`, or `input_recipe` stops the comparison, unless
  you give `--allow-mismatch`. The error names the keys that differ.
- When no pair enters the geometric mean, the tool writes
  `warning: no timings were compared` on stderr.

Exit codes: 0 no regression (and full coverage if `--strict-coverage` is off),
1 one or more regressions (or lost coverage with `--strict-coverage`), 2 usage
error, a file that cannot be read, has a different schema version or has
malformed rows (missing keys, wrong types), or a gated `run.config` mismatch
without `--allow-mismatch`.
```bash
dnn-benchmark -g 'graphs/*.json' -o base.json
dnn-benchmark -g 'graphs/*.json' -o new.json
dnn-benchmark compare base.json new.json
```

To compare the default hipDNN heuristic choice with cuDNN, collect AMD
results with `--runtime hipdnn --validate pytorch --oracle`, without
`--engine` or `--exclude-engine`. Collect NVIDIA results with the command
in [cuDNN runtime](#cudnn-runtime).
Then choose the plan and comparison:

```bash
dnn-benchmark compare amd.json nvidia.json --by default --mode ootb
dnn-benchmark compare amd.json nvidia.json --by default --mode tuned
dnn-benchmark compare amd.json nvidia.json --by ref --mode tuned
```

`--by default` uses the first-ranked hipDNN row and the cuDNN row. The
pinned hipDNN frontend tries that first-ranked engine by default, but
can try another if its build fails. The comparison does not substitute
another row if the first is missing, fails or has no tuned result.
Use `--by best` to compare the fastest measured engine separately.
Use `--by ref` for PyTorch-to-PyTorch using the reference rows, or `--by
engine` for files collected with `--runtime pytorch` on both hosts.

To compare hipDNN with a separate PyTorch baseline, collect both files
back-to-back on the same node. Put the PyTorch-only baseline in A and the
hipDNN result in B. B can contain other runtimes. For a strict CK Flash
baseline, collect A with `--runtime pytorch --pytorch-sdpa-backend flash
--pytorch-rocm-fa-library ck`.

```bash
dnn-benchmark compare pytorch.json hipdnn.json --hipdnn-vs-pytorch --by default
dnn-benchmark compare pytorch.json hipdnn.json --hipdnn-vs-pytorch --by best --mode tuned
dnn-benchmark compare pytorch.json hipdnn.json --hipdnn-vs-pytorch --by engine
```

The flag uses only PyTorch engine rows in A and hipDNN engine rows in B.
A always uses the OOTB plan. If A has multiple eligible rows, use the
fastest, as in `--by best`. `--by default` uses B's first-ranked hipDNN
engine. `--by best` uses B's fastest eligible hipDNN engine. `--by engine`
pairs each hipDNN engine with the same baseline, regardless of engine name.
In that mode, the summary counts each engine pair separately.

A speedup above 1 means hipDNN is faster. `REGRESSION` means hipDNN is
slower than the baseline beyond the noise band. The timing compatibility
checks still apply. An unchecked PyTorch baseline can pair with a validated
hipDNN row that passed. Failed validation still excludes the pair.
For matching graphs, reversed files give exit code 2. Do not use `--by ref`
with this flag.

If A records a backend, the baseline label shows it, for example
`pytorch[flash/ck]`. A baseline that runs math or a manual attention formula
shows `A not fused`, even if another call in the graph uses fused attention.
This also applies to a strict `math` baseline without a dispatch record.
It does not enter the geometric mean or regression count. With
`--strict-coverage`, this exclusion counts as lost coverage. The JSON
report always includes the boolean `hipdnn_vs_pytorch`.

To compare rocKE with hipDNN, see [rocKE runtime](#rocke-runtime).

## Profiling

Each requested pass runs this child process under its profiler:

```text
python -m dnn_benchmarking --internal-profiling-run --graph G --engine E \
    --warmup W --iters 5 --seed S [--plugin-path P] [--input-recipe R] [--cache-mode rotate --rotate-buffers N] [--knobs-json JSON]
```

The child does not recurse and does not print on success.
[methodology.md](methodology.md#profiling-child-process) tells why the
child does not use the timed loop.

Before the first graph, the tool checks that each requested profiler exists
and that it can create files in `--profiling-output-dir`. If a check fails,
the run stops with exit code 2. A pass that starts but fails does not stop
the run: the row records `skipped`, `returncode` or `error_tail` in
`extra_metrics`. If a pass raises an exception, the row keeps its timed
values and gets the warning `profiling failed: <error>`.

Artefacts go to
`<profiling-output-dir>/<graph-stem>-<hash6>/<engine-name>/<pass>/`. The file
`<graph-stem>-<hash6>/.source` holds the path of the graph. The row stores the
parsed values in `extra_metrics.pmc`, `.trace`, `.perf` and `.roofline`. See
[results-schema.md](results-schema.md#extra_metrics) and
[troubleshooting.md](troubleshooting.md) for how to view the artefacts.

## Check graph files

`tools/check_deserialize.py` checks that graph JSON files load, without a
plan build or a kernel launch:

```bash
# Pure-Python loader only (no hipDNN build required)
python tools/check_deserialize.py --level json --src src graphs

# Full deserialize and operation graph build (needs a built hipDNN)
python tools/check_deserialize.py --level opgraph graphs
```

The script accepts globs, directories and extracted tarball trees. It exits
with a non-zero code on a failure and prints the first failures.

# Result file schema (version 3)

`dnn-benchmark -o PATH` writes one result file. The file is JSON, or CSV when
`PATH` ends in `.csv`. This page describes both formats.

The source of truth is `src/dnn_benchmarking/reporting/suite_results.py`. The
key tuples in that module (`RUN_CONFIG_KEYS`, `PROFILING_KEYS`,
`DISPATCH_KEYS`, `ENVIRONMENT_KEYS`, `END_OF_RUN_KEYS`, `ROW_COLUMNS`) list
the keys below.

## General rules

- Every key in this page is always present. A key that does not apply is
  `null`. Do not test for key presence. The exception is the inside of
  `extra_metrics` objects, where the [extra_metrics](#extra_metrics) table
  marks the keys that can be absent.
- The file is strict JSON. The writer maps `NaN` and infinity to `null`.
- The writer rounds every float to 6 significant digits.
- The file is indented by one space. `--compact-json` writes it without
  whitespace.
- Times are in milliseconds (`_ms`) unless the key name gives another unit.
- `MB` and `GB` in environment key names are binary units: MiB (2^20 bytes)
  and GiB (2^30 bytes). `gbps` in `metrics` is decimal: 10^9 bytes per second.
- The writer replaces the file atomically. A reader never sees a
  half-written file. The file mode follows the umask, as for a file that
  `open()` creates.
- `SuiteResult.load(path)` reads a file. It accepts `schema_version` 2 and
  3, and rejects all other values. It prints a warning on stderr when
  `run.complete` is `false`.

## Top level

| Key | Type | Meaning |
|---|---|---|
| `schema_version` | int | Always `3`. See [Version history](#version-history). |
| `tool` | object | `name` (`"dnn-benchmarking"`) and `version` (package version). |
| `run` | object | How and when the suite ran. See [run](#run). |
| `environment` | object | Machine and software snapshot. See [environment](#environment). |
| `summary` | object | Counts over all graphs. See [summary](#summary). |
| `graphs` | array | One object per graph. See [graph](#graph). |

## run

| Key | Type | Meaning |
|---|---|---|
| `started_at` | string | UTC ISO 8601 time of suite start. |
| `finished_at` | string or null | UTC ISO 8601 time of suite end. `null` for an interrupted or in-progress run. A GPU fault stop records the end time. |
| `complete` | bool | `true` only when every graph ran without an unrecoverable GPU context fault. See [Partial files](#partial-files). |
| `argv` | array of string | The command line. |
| `config` | object | The effective configuration. See [run.config](#runconfig). |

### run.config

| Key | Type | Meaning |
|---|---|---|
| `runtime` | string | The first selected runtime: `hipdnn`, `pytorch`, `cudnn`, `rocke`, `aiter`, or `synthetic`. |
| `runtimes` | array of string or null | Every selected runtime in run order, for example `["hipdnn", "rocke"]` for `--runtime hipdnn,rocke`. `null` in files written before this key. |
| `engine_filter` | array of string or null | Explicit selections as hex engine IDs, after glob expansion but before exclusions. `null` means all discovered engines. |
| `excluded_engines` | array of string or null | Unique excluded hipDNN engine IDs in hex, in first-seen order. `null` when none were excluded. Files written before this key do not have it; read it as `null`. |
| `plugin_paths` | array of string or null | Plugin directories or libraries. Multiple paths for hipDNN follow `engine_filter` after glob expansion. With `--runtime rocke`, the directories supply rocKE descriptors. `null` if no paths apply. |
| `warmup_iters` | int | `--warmup`. |
| `iters` | int | `--iters` (minimum timed iterations). |
| `min_time_ms` | float | `--min-time-ms`. `0` means exactly `iters` samples. |
| `cache_mode` | string | `warm`, `cold` (read-only capacity sweep), or `rotate` (rotating I/O buffer sets). |
| `rotate_buffers` | int | `--rotate-buffers`. `0` = auto-sized when `cache_mode` is `rotate`, else `>= 2`. |
| `timing_block` | int | `--timing-block`. `1` = one launch per sample; `N > 1` = rocKE block timing. |
| `seed` | int | Input data seed. |
| `input_recipe` | string | `--input-recipe` (`centered`, `llm`, `heavy_tail`, `legacy`, or `zeros`); `synthetic` for the built-in generator. |
| `input_recipe_version` | int | Input generator version. Version 2 uses Philox and encoded recipe tables for graph files. `synthetic` keeps version 1. |
| `knobs` | object or null | Explicit `--knob` settings applied to hipDNN engines, or `null`. |
| `engine_knobs` | array of object or null entries, or null | TOML `[[engines]].knobs` maps in `engine_filter` order after glob expansion. `null` when no entry supplies knobs. CLI `knobs` override these maps by key. |
| `sweep_knobs` | bool | `--sweep-knobs`. |
| `validate` | string or null | Reference runtime (`pytorch`), or `null` when validation is off. |
| `rtol` | float or null | `--rtol` as given. When both `rtol` and `atol` are `null`, validation uses dtype-aware defaults. When only one is given, it also sets the other, which stays `null` here; each row's `correctness.rtol` and `correctness.atol` hold the values a comparison applied (see [correctness](#correctness) for rows where none ran). |
| `atol` | float or null | `--atol` as given. `null` follows the same rule as `rtol`. |
| `reference_precision` | string or null | `--reference-precision` (`float64` or `native`). `null` when validation is off. Each row's `correctness.reference_precision` gives the reference that the row met. |
| `oracle` | bool | `--oracle`. |
| `autotune` | bool | `--autotune`. |
| `benchmark_work_dir` | string or null | The work directory. For `synthetic`, `null` when no explicit directory enables the cache. See [usage.md](usage.md#work-directory---benchmark-work-dir). |
| `fresh_state` | bool | `--fresh-state`: the command and its `--oracle` tuned children ran on new, empty selection state, removed at exit. |
| `fast` | bool | `--fast`. Do not compare the numbers of a `--fast` run with a run without it; see [usage.md](usage.md#fast-mode---fast). |
| `hipdnn_default` | bool | `true` for unforced hipDNN selection. Absent means false. |
| `pytorch_stock_env` | bool | `true` when the tool leaves the experimental AOTriton and NHWC switches unset. Absent means false. |
| `raw_samples` | bool | `true` when `kernel.samples_ms` and `host.samples_ms` retain samples in measurement order. Absent means false. Each entry is milliseconds per launch, or `null` for a non-finite sample. |
| `pytorch_sdpa_backend` | string or null | `--pytorch-sdpa-backend`. `null` unless `--runtime pytorch` or `--validate pytorch`. |
| `pytorch_rocm_fa_library` | string or null | `--pytorch-rocm-fa-library`. `null` unless PyTorch is selected. |
| `pytorch_dispatch` | bool or null | `true` when PyTorch runs as a runtime or reference provider. `null` otherwise. Older files can use `false` or omit this key. |
| `aiter_rows` | string or null | `all` for `--runtime aiter`, `auto` for `--runtime aiter:auto`. `null` unless AITER is selected. |
| `synthetic_op`, `synthetic_size` | array of string or null | Explicit synthetic catalog filters. `null` selects all, or the runtime is not `synthetic`. |
| `metrics` | bool | `--metrics`: the always-on probes ran. |
| `profiling` | object | Requested profiling passes: `pmc` (set name or null), `trace` (bool), `perf` (bool), `roofline` (bool). |

## environment

The CLI collects these values one time, at suite start.

| Key | Type | Meaning |
|---|---|---|
| `hostname` | string | Host name. |
| `cpu_model` | string | First `model name` in `/proc/cpuinfo`. |
| `cpu_count` | int | Logical CPUs. |
| `numa_nodes` | int | NUMA nodes in `/sys/devices/system/node`. |
| `total_ram_gb` | float | Host RAM, GiB. |
| `kernel_version` | string | Linux kernel release. |
| `gpu_model` | string | GPU name: from the native driver for `synthetic`, else from PyTorch, amdsmi, or rocminfo if available. |
| `gpu_arch` | string | ROCm gfx target, for example `gfx90a`. For `synthetic` on CUDA, an NVRTC target such as `compute_90`. |
| `gpu_compute_units` | int | Compute units, from amdsmi, or from PyTorch when the process has already imported it. |
| `gpu_hbm_gb` | float | Device memory, GiB. |
| `gpu_pcie_link` | string | PCIe link, for example `16 GT/s x16`. |
| `amdgpu_driver_version` | string | amdgpu driver version. |
| `gpu_power_cap_w` | float | Power cap, W. |
| `gpu_max_sclk_mhz` | float | Maximum shader clock, MHz. |
| `gpu_compute_partition` | string | Compute partition mode. |
| `rocm_version` | string | HIPRTC release for AMD `synthetic` runs. Otherwise the `hip` value from the installed `torch/version.py`, if available. |
| `cuda_version` | string | NVRTC release for NVIDIA `synthetic` runs. Otherwise the `cuda` value from the installed `torch/version.py` for CUDA builds. |
| `cudnn_version` | string | cuDNN version. Set only for a CUDA PyTorch that the process has already imported. |
| `cudnn_frontend_version` | string or null | cuDNN Frontend version when the runtime is loaded. |
| `cudnn_frontend_backend_version` | string or null | Backend version reported by cuDNN Frontend. |
| `hipdnn_version` | string | `hipdnn_frontend.__version__`. |
| `rocm_build_version` | string | The ROCm wheel version that `setup_env.py` installed in `--mode rocm`, for example `10.3.0a20261123`. The tool reads it from `dnn-bench-rocm-build.json` in the venv of the running Python (`sys.prefix`). `null` when the venv has no such record: ROCm came from somewhere else, or setup did not install ROCm PyTorch. See [setup.md](setup.md#rocm-nightly-selection). |
| `rocm_build_date` | string | `YYYYMMDD` build date of that ROCm build, from `rocm-pin.json` or its Quartz `status.json`. `null` without a record, or when Quartz has no `status.json` for the version. |
| `therock_commit` | string | The full TheRock commit of that ROCm build, from `rocm-pin.json` or its Quartz `status.json`. `null` in the same cases as `rocm_build_date`. |
| `rocm_build_untested` | array of strings | The Quartz test suites (`rocm`, `pytorch`) that report no result for the GPU architecture of that ROCm build. `[]` when both suites tested it. `null` when setup read no Quartz `status.json` (for example `rocm-pin.json` or an unknown `--rocm-version`). See [setup.md](setup.md#rocm-nightly-selection). |
| `python_version` | string | Python version. |
| `torch_version` | string | `__version__` of `torch/version.py`. |
| `amdsmi_available` | bool | `true` when amdsmi loads, initializes and exposes at least one processor handle. Without amdsmi or a mapped handle, `gpu_hbm_gb`, `gpu_pcie_link`, `amdgpu_driver_version`, `gpu_power_cap_w`, `gpu_max_sclk_mhz`, `gpu_compute_partition` and all clock values are `null`. |
| `selection_env` | object or null | Suite process kernel-selection environment variables: `HIPDNN_CACHE_DIR`, `MIOPEN_USER_DB_PATH`, `HIPDNN_FORCE_BENCHMARKING`, `HIPDNN_DISABLE_CACHE`, `HIPDNN_DISABLE_EXACT_ENGINE_CACHE`, `MIOPEN_CUSTOM_CACHE_DIR`, `MIOPEN_FIND_MODE`, and `MIOPEN_FIND_ENFORCE`. Each value is a string or `null`. This object excludes worker paths. Older results may have `null`. |

## summary

The writer recalculates the summary from `graphs`. The row counts include
`role == "engine"` rows only. The row counts add up to `rows`.

| Key | Meaning |
|---|---|
| `graphs` | Number of graphs. |
| `rows` | Number of engine rows. |
| `passed` | Rows with verdict `passed`. |
| `unchecked` | Rows with verdict `unchecked`. |
| `failed` | Rows with verdict `failed`. |
| `skipped` | Rows with verdict `skipped`. |
| `errors` | Rows with verdict `error`. |
| `graph_errors` | Graphs with status `error`. |
| `no_engine_graphs` | Graphs with status `no_engines`. |

## graph

| Key | Type | Meaning |
|---|---|---|
| `graph_id` | string or null | Join key. See [graph_id](#graph_id). `null` when the file is not valid JSON. |
| `graph_name` | string | `name` field of the graph JSON. The file stem when the graph has no `name` or does not load. |
| `graph_path` | string or null | Path of the graph file; `null` for built-in synthetic graphs. |
| `operation` | string or null | Built-in synthetic operation. `null` for graph files. |
| `status` | string | `ok`, `no_engines` (no engine applies to the graph) or `error` (graph-level failure). |
| `error` | string or null | Graph-level failure, as `ExceptionType: message`. Discovery failures start with `Engine discovery failed: `. Input specification failures start with `Input data generation failed: `. A failure to fill a row's buffers is recorded on that row, not on the graph. |
| `message` | string or null | Why no engine applies, when `status` is `no_engines`: hipDNN's reason, the unsupported tensor data type, or why the tool cannot serve the layout of a variable-length or ragged SDPA graph (the message names the tensor). The console shows `no engines applicable: <message>`. |
| `input_fingerprint` | string or null | First 12 hexadecimal characters of SHA-256. Version 2 hashes the recipe, version, seed, tensor layout, control values, and generated input samples. It hashes up to 12 KiB of encoded values per data tensor: up to 4 KiB each from the beginning, at regular intervals, and from the end. It does not hash the computed SDPA backward O, `stats`, or dO scale. `null` if the run does not form an input specification. |
| `results` | array | One [row](#row) per attempted engine or reference. With `--validate pytorch`, the benchmark attempts a PyTorch reference even if no engine accepts the graph. Graphs that need a separate reference for each engine's `rng_dump` have no shared reference row. A graph-level failure before row execution can leave the array empty. |

### graph_id

`graph_id` is the geometry hash of the graph: the SHA-256 of the canonical
graph JSON without the top-level `name` and `metadata` keys, as 64 lowercase
hex characters:

```python
geometry = {k: v for k, v in graph.items() if k not in ("name", "metadata")}
canonical = json.dumps(
    geometry,
    sort_keys=True,
    separators=(",", ":"),
    ensure_ascii=True,
    allow_nan=False,
)
graph_id = hashlib.sha256(canonical.encode()).hexdigest()
```

The graph geometry decides the ID. The file name, the file path, the graph
`name` and the tags in `metadata` do not. Only the top-level `name` and
`metadata` are removed; a node `name` is part of the geometry. Use
`graph_id` to join the same graph across result files. A graph that holds
NaN or infinity has no `graph_id`, and its `status` is `error`.

### Synthetic results

`--runtime synthetic` produces one graph for each selected catalog entry.
The [catalog](usage.md#synthetic-runtime) defines the order and shapes.

- `graph_id` is `synthetic:<op>:<size>` and `graph_name` is `synthetic_<op>_<size>`.
- `operation` is `conv`, `matmul`, `sdpa`, `norm`, or `batchnorm`.
- Each graph has one `synthetic` engine row.
- `engine.id` and `engine.name` are `synthetic:hiprtc` and `SYNTHETIC_HIPRTC`
  on AMD, or `synthetic:nvrtc` and `SYNTHETIC_NVRTC` on NVIDIA.
- `engine.version` is the first 12 hex characters of the SHA-256 over the
  module source and the canonical kernel spec. The GPU and compiler do not
  change this value.
- `engine.plan_name` is `synthetic_<op>_<size>_fp32`. The same name is the
  only entry in `ootb.dispatch.kernels`. The other dispatch keys are `null`.
- `ootb.build_ms` includes the function lookup. The first row also includes
  the module compilation or cache lookup and the module load.
- `ootb.workspace_bytes` is `0`. `ootb.correctness` and `oracle` are `null`.
  A successful row has `verdict: "unchecked"`.
- `metrics.flops` and `metrics.io_bytes` come from the catalog, also with
  `--no-metrics`. Fused multiply-add counts as two operations. The SDPA
  formula counts the two matrix products, not the softmax. The LayerNorm
  formula estimates the reductions and affine transform, without `rsqrt`.
  The byte count sums the FP32 input and output tensors once.

### Version history

|Version|Change|
|---|---|
|3|`graph_id` is the 64-character geometry hash. A rename or a `metadata` change keeps it. Also adds `run.config` (`rotate_buffers`, `input_recipe`, `input_recipe_version`, `knobs`, `sweep_knobs`), `graph.input_fingerprint`, `engine` (`plan_name`, `knobs`), `timing` (`launch_mode`, `requested_warmup_iters`, `flush_method`, `flush_bytes`, `rotated_buffers`, `timed_work_notes`), and in-run `metrics.clocks_after` telemetry (`in_run_samples`, `throttle_any`, `power_max_w`, `sclk_min_mhz`, `sclk_max_mhz`).|
|2|`graph_id` is the first 12 hex characters of the SHA-256 of the whole canonical graph JSON, `name` and `metadata` included.|

Older files can omit keys added after their release, including `dispatch`,
`selection` and the cuDNN Frontend version fields. Read absent optional keys
as `null`. `dnn-benchmark compare` joins a version 2 file and a version 3
file on `graph_name`. It treats a missing
`input_recipe` in older files as `"legacy"`. It does not pair a `graph_name`
that occurs more than once in either file, and reports that name as ambiguous.
See [usage.md](usage.md#compare).

## row

| Key | Type | Meaning |
|---|---|---|
| `runtime` | string | `hipdnn`, `pytorch`, `cudnn`, `rocke`, `aiter`, or `synthetic`. rocKE rows use `rocke:<variant>` or `rocke:auto:<kernel>`. AITER rows use `aiter:<backend>`, for example `aiter:auto`. |
| `role` | string | `engine` for a benchmarked engine. `reference` for the timed reference row that `--validate pytorch` adds. |
| `engine` | object | See [engine](#engine). |
| `status` | string | `success`, `error` or `skipped`. |
| `verdict` | string | See [Verdicts](#verdicts). |
| `message` | string or null | Error message or skip reason. |
| `started_at` | string | UTC ISO 8601 time when the row started. |
| `elapsed_s` | float | Wall time of the whole row, seconds: build, priming, timing, validation, oracle and profiling. |
| `metrics` | object | Graph values and GPU state. See [metrics](#metrics). |
| `ootb` | object or null | The default (out-of-the-box) plan. See [plan](#plan). `null` when `status` is `error` or `skipped`. |
| `oracle` | object or null | The tuned plan. See [oracle](#oracle). `null` unless `--oracle` ran for the row and tuning produced a result. |
| `oracle_error` | string or null | Why tuning produced no result. `oracle` is then `null`. |
| `warnings` | array of string | Non-fatal notes. See [Row warnings](#row-warnings). |
| `extra_metrics` | object or null | Profiling results. See [extra_metrics](#extra_metrics). |

### engine

| Key | Type | Meaning |
|---|---|---|
| `id` | string or null | hipDNN engine ID as `0x` plus 16 upper-case hex digits. For rocKE, AITER and cuDNN, the stable row name. `null` for PyTorch. |
| `name` | string or null | Engine name, for example `MIOPEN_ENGINE`. `pytorch` or `cudnn` for those runtimes. |
| `version` | string | Plugin or runtime package version, or `"unavailable"`. For cuDNN, the Frontend version. |
| `plan_name` | string or null | Resolved hipDNN plan or descriptor name when exposed by the provider, else `null`. |
| `knobs` | object or null | Explicit knob tuple applied to this row, or `null` for unpinned runs. |

hipDNN engine IDs are signed 64-bit integers. JSON readers that use
floating-point numbers lose precision above 2^53. For this reason the file
stores the ID as the hex form of its unsigned 64-bit value
(`"0x%016X" % (id & 0xFFFFFFFFFFFFFFFF)`). `--engine` accepts this string.

### plan

`ootb` and `oracle` use the same object, so the default plan and the tuned
plan compare key by key. `oracle` adds the keys in [oracle](#oracle).

| Key | Type | Meaning |
|---|---|---|
| `build_ms` | float or null | CPU build time. For cuDNN this includes validation, heuristic query and plan build, but not workspace allocation or execution. For hipDNN it covers the timed build after priming. For rocKE and AITER see [methodology.md](methodology.md). `null` for PyTorch. Build phases differ by runtime. |
| `timing` | object or null | How the samples were measured (`null` only on an untimed plan object). See [timing](#timing). |
| `kernel` | object or null | Device event span per launch (milliseconds). See [stats](#stats). |
| `host` | object or null | Host submit time per launch (Python callback wall time around enqueue, milliseconds). See [stats](#stats). |
| `workspace_bytes` | int or null | Workspace required by the selected hipDNN or cuDNN plan when metrics are enabled. `0` for `synthetic`. |
| `tflops` | float or null | Graph-normalized rate `metrics.flops / (kernel.median_ms * 1e9)`, in decimal 10^12 FLOP/s. `null` when `metrics.flops` is `null` or `kernel.median_ms` is missing, non-finite, or `<= 0`; `0.0` when `metrics.flops == 0`. |
| `gbps` | float or null | Graph-footprint rate `metrics.io_bytes / (kernel.median_ms * 1e6)`, in decimal 10^9 bytes/s. `null` when `metrics.io_bytes` is `null` or `kernel.median_ms` is missing, non-finite, or `<= 0`; `0.0` when `metrics.io_bytes == 0`. |
| `correctness` | object or null | See [correctness](#correctness). `null` when validation did not run. |
| `dispatch` | object or null | See [dispatch](#dispatch) for profiled plans and [synthetic results](#synthetic-results) for the static kernel name. `null` when capture does not apply, `--fast` is set, or the profiler fails. |
| `selection` | object or null | cuDNN plan provenance. `null` on other runtimes. |

For cuDNN, `selection` contains the source (`heuristic` or `search`),
`plan_name`, zero-based `plan_index`, `plan_count`, `provider` (`backend`
or `frontend`), `engine_id` and `knobs`. The tuned plan also records
`candidates_timed`, `candidates_declined`, `candidates_invalid` (candidates
that failed the reference check before the winner), `search_ms` (total
search wall time, including builds and checks), and `search_timing_mode`.
`first_call_ms` measures only the first call in the final benchmark.

### timing

| Key | Type | Meaning |
|---|---|---|
| `mode` | string | `staged` (stall-gated device event span), `events` (event pair around each launch), or `block` (event pair around `timing_block` back-to-back launches; samples are `elapsed / timing_block`). |
| `timer` | string | `hip` (HIP events), `cuda` (native CUDA events for `synthetic`), or `torch` (`torch.cuda.Event`). |
| `warmup_iters` | int | Untimed launches that actually ran inside `measure()`: priming (and, for torch-driven runtimes — PyTorch, rocKE and AITER — the host-sync probe and its rerun) plus the discarded warmups. Always 1 or more. In `block` mode, also the `--warmup` launches before every sample, the discarded first sample included. See [methodology.md](methodology.md#warmup). |
| `requested_warmup_iters` | int or null | The requested `--warmup` value before adding priming/probe launches. |
| `samples` | int | Number of timed samples behind `kernel` and `host` (`n` below). Equal to `--iters` unless `--min-time-ms` extends the loop. |
| `first_call_ms` | float | Wall time of the first launch inside `measure()` plus a device sync. Includes one-time costs not already paid in `prepare()`. |
| `capped` | bool | `true` when the `max_iters` cap (`max(10000, --iters)`) stopped the loop before `--min-time-ms` was reached. |
| `fallback_reason` | string or null | Why `staged` mode was not used. In `block` mode, set when the enqueue syncs with the host. |
| `launch_mode` | string | `raw` (direct kernel launches) or `graph_replay` (internal HIP graph replay). |
| `flush_method` | string or null | Cache de-warming method applied: `read_sweep`, `zero_fill` (fallback), `rotate`, or `null` in `warm` mode. |
| `flush_bytes` | int or null | Bytes swept per iteration (`cold`) or total bytes across the rotated buffer ring (`rotate`); `null` in `warm` mode. |
| `rotated_buffers` | int | Number of independent I/O buffer sets rotated during timing (`1` when not rotating). |
| `timed_work_notes` | array of string or null | Non-core work included in the timed callback when known (for example `output_allocated`, `head_padding`, `triton_buffer_fills`, `split_kv_scratch`, `varlen_per_batch_copy`). |
| `sample_window_ns` | array of two integers | With `--raw-samples` in staged or events mode, host `time.monotonic_ns()` before the first retained iteration and after the last synchronized iteration. Includes inter-sample gaps and cache flushes. Absent in block mode because warmups repeat between blocks. |

The cache mode and the launches per sample apply to the whole run, so they
are in `run.config` (`cache_mode`, `rotate_buffers`, `timing_block`). See
[methodology.md](methodology.md) for the meaning of each mode.
### stats

`kernel` and `host` use the same object. All values are milliseconds. The
sample count `n` is the plan's `timing.samples`.

| Key | Meaning |
|---|---|
| `p25_ms` | 25th percentile. |
| `median_ms` | Upper median, `sorted(samples)[n // 2]` (the rocKE / Solera definition; always an observed sample). This is the headline value. |
| `p75_ms` | 75th percentile. |
| `samples_ms` | Every sample in measurement order, at full precision. Present only with `--raw-samples`. |

Percentiles use linear interpolation (`numpy.percentile`). The tool does not
remove outliers. The interquartile range (IQR) is `p75_ms - p25_ms`;
`dnn-benchmark compare` builds its noise band from it. The verbose console
(`-v`) also shows the mean, standard deviation, minimum, p95 and maximum; the
file does not store them.

### metrics

| Key | Type | Meaning |
|---|---|---|
| `flops` | int or null | Analytical graph FLOPs for one launch. For an SDPA node with variable lengths, it sums the counts over batches from valid lengths. A paged graph uses the real KV lengths; a packed paged graph with a diagonal mask and no length data returns `null`. `null` when any node has no FLOP formula or lacks tensor dims. A partial count is never reported. |
| `flops_formula_version` | int or null | Version of the analytical FLOP/IO formula set (`2` for graph files, `1` for `synthetic`), or `null` when `flops` is `null`. |
| `io_bytes` | int or null | Graph-footprint bytes across all non-virtual tensors (not a hardware traffic lower bound). A tensor with valid lengths counts only its valid elements. Non-ragged paged K, V, Q and O containers count their full size. |
| `clocks_after` | object or null | GPU telemetry sampled during and right after the default plan's timed loop. See [clocks](#clocks). |

`--no-metrics` sets these values and the plan `workspace_bytes`, `tflops` and
`gbps` to `null`.

#### clocks

amdsmi supplies these values. The object is `null` without amdsmi or a mapped
device handle. A value is `null` when the platform does not report it. The
tool finds the amdsmi device of the run by its PCI address, from PyTorch or
from the loaded HIP runtime. If that fails while `HIP_VISIBLE_DEVICES`,
`ROCR_VISIBLE_DEVICES`, `CUDA_VISIBLE_DEVICES` or `GPU_DEVICE_ORDINAL` is set,
the object and the amdsmi values of `environment` are `null`, and a warning
gives the reason.

| Key | Unit |
|---|---|
| `sclk_mhz` | Post-loop shader clock, MHz. |
| `mclk_mhz` | Post-loop memory clock, MHz. |
| `power_w` | Post-loop socket power, W. |
| `temp_hotspot_c` | Post-loop hotspot temperature, degrees C. |
| `throttle_status` | Post-loop throttle status bit field. `0` means no throttle. |
| `in_run_samples` | Total telemetry samples collected during and after the timed loop. |
| `throttle_any` | `true` if any in-run or post-loop sample reported nonzero throttle status. |
| `power_max_w` | Peak socket power observed across in-run and post-loop samples, W. |
| `sclk_min_mhz` | Minimum shader clock observed across in-run and post-loop samples, MHz. |
| `sclk_max_mhz` | Maximum shader clock observed across in-run and post-loop samples, MHz. |

### dispatch

The tool records one untimed launch after the timed loop. hipDNN, cuDNN, AITER
and PyTorch plans record GPU kernels by default. Only PyTorch plans record
`sdpa_backend` and `fa_library`.
With `--fast`, the tool skips capture and sets `ootb.dispatch` to `null`
without a capture warning.
The tuned child process records `oracle.dispatch` for the tuned plan.
See [methodology.md](methodology.md#dispatch-record).

| Key | Type | Meaning |
|---|---|---|
| `sdpa_backend` | string or null | The PyTorch SDPA backend that the launch called: `flash`, `efficient`, `math`, `cudnn` or `overrideable`. With `--pytorch-sdpa-backend default`, this is the choice of the PyTorch dispatcher. `null` when the launch called no PyTorch SDPA op: the graph has no SDPA node, or the tool computes the attention with its own formula (for example the backward formula of an ALiBi graph). When SDPA calls used different backends, the names are joined with `,` in the order of the first call. |
| `fa_library` | string or null | The preferred ROCm Flash Attention library, `aotriton` or `ck`, when a ROCm launch runs `flash` or `efficient`. `--pytorch-rocm-fa-library` sets the preference. Otherwise, read it from `torch.backends.cuda.preferred_rocm_fa_library()`, where `default` means `aotriton`. PyTorch can use another library if the preferred library does not support the operation. Use `kernels` to see what ran. `null` for other backends or when PyTorch does not expose the preference. |
| `kernels` | array of string or null | The distinct GPU kernel names of the launch, in the order of the first launch of each. Input fills, warmup launches, cache flushes, copies and the setup of the first call are not included. `null` when the profiler recorded no kernel (the row then has a warning). |
### correctness

| Key | Type | Meaning |
|---|---|---|
| `match` | bool or null | `true` when every output is within tolerance. `false` on a mismatch, or when validation was requested but no usable reference exists (`message` gives the reason). `null` when no comparison ran, also when the tool skipped validation because the CPU reference would not fit in host memory (`message` gives the estimate). |
| `rtol` | float | Relative tolerance applied, the largest over outputs. For `fp8_e8m0` outputs it applies to log2 values. When no comparison ran (`match` is `false`, `message` is set and `n_total` is `null`), this is `--rtol` when given, else the fp32 default 1e-5, not the tolerance of the output dtype. |
| `atol` | float | Absolute tolerance applied, with the same rules as `rtol`. When no comparison ran, this is `--atol` when given, else 1e-6. |
| `max_abs_diff` | float or null | Largest absolute difference over all outputs. |
| `max_rel_diff` | float or null | Largest `\|actual - expected\| / \|expected\|` over all outputs, taken only over elements with `\|expected\| > atol`. `0.0` when no element qualifies, so a mismatch against a near-zero reference can show `0.0` with `n_mismatch > 0`. Use `match` and `n_mismatch` for pass or fail. |
| `n_mismatch` | int or null | Elements outside tolerance, summed over outputs. |
| `n_total` | int or null | Elements compared, summed over outputs. For a ragged output (SDPA with `ragged_offset_tensor_uid`), only the positions inside the length of each batch count. |
| `worst_output_uid` | int or null | Tensor UID of the output with the largest difference. |
| `reference_precision` | string or null | Arithmetic of the reference that the outputs were compared with: `float64` (a float64 computation from the same inputs, not rounded to the output dtype) or `native` (the graph data types). `native` for graphs outside the float64 scope, for `--reference-precision native`, and when the float64 reference failed. `null` when no comparison ran. See [Reference precision](usage.md#reference-precision). |
| `message` | string or null | Why `match` is `false` or `null`. |

### Row warnings
`warnings` holds short notes. The console table shows the first non-noise note
in the `note` column (`noisy:` warnings are indicated by `*` on `kernel_med`
and printed in full under `-v`). The runner adds these notes after the default
plan's timed loop. Paths are relative to the row:

| Note | Condition |
|---|---|
| `noisy: IQR x% of median` | `(ootb.kernel.p75_ms - ootb.kernel.p25_ms) / ootb.kernel.median_ms` is more than 0.05 and `ootb.timing.samples` is 10 or more. |
| `outlier: max Nx median` | The slowest sample is more than 2 x `ootb.kernel.median_ms`. |
| `timer resolution: zero or nonpositive sample(s)` | One or more timed samples were `<= 0` ms. |
| `capped at max_iters` | `ootb.timing.capped` is `true`. |
| `host-bound: submit is x% of kernel_med in <mode> timing; ...` | `ootb.timing.mode` is `block` or `events`, and `ootb.host.median_ms` is 0.9 x `ootb.kernel.median_ms` or more. |
| `<mode> timing: <reason>` | `ootb.timing.fallback_reason` is set. `<mode>` is `events` or `block` (`ootb.timing.mode`). stderr also shows the same text one time per process. |
| `throttled` | `metrics.clocks_after.throttle_status` is nonzero or `metrics.clocks_after.throttle_any` is `true`. |
| `profiling failed: <error>` | A profiling pass raised an exception. The timed values stay in the row. |
| `dispatch not recorded: <reason>` | The [dispatch](#dispatch) capture failed (`ootb.dispatch` is `null`), or the profiler recorded no GPU kernel (`ootb.dispatch.kernels` is `null`). The tool keeps the timed values and writes at most one dispatch notice per process. |
| `tuned run: dispatch not recorded: <reason>` | The same failure in the tuned child process, for `oracle.dispatch`. |
| `PyTorch SDPA: default dispatch fell back to math` | A timed PyTorch forward used the math backend for at least one call. |
| `PyTorch SDPA: the forward runs as a manual fp32 formula` | A timed PyTorch forward uses a manual formula for an attention sink or dropout mask. |
| `PyTorch SDPA: no fused backward kernel applies ...` | A timed PyTorch backward uses the manual fp32 formula. |
| `float64 reference not used (<reason>); using the graph data types` | `reference` row only. The float64 reference failed or did not fit in memory, so the engine rows of the graph met the native reference. |

The tool never removes samples because of a warning.
`compare --hipdnn-vs-pytorch` excludes baselines with the above SDPA
warnings from the geometric mean and regression count.

### oracle

`oracle` is `null` unless `--oracle` ran for the row and the
tuned run produced a result. When the tuned run fails, `oracle_error` gives
the reason and `oracle` is `null`.

`oracle` is a [plan](#plan) object for the tuned run, with one key added:

| Key | Type | Meaning |
|---|---|---|
| `tuning_available` | bool | hipDNN: the engine exposes `global.benchmarking`. PyTorch: the graph contains a convolution or matmul. cuDNN: more than one candidate completed search timing. |

- hipDNN rows: the tuned plan is a second plan of the same engine, built with
  `global.benchmarking=1` right after the OOTB plan. Its first launch samples
  the candidates, so `oracle.timing.first_call_ms` holds the search cost.
- PyTorch rows: the tuned run comes from a child process (MIOpen exhaustive
  conv search and TunableOp). `build_ms` and `correctness` are `null`.
  `dispatch` is the record of the child process.
- cuDNN rows: the lowest measured candidate median among plans that pass
  the available reference check selects the winner. The tool reports only
  that plan, remeasured with the run's timing policy.

The file does not store a speedup. Use `ootb.kernel.median_ms /
oracle.kernel.median_ms`. Do not report a speedup when either `correctness`
failed. Keep rows with `tuning_available: false` and `reference` rows out of
averages.

### extra_metrics

`extra_metrics` is `null` unless a profiling flag is set. It has one key for
each requested pass: `pmc`, `trace`, `perf` and `roofline`. Each pass runs
in a separate child process. See [usage.md](usage.md#profiling) and
[troubleshooting.md](troubleshooting.md#viewing-profiling-artefacts).

A pass that cannot complete does not stop the run. Its object then has one or
more of these keys: `skipped` (reason), `returncode`, `error_tail` (last 40
lines of tool output), `warnings`, `unexpected_error`.

| Pass | Keys on success |
|---|---|
| `pmc` | `set`, `arch`, `counters_requested`, `db_path`, `per_kernel`. `arch_narrowed_to_fallback` is `true` when `--pmc all` used the fallback set. |
| `trace` | `format` (`pftrace`), `path`. |
| `perf` | `scope` (always `process_total`), `cycles_user`, `instructions_user`, `ipc_user`, `cycles_kernel`, `instructions_kernel`, `task_clock_ms`, `context_switches`, `page_faults`, `kernel_perf_paranoid`, `binary`. Optional: `csv_path` (only when perf wrote its CSV), `binary_substituted`, `kernel_events_skipped_reason`. |
| `roofline` | `roofline_csv` and `workload_path` only when `roofline.csv` was produced; `sysinfo_csv` only when `sysinfo.csv` was produced. At least one of the two is present. |

`pmc.per_kernel` maps each kernel name to one object:

```json
{"dispatches": 15, "counters": {"SQ_WAVES": 1024.0}, "l2_hit_rate": 0.91}
```

`counters` holds the mean value per dispatch. `l2_hit_rate` is present only
when the set has `TCC_HIT` and `TCC_MISS` counters. The child process also
launches input-fill and warmup kernels. Use `dispatches` and the kernel name
to find the engine kernel.

`perf` counts cover the whole child process: interpreter start, imports,
plugin load, graph build, warmup and the loop. Do not compare them with
per-launch times.

## Verdicts

`verdict` is one label per row. The console, the summary and `compare` use
it.

| Verdict | Condition |
|---|---|
| `error` | `status` is `error`. |
| `skipped` | `status` is `skipped`. |
| `reference` | `role` is `reference` and the row ran. |
| `failed` | Validation found a mismatch, or validation was requested but no usable reference exists. |
| `passed` | Validation ran and every output is within tolerance. |
| `unchecked` | The row ran, but no validation result exists. This is not a pass. Validation that the tool skipped because of the host memory estimate also gives `unchecked`. |

The checks apply in the order of the table. The CLI exit code follows from the
verdicts of the `engine` rows; `reference` rows do not count. See
[usage.md](usage.md#exit-codes).

## Partial files

With `-o`, the CLI writes the file while the suite runs:

1. It checks that the output path is writable before the first graph. If it
   is not, the CLI stops with exit code 2.
2. After a graph completes, it writes the file again when 10 s or more have
   passed since the last write.
3. It writes the file one last time when the run ends, also on an error or an
   interrupt.

A failed write in step 2 prints an `ERROR` line on stderr, and the run goes
on. When the last write succeeds, the exit code still follows the verdicts.
A failed last write gives exit code 1, unless an engine row failed
validation, which gives 3 (see [usage.md](usage.md#exit-codes)).

A file from steps 2 and 3 of an unfinished run has `run.complete = false` and
`run.finished_at = null`. It holds every graph that completed. After SIGINT
(Ctrl-C) the exit code is 130. After SIGTERM the exit code is 143. A second
Ctrl-C or SIGTERM during the last write is ignored, so the file is not cut
short.

A CSV file uses the same schedule, but it has no `complete` column. Use JSON
when you must detect a partial run.

## CSV format

A `.csv` path writes one line per row with these columns (`ROW_COLUMNS`):

| Column | Source |
|---|---|
| `gpu_arch` | `environment.gpu_arch` |
| `graph_name` | `graph.graph_name` |
| `graph_id` | `graph.graph_id` |
| `runtime` | `row.runtime` |
| `role` | `row.role` |
| `engine_id` | `row.engine.id` |
| `engine_name` | `row.engine.name` |
| `status` | `row.status` |
| `verdict` | `row.verdict` |
| `kernel_median_ms` | `row.ootb.kernel.median_ms` |
| `kernel_iqr_pct` | `100 * (row.ootb.kernel.p75_ms - row.ootb.kernel.p25_ms) / row.ootb.kernel.median_ms` |
| `host_median_ms` | `row.ootb.host.median_ms` |
| `samples` | `row.ootb.timing.samples` |
| `timing_mode` | `row.ootb.timing.mode` |
| `cache_mode` | `run.config.cache_mode` |
| `timing_block` | `run.config.timing_block` |
| `seed` | `run.config.seed` |
| `tflops` | `row.ootb.tflops` |
| `gbps` | `row.ootb.gbps` |
| `workspace_bytes` | `row.ootb.workspace_bytes` |
| `max_abs_diff` | `row.ootb.correctness.max_abs_diff` |
| `message` | `row.message` |

A graph with no rows gives one line. That line has the graph status in
`status` and the graph `error` or `message` in `message`.
If no engine accepts a graph and the benchmark attempts a PyTorch reference,
the CSV has only the `reference` row. It does not include the graph status.

`dnn-benchmark compare` reads JSON only. It stops with exit code 2 on a CSV
file.

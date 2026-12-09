# Troubleshooting

## SDPA graph deserialization

Some stored forward SDPA graphs use `"UNSET"` for `mma_core_mode`.
Before hipDNN deserialization, dnn-benchmarking changes this value to `"unset"`
in memory. The graph file and other enum values remain unchanged.
This is an interim workaround for
[rocm-libraries PR 16951](https://github.com/ROCm/rocm-libraries/pull/16951).
Remove it when hipDNN accepts the upper-case spelling.

## cuDNN Frontend on NVIDIA

If `--runtime cudnn` fails at startup, use a CUDA build of PyTorch with a
visible NVIDIA GPU and run `setup_env.py --mode cuda`. Check that
`cudnn_frontend_backend_version` matches the intended library. A different
`libcudnn` on `LD_LIBRARY_PATH` can override the backend bundled with PyTorch.

If `timing.mode` is `events`, read `timing.fallback_reason` and stderr.
Do not compare that result with `staged` results as equal device spans.

On the target NVIDIA GPU, run the gate and execution checks before using
the results for cross-vendor comparisons:

```bash
pytest -q tests/integration/test_cudnn_cuda.py -m cuda
```

The checks exercise the mapped signal, device watchdog, output validation,
and both runtimes' OOTB and tuned rows. The deviceless tests do not prove
the driver can run the gate or that any plan runs on a particular GPU.

## Using ROCm libraries from the venv

Prefer the venv ROCm SDK libraries first to avoid LLVM symbol mismatches:

```bash
export LD_LIBRARY_PATH=$PWD/.venv/lib/python3.12/site-packages/_rocm_sdk_core/lib:\
$PWD/.venv/lib/python3.12/site-packages/_rocm_sdk_libraries_gfx90X_dcgpu/lib:\
$PWD/.venv/lib/python3.12/site-packages/triton/backends/amd/lib:\
$LD_LIBRARY_PATH
```

You can make this venv-agnostic by resolving `site-packages` at runtime:

```bash
VENV_SITE=$(python - <<'PY'
import site
print(site.getsitepackages()[0])
PY
)
export LD_LIBRARY_PATH=$VENV_SITE/_rocm_sdk_core/lib:\
$VENV_SITE/_rocm_sdk_libraries_gfx90X_dcgpu/lib:\
$VENV_SITE/triton/backends/amd/lib:\
$LD_LIBRARY_PATH
```

## What each profiling source needs

`setup_env.py` prints this as a `Profiling sources:` block at the end of
a run; the table is what it is checking and how to close each gap.

| Source | Needs | Provided by |
| --- | --- | --- |
| `--pmc`, `--trace` | `rocprofv3` from the **same** ROCm as torch | The rocm-sdk wheels. Never mix a system `/opt/rocm` profiler with wheel-ROCm torch: the profiler injects the system LLVM runtime and the workload dies loading `libamd_comgr.so.3` |
| `--perf` | a **runnable** `perf`, and either `/proc/sys/kernel/perf_event_paranoid <= 1` or `CAP_PERFMON`/`CAP_SYS_ADMIN` for kernel events | Host, not the venv: `apt install linux-tools-$(uname -r)`. Distro `perf` is a wrapper that exits 2 when no linux-tools matches the running kernel — routine in a container. When that happens the run falls back to an installed build from `/usr/lib/linux-tools*` and records `binary` + `binary_substituted` in the slice, so counters from a foreign-kernel perf are always labelled as such. The paranoid sysctl is not namespaced, so a container reads the host's value; a root/privileged container bypasses it by capability and still records `cycles:k` |
| `--roofline` | `rocprof-compute` **paired with the ROCm whose `rocprofv3` it drives** | The `rocprofiler-compute` system package. Deliberately absent from the wheel-only Docker image: pulling it in means adding a second ROCm install, which is the mismatch above. A hand-installed copy is not a shortcut — rocprofiler-compute 3.3.0 against ROCm 7.15 dies on `$ROCM_PATH/share/rocprofiler-sdk/counter_defs.yaml`, which that ROCm does not ship. Note it also clears the whole `-p` directory it is given, so never point it at a directory holding other artefacts |

Before the first graph, dnn-benchmarking checks that each requested
profiler exists and that it can create files in `--profiling-output-dir`.
The default directory is `./profiling-output/<utc-timestamp>/`, and the
startup check tests its root `./profiling-output`. If a check fails, the run stops with exit
code 2 and names the problem. A profiler that starts but fails is not
fatal: the row records a `skipped` reason (or `returncode` and
`error_tail`) in `extra_metrics` and the benchmark continues. If a pass
raises an exception, the row keeps its timed values and gets the warning
`profiling failed: <error>`.

## Profiling integration tests

The profiling smoke tests in `tests/integration/test_profiling.py`
(`--pmc`, `--trace`, `--perf`, `--roofline`) plus the combined
`test_combined_pmc_perf_roofline_merge_into_one_extra_metrics` are
**double-gated**: each carries a pytest marker (`rocprofv3`, `perf`, or
`rocprof_compute`) AND an inline binary/host probe that calls
`pytest.skip` when the precondition isn't met. Strict payload tests also
carry `profiling_strict` and are skipped unless pytest is run with
`--profiling-strict`.

### Running them locally

On a host with `/opt/rocm/bin/rocprofv3`, `perf` and
`rocprof-compute` installed:

```bash
# Single sources — the `not perf and not rocprof_compute` exclusions
# matter: the combined-source smoke also carries the `rocprofv3`
# marker, so the bare `-m rocprofv3` form would collect it and demand
# perf + rocprof-compute too.
pytest -m "rocprofv3 and not perf and not rocprof_compute" tests/integration/test_profiling.py
pytest -m "perf and not rocprofv3 and not rocprof_compute" tests/integration/test_profiling.py
pytest -m "rocprof_compute and not rocprofv3 and not perf" tests/integration/test_profiling.py

# Combined-source smoke (requires all three binaries + paranoid<=1)
pytest -m "rocprofv3 and perf and rocprof_compute" tests/integration/test_profiling.py
# Strict payload tests — require real profiler artifacts, not just
# error/skip diagnostics. Run only on a known-good profiling host.
pytest --profiling-strict -m profiling_strict tests/integration/test_profiling.py
```
`perf` needs `apt install linux-tools-generic`. User-space counters
(``cycles_user``, ``instructions_user``, ``ipc_user``) collect on a
default host without privileges. Kernel-space counters
(``cycles_kernel``, ``instructions_kernel``) additionally require
``sudo sysctl kernel.perf_event_paranoid=1``; without it they record
as ``None`` and the slice carries ``kernel_events_skipped_reason``.

### CI

CI does **not** currently run these — they require a GPU runner. Until
one is wired up, the gate is: anyone touching
`metrics/profiling_orchestrator.py`, `metrics/rocprof_pmc.py`,
`metrics/rocprof_trace.py`, `metrics/perf.py`, or `metrics/roofline.py`
should run the relevant marker-gated tests manually on a gfx90a or
gfx942 host before merging. Tracking a nightly GPU runner job is
follow-up work, not a blocker.

### Tuning the profiling subprocess timeout

Every external profiler invocation (rocprofv3 PMC, rocprofv3 trace,
perf stat, rocprof-compute) is capped at a per-process
wall-clock budget. A wedged child surfaces as
`extra_metrics["<source>"]["skipped"] == "<tool> timed out after Ns"`
(for example `rocprofv3 timed out after 600s`) instead of blocking the
entire suite.

Default is **600 s (10 min)** per subprocess. Override via
`--profiling-timeout SECONDS`:

```bash
# Bump to 30 min for genuinely-long workloads (large convs under
# multi-pass PMC replay on a slow host).
python -m dnn_benchmarking --profiling-timeout 1800 ...

# Disable the timeout entirely (not recommended — a wedged
# subprocess will hang the suite indefinitely).
python -m dnn_benchmarking --profiling-timeout 0 ...
```

The budget applies *per subprocess*, not per suite — a four-source
`--pmc basic --trace --perf --roofline` invocation can
spend up to 4 × the budget under the worst case.

`--profiling-timeout` does not bound tuned children or OOTB PyTorch worker
requests. Use `--oracle-timeout SECONDS` for these runs (default `1800`).

### Profiling VRAM headroom

The opt-in profiling pass spawns a fresh dnn-benchmarking subprocess
that re-runs the same workload under the external profiler. The parent
process releases the engine's I/O buffers and executor (workspace)
*before* spawning, so the subprocess gets the full VRAM headroom the
parent had — there is no double-allocation peak. If you still see OOMs
only under `--pmc` / `--roofline` and not on the headline timed run, the
cause is the profiler's own overhead (rocprof-compute's roofline replay in
particular allocates extra device buffers); run sources one at a time.
The child runs `--warmup` + 5 iterations; `--iters` does not change it.

### Out-of-memory rows

The PyTorch rows and the hipDNN rows of a graph run in one process.
PyTorch keeps freed VRAM in its caching allocator, and hipDNN allocates
with `hipMalloc` outside that cache. After each PyTorch row, the tool
therefore runs `gc.collect()` and `torch.cuda.empty_cache()`, so the
hipDNN rows get the VRAM back. This includes a PyTorch row that ran out
of memory.

When a row fails with an out-of-memory error, its message ends with the
GPU memory at the start of that row, for example
`[at row start the GPU had 31.2 of 64.0 GiB free (all processes) and this process's PyTorch cache held 0.0 GiB unused]`.
The free figure counts every process on the GPU. Low free memory with an
empty PyTorch cache means live allocations hold the VRAM: this process's
own (for example the on-device copy of the reference outputs) or another
process's. The note appears only after PyTorch has initialized the GPU in
this process.

## Viewing profiling artefacts

The opt-in profiling sources don't render their own visualisations —
they capture raw artefacts (CSVs, sqlite dbs, pftrace files) and
record paths in `extra_metrics["<source>"]` of the result JSON. With
`-v`, the console prints a one-line summary and the open-it-with hint
next to each path. The recipes below cover everything beyond the
one-liner hint.

### Roofline (`--roofline`)

The recorded artefacts:

| Key | What |
|---|---|
| `roofline_csv` | Empirical HBM/compute ceilings for the GPU |
| `sysinfo_csv` | Host + GPU topology rocprof-compute captured |
| `workload_path` | Directory to feed to `rocprof-compute analyze` |

#### Set up the analyze venv (once per host)

`rocprof-compute analyze` has its own Python dependencies that are
**not** in the dnn-benchmarking venv. Installing them into the
dnn-benchmarking venv would downgrade numpy 2.x → 1.26.4 and break
torch — use a separate venv:

```bash
python3 -m venv /tmp/rcompute-venv
/tmp/rcompute-venv/bin/pip install -r /opt/rocm/libexec/rocprofiler-compute/requirements.txt
```

Activate it before any `analyze` invocation:

```bash
source /tmp/rcompute-venv/bin/activate
```

#### ASCII roofline (terminal, no setup)

Use `--block 4` to isolate the roofline panel — bare `analyze --path`
runs every speed-of-light block and floods stdout with "Failed to
evaluate expression" warnings for the ~200 counters that `--roof-only`
didn't capture.

```bash
rocprof-compute analyze --path <workload_path> --block 4
```

Output: empirical ceilings table + AI plot points table + the ASCII
roofline plot with `Peak MFMA-FP32 / Peak VALU-FP32 / HBM / L2 / L1 /
LDS` bandwidth lines and per-kernel AI points (`AI_HBM_K0`, etc.).

#### Interactive GUI (web)

```bash
rocprof-compute analyze --path <workload_path> --gui
```

Starts a Dash app on `http://0.0.0.0:8050/`. On a remote host, open an SSH
tunnel from your local machine:

```bash
ssh -L 8050:localhost:8050 <user>@<remote-host>
```

Then browse to `http://localhost:8050`. The GUI offers an
interactive roofline (zoom, hover for per-kernel AI), datatype
selector (FP16/BF16/FP32/INT8 ceilings), and the full speed-of-light
dashboard.

#### Textual UI (same shell, no port forwarding)

```bash
rocprof-compute analyze --path <workload_path> --tui
```

#### Re-rendering with a non-default datatype

`--roofline` profiles ceilings at rocprof-compute's default (FP32);
the post-hoc render can switch:

```bash
rocprof-compute analyze --path <workload_path> --roofline-data-type FP16
```

### Kernel + memcpy trace (`--trace`)

The `path` field under `extra_metrics["trace"]` points to the generated
`.pftrace` file. Open it at:

```text
https://ui.perfetto.dev/
```

Drag the file onto the page (or `Open Trace File`). Tracks include GPU
kernels grouped by stream, memcpy operations, and host-side HIP API calls.
Zoom with `W`/`S`, pan with `A`/`D`, and click a kernel slice for launch
parameters, duration, and queue depth.

### PMC counters (`--pmc basic|memory|flops|all`)

The recorded artefacts:

| Key | What |
|---|---|
| `per_kernel` | Map of kernel name -> `{dispatches, counters, l2_hit_rate}` |
| `counters_requested` | The counters passed to rocprofv3 |
| `db_path` | Raw rocpd sqlite db with every event |
| `set` / `arch` | Which counter set was collected and on which arch |
| `arch_narrowed_to_fallback` | Set when `--pmc all` couldn't find your arch in the CDNA table and fell back to the 2-counter fallback group |

There is no suite-wide aggregate. The profiled child also launches
input-fill kernels, so a sum over every kernel would mix
unrelated work. Each `per_kernel` entry holds:

- `dispatches`: how many times the kernel ran in the child. Each engine
  kernel runs once per execution, and the child runs `--warmup` + 5
  executions.
- `counters`: mean value **per dispatch** for each counter.
- `l2_hit_rate`: `TCC_HIT / (TCC_HIT + TCC_MISS)`, present only for a set
  that collects both (`memory`, `all`).

```json
"per_kernel": {
  "<kernel name>": {"dispatches": 15, "counters": {"SQ_WAVES": 1024.0}, "l2_hit_rate": 0.91}
}
```

With `-v`, the console shows the three kernels with the most dispatches.

#### Full speed-of-light dashboard via rocprof-compute

The rocpd db can be fed to `rocprof-compute analyze`, which provides
the same per-block panels (compute pipeline, LDS, L1/L2, fabric,
etc.). Point `--path` at the db's parent directory:

```bash
source /tmp/rcompute-venv/bin/activate  # same venv as for roofline
rocprof-compute analyze --path "$(dirname <db_path>)"
```

`--list-blocks gfx90a` (or your arch) shows the available panels;
filter with `-b <id>`.

#### Ad-hoc sqlite query

For one-off questions ("which kernel had the most cache misses"):

```bash
sqlite3 <db_path>
sqlite> .tables
sqlite> SELECT sym.kernel_name, p.pmc_id, AVG(p.value), COUNT(*)
   ...> FROM rocpd_pmc_event_<uuid> p
   ...> JOIN rocpd_kernel_dispatch_<uuid> k ON p.event_id = k.dispatch_id
   ...> JOIN rocpd_info_kernel_symbol_<uuid> sym ON k.kernel_id = sym.id
   ...> GROUP BY sym.kernel_name, p.pmc_id;
```

(Table suffixes vary per run — `.tables` first.)

### CPU counters (`--perf`)

The recorded artefacts:

| Key | What |
|---|---|
| `scope` | Always `process_total`: the counts cover the whole child process (interpreter start, imports, plugin load, graph build, warmup and loop), not one launch |
| `cycles_user` / `instructions_user` / `ipc_user` | Always present |
| `cycles_kernel` / `instructions_kernel` | `None` unless `/proc/sys/kernel/perf_event_paranoid <= 1` or the process holds `CAP_PERFMON`/`CAP_SYS_ADMIN` |
| `task_clock_ms` / `context_switches` / `page_faults` | Process-wide host counters |
| `csv_path` | Raw `perf stat -x,` output |
| `kernel_perf_paranoid` | The paranoid value at run time (so you know why kernel counters might be None) |
| `binary` / `binary_substituted` | The perf binary used; `binary_substituted` is set when a build for another kernel was used |

Do not divide these counts by the timed iterations: most of the process
time is start-up, not the benchmark loop. Compare them only between runs of
the same graph and engine.

The raw CSV exists for people who want the per-event breakdown without
our aggregation — it's the standard `perf stat -x,` seven-column format
(`<value>,<unit>,<event>,<run-time-ns>,<percent>,<metric>,<metric-unit>`).

If `cycles_kernel` is None, check `kernel_events_skipped_reason` in
the slice — it spells out the paranoid threshold:

```bash
sudo sysctl kernel.perf_event_paranoid=1
```

…then rerun for kernel events. `perf_event_paranoid=2` is the
default on most distros and blocks kernel events; `>= 3` blocks
unprivileged tracing entirely.

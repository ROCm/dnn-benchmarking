# Troubleshooting

## Using ROCm libraries from the venv

Prefer the venv ROCm SDK libraries first to avoid LLVM symbol mismatches:

```bash
export LD_LIBRARY_PATH=$PWD/.venv/lib/python3.12/site-packages/_rocm_sdk_core/lib:\
$PWD/.venv/lib/python3.12/site-packages/_rocm_sdk_libraries_gfx90X_dcgpu/lib:\
$PWD/.venv/lib/python3.12/site-packages/triton/backends/amd/lib:\
$LD_LIBRARY_PATH
```

Venv-agnostic form, which resolves `site-packages` at runtime:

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

## cuDNN Frontend on NVIDIA

- If `--runtime cudnn` fails at startup, use CUDA PyTorch, a visible NVIDIA GPU, and `setup_env.py --mode cuda`.
- Check `cudnn_frontend_backend_version`. A `libcudnn` on `LD_LIBRARY_PATH` can override the one from PyTorch.
- If `timing.mode` is `events`, read `timing.fallback_reason`. Do not compare that result with `staged` results.
- Before a cross-vendor comparison, run `pytest -q tests/integration/test_cudnn_cuda.py -m cuda` on the target GPU. The deviceless tests do not exercise the gate or any plan.

## NVIDIA runtime compilation

The input-fill and synthetic kernels use NVIDIA Runtime Compilation (NVRTC). When NVRTC comes from a CUDA wheel, the tool loads the matching builtins library from the same directory. If compilation still reports a missing `libnvrtc-builtins` library, check that the NVRTC installation has the builtins library of the same major and minor release.

## What each profiling source needs

`setup_env.py` prints this as a `Profiling sources:` block at the end of a run.

| Source | Needs | Provided by |
| --- | --- | --- |
| `--pmc`, `--trace` | `rocprofv3` from the **same** ROCm as torch | The rocm-sdk wheels. Never mix a system `/opt/rocm` profiler with wheel-ROCm torch. The profiler injects the system LLVM runtime and the workload dies loading `libamd_comgr.so.3` |
| `--perf` | A **runnable** `perf`, and either `/proc/sys/kernel/perf_event_paranoid <= 1` or `CAP_PERFMON`/`CAP_SYS_ADMIN` for kernel events | Host, not the venv: `apt install linux-tools-$(uname -r)`. The distro `perf` is a wrapper that exits 2 when no linux-tools matches the running kernel. This is routine in a container. The run then falls back to an installed build from `/usr/lib/linux-tools*` and records `binary` and `binary_substituted`. The paranoid sysctl is not namespaced, so a container reads the host value. A root or privileged container bypasses it by capability and still records `cycles:k` |
| `--roofline` | `rocprof-compute` **paired with the ROCm whose `rocprofv3` it drives** | The `rocprofiler-compute` system package. It is absent from the wheel-only Docker image. A hand-installed copy is not a shortcut. rocprofiler-compute 3.3.0 against ROCm 7.15 fails on `$ROCM_PATH/share/rocprofiler-sdk/counter_defs.yaml`, which that ROCm does not ship. It also clears the whole `-p` directory. Never point it at a directory that holds other artefacts |

Pre-run check:

- Before the first graph, dnn-benchmarking checks that each requested profiler
  exists and can create files in `--profiling-output-dir`.
- The default directory is `./profiling-output/<utc-timestamp>/`. The startup
  check tests its root, `./profiling-output`.
- A failed check stops the run with exit code 2 and names the problem.
- A profiler that starts but fails is not fatal. The row records a `skipped`
  reason, or `returncode` and `error_tail`, in `extra_metrics`. The benchmark
  continues.
- If a pass raises an exception, the row keeps its timed values and gets the
  warning `profiling failed: <error>`.

## Profiling integration tests

The tests in `tests/integration/test_profiling.py` are **double-gated**:

- Each test has a marker (`rocprofv3`, `perf` or `rocprof_compute`).
- Each test also has an inline probe that calls `pytest.skip` when its
  precondition is not met.
- Strict payload tests also carry `profiling_strict`. They run only with
  `--profiling-strict`.

Run them on a host with `/opt/rocm/bin/rocprofv3`, `perf` and `rocprof-compute`:

```bash
# Single sources. The `not perf and not rocprof_compute` exclusions matter:
# the combined smoke also carries the `rocprofv3` marker.
pytest -m "rocprofv3 and not perf and not rocprof_compute" tests/integration/test_profiling.py
pytest -m "perf and not rocprofv3 and not rocprof_compute" tests/integration/test_profiling.py
pytest -m "rocprof_compute and not rocprofv3 and not perf" tests/integration/test_profiling.py

# Combined smoke (requires all three binaries and paranoid <= 1)
pytest -m "rocprofv3 and perf and rocprof_compute" tests/integration/test_profiling.py

# Strict payload tests (real profiler artefacts, not only error or skip diagnostics)
pytest --profiling-strict -m profiling_strict tests/integration/test_profiling.py
```

- `perf` install: `apt install linux-tools-generic`.
- User-space counters (`cycles_user`, `instructions_user`, `ipc_user`) collect
  on a default host without privileges.
- Kernel counters (`cycles_kernel`, `instructions_kernel`) need
  `sudo sysctl kernel.perf_event_paranoid=1`. Without it they record `None`,
  and the slice carries `kernel_events_skipped_reason`.

CI gate:

- CI does **not** run these tests. They need a GPU runner.
- Before you merge a change to `metrics/profiling_orchestrator.py`,
  `metrics/rocprof_pmc.py`, `metrics/rocprof_trace.py`, `metrics/perf.py` or
  `metrics/roofline.py`, run the relevant marker-gated tests manually on a
  gfx90a or gfx942 host.

### Tuning the profiling subprocess timeout

- Each external profiler call (rocprofv3 PMC, rocprofv3 trace, perf stat,
  rocprof-compute) has a per-process wall-clock budget. Default: **600 s**.
- A timed-out child sets `extra_metrics["<source>"]["skipped"]` to
  `"<tool> timed out after Ns"`. Example: `rocprofv3 timed out after 600s`.
- Override with `--profiling-timeout SECONDS`. `0` disables the timeout. Disabling
  it is not recommended. A wedged child then hangs the run.

```bash
python -m dnn_benchmarking --profiling-timeout 1800 ...
python -m dnn_benchmarking --profiling-timeout 0 ...
```

- The budget applies per subprocess. `--pmc basic --trace --perf --roofline`
  can use up to 4 x the budget.
- `--profiling-timeout` does not bound tuned children or OOTB PyTorch worker
  requests. Use `--oracle-timeout SECONDS` for them. Default: `1800`.

### Profiling VRAM headroom

- The profiling pass spawns a fresh dnn-benchmarking subprocess. It re-runs
  the workload under the external profiler.
- The parent releases the engine I/O buffers and executor (workspace) before
  it spawns. The child therefore gets the full VRAM headroom. There is no
  double-allocation peak.
- The child runs `--warmup` + 5 iterations. `--iters` does not change this.
- If OOM occurs only under `--pmc` or `--roofline`, and not on the timed run,
  the profiler overhead causes it. rocprof-compute's roofline replay allocates
  extra device buffers. Run the sources one at a time.

### Out-of-memory rows

- PyTorch keeps freed VRAM in its caching allocator. hipDNN allocates with
  `hipMalloc`, outside that cache.
- After each PyTorch row, the tool runs `gc.collect()` and
  `torch.cuda.empty_cache()`. This includes a PyTorch row that ran out of
  memory. The hipDNN rows then get the VRAM back.
- An OOM message ends with the GPU memory at row start. Example:
  `[at row start the GPU had 31.2 of 64.0 GiB free (all processes) and this process's PyTorch cache held 0.0 GiB unused]`
- The free figure counts every process on the GPU.
- Low free memory with an empty PyTorch cache means live allocations hold the
  VRAM. Either this process holds them (for example, the on-device copy of the
  reference outputs), or another process does.
- The note appears only after PyTorch has initialized the GPU in this process.

## Viewing profiling artefacts

The profiling sources write raw artefacts and record their paths in
`extra_metrics["<source>"]` of the result JSON. Keys:

| Source | Keys |
|---|---|
| `--roofline` | `roofline_csv`, `sysinfo_csv`, `workload_path` |
| `--trace` | `path` (`.pftrace`) |
| `--pmc` | `per_kernel` (kernel name to `{dispatches, counters, l2_hit_rate}`), `db_path` (raw rocpd sqlite) |
| `--perf` | `csv_path` (raw `perf stat -x,` output), `scope` (`process_total`), `kernel_events_skipped_reason`, `kernel_perf_paranoid`, `binary`, `binary_substituted` |

- There is no suite-wide aggregate. Read each `per_kernel` entry on its own.
- `dispatches` counts runs in the child: `--warmup` + 5 executions.
- `counters` holds the mean value per dispatch.
- `l2_hit_rate` = `TCC_HIT / (TCC_HIT + TCC_MISS)`. It appears only for sets that collect both.
- Do not divide `--perf` counts by the timed iterations. Most of the process
  time is start-up. Compare them only between runs of the same graph and engine.
- `rocprof-compute analyze` needs its own venv. Its requirements downgrade numpy
  to 1.26 and break torch in the dnn-benchmarking venv. `--block 4` prints only
  the roofline. Without it, `analyze` floods stdout with warnings for counters
  that `--roof-only` does not collect.

```bash
python3 -m venv /tmp/rcompute-venv
/tmp/rcompute-venv/bin/pip install -r /opt/rocm/libexec/rocprofiler-compute/requirements.txt
source /tmp/rcompute-venv/bin/activate
rocprof-compute analyze --path <workload_path> --block 4
```

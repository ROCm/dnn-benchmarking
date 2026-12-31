# Setup

`setup_env.py` creates a venv, installs PyTorch, reuses or builds hipDNN and provider plugins, and installs `dnn-benchmarking`. Run `python3 setup_env.py --help` for all options.

- **Prerequisites:** Python 3.12+; source builds require `cmake >= 3.26` and `ninja` on `PATH`.
- **Quick setup (ROCm):** Default `--mode rocm` uses PyTorch's bundled ROCm SDK (no system ROCm required).

```bash
python3 setup_env.py --mode rocm --workspace .workspace
source .workspace/.venv/bin/activate
dnn-benchmark -g graphs/sample_conv_fwd.json
```

## Options and non-obvious rules

- Pass `-y` in non-interactive shells (setup prompts before source builds, `--clean`, or replacing a non-git `rocm-libraries/`).
- `--rocm-libraries-ref` requires a full 40-char SHA; defaults to the commit matched to `--rocm-version`, else `rocm-pin.json`.
- `--torch-index-url` without `--rocm-version` (in `rocm` mode) installs the newest build on that index without reading `rocm-pin.json` or Quartz.
- `--rocm-prefix` overrides the venv ROCm SDK.
- `--reuse-artifacts` keeps an existing venv, PyTorch, and `hipdnn_frontend` (checks package presence only, does not import it) and reinstalls `dnn-benchmarking`. Rejects a fresh workspace, `--clean`, or a mismatched PyTorch build or source flag before modifying the workspace.
- Workspace selection order: `--workspace` -> `$DNN_BENCH_WORKSPACE` -> writable `/workspace` (Linux) -> `.workspace`.
- Linux venv activation exports `ROCM_PATH`, `LD_LIBRARY_PATH` (`$ROCM_PATH/lib` then toolchain `lib`), `DNN_BENCH_WORKSPACE`, `PYTHONPYCACHEPREFIX`, and `AITER_JIT_DIR`. Engine plugins load from `$ROCM_PATH/lib/hipdnn_plugins/engines/`.
- Setup reuses the prebuilt hipDNN, MIOpen, and hipBLASLt binaries in the ROCm SDK prefix when they are present and match the pinned `rocm-libraries` commit. It then builds only `hip-kernel-provider` (skipped on Windows when all plugins are prebuilt).
- `--build-from-source` builds hipDNN and every provider from source. `--rocm-libraries-ref` implies it. It cannot be combined with `--reuse-artifacts`.

## Installation modes

| Mode | PyTorch | hipDNN / providers | Use |
|---|---|---|---|
| `rocm` (default) | ROCm nightly (`rocm-pin.json` or Quartz) | Built against wheel ROCm SDK | AMD GPU benchmarks. |
| `cuda` | CUDA PyTorch (PyPI on Linux, `cu124` index on Windows) | Not built; installs cuDNN Frontend and CUDA bindings | `--runtime pytorch` and `--runtime cudnn` on NVIDIA GPUs. |
| `cpu` | CPU-only PyTorch | Built against `--rocm-prefix` / `$ROCM_PATH` / `/opt/rocm` | `--validate pytorch` (no `--runtime pytorch`). |

- PyTorch >= 2.5 is required (`enable_gqa` in SDPA).
- `--runtime cudnn` needs `nvidia-cudnn-frontend==1.33.0` and a loadable cuDNN 9 backend, normally the one from CUDA PyTorch.
- Use one workspace per mode. `--mode` replaces `--torch-mode`; the `existing` and `none` modes are gone. To reuse a venv, select the mode that matches its PyTorch build.
- GPU arch detection uses `rocm_agent_enumerator` / `rocminfo` on Linux (default `gfx1151` on Windows); pass `--gpu-arch` (`gfx90a`, `gfx942`, `gfx950`) on multi-GPU hosts or when detection fails.

### Mixed ROCm torch and hipDNN prefixes

ROCm torch wheels bundle `libhipdnn_backend.so`, HIP, and COMGR. When `--rocm-prefix` selects a different hipDNN install, the hipDNN CLI imports `hipdnn_frontend` before PyTorch so the selected prefix binds first; `--runtime pytorch` imports torch first. Import order does not make mismatched HIP/COMGR versions compatible:

- Verify loaded `.so` paths via `/proc/self/maps` (`libhipdnn_backend`, `libamdhip64`, `libamd_comgr`).
- Prefer matching ROCm torch and hipDNN versions.
- Never use `LD_PRELOAD` for `libhipdnn_backend.so`: loading two LLVM runtimes aborts with `LLVM ERROR: support is already registered`.

## ROCm nightly selection

By default `--mode rocm` uses the pinned build in `rocm-pin.json` (updated via `tools/bump_rocm_pin.py`), never querying Quartz.

- `--rocm-version latest` scans [Quartz](https://github.com/ROCm/Quartz) (`nightly/latest.json`, up to 14 days back) and selects the first nightly where `summary.<platform>.{rocm,pytorch}.build.status == "success"`, the target arch/family (`gfx94X-dcgpu`, `gfx110X-all`, etc.) and `urls.wheels` exist, and any present `pipelines.{rocm,pytorch}.test.<platform>.<target>.status` is `success`. Missing test entries are allowed and recorded as untested; any non-`success` status rejects the nightly. Stops if `status.json` schema major != 2 or no nightly qualifies.
- `--rocm-version <ver>` installs that build even if Quartz marks it failed (logs a warning).
- Metadata is saved to `<workspace>/.venv/dnn-bench-rocm-build.json` and copied into result files ([results-schema.md](results-schema.md#environment)).

## rocm-libraries source

`rocm-libraries/` is a gitignored sparse blobless clone (`.dvc`, `cmake`, `shared/ctest`, `projects/hipdnn`, `dnn-providers`) fetched on demand at the resolved commit (`--rocm-libraries-ref` -> build record -> `rocm-pin.json`). An existing checkout is used as-is (with a warning if at another commit). To benchmark another checkout, add it as a git worktree at `rocm-libraries/`. Each run replaces the build and install, so comparing two revisions needs two `dnn-benchmarking` checkouts.

## Extra CMake defines

`--cmake-arg NAME=VALUE` appends after setup defaults (use `=` with `-D`: `--cmake-arg=-DFOO=ON`, otherwise argparse treats `-D...` as a flag).

- Linux enables `HIPKERNELPROVIDER_ENABLE_ROCKE`, `HIPKERNELPROVIDER_ENABLE_FLYDSL`, `HIPDNN_ENABLE_KERNEL_INGESTOR`, and `HIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS=ON` (fails configure if stage 6 `dvc pull` did not populate descriptors). Windows disables them.
- Turning an engine option off still installs the plugin. Graphs that only that engine supports then report `no engines applicable`.
- SDPA backward engines at the pinned commit: `hipkernel:flydsl_sdpa_bwd_split` (`gfx950/942/90a/11`, bf16/fp16/fp32), `hipkernel:flydsl_sdpa_bwd_merged` (`gfx950`, bf16/fp16), `ASM_SDPA_ENGINE` (`gfx942`, bf16/fp16, `ENABLE_ASM_SDPA_ENGINE`).
- On Linux, setup also installs `rocke`, `kernels`, `builders`, `dispatch` from `rocm-libraries/dnn-providers/hip-kernel-provider/rocke` for `--runtime rocke` (use `--no-editable` for portable venvs).

## AITER

On Linux with ROCm torch (skip with `--no-aiter`), setup fetches the pinned `aiter` submodule + `3rdparty/composable_kernel`, installs editable with `--no-build-isolation` and `AITER_USE_SYSTEM_TRITON=1` (keeps torch's Triton), and pre-JITs supported backends (`gfx90a`, `gfx942`, `gfx950`) into `<venv>/aiter-jit`.

- `ROCM_HOME` is set to the ROCm toolchain prefix (not `ROCM_PATH`, which points to hipDNN and lacks the HIP version file; missing `ROCM_HOME` without `/opt/rocm` fails with `ROCm version file not found`).
- See [AITER runtime](usage.md#aiter-runtime).

## Reusing a venv

- Setup records torch index/arch in `<workspace>/.venv/dnn-bench-torch.json` and rejects conflicting `--gpu-arch`, `--torch-index-url`, `--rocm-version`, `--mode`, or undetected recorded arch until `--clean` is passed.
- Shared CMake build dirs (`rocm-libraries/build`, `rocm-libraries/bindings/python/hipdnn-frontend/build`) record configure args in `dnn-bench-prefixes.json` and wipe/rebuild automatically when args change.
- Full reset: `python3 setup_env.py --clean -y`.
- Manual package-only install (no torch/hipDNN): `pip install -e ".[test]"`.

## Docker

Build and run with `dockerfiles/build-dnn-benchmark-performance-image.sh` (see `--help`; reads `rocm-pin.json` by default, or queries Quartz for `--rocm-version latest`).

```bash
./dockerfiles/build-dnn-benchmark-performance-image.sh --device-target gfx942
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video \
  --group-add "$(getent group render | cut -d: -f3)" \
  dnn-benchmark-performance:gfx942 -g graphs/sample_conv_fwd.json
```

Image label `com.amd.dnn-benchmark.rocm-version` records the ROCm version. Image includes `rocprofv3` and `perf`, but not `rocprof-compute` (`--roofline` unavailable; see [profiling sources](troubleshooting.md#what-each-profiling-source-needs)).

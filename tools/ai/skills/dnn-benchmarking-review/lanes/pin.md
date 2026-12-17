# Lane: pin (`PIN`)

This lane judges dependency pins and the install: `rocm-pin.json` per arch, the `aiter` gitlink, the `setup_env.py` install mechanism and the pin-bump tooling. It answers: does the bump change what the tool restates, loads or launches, and does the install do what its settings claim?

Runs code: no.

Read first: `lanes/common.md`.

## Checks

### DB-17: `rocm-pin.json` and `aiter` pin bumps

**Applies when:** the diff changes `rocm-pin.json` (any arch's `rocm_libraries_commit`, `therock_commit`, `rocm_version` or `index_url`), or the `aiter` gitlink or `.gitmodules`, or `tools/bump_rocm_pin.py` or `.github/workflows/bump-rocm-pin.yml`. The pin file holds `"default"` and, per arch under `archs` (`gfx90a`, `gfx942`, `gfx950`, `gfx1151`), `rocm_version`, `build_date`, `therock_commit`, `rocm_libraries_commit` and `index_url`. Archs may pin different commits. The workflow `bump-rocm-pin.yml` (workflow_dispatch, per arch) runs the tool.

**Look for:** for each arch that changed, changes between the old and new `rocm_libraries_commit` in what the tool restates or loads, with no matching change in this repo. State which arch each finding holds for.

- SDPA semantics and CPU references: `projects/hipdnn/docs/SdpaSemanticsRegister.md`,
  `projects/hipdnn/test_sdk/include/hipdnn_test_sdk/utilities/CpuFpReference*.hpp` (DB-2, DB-5).
- Node validators and key placement: `projects/hipdnn/frontend/include/hipdnn_frontend/node/`
  (DB-6, DB-14).
- The Python frontend the tool calls: `projects/hipdnn/python/`.
- What the `rocke` runtime launches: `dnn-providers/hip-kernel-provider/config/hipkernel_Gfx950AttentionDense.toml`,
  `dnn-providers/hip-kernel-provider/rocke/library/` (`builders`, `dispatch`, `kernels`) and
  `dnn-providers/hip-kernel-provider/descriptor-packaging/` (read by `execution/rocke_sdpa.py`,
  `execution/rocke_executor.py`, `execution/kpack.py`).
- CMake option names and defaults that `setup_env.py` passes.

For the `aiter` gitlink: `VERIFIED_AITER_COMMIT` in `src/dnn_benchmarking/execution/aiter_sdpa.py` must match the new gitlink, and its test (`tests/unit/execution/test_aiter_sdpa.py`) must still pass. What a launch does may change with either pin; hand the timing consequences to `TIMING` (`PIN: <line>` in Handoffs).

**Prove it:** per changed arch, `git -C <rocm-libraries clone> diff --stat <old> <new> -- <paths above>`, then the changed lines against this repo's copy. For the rocKE paths, run the hipdnn-ingestor-impact skill's `<rocm-libraries clone>/projects/hipdnn/tools/ai/skills/hipdnn-ingestor-impact/scripts/impact.py report --repo <rocm-libraries clone> --base <old> --head <new>` (no `--target-tip`); its `Runtime impact:` line says whether shipped variants' kernel arguments or dispatch changed. Check which CI jobs ran on the bump and whether any GPU test executed (DB-20). Read the old and new pin with `git -C <clone> show <rev>:rocm-pin.json`.

Without the `rocm-libraries:` input the hipDNN-side reads and `impact.py` do not run: DB-17 reports `UNVERIFIED`, and the old and new pin values from `rocm-pin.json` are still recorded.

### DB-24: an install setting that the install mechanism hides

**Applies when:** `setup_env.py` installs a third-party package from source (`pip install -e`,
`pip install <dir>`) and passes it an environment variable or relies on its `setup.py` to detect
what is already installed (torch, Triton, a ROCm SDK); or a diff moves the import order of `torch`, `hipdnn_frontend` or `amdsmi`, or changes the loader setup (`common/rocm_runtime.py`).

**Look for:** pip's default build isolation. The build backend runs with the venv's site-packages
hidden, so a `setup.py` that checks `importlib.metadata` or `import torch` sees nothing installed.
A "keep the system X" variable that also needs X to be detected then has no effect, and the
package's fallback (an install script) runs instead, usually against the `python3` on `PATH`,
which `setup_env.py` does not point at the venv (`self.env = dict(os.environ)`).

**Prove it:** a spike: a tiny local package whose `setup.py` copies the package's decision logic
and writes a marker (detected versions, `sys.executable`, `shutil.which("python3")`, `PYTHONPATH`),
installed into a throwaway venv that holds a dummy distribution of the dependency, once with and
once without `--no-build-isolation`. pip hides the backend's output, so a CI log cannot show the
branch; `pip -v` or the spike can. The spike settles the branch; what the fallback script then does
on Linux is read from the script.

**Look also for:** the venv's package surviving only by accident. With `AITER_USE_SYSTEM_TRITON=1` and an isolated editable install, AITER's `setup.py` takes its `install_triton.sh` branch; the venv's Triton survives only when the script hits another interpreter.

**Import order:** on ROCm, importing `torch` first can load a bundled copy of a native library (the source comment names `libamd_smi`), so a `hipdnn_frontend` or `amdsmi` from `--rocm-prefix` binds to torch's copy without an error. `suite_runner_cli.py` initialises `amdsmi` (`is_amdsmi_available()`) before `start_runtime()`, and `cli/runtimes.py` imports `hipdnn_frontend` (`_load_hipdnn_bindings`) before `preload_torch()`; `initialize_pip_rocm_runtime()` does nothing when `ROCM_PATH` is set. A diff that puts `torch` ahead of either, or changes that setup, needs the loaded library path recorded: `/proc/self/maps` on Linux after the imports, or each module's `__file__` plus the loaded-library listing.

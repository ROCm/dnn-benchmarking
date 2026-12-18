# Setup

`setup_env.py` creates a virtual environment, installs PyTorch, builds hipDNN
and the provider plugins, and installs dnn-benchmarking. It requires Python
3.12 or newer. The source build also requires `cmake` 3.26 or newer and
`ninja` on `PATH`; setup checks the `cmake` version before its first stage.
`python3 setup_env.py --help` lists every option.

## Quick setup (ROCm)

```bash
python3 setup_env.py --mode rocm --workspace .workspace
source .workspace/.venv/bin/activate
dnn-benchmark -g graphs/sample_conv_fwd.json
```

The default `--mode rocm` does not need a system ROCm installation.
Setup prints each stage as `==> [k/n] <name>`. With `--mode rocm` the
stages are:

1. `Virtual environment`: create `<workspace>/.venv`, or reuse it. See
   [Reusing a venv](#reusing-a-venv).
2. `PyTorch (--mode rocm)`: detect the GPU architecture, resolve the
   ROCm nightly (from `rocm-pin.json` by default; see
   [ROCm nightly selection](#rocm-nightly-selection)) and install its ROCm
   PyTorch (`torch[device-<arch>]`). Its ROCm SDK libraries and toolchain are
   used for the build.
3. `dnn-benchmarking package`: install dnn-benchmarking (editable unless
   `--no-editable`).
4. `rocm-libraries sources`: fetch `rocm-libraries` if it is absent (see
   [rocm-libraries source](#rocm-libraries-source)). Skipped with
   `--reuse-artifacts`, which builds nothing from these sources.
5. `Build dependencies`: pip packages the source build needs. Skipped with
   `--reuse-artifacts`.
6. `Provider descriptor artifacts`: `dvc pull` the DVC-tracked
   kernel-ingestor descriptors for the build targets. Skipped with
   `--reuse-artifacts`.
7. `hipDNN and provider plugins`: build hipDNN and the MIOpen, hipBLASLt and
   hip-kernel providers. Replace the SDK's plugin tree with the newly installed
   tree. With `--reuse-artifacts`, only check that hipDNN is in the prefix.
8. `hipDNN Python bindings`: build `hipdnn_frontend` against that prefix.
   With `--reuse-artifacts`, build nothing and instead check that the venv
   has the `hipdnn_frontend` package, without importing it (its native
   libraries may need a GPU this host has not got). Setup fails when the
   package is absent.
9. `rocKE Python packages`: Linux only. Install rocKE's Python packages for
   `--runtime rocke` (see [Extra CMake defines](#extra-cmake-defines)).
10. `AITER`: Linux with ROCm torch only. Install AITER for `--runtime aiter`
    and compile its attention kernels (see [AITER](#aiter)). Skipped with
    `--no-aiter`.
11. `amdsmi and rocprofiler libraries`: install the amdsmi Python bindings
    and link the wheel rocprofiler libraries. A rocm-sdk-core wheel that ships
    `share/amd_smi/amdsmi` without `setup.py` or `pyproject.toml` gets a
    symlink `site-packages/amdsmi` to that package. Other sources are
    installed with `pip install -e`.
12. `Verify installation`.

Then setup prints the `Profiling sources:` block. See
[troubleshooting.md](troubleshooting.md#what-each-profiling-source-needs).
With `--mode cuda`, setup runs stages 1–3, installs cuDNN Frontend and the
CUDA driver bindings, and verifies the installation. It skips ROCm build
stages and the `Profiling sources:` block.

The setup prints the prefix as `Using hipDNN/ROCm prefix: ...`.

## Options

| Option | Description |
|---|---|
| `--mode {rocm,cuda,cpu}` | Installation mode. Default `rocm`. See [Installation modes](#installation-modes). |
| `--workspace WORKSPACE` | Root for the venv, the Python bytecode cache and the runtime caches. See [Workspace](#workspace). |
| `--no-editable` | Install dnn-benchmarking and the rocKE packages into the venv. The default links to the source tree. |
| `--torch-index-url URL` | pip index URL for PyTorch. In ROCm mode without `--rocm-version`, setup installs the newest build on this index instead of `rocm-pin.json`. |
| `--rocm-version VERSION` | ROCm wheel version for `--mode rocm`: `latest` (newest usable Quartz nightly) or a specific version such as `10.3.0a20261123`. Default: the version pinned in `rocm-pin.json`. See [ROCm nightly selection](#rocm-nightly-selection). |
| `--gpu-arch GPU_ARCH` | GPU architecture for the ROCm PyTorch nightly and the build. See [GPU architecture](#gpu-architecture). |
| `--rocm-prefix ROCM_PREFIX` | ROCm and hipDNN prefix for the binding and provider builds. This prefix has priority over the venv ROCm SDK. |
| `--reuse-artifacts` | Reuse installed hipDNN artifacts without building them. ROCm and CPU modes require a prepared venv with matching PyTorch and reject `--clean`. CUDA needs no hipDNN bindings. |
| `--sdk-only` | Prepare a ROCm venv with PyTorch, SDK wheels, dnn-benchmarking and build dependencies. Do not fetch `rocm-libraries` or build plugins. |
| `--plugins-only` | Build hipDNN, providers and Python bindings in a prepared ROCm venv without reinstalling SDK wheels or build dependencies. Incompatible with `--clean`. |
| `--plugin-staging-dir DIR` | Export hipDNN, the providers and the bindings wheel instead of installing them into the SDK and venv. `DIR` must be absent, empty or a previous setup export. |
| `--all-descriptors` | Pull descriptors for all architectures, not only the build targets. |
| `--no-aiter` | Skip the `AITER` stage. Only `--runtime aiter` needs it. |
| `--clean` | Delete and recreate the venv and delete the hipDNN, provider and binding build directories. |
| `--rocm-libraries-ref SHA` | Full 40-character `rocm-libraries` commit to fetch when `rocm-libraries/` is absent. Default: matched to `--rocm-version` (`latest` or explicit), else `rocm_libraries_commit` from `rocm-pin.json`. Abbreviated SHAs and branch names are rejected. |
| `--cmake-arg NAME=VALUE` | Extra CMake define for the hipDNN and provider configure. Repeatable. See [Extra CMake defines](#extra-cmake-defines). |
| `-y`, `--yes` | Answer yes to every prompt. Required when stdin is not a terminal and a prompt would show. |

Setup asks for confirmation before a source build, before `--clean` deletes
a venv, and before it replaces a non-git `rocm-libraries/` directory.

## Staged ROCm setup

1. Create an SDK base without a `rocm-libraries` checkout or a CMake build:

   ```bash
   python3 setup_env.py --workspace .workspace --gpu-arch gfx950 --sdk-only --no-editable
   ```

2. Reuse that workspace to build the hipDNN artifacts. Omit
   `--plugin-staging-dir` to install them directly.

   ```bash
   python3 setup_env.py --workspace .workspace --plugins-only --plugin-staging-dir ./plugin-export -y
   ```

3. To deploy the export, use a matching SDK image with the same venv and
   SDK paths. Remove the existing `lib/hipdnn_plugins` (Linux) or
   `bin/hipdnn_plugins` (Windows) tree from the SDK prefix. Overlay the
   exported install tree onto the SDK prefix, excluding `wheels/` and
   `.dnn-bench-plugin-staging`. Install `wheels/hipdnn_frontend-*.whl`
   with the target venv's `python -m pip install --force-reinstall`.

The export does not change the SDK install or venv activation script.
The staged modes do not install the rocKE Python packages, AITER or
optional profiling dependencies. A full setup without staging installs
those extras as before.

## Workspace

Setup selects the workspace in this order:

1. `--workspace <path>`
2. `$DNN_BENCH_WORKSPACE`
3. `/workspace`, when it exists and is writable (Linux only)
4. `.workspace` in the dnn-benchmarking directory

```bash
python3 setup_env.py --workspace /tmp/dnn-bench
source /tmp/dnn-bench/.venv/bin/activate
```

On Linux the venv activation script exports these variables:

| Variable | Value |
|---|---|
| `ROCM_PATH` | The selected ROCm prefix. |
| `LD_LIBRARY_PATH` | `$ROCM_PATH/lib`, then the ROCm toolchain `lib` directory (rocm-sdk-devel in `rocm` torch mode), added at the start. |
| `DNN_BENCH_WORKSPACE` | The workspace. The default `--benchmark-work-dir` is `<workspace>/work`: compile caches, and the kernel-selection state of the runs. |
| `PYTHONPYCACHEPREFIX` | `<workspace>/pycache`. |
| `AITER_JIT_DIR` | `<venv>/aiter-jit`, where the `AITER` stage compiles AITER's modules. A plain `import aiter` in the venv loads them. |

dnn-benchmarking finds the engine plugins in
`$ROCM_PATH/lib/hipdnn_plugins/engines/`. Give this directory to
`--plugin-path` only when you use a different plugin build.

## Installation modes

| Mode | PyTorch | hipDNN and providers | Use |
|---|---|---|---|
| `rocm` (default) | ROCm nightly pinned in `rocm-pin.json` (or `--rocm-version latest` via Quartz) | Built against the ROCm SDK from the PyTorch wheels | Benchmarks on AMD GPUs. |
| `cuda` | CUDA PyTorch from PyPI on Linux or the PyTorch `cu124` index on Windows. `--torch-index-url` overrides either. | Not built. Setup installs cuDNN Frontend and CUDA bindings instead. | `--runtime pytorch` and `--runtime cudnn` on NVIDIA GPUs. |
| `cpu` | CPU-only PyTorch from the PyTorch CPU index unless `--torch-index-url` overrides it. | Uses an installed ROCm SDK to build or reuse hipDNN. | CPU reference validation with `--validate pytorch`. |

A CPU-only PyTorch never enables `--runtime pytorch`. It is only for
`--validate pytorch`. `--runtime pytorch` needs a ROCm or CUDA build.

`--runtime cudnn` requires `nvidia-cudnn-frontend==1.33.0` and a loadable
cuDNN 9 backend. The frontend normally loads the backend shipped with
CUDA PyTorch. The result records the frontend and its backend versions
separately from PyTorch's cuDNN version.

For deviceless tests that do not need hipDNN, use a separate venv with
CPU-only PyTorch and `python -m pip install -e ".[test]"`.

Use separate workspaces to keep ROCm and CUDA environments side by side.
For example, use `--workspace .workspace-rocm` and `--workspace .workspace-cuda`.
Replace `--torch-mode rocm`, `--torch-mode cuda`, and `--torch-mode cpu`
with `--mode rocm`, `--mode cuda`, and `--mode cpu`, respectively.
To reuse a venv, select the mode that matches its PyTorch build.

With CPU-only torch, `--validate pytorch` still grades every hipDNN engine
row: the reference outputs are computed on the CPU. Only the timed `pytorch`
reference row is skipped, and its `skip_reason` names which of the row's two
steps failed ("Timing skipped" or "Reference output pass failed"), says that
engines are still graded, and gives the CPU reference time. The CPU reference
is much slower for large SDPA graphs (on an MI355X host with 8 cores, the CPU
reference for B4 H48 fp16 graphs took 2.8 s at S1024, 10 s at S2048 and 65 s
at S4096, while the whole three-graph run took about 6 s with ROCm torch), so
use ROCm torch for large correctness runs.

CPU mode uses the installed ROCm SDK, not the SDK from ROCm PyTorch wheels.
It uses `--rocm-prefix`, then `$ROCM_PATH`, then `/opt/rocm` to find that SDK.
ROCm mode also accepts `--rocm-prefix` to select a different SDK.
To reuse an installed hipDNN, first prepare a venv with the matching
PyTorch mode and a compatible `hipdnn_frontend` package. The selected
prefix must contain hipDNN CMake configurations. Setup keeps that venv,
PyTorch and the bindings, but reinstalls the dnn-benchmarking package.
Setup rejects a fresh reuse workspace, `--clean`, or a mismatched PyTorch
build before changing the workspace. It also checks explicit `--torch-index-url`,
`--gpu-arch`, and `--rocm-version` against the recorded install.
For example, after preparing `.workspace/.venv` with ROCm PyTorch and the bindings:

```bash
python3 setup_env.py --workspace .workspace --mode rocm --rocm-prefix /opt/rocm --reuse-artifacts -y
```

To reuse the bindings with CPU-only PyTorch, prepare the venv with that
build instead and use `--mode cpu` in the command above.

The bindings check only checks package presence. On a host with a usable
ROCm runtime, import `hipdnn_frontend` to check its native libraries.

ROCm wheel reuse without `--rocm-prefix` also needs the venv's devel SDK.
Setup does not download that SDK in reuse mode.

### Mixed ROCm torch and hipDNN prefixes

ROCm torch wheels can contain their own `libhipdnn_backend.so` alongside HIP
and COMGR. When `--rocm-prefix` selects a different hipDNN install, the
hipDNN CLI imports `hipdnn_frontend` before it loads PyTorch for kernel capture
or an optional reference. This gives the selected prefix's hipDNN library on
`LD_LIBRARY_PATH` the first chance to bind. `--runtime pytorch` imports torch
first. On ROCm its optional HIP event timer can import the bindings later;
the backend that torch mapped first remains loaded. A CPU or CUDA PyTorch
build does not require hipDNN.

Import order does not make different HIP or COMGR versions compatible. On
Linux, check `/proc/self/maps` in the benchmark process for
`libhipdnn_backend`, `libamdhip64` and `libamd_comgr`; finding a package on
disk does not show which shared library is loaded. Prefer a matching ROCm
torch wheel and hipDNN install. Do not use `LD_PRELOAD` to force a different
hipDNN backend: loading two LLVM runtimes can abort the process with
`LLVM ERROR: support is already registered`.

## CUDA hosts

```bash
python3 setup_env.py --mode cuda --workspace .workspace
source .workspace/.venv/bin/activate
dnn-benchmark -g 'graphs/*.json' --runtime pytorch -o cuda_results.json
```

CUDA hosts support `--runtime pytorch` and `--runtime cudnn`. Both use
`torch.cuda` events, with staged timing when the CUDA stall gate is available.
Check `timing.mode` and `timing.fallback_reason` before comparing results.
In the result file, `rocm_version` is `null` and `cuda_version` is set.
See [cuDNN runtime](usage.md#cudnn-runtime) for a validated CUDA run.

## GPU architecture

On Linux, setup detects the architecture with `rocm_agent_enumerator` or
`rocminfo`. If detection fails, or the host has more than one GPU
architecture, give `--gpu-arch`:

| GPU | `--gpu-arch` |
|---|---|
| MI200, MI210, MI250 | `gfx90a` |
| MI300X, MI300A | `gfx942` |
| MI350 | `gfx950` |

On Windows the default is `gfx1151`.

## ROCm nightly selection

By default, `--mode rocm` installs the per-architecture ROCm nightly and
matching `rocm-libraries` commit checked into `rocm-pin.json` (falling back to
its `default` entry for unlisted architectures). This keeps the ROCm PyTorch
wheels, MIOpen and `miopen-provider` in lockstep without reading Quartz on
every setup run, lets each architecture advance independently as its Quartz
tests pass, and isolates upstream regressions to gated bump PRs
(`tools/bump_rocm_pin.py` and `.github/workflows/bump-rocm-pin.yml`).

The manifest has explicit entries for `gfx90a`, `gfx942`, `gfx950`,
`gfx1100`, `gfx1101`, `gfx1150`, `gfx1151` and `gfx1201`. Their minimum
version is `10.3.0a20261123`, which includes the kpack table-of-contents fix.

To pull the newest passing nightly directly from
[Quartz](https://github.com/ROCm/Quartz), pass `--rocm-version latest`:

```bash
python3 setup_env.py --rocm-version latest
```

With `--rocm-version latest`, setup reads Quartz's `status.json` files:

1. Setup reads `nightly/latest.json` from
   `https://raw.githubusercontent.com/ROCm/quartz/main/`. This gives the build
   date of the newest nightly.
2. Setup reads `nightly/<build date>/status.json` for that day and for each
   earlier day, 14 days in total. It takes the first nightly that has all of
   these, for the platform of the host (`linux` or `windows`) and the GPU
   architecture:
   - `summary.<platform>.rocm.build.status` is `success`.
   - `summary.<platform>.pytorch.build.status` is `success`.
   - `summary.<platform>.architectures` has a TheRock target for the GPU
     architecture. A target that ends in `X` is a family: `gfx94X-dcgpu`
     covers `gfx942`, `gfx110X-all` covers `gfx1100` to `gfx1103`.
   - `summary.<platform>.urls.wheels` is set.
   - `pipelines.rocm.test.<platform>.<target>.status` is `success`, when
     this entry exists.
   - `pipelines.pytorch.test.<platform>.<target>.status` is `success`, when
     this entry exists. Quartz rolls the results of the PyTorch variants up
     into this status: `failure` when a variant failed, else `in_progress`
     while a variant runs.
3. Setup installs `rocm[libraries,devel,device-<arch>]==<rocm_version>` and
   `torch[device-<arch>]` from that wheels URL. The torch wheel requires the
   `rocm` version that it was built with, so pip installs the torch of the
   same nightly. Setup also resolves the `rocm-libraries` commit pinned by
   that nightly's `therock_commit` in `ROCm/TheRock`.
4. When no nightly in the 14 days qualifies, setup stops with an error that
   lists each nightly and each reason it was rejected, for example
   `linux rocm tests of gfx94X-dcgpu are failure`. Setup does not install an
   unchecked build instead.

A test entry that is `failure`, `in_progress`, `cancelled` or any value
other than `success` rejects the nightly. A missing test entry does not:
Quartz does not run every suite on every architecture. For example, the
nightlies 20261113 to 20261123 have no ROCm test entry for `gfx950-dcgpu`.
Setup then accepts the nightly, prints the suites without a result, and
records them as untested.

Setup does not read the test counters, `pipelines.pytorch.test_full` or
`summary.overall_status`. These include all architectures and test suites
that often fail, so almost no nightly has an overall `success`. Setup also
stops when a `status.json` has a schema major other than 2.

To install a specific build, for example to repeat an older run, give its
version:

```bash
python3 setup_env.py --rocm-version 10.3.0a20261114
```

Setup installs that version even when Quartz reports it as failed, and shows
a warning that names each failed build or test of the GPU architecture.
`--torch-index-url` gives another index. `--torch-index-url` without
`--rocm-version` installs the newest build on that index and does not read
`rocm-pin.json` or Quartz.

After the install, setup writes `<workspace>/.venv/dnn-bench-rocm-build.json`:
the ROCm wheel version, the TheRock build date and commit, the matched
`rocm-libraries` commit, the untested suites (`untested`, for example
`["rocm"]` when selected via Quartz, or `null` when selected from
`rocm-pin.json`), the `status.json` URL, the index URL, and what selected the
build (`rocm-pin.json`, `quartz`, `--rocm-version` or `--torch-index-url`).
Result files copy the build fields to `environment.rocm_build_version`,
`environment.rocm_build_date`, `environment.therock_commit` and
`environment.rocm_build_untested` (see
[results-schema.md](results-schema.md#environment)).

CI (`setup.yml` gpu-test and `check-deserialize.yml`) uses `rocm-pin.json`.
To test another build in CI, set the `ROCM_VERSION` repository variable (for
example `latest` or a specific version). Each job prints the ROCm build and
`rocm-libraries` commit in its log and in the job summary.
`tools/bump_rocm_pin.py` (also runnable manually via
`.github/workflows/bump-rocm-pin.yml`) checks each architecture in
`rocm-pin.json` independently (`gfx90a`, `gfx942`, `gfx950` on Linux;
`gfx1151` on Windows + Linux builds), advances only the architectures whose
Quartz tests pass, and leaves failing architectures untouched.

## rocm-libraries source

`rocm-libraries/` is cloned on demand by `setup_env.py` (it is gitignored,
not a git submodule). It holds the hipDNN and provider sources.

- When `rocm-libraries/` is absent, setup does a sparse, blobless clone from
  `https://github.com/ROCm/rocm-libraries.git`. It selects the commit in this
  order:
  1. `--rocm-libraries-ref SHA`, when passed.
  2. In `--mode rocm`, the `rocm_libraries_commit` recorded
     for the installed ROCm build (from `rocm-pin.json` by default, or
     resolved from `ROCm/TheRock` at the Quartz nightly's `therock_commit`
     when `--rocm-version latest` or an explicit `--rocm-version` was used).
  3. Otherwise (for example, a custom `--torch-index-url` without
     `--rocm-version`, or a `--rocm-version`
     unknown to Quartz), `rocm_libraries_commit` from `rocm-pin.json`.
  The clone contains only `.dvc`, `cmake`, `shared/ctest`, `projects/hipdnn`
  and `dnn-providers`, not the full monorepo. `shared/ctest` carries the CMake
  file that declares hipDNN's test categories; the rest of `shared/` (Tensile
  and friends) stays out.
- Setup uses an existing checkout as it is. Setup shows a warning when the
  checkout is not at the expected commit. When that checkout is sparse and was
  made by an older setup, the root directories added since are added to its
  sparse set; a full checkout is left alone.

To build against a different commit, check it out directly:

```bash
git -C rocm-libraries fetch --depth 1 origin <ref>
git -C rocm-libraries checkout FETCH_HEAD
```

Setup builds only from `rocm-libraries/` in this directory. To benchmark a
revision you already have in another checkout, add it there as a worktree
(`rocm-libraries/` must be absent or empty):

```bash
git -C <your-checkout> worktree add <dnn-benchmarking>/rocm-libraries <rev>
```

Each run replaces the build and install in this checkout, so comparing two
revisions needs two `dnn-benchmarking` checkouts.

## Extra CMake defines

Setup configures hipDNN and the providers with fixed defaults.
`--cmake-arg NAME=VALUE` adds a define after the defaults, so it can override
a default. The option is repeatable.

Setup accepts `NAME=VALUE` and `-DNAME=VALUE`. It adds `-D` when absent.
Write the `-D` form with `=` (`--cmake-arg=-DFOO=ON`). With a space, argparse
reads `-DFOO=ON` as an option.

```bash
# Build without rocKE, FlyDSL and their descriptor-backed engines
python3 setup_env.py \
  --cmake-arg HIPKERNELPROVIDER_ENABLE_ROCKE=OFF \
  --cmake-arg HIPKERNELPROVIDER_ENABLE_FLYDSL=OFF \
  --cmake-arg HIPDNN_ENABLE_KERNEL_INGESTOR=OFF

# The -D form needs '='
python3 setup_env.py --cmake-arg HIPDNN_ENABLE_SDPA=OFF --cmake-arg=-DCMAKE_BUILD_TYPE=Debug
```

On Linux, rocKE, FlyDSL and their descriptor-backed engines are on by default
(`HIPKERNELPROVIDER_ENABLE_ROCKE`, `HIPKERNELPROVIDER_ENABLE_FLYDSL` and
`HIPDNN_ENABLE_KERNEL_INGESTOR`). On Windows they are off.

Setup pulls descriptors for the CMake GPU targets and includes shared
descriptors and compatible generic targets. Use `--all-descriptors` to
restore the full pull. Setup also pulls all descriptors if it cannot identify
the targets. Before the pull, setup removes untracked files in the production
and test descriptor trees that are not outputs of selected pointers.
Git-tracked files are kept. Add locally authored descriptors to Git before
running setup.

DVC checks the selected outputs. When setup omits pointers, it disables
CMake's `HIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS` check because that check
requires every pointer, including those for other architectures.
When you turn an engine option off, setup still installs the plugin `.so`.
Graphs that only that engine supports then report `no engines applicable`.

These hipDNN engines serve SDPA backward (`SdpaBackwardAttributes`) at the
pinned `rocm-libraries`:

| Engine | Architectures | Data types | Build option |
|---|---|---|---|
| `hipkernel:flydsl_sdpa_bwd_split` | gfx950, gfx942, gfx90a, gfx11 (`gfx11-generic`: gfx1100 to gfx1103, gfx1150 to gfx1153) | bf16, fp16, fp32 | `HIPKERNELPROVIDER_ENABLE_FLYDSL` |
| `hipkernel:flydsl_sdpa_bwd_merged` | gfx950 | bf16, fp16 | `HIPKERNELPROVIDER_ENABLE_FLYDSL` |
| `ASM_SDPA_ENGINE` | gfx942 | bf16, fp16 | `ENABLE_ASM_SDPA_ENGINE` |

The FlyDSL engines have no Windows build in this setup. With FlyDSL on, the
FlyDSL SDPA forward and RMSNorm engines also ship.

On Linux, setup also installs the rocKE Python packages (`rocke`, `kernels`,
`builders`, `dispatch`) into the venv from
`rocm-libraries/dnn-providers/hip-kernel-provider/rocke`. They are editable
installs by default; with `--no-editable` setup copies them into the venv, so
a venv copied without the checkout (as in a multi-stage image) still imports
them. `--runtime rocke`
needs them. In a source build they come from the same checkout as the
plugins, so rocKE's specs and runtime match the kernels that the plugin
ships. With `--reuse-artifacts`, the plugins come from an earlier build, so
the checkout can differ from the one they were built from. The rocKE rows
then fail with an argument-list, grid or SHA-256 error rather than give wrong
numbers.

## AITER

On Linux with ROCm torch, the `AITER` stage installs AITER for
`--runtime aiter`:

1. It fetches the `aiter` submodule at the commit that this repository pins,
   with the release tags at that commit, and AITER's
   `3rdparty/composable_kernel` submodule, each at depth 1. The tags give
   the AITER package its release version, which the result files record.
   An existing checkout (for example from `git submodule update --init
   --recursive aiter`) is kept; a commit other than the pin gives a warning.
   With `--reuse-artifacts`, it fetches nothing: without a checkout, it
   skips the stage.
2. It installs AITER's `requirements.txt` and its build requirements
   (`[build-system] requires` in `aiter/pyproject.toml`), then AITER as an
   editable package without build isolation and with
   `AITER_USE_SYSTEM_TRITON=1`. Both are needed to keep torch's Triton: an
   isolated build cannot see it, and AITER then runs its own Triton install
   script. The AITER build and step 3 also get `ROCM_HOME` set to the ROCm
   toolchain prefix (rocm-sdk-devel in `rocm` torch mode), unless
   `ROCM_HOME` is already set. AITER reads the HIP version from
   `ROCM_HOME`, else from `ROCM_PATH`. `ROCM_PATH` is the hipDNN prefix,
   which has no HIP version file. Without `ROCM_HOME`, a host without
   `/opt/rocm` stops with "ROCm version file not found". `ROCM_PATH` is
   not changed.
3. On a GPU that AITER supports (gfx90a, gfx942, gfx950), it runs every
   AITER backend that `--runtime aiter` runs on that GPU once, for fp16 and
   bf16 with and without a causal mask. This compiles AITER's host modules
   (JIT) into the `aiter-jit` directory of the venv, so the first benchmark
   does not compile and `--clean` removes them. The CK modules take minutes
   each. Without a GPU, each backend compiles on its first use. A backend
   that does not compile gives a warning; its rows then report the same
   error.

AITER compiles with the pip ROCm SDK of torch (see
[AITER runtime](usage.md#aiter-runtime)). Other torch modes and Windows skip
the stage. It adds about 6 minutes to the CI setup and 15 to 18 minutes on
a 32-core node. Use `--no-aiter` when you do not run `--runtime aiter`.

## Rebuild from zero

```bash
python3 setup_env.py --clean -y
```

`--clean` deletes the venv (and its PyTorch) and the CMake build directories.

### Reusing a venv

Without `--clean`, setup keeps the venv and its PyTorch and builds
incrementally. It does not read Quartz again. When setup installs PyTorch it
records the index URL and GPU architecture in
`<workspace>/.venv/dnn-bench-torch.json`, and the ROCm build in
`dnn-bench-rocm-build.json`. On a later run, an explicit `--gpu-arch`,
`--torch-index-url` or `--rocm-version` that differs from the record
stops setup with an error that asks for `--clean`. Without them, a
`--mode rocm` run builds for the recorded GPU architecture and installs
a missing rocm-sdk-devel of the recorded ROCm version from the recorded index.
If no detected GPU has the recorded architecture, setup stops with an error
that names the detected and the recorded architectures. Then pass `--clean`
to set up the venv again (add `--gpu-arch` on a host with several
architectures), or `--gpu-arch <recorded arch>` to keep the recorded build.
When one of the detected GPUs has the recorded architecture, or setup detects
no GPU, setup uses the recorded architecture. A venv without the record
(PyTorch installed another way) cannot be checked; setup shows a warning
instead. A different PyTorch build than the one required by `--mode` also
asks for `--clean` or a different workspace.

The CMake build directories live in the checkout (`rocm-libraries/build`,
`rocm-libraries/bindings/python/hipdnn-frontend/build`, or legacy
`rocm-libraries/projects/hipdnn/python/build`), so every workspace shares
`dnn-bench-prefixes.json`: the install and toolchain prefixes, the GPU
architecture, the defaults setup passes and any `--cmake-arg` defines. A run
whose configure arguments differ (another `--workspace`, `--rocm-prefix` or
GPU architecture, other defines, or a setup_env.py with other defaults) wipes
that directory and rebuilds it from zero. So one workspace never builds with
another workspace's compiler or ROCm SDK, and a define that drops off the
configure line does not stay in the CMake cache.

## Manual install

To install the package in an existing environment:

```bash
pip install -e ".[test]"
```

This installs `numpy`, `psutil` and the test tools. It does not install
PyTorch, hipDNN or the plugins. PyTorch is not in `pyproject.toml`, because
the correct wheel depends on the target (ROCm, CUDA or CPU).

## Docker

`dockerfiles/build-dnn-benchmark-performance-image.sh` builds a runtime image
from the local checkout:

```bash
./dockerfiles/build-dnn-benchmark-performance-image.sh --device-target gfx942
./dockerfiles/build-dnn-benchmark-performance-image.sh --container-command podman --device-target gfx90a
```

| Option | Default | Description |
|---|---|---|
| `--container-command CMD` | `docker` | Container command. |
| `--device-target TARGET` | `gfx942` | ROCm PyTorch architecture: `gfx90a`, `gfx942`, `gfx950`, `gfx1151` or `gfx1152`. |
| `--tag TAG` | `dnn-benchmark-performance:<device-target>` | Image tag. |
| `--rocm-version VERSION` | `rocm-pin.json` | ROCm wheel version to install (`latest` for Quartz, or a specific version). |
| `--rocm-libraries-ref SHA` | matched to `--rocm-version` | Full 40-character `rocm-libraries` commit to build. |
| `-- ARGS...` | none | More arguments for the container build command. |

By default, the script reads `rocm-pin.json` on the host (requiring only
`python3`, with no network or host `git` call) and passes `ROCM_VERSION`,
`ROCM_LIBRARIES_REF` and `ROCM_TORCH_INDEX_URL` to the build. When
`--rocm-version latest` or another version is passed, it queries Quartz and
resolves the matching `rocm-libraries` commit from `ROCm/TheRock` on the host
(requiring `git` and HTTPS access to `github.com`), unless
`--rocm-libraries-ref` overrides it. Both `ROCM_VERSION` and
`ROCM_LIBRARIES_REF` are declared after the `apt-get` stage, so a new pin
reuses the apt layer and rebuilds only the setup layer. A direct `docker build`
without build arguments reads `rocm-pin.json` from the build context. The
image carries the ROCm version in the label
`com.amd.dnn-benchmark.rocm-version`:

```bash
docker inspect --format \
  '{{ index .Config.Labels "com.amd.dnn-benchmark.rocm-version" }}' \
  dnn-benchmark-performance:gfx942
```

The image runs `setup_env.py --mode rocm --rocm-version <version>
--no-editable -y` with the venv in `/opt/dnn-benchmark/.venv`. The entry
point is `dnn-benchmark`, so arguments go straight to the tool:

```bash
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video \
  --group-add "$(getent group render | cut -d: -f3)" \
  dnn-benchmark-performance:gfx942 -g graphs/sample_conv_fwd.json
```

The image contains `rocprofv3` from the ROCm wheels and `perf`. It does not
contain `rocprof-compute`, so `--roofline` does not work in the image. See
[troubleshooting.md](troubleshooting.md#what-each-profiling-source-needs).

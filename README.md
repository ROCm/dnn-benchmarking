<div align="center">

# dnn-benchmarking

**Unified benchmarking and numerical validation for hipDNN graphs across ROCm and CUDA runtimes.**

[![Unit Tests](https://github.com/ROCm/dnn-benchmarking/actions/workflows/unit-tests.yml/badge.svg)](https://github.com/ROCm/dnn-benchmarking/actions/workflows/unit-tests.yml)
[![Graph Deserialize](https://github.com/ROCm/dnn-benchmarking/actions/workflows/check-deserialize.yml/badge.svg)](https://github.com/ROCm/dnn-benchmarking/actions/workflows/check-deserialize.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Backends](https://img.shields.io/badge/runtimes-hipDNN%20%7C%20PyTorch%20%7C%20cuDNN%20%7C%20rocKE%20%7C%20AITER-ED1C24)](#runtimes)

[Quick Start](#quick-start) · [Runtimes](#runtimes) · [Commands](#command-forms) · [Documentation](#documentation) · [Graph Validation](#validating-graphs) · [Tests](#tests)

</div>

> [!CAUTION]
> **Early development:** Interfaces, schemas, and defaults can change. Do not use `dnn-benchmarking` for CI gating or release workflows.

## Runtimes

Runs serialized hipDNN graphs (`.json`) through one or more runtimes in a single pass (`--runtime hipdnn,rocke`), measures median kernel time (`kernel_med`), and optionally validates outputs against a PyTorch reference. Timing is stall-gated where the engine and device support it. Other rows can include host launch gaps, so the tool labels them and does not rank them against stall-gated rows.

| Runtime | Flag | Platform | Requirements |
|---|---|---|---|
| **hipDNN** | `hipdnn` *(default)* | AMD ROCm | `hipdnn_frontend` + engine plugins (`setup_env.py` builds both) |
| **PyTorch** | `--runtime pytorch` | AMD ROCm / NVIDIA CUDA | ROCm or CUDA PyTorch >= 2.5 (no hipDNN required) |
| **cuDNN** | `--runtime cudnn` | NVIDIA CUDA | CUDA PyTorch + cuDNN Frontend (`setup_env.py --mode cuda`). See [cuDNN runtime](docs/usage.md#cudnn-runtime) |
| **rocKE** | `--runtime rocke` | AMD ROCm (Linux) | See [rocKE runtime](docs/usage.md#rocke-runtime) |
| **AITER** | `--runtime aiter` | AMD ROCm (Linux) | See [AITER runtime](docs/usage.md#aiter-runtime) |
| **Synthetic** | `--runtime synthetic` | AMD ROCm / NVIDIA CUDA | GPU driver and runtime compiler only; no graphs. See [Synthetic runtime](docs/usage.md#synthetic-runtime) |
| **Validation** | `--validate pytorch` | Any | Any PyTorch >= 2.5 (CPU build is sufficient) |
| **Profiling** | `--pmc` / `--trace` / `--perf` / `--roofline` | AMD ROCm (Linux) | Optional: `amdsmi`, `rocprofv3`, `perf`, `rocprof-compute` |

> [!WARNING]
> **Mixed-prefix hazard:** Using ROCm PyTorch with a separate `--rocm-prefix` can expose two `libhipdnn_backend.so` builds in one process. Read [Mixed ROCm torch and hipDNN prefixes](docs/setup.md#mixed-rocm-torch-and-hipdnn-prefixes) before combining them with `--validate pytorch`.

## Quick start

**1. Bootstrap environment** *(Python 3.12+; see [docs/setup.md](docs/setup.md) for CUDA, CPU-only, or Docker)*

```bash
python3 setup_env.py --mode rocm --workspace .workspace
source .workspace/.venv/bin/activate
```

**2. Benchmark a graph** *(hipDNN or PyTorch)*

```bash
dnn-benchmark -g graphs/sample_conv_fwd.json
dnn-benchmark -g graphs/sample_conv_fwd.json --runtime pytorch
```

**3. Validate a suite and save results**

```bash
dnn-benchmark -g 'graphs/*.json' --validate pytorch -o results.json
dnn-benchmark -g 'graphs/*.json' --validate pytorch -o results.csv
```

**4. Compare two runs** *(`speedup = A / B`; `> 1.0` means `B` is faster)*

```bash
dnn-benchmark compare base.json results.json
dnn-benchmark compare pytorch.json hipdnn.json --hipdnn-vs-pytorch --by default
```

## Command forms

```text
dnn-benchmark -g PATH [PATH ...] [options]
dnn-benchmark --runtime synthetic [options]
dnn-benchmark --config FILE [options]
dnn-benchmark compare A.json B.json [options]
```

> [!TIP]
> `python -m dnn_benchmarking` is equivalent to `dnn-benchmark`. Run `dnn-benchmark --help`, `dnn-benchmark compare --help`, or `python3 setup_env.py --help` for the authoritative CLI option reference.

## Documentation

| Doc | Scope |
|---|---|
| [docs/setup.md](docs/setup.md) | `setup_env.py` installation modes, Quartz/nightly pins, CMake defines, AITER, CUDA, Docker |
| [docs/usage.md](docs/usage.md) | Engine selection, runtimes, `--fast`, `--oracle`, config files, [exit codes](docs/usage.md#exit-codes), `compare` |
| [docs/graph-store.md](docs/graph-store.md) | S3 object keys, tag vocabulary, `--tag` queries, upload workflow |
| [docs/methodology.md](docs/methodology.md) | `kernel_med`, stall-gating, cache modes, stop rules, statistics, parity, limits |
| [docs/results-schema.md](docs/results-schema.md) | Result schema v3 contract (JSON and CSV) |
| [docs/troubleshooting.md](docs/troubleshooting.md) | ROCm library paths, profiler permissions, artefacts |
| [AGENTS.md](AGENTS.md) | Architecture and development rules |

## Validating graphs

Run `tools/check_deserialize.py` before uploading graphs to the store (accepts globs, directories, and tarball trees; exits non-zero on failure):

| Command | hipDNN build | Purpose |
|---|---|---|
| `python tools/check_deserialize.py --level json --src src graphs` | No | Pure-Python loader check |
| `python tools/check_deserialize.py --level opgraph graphs` | Yes | Full backend opgraph deserialize + finalize |
| `python tools/check_deserialize.py --level json --src src <work>/graph-store/therock-dvc/dnn-benchmarking-graphs` | No | Local graph store copy |

<details>
<summary><strong>SDPA validation warning codes</strong> (<code>NOSCALE</code>, <code>DECODE</code>)</summary>

- **`NOSCALE`** *(exit 0; `--strict-scale` fails)*: SDPA forward/backward node has neither `attn_scale_value` nor `scale_tensor_uid` (hipDNN defaults to `1.0`, matching cuDNN).
- **`DECODE`** *(exit 0; `--strict-decode-mask` fails)*: Causal SDPA node has `Sq = 1` with a top-left effective diagonal (attends only key 0). Other effective top-left causal nodes with `Sq != Skv` also warn; bottom-right is standard for decode and chunked prefill.

</details>

## Tests

- **Unit tests (any host):** `pytest -m "not gpu"`
- **Full suite (ROCm / CUDA GPU):** `pytest` — see [AGENTS.md#tests](AGENTS.md#tests)

### Related tools

- [`dnn-convert-shapes`](https://github.com/ROCm/rocm-libraries/tree/develop/projects/hipdnn/tools/dnn-convert-shapes)

# dnn-benchmarking

Benchmarking and validation tool for hipDNN graphs.

> **Caution**: This tool is in early development and can change. Do not use it in build workflows or CI gating.

## Purpose

The tool:

- Loads serialized hipDNN graphs (JSON).
- Runs each graph through:
  - hipDNN engine plugins (default).
  - `--runtime pytorch`.
  - `--runtime rocke`.
  - `--runtime aiter`.
- Accepts a comma list for `--runtime`, for example `--runtime hipdnn,rocke`.

## Requirements

| Use | Requires |
|---|---|
| All use | Python 3.12+ |
| hipDNN runtime | AMD GPU with ROCm, `hipdnn_frontend`, and engine plugins. `setup_env.py` builds them. |
| PyTorch runtime | ROCm or CUDA build of PyTorch. hipDNN not needed. |
| rocKE runtime | See [rocKE runtime](docs/usage.md#rocke-runtime). |
| AITER runtime | See [AITER runtime](docs/usage.md#aiter-runtime). |
| `--validate pytorch` | Any build. CPU is enough. |
| Profiling flags | Optional: `amdsmi`, `rocprofv3`, `perf`, `rocprof-compute`. |

> **Mixed-prefix hazard**: With ROCm torch and a separate `--rocm-prefix`, one process can see two hipDNN backends. Read [Mixed ROCm torch and hipDNN prefixes](docs/setup.md#mixed-rocm-torch-and-hipdnn-prefixes) before you use `--validate pytorch`.

## Quick start

1. Set up the environment:

   ```bash
   python3 setup_env.py --mode rocm --workspace .workspace
   source .workspace/.venv/bin/activate
   ```

   For CUDA, CPU-only, or Docker hosts, see [docs/setup.md](docs/setup.md).

2. Run one graph on hipDNN:

   ```bash
   dnn-benchmark -g graphs/sample_conv_fwd.json
   ```

   Sample output header:

   ```text
   sample_conv_fwd (sample_conv_fwd_16x16x16x16_k16_3x3) [c6ab89a41cb4]
   ```

   The engines are `MIOPEN_ENGINE` and `MIOPEN_ENGINE_DETERMINISTIC`.

3. Run the same graph on PyTorch:

   ```bash
   dnn-benchmark -g graphs/sample_conv_fwd.json --runtime pytorch
   ```

4. Run a graph set with validation and save results:

   ```bash
   dnn-benchmark -g 'graphs/*.json' --validate pytorch -o results.json
   dnn-benchmark -g 'graphs/*.json' --validate pytorch -o results.csv
   ```

5. Compare two JSON result files. Speedup = A / B. A value above 1 means B is faster.

   ```bash
   dnn-benchmark compare base.json results.json
   ```

## Command forms

```text
dnn-benchmark -g PATH [PATH ...] [options]
dnn-benchmark --config FILE [options]
dnn-benchmark compare A.json B.json [options]
```

`python -m dnn_benchmarking` runs the same command.

For all flags, run `dnn-benchmark --help` and `dnn-benchmark compare --help`. The help text is the authoritative option list.

## Documentation

| File | Content |
|---|---|
| [setup.md](docs/setup.md) | `setup_env.py`: torch modes, CMake defines, rocm-libraries source, CUDA hosts, Docker. |
| [usage.md](docs/usage.md) | Runtime behavior, config files, output, exit codes, `compare`, profiling. |
| [graph-store.md](docs/graph-store.md) | Object keys, tag vocabulary, `--tag` queries, upload procedure. |
| [methodology.md](docs/methodology.md) | What `kernel_med` measures, warmup, cache modes, stop rule, statistics, parity with rocKE and PyTorch, known limits. |
| [results-schema.md](docs/results-schema.md) | Result schema v3 (JSON and CSV). |
| [troubleshooting.md](docs/troubleshooting.md) | ROCm library paths, profiler requirements, artefacts. |
| [AGENTS.md](AGENTS.md) | Architecture and development rules. |

## Exit codes

See [Exit codes](docs/usage.md#exit-codes).

## Validating graphs

Run these checks before you upload graphs.

| Command | Needs hipDNN build | Notes |
|---|---|---|
| `python tools/check_deserialize.py --level json --src src graphs` | No | Pure-Python loader. |
| `python tools/check_deserialize.py --level opgraph graphs` | Yes | |
| `python tools/check_deserialize.py --level json --src src <work>/graph-store/therock-dvc/dnn-benchmarking-graphs` | No | Checks a local graph store copy. |

The script accepts globs, directories, and tarball trees. It exits non-zero on any failure and prints the first failures.

It also prints warnings:

- `NOSCALE`: an SDPA node (forward or backward) has neither `attn_scale_value` nor `scale_tensor_uid`. hipDNN reads 1.0, as cuDNN does. Exit 0. `--strict-scale` makes it a failure.
- `DECODE`: a causal SDPA node has Sq = 1 and a top-left effective diagonal. It attends only key 0. Exit 0. `--strict-decode-mask` makes it a failure.

"Effective" means the mask hipDNN resolves. Other effective top-left causal nodes with Sq != Skv give a warning. Bottom-right is usual for decode and chunked prefill.

## Related tools

- `dnn-convert-shapes`: <https://github.com/ROCm/rocm-libraries/tree/develop/projects/hipdnn/tools/dnn-convert-shapes>

## Tests

- `pytest -m "not gpu"`: any host.
- `pytest`: GPU host with ROCm or CUDA.

See [AGENTS.md#tests](AGENTS.md#tests).

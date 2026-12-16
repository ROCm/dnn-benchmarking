# Lane: metrics (`METRICS`)

This lane judges the numbers the tool derives from a graph and a timing: `analytical_flops`, `analytical_io_bytes`, `tflops`, `gbps`, and the version that labels them. It answers: does each handler read the keys hipDNN writes, does the byte count mean what the docs and the PR say, do FLOPs and bytes describe the same data on one row, does a failed probe show up in the row, is the rate divided by the row's own median, does a formula change carry a version bump, does "unknown" stay distinct from zero, and does a rate sit next to a verdict it should not. FLOP parity with hipDNN semantics (the mask meaning, per-node formulas against hipDNN) is DB-2 (`SEM`). The host-memory estimate for the PyTorch reference (`_sdpa_scratch_bytes`, `estimate_reference_host_bytes`) is DB-23 (`INPUTS`). This lane owns the numbers and the byte semantics; it does not re-judge those two.

Runs code: proof. Most proofs run locally with numpy and pytest, because `tests/unit/metrics/test_analytical.py` imports no torch (it imports numpy, pytest, `dnn_benchmarking.graph.tensor_info` and `dnn_benchmarking.metrics.analytical`). A finding's proof runs locally or on the run host by the verifier or orchestrator, never by the lane itself. Trigger: see `## Trigger`. When the trigger does not hold, the lane returns only `N/A: <reason>`.

Read first: `lanes/common.md`.

Evidence tags used below: `untested recipe` = a recipe nobody has run. A reviewer who runs one for the first time says so in the finding.

## Trigger

The lane runs when the diff changes any of these paths (repo-relative), or any hunk matches a token below.

Paths:

- `src/dnn_benchmarking/metrics/analytical/**` (`__init__.py`, `_common.py`, `conv.py`, `matmul.py`, `elementwise.py`, `normalization.py`, `reduction.py`, `sdpa.py`)
- `src/dnn_benchmarking/metrics/roofline.py`
- `src/dnn_benchmarking/metrics/arch.py` (only when a peak or efficiency token appears in the diff)
- `src/dnn_benchmarking/graph/tensor_info.py` (`size_bytes`, `storage_elements`, `valid_elements`, `is_pass_by_value`)
- `src/dnn_benchmarking/graph/varlen.py` (decides which tensors get a `varlen` layout, so what the byte count sees)
- `src/dnn_benchmarking/common/dtypes.py` (element sizes)
- `src/dnn_benchmarking/execution/suite_runner.py` (only hunks touching `analytical_*`, `derive_throughputs`, `ctx.flops`, `ctx.io_bytes`, and the `try/except` around `compute_flops` and `compute_io_bytes`)
- `src/dnn_benchmarking/execution/oracle.py` (only the `derive_throughputs` call)
- `src/dnn_benchmarking/reporting/{suite_results,reporter}.py` (only hunks naming `tflops`, `gbps`, `io_bytes`, `flops`, `derived_`)
- `docs/{methodology,results-schema,usage}.md` (only sections naming `tflops`, `gbps`, `io_bytes`, `flops`, `bandwidth`, `roofline`)
- `tests/unit/metrics/test_analytical.py`, `tests/unit/test_perf_integrity.py` (the formula-version test), `tests/unit/execution/test_oracle.py` (throughput tests)
- `rocm-pin.json` bumps (a hipDNN change to node attribute keys or the graph JSON writer breaks handlers; see DB-17 in `PIN`)
- a diff that adds or edits a file under `graphs/` (it must pass the DB-36 sweep)

Code patterns (any file under `src/` or `docs/`, case-insensitive): `io_bytes`, `analytical_`, `derive_throughputs`, `gbps`, `tflops`, `FORMULA_VERSION`, `peak`, `efficiency`, `arithmetic.intensity`, `roofline`, `GiB`, `GB/s`, `bandwidth`.

Shared with other lanes: key placement in the graph JSON is DB-6 (`SEM`); storage widths and boundary inputs are DB-8 and DB-7 (`INPUTS`); behavior claims in PR text are DB-10 (`CONTRACT`). This lane keeps only the metric-side instance of each.

## Metrics map

Cites give a path and a symbol; locate them at the pinned head (`git show <head>:<path>`). The structure is the claim.

- FLOP handlers: `src/dnn_benchmarking/metrics/analytical/{conv,matmul,elementwise,normalization,reduction,sdpa}.py`. Dispatch and `compute_flops` are in `analytical/__init__.py`. Placement of node attributes: `_common.py`.
- Bytes: one function, `compute_io_bytes` (`analytical/__init__.py`). It sums `size_bytes` over non-virtual `TensorInfo`, or `valid_elements * element_size` when `ti.varlen` is set. There is no per-node or per-op byte formula.
- Rates: `derive_throughputs` in `analytical/__init__.py` (decimal GB and TFLOP; divides by the median of `kernel.median_ms`). Wired in `execution/suite_runner.py` (OOTB) and `execution/oracle.py` (tuned: the same flops and bytes, the tuned median).
- Version: `ANALYTICAL_FORMULA_VERSION` in `analytical/__init__.py`; written to the row as `flops_formula_version` (`suite_runner.py`); pinned by `tests/unit/test_perf_integrity.py`.
- Not in the repo: a peak-spec table, arithmetic intensity, efficiency percent, roofline math. `metrics/roofline.py` only wraps `rocprof-compute --roof-only` and records CSV paths. DB-43 is therefore a guard for future code.
- Docs contract: `docs/methodology.md` (rates are "graph-normalized ... not hardware utilization"; `io_bytes` is footprint, not a lower bound on HBM traffic) and `docs/results-schema.md` (the `tflops`, `gbps`, `io_bytes`, version and `_gb` rows).

## Checks

### DB-36: A handler that returns None, or reads a wrong key, drops whole-graph FLOPs without a warning

**Applies when:** the diff touches `metrics/analytical/**`, adds an op to the FLOP dispatch table, adds or edits a file under `graphs/`, or bumps `rocm-pin.json` in a way that changes hipDNN node attributes or the graph JSON writers. Key placement is DB-6 (`SEM`); this is the metric-side instance.

**Look for:** a handler that reads a key hipDNN does not write, or a renamed key, and so returns `None`. `compute_flops` then returns `None` for the whole graph. Only the unknown-node-type branch calls `warn_once` (`analytical/__init__.py`, `compute_flops`); a handler returning `None` stays silent, so `tflops` prints `-` and nobody sees why. The result is `null`, not a wrong number. Check each key string against what hipDNN writes: for example `out_0_tensor_uid` (`elementwise.py`), `in_tensor_uid` (`reduction.py`), `dx_tensor_uid` (`normalization.py`), the conv and matmul attribute keys, and the placement rules in `_common.py`. A test graph typed by the same author that wrote the handler shares the author's misreading (DB-3). Real instances: a reduction handler that read `x_tensor_uid` where hipDNN uses `in_tensor_uid` returned no FLOPs on every real graph; a grouped-conv handler read a non-existent `group_count` key, so the count was too high by the group factor. hipDNN's graph JSON writes an unset optional attribute as an explicit `null`, and `dict.get(key, default)` returns `None` for it, so a handler must treat `null` like an absent key (`_node_param` in `execution/pytorch_ops/_common.py`).

**Prove it:**

1. Local (numpy only), file `tests/unit/metrics/test_analytical.py`: for every `graphs/*.json`, and every graph the PR adds, assert `compute_flops(json.load(f)) is not None` and `list_unsupported_node_types(g) == []`. Expected green on `main`: every graph in `graphs/` returns non-None FLOPs, and no test globs `graphs/`. Mutant: rename one key string in one handler; the sweep must go red. If the PR adds no such sweep, a finding on a changed handler is a test-gap and the fix is the sweep.
2. For a new handler, a hand-sized graph copied from a real hipDNN dump (not hand-typed keys) with the expected integer computed by hand from an external source.

**Tier:** IMPORTANT. BLOCKING if the PR adds a handler whose keys were checked only against a test graph the author wrote.

Related: DB-2, DB-3, DB-6.

### DB-37: `io_bytes` is footprint, not traffic: strides, stride-0, padding, ragged, storage width

**Applies when:** the diff touches `graph/tensor_info.py`, `graph/varlen.py`, `common/dtypes.py`, `compute_io_bytes`, adds a tensor flavour (ragged, paged, packed fp4 or fp8, block-scale tensors), or writes a sentence about bytes, GB/s, traffic or bandwidth in docs or a PR body (claims are DB-10).

**Look for:** `gbps = footprint / median` read as bandwidth. The footprint is storage-span based and implemented by `storage_elements` (`graph/tensor_info.py`): read its rule at `<head>` for holes, stride-0 broadcast, empty `strides`, and a dims/strides length mismatch (it raises). Non-ragged padded tensors count whole, varlen tensors count valid elements only (`valid_elements`), so one function mixes three byte semantics. `size_bytes` uses the storage dtype size from `common/dtypes.py`, not the numpy host dtype. Pass-by-value scalars: `compute_io_bytes` skips only `is_virtual`, but the allocators also skip `is_pass_by_value` (`buffer_manager.py`, `buffer_set_bytes`; `TensorInfo.is_pass_by_value` is unused in metrics). The effect is a few bytes (a drift marker, not a visible bug), but it breaks an exact-equality test against the allocator. The docs promise only footprint (`docs/methodology.md`, the `io_bytes` non-guarantee). A PR that changes what is counted without updating the docs, or that says "traffic" or "HBM bandwidth", is wrong.

**Prove it:**

1. Local, `tests/unit/metrics/test_analytical.py::TestComputeIoBytes`. List which of these the existing tests already cover (read the class at `<head>`): virtual skip, one dtype, empty graph, padded varlen, strided-with-holes, stride-0, ragged (`VarlenLayout.starts` set), fp8, bf16, int64, empty `strides`, pass-by-value. For each uncovered case, hand-compute the expected byte count from `storage_elements` and `valid_elements` (`graph/tensor_info.py`) and the element size in `common/dtypes.py`, then assert it. Cases to size:
   - padded varlen: valid elements against padded elements.
   - stride-0 broadcast axis.
   - a stride with a hole between rows.
   - pass-by-value: a `TensorInfo` with `value` set (see its fields in `tensor_info.py`) beside a normal tensor; assert `compute_io_bytes` equals the normal tensor's bytes. Red by the scalar's bytes.
2. Standard cross-check (local; the buffer-manager side may need the run host if the test file imports torch, check the imports first): `compute_io_bytes(infos)` equals the allocator's own sum, `buffer_set_bytes(infos)` in `execution/buffer_manager.py` (`storage_elements * element_size` over non-virtual, non-pass-by-value tensors), on every non-varlen graph. Any difference is exactly the pass-by-value case above or a varlen or paged case (DB-38). The pattern `TensorInfo.size_bytes == numpy-storage.nbytes` exists in `tests/unit/execution/test_varlen_storage.py` and `tests/unit/execution/test_buffer_manager_dtypes.py`.
3. Mutant (local): replace `valid_elements * element_size` by `size_bytes` in the varlen branch of `compute_io_bytes`; the padded-varlen byte test in `test_analytical.py` must go red (valid-element bytes against padded bytes, both hand-computed).

**Tier:** IMPORTANT when a PR changes what is counted without updating the docs. BLOCKING when a doc or the PR claims "traffic" or "HBM bandwidth", or when `gbps` is compared against a hardware peak. SUGGESTION for the pass-by-value drift alone.

Related: storage widths are DB-8 (`INPUTS`); claims are DB-10 (`CONTRACT`).

### DB-38: Paged and varlen: the FLOP numerator and the byte numerator describe different data

**Applies when:** the diff touches `graph/varlen.py` paged resolution, the paged branch of `metrics/analytical/sdpa.py`, `compute_io_bytes`, or a PR or doc sentence with "paged", "page table" or "KV cache" next to "byte", "GB/s" or "correct".

**Look for:** for a paged SDPA, FLOPs sum over live KV lengths from the input data (`sdpa.py`, with a fallback when no input data exists: read it at `<head>`), but `compute_io_bytes` counts the whole K/V page pool and the page tables, because `resolve_varlen_layouts` gives paged K and V no `varlen` (`graph/varlen.py`). `gbps` inflates with pool oversizing and `tflops` does not. Ragged Q and O over paged KV count valid elements only, while the cache counts whole. Fixture for the check: `graphs/sample_sdpa_paged.json`.

**Prove it:** local (numpy), `tests/unit/metrics/test_analytical.py`. Build the `sample_sdpa_paged` tensor list. Compute the expected `compute_io_bytes` from `graphs/sample_sdpa_paged.json` with the footprint rule in `storage_elements` and the element sizes in `common/dtypes.py`. Change the `seq_len_kv` input data to a smaller value. Assert `compute_io_bytes` does not change while `compute_flops(graph, input_data)` drops. If the PR says paged bytes are live-length bytes, that assertion contradicts it. The docs say bytes are not live (`docs/methodology.md` and `docs/results-schema.md`, the `io_bytes` rows). Whether a byte-side paged test exists: read `test_analytical.py` at `<head>`; the FLOP-side paged tests are there.

**Tier:** IMPORTANT. BLOCKING if the PR body or docs claim paged bytes are "correct" or "live" and the code disagrees: a PR that says paged graphs get correct FLOP and byte counts while the byte path still counts the whole pool is the typical case.

Related: DB-10 is the claim-against-code rule; DB-2 is the paged FLOP copy.

### DB-39: Metric failure is silent: a probe raise leaves a success row with null rates

**Applies when:** the diff touches the `try/except` around `compute_flops` and `compute_io_bytes` in `execution/suite_runner.py`, changes what those functions may raise (`ValueError` in `tensor_info.py`, `UnsupportedGraphError` for an unresolved ragged tensor), or adds a new raising path to the analytical code.

**Look for:** a bare `except Exception` that calls `warn_once` and returns `None`. The row keeps `status=success`, `tflops` and `gbps` are `null`, and no entry is added to the row's `warnings[]`; only a once-per-graph stderr line records it. A consumer cannot tell "probe failed" from `--no-metrics`. The closest rule is DB-13 (how a refused graph is reported, `INPUTS`); this is the metrics-only facet.

**Prove it:** unit test on the `_GraphContext` builder in `suite_runner.py` with a malformed tensor (strides length not equal to dims length): assert the row carries a warning, not only stderr. The builder's import chain may need torch; run locally if it imports, else on the run host. The existing integration test only checks the `--no-metrics` case (`tests/integration/test_suite_execution.py`).

**Tier:** SUGGESTION. IMPORTANT if the PR introduces a new raising path.

### DB-40: Rate denominator and comparability: the row's own median, one timing mode, one numerator

**Applies when:** the diff touches `derive_throughputs`, the column set in `reporting/reporter.py`, a new timing or cache mode, a new runtime or executor, a new backend in `aiter_executor`, a new fusion in `pytorch_ops/`, a handler that materializes a virtual tensor, or a new consumer of `tflops` or `gbps` (compare, a dashboard, a summary).

**Look for:**

- Denominator: `derive_throughputs` must divide by that row's own `kernel.median_ms` (`suite_runner.py`: `ctx.flops, ctx.io_bytes, kernel.median_ms`). The tuned row uses the same numerators and the tuned median by design (`oracle.py`, pinned by `tests/unit/execution/test_oracle.py`).
- Mode gate: `vs_best` is gated on one `(mode, launch_mode)` (`reporter.py`), but the `tflops` and `gbps` columns are not. Rows in different modes (events, staged, block; warm, cold, rotate) show comparable-looking rates. A warm working set below L2 or MALL gives `gbps` above HBM peak (admitted in `docs/methodology.md`). A new ratio across rows must carry the same gate. `compare.py` does not use `tflops` or `gbps`.
- Shared numerator: one graph numerator serves every runtime row. PyTorch runs a fused hipDNN graph as separate ops with real intermediates; AITER and rocKE rows add output allocation, head padding, fills, split-KV scratch and varlen per-batch copies. Their GB/s overstates the efficiency of the hardware work they did. The rule is stated in `docs/methodology.md`; the disclosure is `timing.timed_work_notes` (`aiter_executor.py`, `pytorch_ops/_common.py`, `pytorch_executor.py`; `varlen_per_batch_copy` is one note).

Timing-side problems (what runs in the span, mode choice, notes completeness) go to `TIMING` (DB-25, DB-31, DB-33); hand them off as `METRICS: <line>`.

**Prove it:**

- Local: `derive_throughputs` with hand inputs, `flops=2e9, ms=2.0` gives 1.0 TFLOP/s, and `io=3e6` gives 1.5 GB/s; `TestDeriveThroughputs` is in `test_analytical.py`. Show the new code divides by the same `median_ms` the row reports (`row.ootb.gpu_kernel_stats.median_ms`). The oracle-side test (`test_oracle.py`) may import torch; check before running locally.
- For a new cross-row ratio, require the `vs_best` gate. Mutant: remove the gate; a mixed-mode test must go red.
- For a new backend: list the extra kernels and allocations in its timed span and show each appears in `timed_work_notes`. GPU recipe, `untested recipe` (GPU host, after approval): run with `--pytorch-dispatch` or `--trace` and compare the kernel list with the notes.

**Tier:** IMPORTANT for a new cross-row comparison or a new runtime whose rate is advertised as a ranking. SUGGESTION otherwise.

Related: DB-9 (unsettled semantics), DB-25, DB-31.

### DB-41: A formula change needs `ANALYTICAL_FORMULA_VERSION`; proxy multipliers and the dgrad/wgrad mapping

**Applies when:** any hunk in `metrics/analytical/{conv,matmul,elementwise,normalization,reduction}.py` changes an expression or a multiplier, or adds an op.

**Look for:**

- Version: a changed formula without a bump of `ANALYTICAL_FORMULA_VERSION` (`analytical/__init__.py`) makes old and new result files silently incomparable. Only an equality test exists (`tests/unit/test_perf_integrity.py`, `== <current version>`); it cannot detect a missing bump. Check that the bump, the test and the two docs agree: the version row in `docs/results-schema.md` and the proxy list in `docs/methodology.md`.
- Proxy multipliers are not exact counts: the per-op constants are listed in the `analytical/__init__.py` module docstring and `docs/methodology.md`; read them at `<head>`. Check that the handlers (`normalization.py`, `elementwise.py`, `reduction.py`) agree with that list, including where one op reuses another's constant. A PR that changes one needs a source citation.
- `ConvolutionBwd` and `Wrw` pass dx or dw into the forward formula. This is right only if `N` is read from the activation-shaped tensor (`conv.py`).
- Matmul takes `K` from `a` and the batch from `c` (`matmul.py`; read the exact indexing at `<head>`). Right for batch broadcast (`sample_matmul_broadcast`: hand-compute the expected FLOPs from the graph). Wrong if `a` ever carries a transpose flag the dims do not already reflect.
- MoE counts assume `first_token_offset` routes every row (`matmul.py`; runtime data).
- Past FLOP defects of this kind: grouped conv not multiplied by the group count, conv1d returning `None`, backward SDPA, MoE. What the current `ANALYTICAL_FORMULA_VERSION` defines for missing dims, scalar `[]` and a 0 count is documented in `docs/results-schema.md` and `docs/methodology.md` (DB-42).

Mask meaning and per-node parity with hipDNN is DB-2 (`SEM`); this check owns the number and the version.

**Prove it:** local, `tests/unit/metrics/test_analytical.py`.

1. Hand-size the graph (3 to 6 dims) and write the expected value from the external source (MIOpen `conv_driver.hpp`, CK norm benchmarks) in the test, not from the handler.
2. Mutant: change one multiplier by one. A test using that op must go red. Find the existing killers in `test_analytical.py` at `<head>`.
3. Check that the version constant changed in the same diff and that the `== N` test was updated.

**Tier:** BLOCKING when a formula changes without a version bump or doc update. IMPORTANT for a changed multiplier without a source citation. SUGGESTION for proxy-purity remarks.

The proxies are listed in the `analytical/__init__.py` module docstring and `docs/methodology.md`. Related: DB-2, DB-11.

### DB-42: Unknown, zero and non-finite are three different values; decimal against binary units

**Applies when:** the diff touches `tensor_dim_product` (`analytical/_common.py`), `derive_throughputs`, the schema text for `tflops` or `gbps`, a new schema key ending `_gb`, `_gbps` or `_mb`, or a new reporter column.

**Look for:**

- Unknown against zero: `tensor_dim_product` returns `None` for absent dims, 1 for `[]`, 0 for a zero dim (`_common.py`). `derive_throughputs` maps a 0 numerator to `0.0` and `None` to `None`. A "simplification" such as `or 0`, `if not flops` or `max(..., 1)` turns `-` into a fake `0.00` TFLOP/s. Handlers that test `not x` treat an empty dict as missing; conv returns `None` for `dims` shorter than 3 (`conv.py`).
- Non-finite and non-positive medians must give `None`, not `inf` or a division error.
- Units: `derive_throughputs` fixes the rate units (decimal or binary; read its divisors at `<head>`). `docs/results-schema.md` defines the unit of each environment key ending `_gb`. `reporter.py` prints `io` in its own unit next to `gbps`. Flag a new field named `gb` or `gbps` whose divisor differs from those, or a comparison of `gbps` with a spec in the other unit family (GiB against GB is a 2^30/10^9 ratio, about 7.4%). The unit risk arises only when new fields are added.

**Prove it:** local, `test_analytical.py`.

1. Four corners: `(None, None, 1.0)` gives `(None, None)`; `(0, 0, 1.0)` gives `(0.0, 0.0)`; `kernel_median_ms` in `{0, -1, nan, inf}` gives `(None, None)`; a node output with missing `dims` gives `compute_flops is None`. Mutant: `if flops` instead of `if flops is not None` must fail the zero case. Existing tests: `TestDeriveThroughputs` in `test_analytical.py` and the throughput tests in `test_perf_integrity.py`.
2. Units: hand inputs for `derive_throughputs` whose decimal answer is exact arithmetic (the existing unit test is in `test_analytical.py`). Mutant: change the divisor to the binary unit. It must go red. A new field needs one numeric example in the schema row that matches the code.

**Tier:** IMPORTANT for the zero and unknown conflation. SUGGESTION for units, IMPORTANT if a new field is documented without a unit.

Related: DB-7 (boundary inputs), DB-21 (schema compatibility), DB-10.

### DB-43: Rates beside failed or unchecked verdicts; future peak, efficiency or roofline code

**Applies when:** the diff changes what the reporter or the CSV exports with `tflops` or `gbps`, adds a "best rate", "max TFLOP/s" or any aggregate or dashboard over rates, or the diff matches `peak|efficien|intensity|roofline|%.*of` or adds a table keyed by gfx name.

**Look for:**

- Verdict: `tflops` and `gbps` exist for every `status=success` row (`suite_results.py`), including a row whose `verdict` is `fail` or `unchecked` (`suite_runner.py` writes them whenever a probe exists). The CSV rows (`suite_results.py`) and the table (`reporter.py`) print them with no verdict filter, while `vs_best` excludes ineligible verdicts (`reporter.py`; `unchecked` rows are excluded from ranking only when validated rows exist, and only ranking is filtered). A fast wrong engine looks like a high-TFLOP/s engine. Any new aggregate must exclude them. Check whether nightly consumers (`tests/unit/data/quartz/nightly`) filter on `verdict`.
- Future code: the repo has no peak table, arithmetic intensity, efficiency percent or roofline math (`rg -i "peak|efficiency|arithmetic.intens"` over `src` finds only an unrelated memory-estimate comment). A PR that adds one inherits DB-37 (footprint is not traffic), DB-38 (pool against live length) and DB-40 (warm-cache `gbps` above HBM peak). Also: key the peak by arch and dtype (`metrics/roofline.py` notes `rocprof-compute` profiles FP32 only); `detect_arch()` can return `"unknown"` and that must not be a table key (`metrics/arch.py`); MFMA peaks differ for fp16, bf16 and fp8; clocks throttle (`clocks_after`).

**Prove it:** local.

1. A row with `verdict="fail"` and a finite `derived_tflops_per_s`: the new summary must exclude it. Show that the CSV `rows` in `suite_results.py` still emit `tflops` for it.
2. For efficiency code: a hand example (bf16 GEMM 4096^3 on a named arch, peak from the vendor spec, time X, efficiency computed by hand); assert the dtype key is present; show that arch `"unknown"` gives `None`, not a default peak.

**Tier:** IMPORTANT for a new aggregate over rates; SUGGESTION for the existing columns. BLOCKING if efficiency is derived from footprint bytes and shown as bandwidth utilization.

The docs state the rates are "not physical hardware utilization" (`docs/methodology.md`). Related: DB-4, DB-5, DB-13.

## Not checks

These hazards were examined and not kept. Do not re-raise them without new evidence.

- Virtual and intermediate tensors in fused graphs are excluded from bytes (the `is_virtual` skip in `compute_io_bytes`). That is ideal-fusion bytes and is documented. Pointwise FLOPs for fused nodes count per node at that node's output dims, including virtual outputs, which matches the real arithmetic; there is no byte double-count.
- A tensor read by two nodes counts once, because bytes come from the tensor list, not the edges. This is consistent with the footprint definition.
- Workspace and rng-dump or philox buffers are not in `io_bytes`; workspace is reported separately (`suite_results.py`). Documented.
- Element sizes: `common/dtypes.py` defines the storage size of every dtype (fp8, bf16 and the rest), and `size_bytes` uses it, not the numpy host dtype. The "bf16 counted as a float32 host array" trap does not reach the metrics. Only a missing bf16 or fp8 test case is worth noting, under DB-37, when bytes are touched.
- The host-memory estimate for the reference (`validation/providers/pytorch_provider.py`) is an admission estimate, not a reported metric: DB-23 (`INPUTS`).
- FLOP parity with hipDNN semantics, including the mask meaning in both copies: DB-2 (`SEM`).

## Method

For each changed metric path, the reviewer states before judging:

1. which reported field it feeds (`analytical_flops`, `analytical_io_bytes`, `tflops`, `gbps`, `flops_formula_version`);
2. the data the number describes (full footprint, valid elements, live lengths) and the data the neighbouring number describes;
3. the denominator and the timing mode of the row.

Where each proof runs:

- Local (numpy and pytest, no torch): `tests/unit/metrics/test_analytical.py`, the `ANALYTICAL_FORMULA_VERSION` test in `tests/unit/test_perf_integrity.py`, the DB-36 graph sweep, all hand-sized byte and rate tables, the four corners and the unit checks (DB-36, DB-37 steps 1 and 3, DB-38, DB-41, DB-42, the DB-43 hand examples). Check the imports of any other test file before running it without torch.
- Needs the run host or may need torch: the allocator cross-check if the buffer-manager test imports torch, the `suite_runner` context-builder test (DB-39), the oracle throughput tests (DB-40).
- Needs a GPU and the user's approval, `untested recipe`: the extra-kernels list for a new backend (DB-40, `--pytorch-dispatch` or `--trace`).

Report one line per check in `Checked, no finding`, each `DB-n: no finding <evidence>` or `DB-n: N/A <reason>`:

- DB-36: handler `None` and wrong keys (graph sweep)
- DB-37: footprint bytes against allocator sum
- DB-38: paged and varlen numerator mismatch
- DB-39: probe failure visible in the row
- DB-40: rate denominator, mode gate, shared numerator
- DB-41: formula version bump, proxies, dgrad/wgrad mapping
- DB-42: unknown, zero, non-finite; units
- DB-43: rates beside bad verdicts; peak, efficiency, roofline code

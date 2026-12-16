# Lane: reproducibility (`REPRO`)

This lane judges whether the inputs the engine and the reference see are reproducible from the recorded seed and recipe, and whether a change to input generation is visible in the results. It answers: does the same `(seed, recipe)` still give the same tensors, does a new draw leave the old tensors alone, do engine and reference still read one set of lengths, can a reader tell that two result files used different inputs, and is any randomness on a product path unseeded.

Runs code: proof. The checks are static reads; the proofs are numpy-only and run locally unless a step says run host. The lane itself never runs code; a proof that needs the run host goes into `r<k>/lanes/REPRO-run/` as an exact recipe (phase A), the orchestrator runs it (phase B), and `REPRO-f1` turns the phase B logs into verdicts. Trigger: see `## Trigger`. When the trigger does not hold, the lane returns only `N/A: <reason>`.

Read first: `lanes/common.md`.

Cites give a path and a symbol; locate them at the pinned head (`git show <head>:<path>`). The structure is the claim.

Evidence tag: `untested recipe` = a recipe nobody has run. A reviewer who runs it for the first time says so in the finding.

## Trigger

The lane runs when the diff changes any of these paths (repo-relative), or any added line matches a pattern below.

Paths:

- `src/dnn_benchmarking/execution/{buffer_manager,varlen_inputs,sdpa_backward_inputs,sdpa_dropout,oracle,aiter_executor}.py`
- `src/dnn_benchmarking/common/blocks.py`
- `src/dnn_benchmarking/config/benchmark_config.py` (hunks on `seed`, `input_recipe`, `INPUT_RECIPE_*`)
- `src/dnn_benchmarking/cli/{hipdnn_tuned_child,cudnn_tuned_child,internal_profiling}.py`
- `src/dnn_benchmarking/metrics/profiling_orchestrator.py`
- `src/dnn_benchmarking/reporting/{compare,suite_results}.py` (hunks on `seed`, `input_fingerprint`, `_GATED`)
- `src/dnn_benchmarking/execution/suite_runner.py` (hunks that build `input_data` or call `input_fingerprint`)
- `tests/unit/execution/{test_input_dropout,test_varlen_inputs}.py`, `tests/unit/config/test_benchmark_config.py`

Code patterns (added lines, any file under `src/`, plus `tests/`):

- `rg -n "rand|seed|fingerprint|INPUT_RECIPE"`
- `torch\.(rand|randn|randint|rand_like|randn_like)`, `np\.random\.`, `default_rng`, `SeedSequence`, `import random`, `manual_seed`
- `generate_input_data(`, `generate_varlen_inputs(`, `resolve_varlen_layouts(`

## What is already sound

Do not re-raise these. `rg 'np.random\.(seed|rand|normal)|import random|manual_seed' src` has no hit.

- No global RNG. `generate_input_data` builds a fresh `np.random.default_rng(seed)` per call (`execution/buffer_manager.py`). Graph order and suite order cannot change inputs.
- Fresh generator per graph: every graph calls `generate_input_data` itself and gets its own context (`suite_runner.py`).
- Seed default is 0, not `None` (`config/benchmark_config.py`; regression test in `tests/unit/config/test_benchmark_config.py`). A `None` default leaves the profiling child without the seed.
- Seed and fingerprint are recorded: `run.config.seed` (`cli/suite_runner_cli.py`; `docs/results-schema.md`), the console banner (`reporting/reporter.py`), and a per-graph `input_fingerprint` (`suite_runner.py`; `docs/results-schema.md`).
- Engine, reference and children share seed and recipe. All runtimes read one `ctx.input_data` (`suite_runner.py`). Tuned, cuDNN and profiling children regenerate from the same `(seed, recipe)` (`cli/hipdnn_tuned_child.py`, `cli/cudnn_tuned_child.py`, `cli/internal_profiling.py`); the parent forwards them (`execution/oracle.py`, `metrics/profiling_orchestrator.py`).
- Dropout and varlen own their streams: dropout draws from `SeedSequence(seed).spawn(1)` (`buffer_manager.py`), varlen from `default_rng([seed, _STREAM])` (`execution/varlen_inputs.py`).
- The block-wise draw is order-stable (the comment in `buffer_manager.py`; `BLOCK_ELEMENTS = 1 << 22` in `common/blocks.py`).
- No unseeded randomness in `tests/unit` (the only hits are in `tests/integration`; see DB-12 in `lanes/test-quality.md`).

## Checks

### DB-44: Input-generation change without a recipe-version bump or compare gate

**Applies when:** the diff touches `_draw_float_block`, the fill loop of `generate_input_data`, `_tensor_roles`, `_signed_input_uids`, `_fp32_conv_input_uids`, the dropout or page-table inputs (execution/buffer_manager.py), `varlen_inputs.py`, `sdpa_backward_inputs.py`, `common/blocks.py`, or `INPUT_RECIPE_*`.

**Look for:** a change to which values a given `(recipe, seed)` produces (distribution, scaling, role assignment, draw order, block size) while `INPUT_RECIPE_VERSION` stays at 1 (config/benchmark_config.py). Every input value changes and nothing says so. Moving fp16 conv data to U[-1,1) or rescaling the `centered` SDPA Q/K/V in `buffer_manager.py` changes the distribution; the constant must move with it. The maintainers have noted an SDPA-backward input change as a "tool version" note (docs/methodology.md) rather than a recipe-version bump, so do not assume the constant moves on its own. The guard is weak in two places. `compare.py` gates only `("cache_mode", "timing_block", "input_recipe")` (reporting/compare.py, `_GATED`): it does not gate `input_recipe_version`, `seed` or `input_fingerprint`, and `_config_warnings` (compare.py) only warns on a key difference. The version is hashed into the fingerprint (buffer_manager.py hashes `v{INPUT_RECIPE_VERSION}`), but a version bump alone does not stop `compare` from putting two files side by side. No test pins the constant or a golden fingerprint (`rg INPUT_RECIPE_VERSION tests` has no hit).

**Prove it:**

- Local (numpy only): on base and head, over a fixed small graph set (one per role: conv fp16, batchnorm, SDPA forward, SDPA with dropout, varlen) and every recipe in `INPUT_RECIPE_CHOICES`, call `generate_input_data` and print `input_fingerprint`. Expect identical fingerprints unless the diff bumps `INPUT_RECIPE_VERSION`. A changed fingerprint with an unchanged constant is the finding. `untested recipe`.
- The fingerprint samples tensors above 64 KiB (DB-47), so also diff `sha256(arr.tobytes())` per tensor for a graph with a tensor above 64 KiB.
- Gate gap: when the version is bumped, check that the PR also makes `compare` refuse or flag two files with different versions (read `_GATED` in compare.py and the gate tests). A bump with no gate is a finding.

**Tier:** IMPORTANT. BLOCKING when the PR also compares against stored baselines or claims trend continuity. The failure is silent: every run still passes.

Related: DB-21 covers result-file compatibility, not input-value compatibility.

### DB-45: A new draw on a shared generator shifts later tensors

**Applies when:** the diff adds a branch to the `generate_input_data` loop, a new `_*_input_uids` set, a new generator that takes `rng`, reorders `tensor_infos`, or changes how many values a tensor draws.

**Look for:** all unconstrained float tensors share one `rng`, consumed in `tensor_infos` order (buffer_manager.py, `generate_input_data`). A new role that draws from that `rng`, a reorder, or a change in draw count moves every later tensor. Dropout and varlen were split onto their own streams for this reason (buffer_manager.py, execution/varlen_inputs.py, docs/methodology.md). A new special-input class (paged tables, backward inputs) must own a stream too; no equivalent pin exists for paged tables or backward-input generation. Order comes from `GraphLoader.extract_tensor_info`.

**Prove it:** local. Generate inputs for a graph without the new feature and with it; assert `np.array_equal` for every pre-existing uid. Model: `test_non_dropout_inputs_do_not_change_with_dropout_fill` (tests/unit/execution/test_input_dropout.py). Expect green when the new class uses its own `SeedSequence.spawn` stream. Mutant: pass the shared `rng` to the new generator; the test must go red. Green on the mutant means the test does not cover the shift. `untested recipe` for any class other than dropout.

**Tier:** IMPORTANT. The drift is silent, and it feeds DB-44.

Related: DB-3 and DB-11 cover the test gap in part; neither covers stream isolation.

**Look also for:** inputs that depend on the device or the torch version (SDPA-backward O and stats) and are regenerated in a second process. The two processes can then draw different values for one `(recipe, seed)`. Use the DB-58 boundary inventory (`lanes/process.md`) to find these.

### DB-46: Varlen lengths drawn once, shared by engine and reference

**Applies when:** the diff adds a caller of `generate_varlen_inputs` or `generate_input_data`, a new child or runtime that builds inputs, or edits the length constraints (`_draw_bounded`, execution/varlen_inputs.py).

**Look for:** a second draw, or a draw with a different `seed`. `resolve_varlen_layouts(tensor_infos, graph_json, input_data)` reads lengths out of the `input_data` already drawn (suite_runner.py, cli/hipdnn_tuned_child.py, cli/cudnn_tuned_child.py). A path that draws again gives engine buffers sized for other lengths than the reference sees. Every caller derives lengths from the same `input_data`; a new caller is the hazard. Also check that length edits keep the invariants documented in varlen_inputs.py (minimum at least 1, maximum at most `S`, at least one padded and one full batch).

**Prove it:**

- Local: `rg -n "generate_varlen_inputs|generate_input_data" src` on base and head. Expect exactly the existing call set; any new site must pass the already-drawn `input_data` on.
- Local: for `seed in range(12)` (the repo's `SEEDS` in tests/unit/execution/test_varlen_inputs.py), assert the lengths satisfy the invariants. One seed is not proof (DB-4's seed-sweep rule).

**Tier:** IMPORTANT.

Related: boundary values of the lengths are DB-7 (`INPUTS`).

### DB-47: Fingerprint fidelity: sampled above 64 KiB, children never recheck

**Applies when:** the PR text or a doc claims "same inputs", "inputs unchanged" or "bit-identical inputs"; or the diff adds an input generator path, a child process, or a runtime that regenerates inputs; or edits `input_fingerprint`.

**Look for:** a claim that rests on `input_fingerprint`. Above 64 KiB it hashes only the first, a strided and the last 4096 bytes of each tensor (buffer_manager.py, `input_fingerprint`). A change in the middle of a large tensor, or an input skew between engine and reference, leaves it unchanged. The fingerprint is computed in the parent only (suite_runner.py); tuned, profiling and oracle children regenerate inputs but neither emit nor compare a fingerprint (cli/hipdnn_tuned_child.py). docs/results-schema.md documents the sampling, so a PR that follows the doc is honest. A PR that claims bit-identical inputs from a fingerprint match is not.

**Prove it:**

- Local: generate a tensor above 64 KiB, flip one element at index `n // 3`, and assert the fingerprint does not change. This shows the blind spot. For a bit-identical claim, require `sha256(arr.tobytes())` per tensor.
- Child path (run host, needs a hipDNN build, `untested recipe`): print `input_fingerprint` in the parent and in the child for the same `(seed, recipe)`. Expect equal.

**Tier:** SUGGESTION. IMPORTANT when the PR text claims bit-identical inputs without a full hash.

Related: claims in a PR body are also DB-10.

**Look also for:** a path that ships inputs (an npz) instead of regenerating them. A fingerprint match is then vacuous, because both sides read the same file. Check that every child kind receives the shipped path; a kind that misses it (the cuDNN tuned child is the one to check) regenerates its own inputs. Use the DB-58 boundary inventory (`lanes/process.md`).

### DB-48: Unseeded randomness and dropout seed/offset semantics on product paths

**Applies when:** the diff adds `torch.rand*`, `np.random.*`, `import random` or `default_rng` anywhere under `src/`; or touches `execution/aiter_executor.py` prebuild; or touches `sdpa_dropout.py`, `_generate_dropout_input`, `check_rng_dump`, or any text about dropout seed, offset or mask.

**Look for:**

1. Unseeded draws. The one known site is the prebuild in `execution/aiter_executor.py`: prebuild and self-test tensors come from `torch.randn` with no seed. They only warm-compile kernels and the outcome is pass or fail of preparation, so values should not decide it, but a failure there is not reproducible. Any other new hit in `src/` should come from `generate_input_data` or a seeded generator. AGENTS.md has no seeding rule (`rg seed AGENTS.md` is empty), so cite this check, not DB-1.
2. Dropout semantics. Seed and offset values come from `dropout_rng` (random in [1, 2^31-1], or 1 for a non-integer dtype; buffer_manager.py); the mask is a Bernoulli draw with a default keep rate of 0.9 when no `dropout_scale` is given. These are reproducible, but they are not hipDNN Philox state. The reference never replays them; it validates dropout only through the engine's `rng_dump` (execution/pytorch_ops/handlers/sdpa.py, docs/methodology.md; the decline rules are in docs/methodology.md). A PR that treats the values as hipDNN-compatible Philox state, or lets the reference replay seed and offset, is wrong.

**Prove it:**

- Local: `rg -n "torch\.(rand|randn|randint|rand_like|randn_like)|np\.random\.[a-z]" src` on base and head. Expect no new hit beyond the `aiter_executor.py` prebuild.
- Local: `generate_input_data` twice with one seed gives identical seed, offset and mask (exists in tests/unit/execution/test_input_dropout.py). Check the mask's empirical keep rate against `1/scale` over a large mask and several seeds.
- Engine side (run host with a hipDNN build, `untested recipe`): run a Philox graph twice with the same seed tensor and assert `rng_dump` is identical.

**Tier:** SUGGESTION for an unseeded draw that cannot decide pass or fail. IMPORTANT when the PR changes dropout semantics, or when an unseeded value reaches a validated or timed tensor.

Related: parity of dropout with hipDNN is DB-2; semantics hipDNN has not settled are DB-9.

## Not checks

These hazards were examined and not kept. Do not re-raise them without new evidence.

- Cross-graph RNG state: none; each graph gets a fresh generator (suite_runner.py).
- The reference regenerating inputs apart from the engine: it does not; all runtimes share `ctx.input_data`.
- `torch.use_deterministic_algorithms` missing: the reference is a MATH, fp32 pass and the repo makes no determinism claim (docs/methodology.md). Do not flag the absence.
- Dropout seed colliding with the float stream: it uses its own spawned stream (buffer_manager.py).
- `set()` or dict ordering in fill order: not used; the fingerprint sorts uids (buffer_manager.py).
- Single-seed pass or fail proofs and tolerance margins that depend on the distribution: these are DB-4's seed sweep (`VERDICT`), not this lane.
- Engine nondeterminism (atomic accumulation in a backward kernel) mistaken for tool flakiness or hidden by tolerance: this is `VERDICT`'s.
- Unseeded GPU integration tests: this is DB-12's **Look also for** in `lanes/test-quality.md`.

## Method

1. Place the diff: does it change which values a `(recipe, seed)` produces (DB-44, DB-45), who calls the generators (DB-46), how a reader can tell inputs changed (DB-47), or randomness outside `generate_input_data` (DB-48)?
2. Run the cheapest proof first: the fingerprint sweep of base against head over `INPUT_RECIPE_CHOICES` and the fixed graph set (DB-44), then the `rg` for new unseeded draws in `src/` (DB-48). Both are numpy-only and run locally.
3. Only the child fingerprint comparison (DB-47) and the Philox `rng_dump` rerun (DB-48) need the run host. Write them into `r<k>/lanes/REPRO-run/` and list them in **Approval requests**.

Report one line per check in `Checked, no finding`: `DB-44: no finding <evidence>` through `DB-48`, or `DB-n: N/A <reason>`.

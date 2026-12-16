# Lane: verdict (`VERDICT`)

Judges whether a wrong engine would pass the tool's own validation. It asks what the comparison skips, whether the tolerances hide a plausible wrong engine, and whether a simulation with the tool's own inputs and tolerances catches each one. It also judges tolerance moves: a changed tolerance, comparison rule or input magnitude must be shown at the old and the new value, because the fixed `atol` is absolute and a changed input recipe loosens or tightens validation without any tolerance edit.

Runs code: yes-host. Trigger: `src/dnn_benchmarking/validation/`, `execution/{correctness,oracle}.py`, `graph/tensor_info.py` (`varlen`, `matching_infinities`), `execution/buffer_manager.py` (`generate_input_data` and input generation), `execution/sdpa_backward_inputs.py`, the reference and `unchecked` paths in `execution/suite_runner.py`, `ValidationConfig` (`config/benchmark_config.py`) and its CLI flags in `cli/parser.py` (`--rtol`, `--atol`, `--reference-precision`, `--validate`, `--input-recipe`), a new op handler under `execution/pytorch_ops/handlers/`, any tolerance or ULP hunk in `docs/methodology.md` or `docs/usage.md`, any tolerance table change; or diff text matching `rtol|atol|TOLERANCES|OP_TOLERANCES|unchecked|reference_precision|supports_float64`. When the trigger does not hold, the lane returns only `N/A: <reason>`.

Read first: `lanes/common.md`.

## Checks

### DB-4: would a wrong engine pass validation?

**Applies when:** input generation, layouts, the reference, the comparison or the tolerances change.

**Look for:** the plausible wrong engines for the feature (ignores `seq_len_kv`, reads the padding,
window off by one, wrong diagonal alignment, writes garbage in padded rows) and whether the tool's
verdict catches each one.

**Prove it:** simulate the wrong engine with the tool's own inputs and tolerances, not with `randn`:

- inputs from `execution/buffer_manager.generate_input_data` (U[0, 1) floats rounded to the graph
  type; signed U[-1, 1) only for the operands of an fp16-output convolution);
- storage through `_encode_to_storage` / `_decode`, so ragged layouts and padding are what an engine
  would read;
- tolerances from `execution/correctness.py:TOLERANCES` (and the `OP_TOLERANCES` entry for the node and
  dtype under test, via `tolerance_for`), read at `<head>`, compared with `validation/comparison.compare`.

Run several seeds and sizes; report the pass/fail split, not one run.

**Caution:** with non-negative uniform inputs an SDPA output is an average near 0.5, so extra or
missing keys move it little. A reviewer simulation that says zero padding hides an engine that
ignores `seq_len_kv`, and random padding exposes it, is not proven: with this tool's inputs at bf16
tolerance the outcome depends on seed and size. A detection argument needs this simulation. This
subtlety is specific to *masking* bugs (an engine reads the wrong set of keys): a value/formula
bug in an additive bias (wrong scale, wrong per-head slope, sign flip) is not subtle at the same
bf16 tolerance. Independent wrong ALiBi-slope formulas are caught at every seed and size at the bf16
`TOLERANCES` entry with plain U[0, 1) inputs and realistic head counts. Reserve the "might depend on
seed" framing for masking bugs; a score-modifier value bug does not need the hedge.

**Look also for (tolerance or input recipe changes):** when a tolerance or an input recipe changes, run
this simulation at the old and at the new value, not only the new one (DB-35). A detection or tolerance
claim that rests on one seed or one config is not proven: sweep seeds. The sweep is runnable locally
with numpy for the generator and comparator; the torch reference runs on the run host. The report is the
pass/fail split over seeds, for example 12 of 12, not 1 of 1. Tier: IMPORTANT for a detection claim,
SUGGESTION otherwise. Distribution dependence is real: an input distribution that overflows fp16 turns
whole graphs into NaN/Inf failures, and the centered-V special case in `execution/buffer_manager.py`
exists because the fp32 `atol` in `TOLERANCES` rejects cancellation.

### DB-5: what the comparison skips

**Applies when:** `validation/comparison.py`, `execution/correctness.py`, `execution/oracle.py`, or the
`varlen` / `matching_infinities` fields of `TensorInfo` change.

**Look for:** every position the comparison does not check (a `lengths` mask, matched infinities, an
`unchecked` verdict) and whether hipDNN defines those positions. SEM-008: rows at or past
`seq_len_q` hold O = 0 and stats = -inf; gradients past a length are 0. Defined positions are
compared; only storage that holds nothing (ragged padding) is skipped.

**Prove it:** a test-sized output with garbage in the skipped positions that still passes.

**Look also for:** nondeterministic (atomic) backward accumulation can flap validation. A flash-style
backward that accumulates dQ with atomics gives different results run to run, so a tight tolerance flaps,
and a tolerance widened to cover the spread can mask a wrong result. `docs/methodology.md` states which
FlyDSL engines are atomic-free and what test backs it. Applies when a PR changes an
SDPA backward tolerance (`OP_TOLERANCES`, `execution/correctness.py`), adds a backward engine, or
writes "deterministic" or "bitwise identical". Proof: run the same graph with the same seed 3 times
(`dnn-benchmark -g G --validate pytorch --seed S -e ENGINE`, outputs saved where the child allows) and
compare `sha256` of the outputs; identical hashes support a determinism claim, differing hashes falsify it
and the validation margin must cover the spread. Needs a GPU host; `untested recipe`. Tier: IMPORTANT only
when the PR claims determinism or loosens a tolerance; otherwise SUGGESTION.

**Look also for:** a reference or output that crosses a process or file boundary. After the round trip, check that the dtype of bf16 and fp8 words, ragged storage, `matching_infinities` and skip reasons all survive. Check also that every new failure channel (worker timeout, crash, bad reply) maps to a failing or error verdict, never `unchecked` or pass. Use the DB-58 boundary inventory (`lanes/process.md`) to list the crossings.

### DB-35: a tolerance, comparison-rule or input-magnitude change, shown at the old and the new value

**Applies when:** the diff touches `TOLERANCES`, `OP_TOLERANCES`, `DEFAULT_TOLERANCE` or `tolerance_for` (`execution/correctness.py`); a tolerance or ULP statement in `docs/methodology.md` or `docs/usage.md`; the comparison rule (`validation/comparison.py`); or input generation that changes output magnitudes (`execution/buffer_manager.py`, `execution/sdpa_backward_inputs.py`, `INPUT_RECIPE_VERSION`), a new op handler, or a new shape class (decode, large-K, large N*Ho*Wo). The last group changes the effective tolerance with no tolerance edit, which a tolerance-keyed trigger misses.

**Look for:**

- **Unmeasured widening:** a new or widened override justified by "N graphs failed" with no error distribution measured against an exact (float64) reference. Ask for the failing graph names, the failing element count, `max_abs_diff` and `max_rel_diff` (printed in `ComparisonResult.message`), and the engine error and reference error each against float64 (rel-L2 numbers).
- **Mutant no longer caught:** a mutant the old tuple caught that the new tuple passes (zero output, a dropped `1/(1-p)` scale, one halved term, an off-by-one band, an intermediate rounded to bf16). The PR must name each one it no longer catches and say why that is acceptable.
- **Fixed atol:** `compare` is `|a-e| <= atol + rtol*|e|` with a fixed `atol` (`validation/comparison.py`). When an output sits below `atol`, anything passes, including an engine that writes nothing. `max_rel_diff` masks `|e| <= atol`, so the reported relative error hides exactly those elements.
- **Input-scale shift:** an input distribution or recipe change (centering, signed inputs, a removed dO scale, a new recipe default) that shrinks output magnitude loosens validation in effect. Compute `golden.abs().max()` and the fraction of elements with `|e| <= atol`, before and after, for each output of each op class.

**Prove it:**

1. Local (numpy golden, or the run host with torch): the zero-output test `compare(np.zeros_like(golden), golden, rtol, atol)` must not pass for every output of the op, at the real tolerance and at the shape class in question. Copy `test_unwritten_decode_gradients_fail_validation` (`tests/unit/execution/test_sdpa_backward_inputs.py`). Report `golden.abs().max()` against `atol`. `untested recipe` for a new op.
2. Run host (torch needed for goldens): the DB-4 simulation run at the old and at the new tuple. Inputs from `buffer_manager.generate_input_data`, not `randn`. Golden from `ReferenceProviderRegistry.get_provider("pytorch")` (float64 for conv). Mutants as in "Mutant no longer caught". At least 5 seeds and 3 shapes, including a decode shape (Sq 1-2, Skv thousands) and a large-reduction shape. Report caught/total per tuple. Every mutant the old tuple caught must still be caught, or the PR names it. `untested recipe`.
3. GPU host, after approval: a float64 error-distribution measurement for the motivating case. Engine against float64 and reference against float64 should be the same order, which shows the engine is correct and the reference or rounding model is what differs. Check that the graphs flipping red to green equal the graphs the PR names, and that the arch(s) covered are stated; one arch does not cover the others. `untested recipe`.

**Tier:**

- BLOCKING: a tolerance loosened with no float64 (exact) measurement; a loosening beyond 1 ULP of the output dtype that the stated mechanism does not explain (a widening that a measured max error of about that size explains is acceptable; a tenfold one is not); a previously caught mutant that now passes and the PR does not acknowledge it; an all-zero output that passes for a new output tensor, or an output class left with `max|golden| <= atol`; a default path (not a CLI override) that becomes looser; a skip with no reason.
- IMPORTANT: a measured tolerance with no old/new wrong-engine table; a loosened value with no reject test at the new bound (see "Test restates tolerance"); a derivation that is stale, not only the number (see "Three-place drift").
- SUGGESTION: only the `max_rel_diff` reporting is affected; reporting-only items ("Hidden per-output tolerance", the per-output recording under "Silent knob").

**Look also for:**

- **Shared reference error:** a change to `supports_float64`, `_use_float64_reference`, `_note_native_reference`, `pytorch_provider.py` precision paths, or a new op with a native-precision reference (`execution/suite_runner.py`). A reference that rounds the way the engine does lets a tolerance sized to that shared error pass real bugs: when the reference and `MIOPEN_ENGINE` run the same ASM NHWC kernel, the correct engine can fail while the wrong one passes. Moving to float64 flips verdicts both ways, so re-check the old tolerance. Proof: `correctness.reference_precision` in the result JSON is `float64` for the supported graph classes and each fallback (OOM, CPU failure, profiled) has a test; run the engine that shares the reference kernel at `--reference-precision native` and at float64 (GPU, `untested recipe`). BLOCKING when a native or shared-kernel reference becomes the default for an op class that had float64, or silently downgrades; IMPORTANT for a new native-reference op with a measured tuple; SUGGESTION to surface the downgrade in the row verdict.
- **Silent knob:** `--rtol X` alone sets both rtol and atol to X (`config/benchmark_config.py`); one override applies to every output of every graph in the run; `run.config.rtol/atol` is None when defaulted and the row's `correctness.rtol/atol` is a max over outputs (`correctness.py`); a new `CLI_OPTIONS` entry or config key that changes comparison is a new bypass. Proof: `ValidationConfig(rtol=nan|inf|-1)` stays rejected; a new knob leaves the strict default and records its value in the result (every result key is always present, `AGENTS.md`). BLOCKING when a default path becomes looser or a bypass is not recorded; IMPORTANT for a new loosening knob without recording; SUGGESTION for the scope and max-aggregation notes.
- **New skip:** a new `unchecked(` call, wider `ignore_uids`, a new `TensorInfo` flag consumed by `_compare_output`, or a new early `return None` in `check_correctness` (`correctness.py`, `suite_runner.py`). An `unchecked` row does not raise exit 3. Proof is the DB-5 recipe, plus the count of `unchecked` rows in a real corpus run before and after. BLOCKING when a previously compared output becomes skipped with no hipDNN-defined reason; IMPORTANT otherwise.
- **Norm mode** (a norm, RMS or relative-L2 comparison): a norm passes an engine that errs on a few elements by a lot, which is the unwritten-output or one-wrong-tile bug. The "Not yet" section of `docs/methodology.md` names a norm-based tolerance as the wanted fix for the large fp16 SDPA backward gradients, so a PR that raises that rtol/atol instead of adding a norm is the "Unmeasured widening" hazard. Proof: keep a hard element-wise cap beside any norm, then the DB-4 simulation with a localized mutant (one 16x16 tile, one row, one batch unwritten); numpy only locally, `untested recipe`. BLOCKING when the norm replaces the element-wise gate and a localized mutant passes.
- **Hidden per-output tolerance:** `check_correctness` records `rtol`/`atol` as a max over outputs and `mismatch()` / `unchecked()` report `DEFAULT_TOLERANCE` (`execution/correctness.py`). Proof: a test with two outputs of different dtype whose recorded tolerances identify each. SUGGESTION.
- **Test restates tolerance:** `tests/unit/execution/test_correctness.py` pins the tuples (against `AGENTS.md`), so a PR that loosens a value edits the expected tuple in the same diff and the test passes by construction. It is a known exception, not independent evidence. Require a reject test one ULP beyond the new bound plus the accept test for the motivating case (the e4m3 one-ULP tests in `test_correctness.py`). Mutation proof belongs to DB-11: revert the tuple to the old value and the accept test must go red; set it to 10x and a reject test must go red. IMPORTANT for a loosening with only an accept test.
- **Three-place drift:** each tuple is written in the `correctness.py` comments, `docs/methodology.md` and `docs/usage.md` (the tolerance statements near `OP_TOLERANCES` / `TOLERANCES`, in methodology.md's SDPA backward inputs section, and in usage.md's `--rtol` / `--atol` text). Proof: read every tuple in `TOLERANCES`, `OP_TOLERANCES` and `DEFAULT_TOLERANCE` at `<head>`, then `rg -n` the formatted value of each rtol and atol in `docs` and `src/dnn_benchmarking/execution/correctness.py` after the change; every hit must agree with the table, and no doc may state a tuple the table no longer holds. IMPORTANT when the derivation, not only the number, is stale.

**Caution:** documented residual gaps are known, not discovered. Read `docs/methodology.md` ("Not yet", and the SDPA backward inputs section) and the comments above `OP_TOLERANCES` in `execution/correctness.py` for the current list, including any override the comment says is not yet re-measured against the current reference; a PR that touches such an override should close that item or not worsen it. Typical entries: a dropout `1/(1-p)` scale bug passes whenever `p` is below the dtype's rtol; non-conv graphs use a native-precision reference, so the tolerances must be loose. A fixed `atol` accepts an all-zero dK/dV; every SDPA backward output needs the zero-output test.

## Method

VERDICT is a run lane: it runs in queue step 1 beside `RUN`, `DRIFT` and `TESTQ`, not after the static lanes, and needs no other lane's output. It never runs code itself; phase A writes the recipe, phase B runs it, `VERDICT-f1` judges the logs.

Phase A (the lane agent, local, read-only on the repo):

1. List the plausible wrong engines for each changed feature (DB-4 *Look for*) and each skipped position (DB-5).
2. Write one simulation script per wrong engine into `r<k>/lanes/VERDICT-run/`. Each script builds inputs with `generate_input_data`, stores them through `_encode_to_storage` / `_decode`, applies the wrong engine, and calls `validation/comparison.compare` with the `TOLERANCES` entry for the dtype. Each takes seeds and sizes as arguments.
3. Write a `RECIPE.md` there: the seeds (at least 5), the sizes (at least 3, small to realistic head counts), the run command, and the output file name. Follow `lanes/common.md` § Placement for the run-host run.
4. Write the DB-5 garbage-in-skipped-positions cases the same way, one per skipped position.
5. Report each simulation as a candidate `detection` finding marked `pending run`, and list the run in **Approval requests**.
6. Skip the DB-4 wrong-engine simulation when the PR changes only how the reference travels (process or file boundary), and say so in the report. Run the DB-5 round-trip checks instead.

Phase B (the orchestrator): run the recipe on the run host, copy the logs and result files back into `r<k>/lanes/VERDICT-run/`.

## Follow-up `VERDICT-f1`

Run after phase B. Read the `VERDICT` report and the result files in `r<k>/lanes/VERDICT-run/`. Write only the verdicts and any new findings.

1. For each wrong engine, tabulate the pass/fail split per seed and per size (engine | size | seeds that failed validation / seeds run).
2. Turn each row into a verdict:
   - Every seed and size fails validation: the tool catches the engine. `DB-4: no finding <evidence>`.
   - Every seed and size passes: a wrong engine passes. File a `detection` finding at least IMPORTANT (`SKILL` grading).
   - A mix: the verdict depends on seed or size. File a `detection` finding; state the split. For a masking bug this is the expected shape (DB-4 Caution); for a score-modifier value bug it is a finding to grade up, not hedge.
3. For DB-5, a garbage-in-skipped-positions case that still passes is the finding when hipDNN defines those positions (SEM-008); it is no finding when the storage holds nothing.
4. A script that did not run, or a log that does not show the claimed split, leaves the line `UNVERIFIED <reason>`. Never infer a split from a partial run.
5. DB-15's comparison half (a relaxed comparison rule that unlocks a wrong reference) arrives here by handoff from `INPUTS`. Run the handed-over graph through the changed comparison against an independent per-sequence reference, and report it as a DB-15 finding under `VERDICT`.

## Not checks

The tolerance review examined these and ruled them out. Do not file them.

- `tolerance_for` (`execution/correctness.py`) chains with `or` on tuples. `(0.0, 0.0)` is a non-empty tuple and truthy, so `--rtol 0 --atol 0` is honored. Not a bug.
- The e8m0 tolerance, compared in log2 space, is derived in the comment in `execution/correctness.py` (see the e8m0 entry in `TOLERANCES`). Re-derive the arithmetic from that comment at `<head>` before judging it. Not a loosening unless the derivation no longer holds.
- NaN, inf and negative `--rtol` / `--atol` are already rejected (`cli/parser.py`, `config/benchmark_config.py`, tests in `tests/unit/config/test_benchmark_config.py`).
- A norm, RMS or `allclose` comparison mode does not exist in `src/` (searched `validation/`, `src/`, `tests/`, `docs/`). The "Norm mode" item under DB-35 is forward-looking: it applies only when a PR adds one.
- `execution/oracle.py` is the timing oracle (OOTB run against tuned run). It carries reference outputs and precision to the child and has no tolerance logic of its own.

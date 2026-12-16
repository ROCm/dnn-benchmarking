# Lane: test quality (`TESTQ`)

Judges whether each added or changed test would fail on a plausible bug: the oracle is independent of the code, mutation survivors are named, the repo's test rules hold, and a regression test fails without the fix.

Runs code: yes-host. Trigger: `tests/` changes; any non-doc change under `src/` or `tools/`; or the PR fixes a defect. When the trigger does not hold, the lane returns only `N/A: <reason>`.

Read first: `lanes/common.md`.

## Checks

### DB-3: tests that share the code's misunderstanding

**Applies when:** a test's expected value comes from a helper parameter or formula written by the
same author as the code (a `width`, an alignment flag, an offset).

**Look for:** the test's oracle encoding the same rule as the code. The `left_bound` tests passed
because their expected `width` was `left_bound + 1`, the same mistake as the code.

**Prove it:** derive the expected value from the external spec (DB-2) and show the test's value
differs.

### DB-11: test gaps by mutation

**Applies when:** a change adds a condition, branch, refusal or formula.

**Look for:** a mutation that the unit tier does not notice: drop a condition, swap an operand,
replace a value with a constant. Reviewers phrase these as "changing X still passes the suite".

**Prove it:** the `Mutation:` runner on the run host (see `environment.md`), one evidence
directory per mutant. A surviving mutant is the finding; name the test that would kill it. A small
diff with CPU-only torch tests already proven to need no GPU/network can mutate locally instead
(hand-rolled restore-after-each-mutant loop; `environment.md` has the Windows CRLF trap this hits).

**Look also for:** a feature tested against GQA (`q_heads != kv_heads`) in its forward handler but
not in its backward handler, or vice versa -- the two are separate code paths that both bind a
per-query-head value, and one can regress without the other's tests noticing. Example:
`compile_sdpa_backward`'s ALiBi slope head-count (`q.shape[1]`) needs a GQA-distinguishing test;
swapping it for `k.shape[1]` (the SEM-021 bug the forward tests already guard against) passes the
unit suite unchanged unless such a test exists.

**Look also for:** a new feature class (a new combination of an existing axis with another, like
"ragged" x "paged") shipping with tests only for its own baseline, not crossed with the other
modifiers its *parent* feature already supports elsewhere (masks, windows, sinks, GQA). Mutations of
a ragged-over-paged planner (building the mask for the wrong row count, slicing Q by the wrong offset
in the sink path, a generator change that refuses every such graph outright) all pass a non-GPU suite
that tests only the baseline. One parametrized test (causal, bottom-right, window, sink) catches all three.

**Look also for:** a runtime whose boolean mapping (causal, bottom-right, alibi) is unit-tested in
one direction only, and whose GPU integration params all share one value of it. Then
`is_causal -> return True` passes the unit tier and the CI GPU tier when every integration shape is
causal, and mutants of new planner and launch code survive the unit tier. The prior art to grade
against: rocKE tests `causal` both ways through its launch arguments (`test_rocke_executor.py`).

**Dimensions to cross** when listing what a changed behavior needs tests for: the coverage matrix in *Method* phase A step 1. "Covered" needs a test name; a gap needs the mutant that shows it.

### DB-12: test quality under the repo's rules

**Applies when:** tests change.

**Look for:** pinned message wording, pinned defaults, `hasattr` checks or mock wiring (forbidden by
`AGENTS.md`); unit tests that touch a GPU or the network; GPU tests that do not skip themselves on
the wrong platform. Existing example of pinned wording: `test_illegal_bounds_are_declined` in
`tests/unit/execution/test_pytorch_ops.py` matched the exact refusal text.

**Prove it:** the assertion and the rule.

**Look also for:** a GPU integration test that calls `torch.randn` or `torch.rand` with no `torch.manual_seed` in the same test body and then asserts numeric closeness. The test then inherits the torch RNG state of whichever test ran before it, so its result depends on run order, `-k` selection and `-x`. Find the unseeded calls with `rg -n "torch\.(randn|rand)\(" tests/integration` and check each test body for `torch.manual_seed`. `pyproject.toml` has no random-order or xdist plugin. The CI unit job runs only `tests/unit -m 'not gpu'` (`unit-tests.yml`), so CI never runs these tests (DB-20). Proof on the GPU host (torch and a GPU needed, `untested recipe`): run the new test alone, then the whole file, then the test ids in reverse order; the pass or fail result and the asserted values must be the same. For a value-sensitive assert, add `torch.manual_seed(k)` for `k` in 0..11 and report the split. SUGGESTION by default; IMPORTANT if the assert is a tolerance compare on the unseeded data.

### DB-19: the regression test fails without the fix

**Applies when:** the PR, or a later round's commit, fixes a defect (a review finding included).

**Look for:** a test that fails without the fix and passes with it. A test that passes both ways is
not a regression test, whatever its name.

**Prove it:** run the named test with head's tests over the code before the fix. One-hunk fix: a
mutant (`environment.md` § Mutants) whose replaced and replacement text revert the hunk, naming the test that must fail; it
must be `KILLED`. Several hunks or files: pack head's tree, overlay `src/` from the commit before the
fix (`git archive <fix>^ src`), and run the test there; it must fail for the fixed reason.

## Method

Phase A (the lane agent, local, read-only on the repo):

1. Coverage matrix. List each behavior the diff introduces or changes: a new key, branch, refusal, layout, dtype, runtime path, formula, CLI option or result key. Cross each over the dimensions that apply; skip a dimension the behavior cannot reach and say why in one phrase.
   - Base set: storage dtype (fp32, fp16, bf16, fp8; DB-8); layout (packed, padded, ragged, paged; zero and negative strides; DB-7); key placement (`attributes`, `parameters`, top level; DB-6); runtime (`hipdnn`, `pytorch`, `cudnn`, `rocke`, `aiter`); forward and backward; GQA; masks, windows, sinks and diagonal alignment; refusals (DB-13); the tier the test lands in (DB-20).
   - For a change that adds or alters a child process, a worker, kept state or a CLI option, add: OOTB (out-of-the-box) against tuned; `--fast` against `--fresh-state`; in-process against persistent worker against fresh child; runtime set (hipDNN only, PyTorch only, mixed); OS (Linux, Windows); the CI tier that executes the test (unit, setup, gfx950 gpu-tests).

   For each (behavior, dimension) cell, find the test at the pinned head that reaches it: grep the symbol in `tests/`, follow the fixture or parametrization, read the assertion. Record the test name and tier (`unit`, `gpu`, CI job). A test that no CI tier runs (DB-20) does not cover the cell. A subprocess test that stubs torch covers plumbing only (arguments, environment, exit codes, payload shape), never the numbers, the verdict or the timing: give the real-GPU cell its own row and leave it `gap` until a GPU-tier test reaches it. Write the table into the lane report:

   | Behavior | Dimension | Test name or `gap` |
   |---|---|---|

   Each `gap` is a `test-gap` candidate that step 2 turns into a mutant row.
2. Review every added or changed test in four passes: oracle independence (DB-3), repo rules (DB-12), mutation sensitivity (DB-11), regression property (DB-19).
3. For each changed product branch and each matrix `gap`, name the mutation and the test that should kill it. A `gap` row names the selection that passes unmutated and is expected to survive.
4. Attack each proposed test or fix with its own mutant before proposing it: proposed fixes get adopted verbatim.
5. Write the mutants to `r<k>/lanes/TESTQ-run/` as `environment.md` § Mutants describes, in the format `Mutation:` takes (a list with the same facts when `Mutation:` is none). Each mutant names:
   - an id: a short unique name.
   - the file: the path under `src/`.
   - the exact text to replace; it must occur once.
   - the mutated text.
   - the pytest targets that must fail, with an optional ` -k <expr>`. For a whole-tier target, deselect the known baseline failure (`environment.md` § Known baseline failures).
   - a note: what the mutant models and which candidate or matrix cell it serves.
6. For each DB-19 fix, add a revert mutant (one hunk) or a note naming the `git archive <fix>^ src` overlay (several hunks).
7. Write `r<k>/lanes/TESTQ-run/RECIPE.md`: the tar, the Python environment, the `Mutation:` command line, per `environment.md` § Run-host recipe. Follow `lanes/common.md` § Placement.
8. Report each mutant as a candidate `test-gap` finding marked `pending run`, and list the run in **Approval requests**.

Phase B (the orchestrator): run the table in `r<k>/lanes/TESTQ-run/` on the run host, copy the evidence directory back into `r<k>/lanes/TESTQ-run/`. Check the harness before trusting the result (`environment.md` § Harness traps: all-survived, stale bytecode).

## Follow-up `TESTQ-f1`

Run after phase B. Read the `TESTQ` report, the `RUN` report and the mutant results in `r<k>/lanes/TESTQ-run/`. Write only the verdicts and any new findings.

1. For each mutant: `KILLED` closes its candidate (`DB-11: no finding <evidence>`); `SURVIVED` becomes a `test-gap` finding that names the test that would kill it (a matrix `gap` cell stays a `test-gap` finding when its mutant survives); `SKIP` or an unreadable result stays `UNVERIFIED <reason>`.
2. Reconcile against `RUN`: a mutant whose target had a red baseline in `RUN` is not evidence either way. Compare the mutant run's baseline pass count with `RUN`'s executed count for the same selection.
3. DB-19 is `PASS` only when an executed run shows the regression test failing without the fix and passing at head, for the fixed reason. `FAIL` when the test passes without the fix: it is not a regression test; file the finding. `UNVERIFIED` when nothing ran it. Reading what the test exercises against what the fix changed does not confirm DB-19.

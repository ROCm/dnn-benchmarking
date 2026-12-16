# Lane: author testing (`AUTH`)

Compares what the author and CI ran against what the change needs. It adds execution evidence to the requirements table the orchestrator built, and it asks whether each test claim was executed, not skipped.

Runs code: no. Trigger: always. When the trigger does not hold, the lane returns only `N/A: <reason>`.

Read first: `lanes/common.md`.

The first pass runs beside `RUN` and needs nothing from it. The follow-up `AUTH-f1` reads the `AUTH` and `RUN` reports after `RUN` returns and does only *Follow-up `AUTH-f1`*.

## Checks

### DB-20: executed, not skipped

**Applies when:** the PR body claims test results, or the PR adds `gpu`, `cuda` or profiler-marked
tests.

**Look for:** GPU tests skip themselves on the wrong platform, and a skip reads as a pass. In CI,
`unit-tests.yml` runs `tests/unit -m 'not gpu'` (Linux, Windows); `setup.yml` runs `-m "not gpu"`
after each install path, and only its `gpu-test` job (gfx950) runs the full `pytest`. No CI job has
a CUDA GPU, so a `cuda`-marked test never executes in CI. On a local Python without torch,
`importorskip('torch')` files skip.

**Prove it:** the test's line in the `gpu-test` log (`gh run view <id> --log`, then read the `-ra`
skip summary), or the absence of any CI job that selects its marker. Count a claim only for tests
that executed, on the runtime and architecture under review. The `setup.yml` `gpu-test` comment
states the hazard: without a device "every hipDNN, PyTorch or rocKE GPU test skips and the job
still passes".

## Method

1. **Requirements table.** Read `r<k>/requirements.md`; its path is in the dispatch Context. Do not fetch the ticket, its parent or siblings, and do not rebuild the table. Add execution evidence to its rows: a row moves to `Met` only on an executed run, and an `Unverified` row names what would settle it. Write the updated rows into the lane report; do not write `findings.md`.
2. **Claimed.** Extract every test claim from the PR body: command, suite, runtime, architecture, OS and result. This is the test-result half of DB-10; the behavior-claim half is `CONTRACT`'s. Flag a claim with no command or architecture. Stale numbers in the Testing Checklist after a later round are a finding.
3. **Executed in CI.** For every check run at the pinned head that runs tests, record the suite, architecture, OS, and the executed and skipped counts. List the runs with `gh api --paginate "repos/ROCm/dnn-benchmarking/commits/<head>/check-runs"`. Save each log under `r<k>/lanes/AUTH-evidence/`, never print it (`gh run view <id> -R ROCm/dnn-benchmarking --log`, about 15k lines for `setup.yml`), and grep the file. Read DB-20 for what each workflow selects. With no PR or no checks, record "no CI".
4. **Required.** Take the scope from the code: which runtimes (`hipdnn`, `pytorch`, `cudnn`, `rocke`, `aiter`), which architectures, which marker tier. A change to a GPU-only path needs an executed `gpu-test` run on the architecture under review. Do not over-escalate: a docs-only or tooling-only change needs only the author's run of that tooling.
5. **Compare.** Every required (runtime, architecture, tier) pair needs a claimed or CI execution. Report each missing pair. Close each gap with the job that covers it (for example the `gpu-test` job on gfx950), not a plain rerun.

Red flags:

- Touched paths for several runtimes or architectures, tested on one: `test-gap` IMPORTANT, listing each pair that went untested.
- A Testing section that is absent, or "tested locally" with no command: `process` finding (IMPORTANT).
- Checklist items marked passed with no log or CI run: `process` finding (IMPORTANT).
- Results from a head other than the pinned head when the delta touches the tested code: `process` finding (IMPORTANT).
- A performance claim with no method, baseline and hardware: `process` finding (SUGGESTION).

## Follow-up `AUTH-f1`

Run after `RUN` returns. Read the `AUTH` and `RUN` reports. Write only the reconciliation and any new findings.

1. Compare each claim marked `pending RUN` with the matching `RUN` row: counts registered, ran and skipped, and failed.
2. Report a claim `RUN` contradicts (the author says green, `RUN` shows a failure or a different count) and a claim `RUN` could not execute (a GPU-only test, a CUDA marker).
3. Give registered, ran and skipped counts for each suite. A pass percentage hides skips; the counts do not.
4. Update the requirements table: a row moves to `Met` only on an executed run, from CI or `RUN`.

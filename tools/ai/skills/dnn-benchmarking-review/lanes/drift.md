# Lane: drift (`DRIFT`)

This lane judges the change merged onto `main`'s tip. It answers: do two PRs that pass alone fail together?

Runs code: yes-host. Trigger: PR-level: `git rev-list --count <base>..origin/main` > 0 (recorded in `PIN.md`), or an open PR against `main` shares a changed file (`gh pr list -R ROCm/dnn-benchmarking --state open --json number,title,files`). Re-run every round (ledger rule). When the trigger does not hold, the lane returns only `N/A: <reason>`.

Read first: `lanes/common.md`.

This is a run lane with two phases. Phase A: the lane agent runs `git merge-tree --write-tree <head> origin/main` locally, reads `<base>..origin/main` for overlap, and writes the exact recipe for the merged-tree unit tier into `r<k>/lanes/DRIFT-run/` (the run-host recipe in `environment.md`, with the merged tree as the tar). Phase B: the orchestrator runs it and copies the logs back. Follow-up `DRIFT-f1` turns the results into verdicts.

## Checks

### DB-18: the change merged onto `main`'s tip

**Applies when:** `main` has moved past the merge base (`git rev-list --count <base>..origin/main`).

**Look for:** commits in `<base>..origin/main` that touch a changed file or code it calls: renamed
helpers, new result keys, new `AGENTS.md` rules, new tests the PR's code now has to pass. Two PRs
that pass alone and fail together.

**Prove it:** `git merge-tree --write-tree <head> origin/main` (git 2.38 or later) for conflicts, then
the unit tier on the merged tree (`environment.md`). A failure on the merge that does not fail at
head is the finding. A conflict that needs the author's decision is IMPORTANT. A clean merge with a
green tier is no finding; say so in the report.

**Look also for:** open PRs against `main` that touch the same files, or the code the change calls
(`gh pr list -R ROCm/dnn-benchmarking --state open --json number,title,files`). Check each overlap for
logic conflicts: read the other PR's diff against this one and ask whether either changes a contract,
a default or a code path the other relies on. A merge-order dependency is a finding: an open PR adds an option
that the new code path must forward, so the option silently does nothing on the new path once both land.

## Follow-up `DRIFT-f1`

Read the merged-tree logs. Compare against the same run at head (`RUN`) and the known baseline failures in `environment.md`. A failure on the merge that does not fail at head is a finding; give the merge-tree result, the failing tests and the `origin/main` commit that causes it. A clean merge with a green tier: write `DB-18: no finding` with the counts (registered, ran, passed, failed, skipped).

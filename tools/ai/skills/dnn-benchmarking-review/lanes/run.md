# Lane: run (`RUN`)

This lane runs the unit tier at the pinned head. It answers: what was registered, what ran, what passed, failed and skipped, and which failures are the known baseline? `AUTH-f1` and `TESTQ-f1` reconcile against these counts.

Runs code: yes-host. Trigger: any non-doc change. When the trigger does not hold, the lane returns only `N/A: <reason>`.

Read first: `lanes/common.md`.

This lane has no DB-n check. It is a run lane with two phases.

## Method

Phase A: the lane agent writes the exact command block into `r<k>/lanes/RUN-run/`. Phase B: the orchestrator runs it on the run host and copies the logs and the junit XML back. The agent never runs it.

1. Pack the tree at the pinned head and run it per `environment.md` § Run-host recipe (CPU tier and mutants). Cite the recipe; do not copy it into the block beyond the commands.
2. The command is `pytest tests/unit -m "not gpu"` with `-rA` (so the `-ra` information is in the log) and `--junitxml`. Deselect the known baseline failures listed in `environment.md` § Known baseline failures: `-k "not test_nonexistent_path_raises_graph_load_error"`. For `test_rocke_rows_without_a_reference[*]`, check whether the merge base already contains the commit that introduced that test's subject before deselecting; state which choice the block makes.
3. Report five counts: registered (collected), ran, passed, failed, skipped. Read them from the `-ra` summary and the junit XML. A skip is not a pass: list each skip reason and its count. A torch file that skips reads as green; the count says otherwise (`environment.md` § Where each kind of run goes).
4. Defect fix (the PR, or a later round's commit, fixes a defect): also write DB-19's pre-fix overlay run. Pack head's tree, overlay `src/` from the commit before the fix (`git archive <fix>^ src`), and run the fix's named test there. `TESTQ-f1` reads this result to reconcile DB-19.
5. Record the tar's sha256 on both sides and the head SHA in the block.

## Follow-up `RUN-f1`

Write the counts table: registered / ran / passed / failed / skipped for the head run, plus the overlay run when it exists. List each failure as baseline (named in `environment.md`) or new. A new failure at head is a finding for the lane that owns the test's subject; hand it off as `RUN: <line>`. Provide the counts `AUTH-f1` needs to compare against what the author and CI reported. State the Python, torch and numpy versions the run used.

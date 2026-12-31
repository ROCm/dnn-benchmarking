# dnn-benchmarking review checks (index)

This file is an index. The text of each check (Applies when, Look for, Prove it) lives in
the brief of the lane that owns it, so an old ledger that cites DB-n still resolves: find the ID
here, then open the brief. Lane triggers and the lane table are in `SKILL.md`, step 2. Paths in the
briefs are relative to the dnn-benchmarking repo root unless they name another repo.

Brief files are under `lanes/`. DB-16 is not a lane check: it is the rule for every read of hipDNN
and lives in `lanes/common.md`.

| ID | Title | Lane | Brief file |
|---|---|---|---|
| DB-1 | the repo's own design rules | `CONTRACT` | `lanes/contract.md` |
| DB-2 | semantic parity with hipDNN, in both copies | `SEM` | `lanes/semantics.md` |
| DB-3 | tests that share the code's misunderstanding | `TESTQ` | `lanes/test-quality.md` |
| DB-4 | would a wrong engine pass validation? | `VERDICT` | `lanes/verdict.md` |
| DB-5 | what the comparison skips | `VERDICT` | `lanes/verdict.md` |
| DB-6 | where a node keeps its keys | `SEM` | `lanes/semantics.md` |
| DB-7 | boundary inputs | `INPUTS` | `lanes/inputs.md` |
| DB-8 | storage widths and mixed dtypes | `INPUTS` | `lanes/inputs.md` |
| DB-9 | semantics hipDNN has not settled | `SEM` | `lanes/semantics.md` |
| DB-10 | claims in docs and the PR body | `CONTRACT` | `lanes/contract.md` |
| DB-11 | test gaps by mutation (and the "Dimensions to cross" list that opens `TESTQ` phase A) | `TESTQ` | `lanes/test-quality.md` |
| DB-12 | test quality under the repo's rules | `TESTQ` | `lanes/test-quality.md` |
| DB-13 | how a refused graph is reported | `INPUTS` | `lanes/inputs.md` |
| DB-14 | tensor-shape assumptions against the real producer | `INPUTS` | `lanes/inputs.md` |
| DB-15 | a relaxed refusal or comparison rule reaches code that was never written for it | `INPUTS` | `lanes/inputs.md` |
| DB-16 | the hipDNN contract at the build and at the tip | (common) | `lanes/common.md` § Reading hipDNN (DB-16) |
| DB-17 | dependency pin bumps (`rocm-pin.json` per arch, the `aiter` gitlink) | `PIN` | `lanes/pin.md` |
| DB-18 | the change merged onto `main`'s tip | `DRIFT` | `lanes/drift.md` |
| DB-19 | the regression test fails without the fix | `TESTQ` | `lanes/test-quality.md` |
| DB-20 | executed, not skipped | `AUTH` | `lanes/author-testing.md` |
| DB-21 | result file, CLI and exit-code compatibility | `CONTRACT` | `lanes/contract.md` |
| DB-22 | private details in published text | `LEAK` | `lanes/leaks.md` |
| DB-23 | host-memory-estimate scaling, not just presence | `INPUTS` | `lanes/inputs.md` |
| DB-24 | an install setting that the install mechanism hides | `PIN` | `lanes/pin.md` |
| DB-25 | Timed-closure census | `TIMING` | `lanes/timing.md` |
| DB-26 | Host sync in the enqueue; the row stays staged | `TIMING` | `lanes/timing.md` |
| DB-27 | Stream identity | `TIMING` | `lanes/timing.md` |
| DB-28 | One-time cost placement (priming, ring slots, build-time region) | `TIMING` | `lanes/timing.md` |
| DB-29 | Warmup, stop-rule and default drift | `TIMING` | `lanes/timing.md` |
| DB-30 | Cache-mode correctness and comparability | `TIMING` | `lanes/timing.md` |
| DB-31 | Cross-runtime measurement parity | `TIMING` | `lanes/timing.md` |
| DB-32 | Tuned and oracle child timing parity | `TIMING` | `lanes/timing.md` |
| DB-33 | Timing provenance fidelity | `TIMING` | `lanes/timing.md` |
| DB-34 | Timing statistics, units and keys | `TIMING` | `lanes/timing.md` |
| DB-35 | a tolerance, comparison-rule or input-magnitude change, shown at the old and the new value | `VERDICT` | `lanes/verdict.md` |
| DB-36 | A handler that returns None or reads a wrong key drops whole-graph FLOPs silently | `METRICS` | `lanes/metrics.md` |
| DB-37 | `io_bytes` is footprint, not traffic: strides, stride-0, padding, ragged, storage width, pass-by-value | `METRICS` | `lanes/metrics.md` |
| DB-38 | Paged and varlen: FLOP and byte numerators describe different data | `METRICS` | `lanes/metrics.md` |
| DB-39 | A metric probe failure is silent: success row with null rates | `METRICS` | `lanes/metrics.md` |
| DB-40 | Rate denominator and comparability: own median, timing-mode gate, shared numerator | `METRICS` | `lanes/metrics.md` |
| DB-41 | A formula change needs `ANALYTICAL_FORMULA_VERSION`; proxy multipliers and dgrad/wgrad mapping | `METRICS` | `lanes/metrics.md` |
| DB-42 | Unknown, zero and non-finite are different; decimal against binary units | `METRICS` | `lanes/metrics.md` |
| DB-43 | Rates beside fail or unchecked verdicts; future peak, efficiency or roofline code | `METRICS` | `lanes/metrics.md` |
| DB-44 | Input-generation change without a recipe-version bump or compare gate | `REPRO` | `lanes/reproducibility.md` |
| DB-45 | A new draw on a shared generator shifts later tensors | `REPRO` | `lanes/reproducibility.md` |
| DB-46 | Varlen lengths drawn once, shared by engine and reference | `REPRO` | `lanes/reproducibility.md` |
| DB-47 | Fingerprint fidelity: sampled above 64 KiB, children never recheck | `REPRO` | `lanes/reproducibility.md` |
| DB-48 | Unseeded randomness and dropout seed/offset semantics on product paths | `REPRO` | `lanes/reproducibility.md` |
| DB-49 | Child failure, timeout and the suite exit code | `PROC` | `lanes/process.md` |
| DB-50 | A spawn goes through `run_capped` and the timeout kills the whole tree | `PROC` | `lanes/process.md` |
| DB-51 | Signals reach children and `_Terminated` is not swallowed | `PROC` | `lanes/process.md` |
| DB-52 | Native crash and per-graph isolation of in-process rows | `PROC` | `lanes/process.md` |
| DB-53 | OOM classification stays consistent | `PROC` | `lanes/process.md` |
| DB-54 | Environment and option forwarding across the child boundary | `PROC` | `lanes/process.md` |
| DB-55 | Windows and Linux process behavior | `PROC` | `lanes/process.md` |
| DB-56 | Child diagnostics and stdout hygiene | `PROC` | `lanes/process.md` |
| DB-57 | Selection and tuning state shared across runtimes | `PROC` | `lanes/process.md` |
| DB-58 | What crosses a process boundary | `PROC` | `lanes/process.md` |
| DB-59 | Persistent worker protocol | `PROC` | `lanes/process.md` |
| DB-60 | Design alternatives and duplicated plumbing | `DESIGN` | `lanes/design.md` |

`RUN` (the unit tier at the pinned head) owns no check of its own. `DB-1`'s "A second timed loop" bullet stays in DB-1; the
`TIMING` lane proves it.

## Per-PR state

Open, deferred and resolved findings of a PR live in that PR's `LEDGER.md` (`SKILL.md`, "Rounds and
the ledger"), never in this file.

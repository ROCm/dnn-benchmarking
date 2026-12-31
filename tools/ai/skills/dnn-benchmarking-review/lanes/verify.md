# Verify

A fresh agent tries to disprove every BLOCKING and
IMPORTANT candidate. A verifier reads `lanes/common.md` and the owning brief of each finding (the
brief that holds the finding's DB-n check), besides the dispatch.

The reporter of a finding is not its verifier. Send every BLOCKING and IMPORTANT candidate to a
fresh agent that did not report it, at most 10 findings per agent. A subagent sees only its
dispatch, so it holds: each finding (check ID, tier, Where at the pinned head, claim, proof so far);
the pinned SHAs (head, merge base, the `rocm-pin.json` pins, develop tip); the paths of `checks.md`
and `environment.md`; and the placement rules (test and mutant runs of someone else's PR go to the
run host; local runs stay within `Cores:`, and the dispatch carries `Agents:`, `Cores:` and
`Mutation:`).

The verifier tries to disprove each finding. CONFIRMED and REFUTED are equal outcomes: it corrects
tier inflation as readily as errors.

1. Re-read every cited line at the pinned head. If the code does not say what the finding says, the
   verdict is REFUTED.
2. Look for what the reporter missed: an upstream refusal (`graph/varlen.py`,
   `UnsupportedGraphError`), a caller that never passes the input, a hipDNN validator that rejects
   the shape, a test elsewhere, a doc that makes the behavior intentional.
3. Run the proof for the finding's kind:

   | Kind | Confirmed when |
   |---|---|
   | defect | The smallest graph or call fails at head for the stated reason, and passes at the merge base when the finding says the PR introduced it |
   | test-gap | The named tests pass unmutated and a non-equivalent mutant survives them. When the reporter already mutated, rerun the 3 most decisive mutants |
   | detection (DB-4) | The verifier's own seeds and sizes give the claimed pass/fail split |
   | source-claim | Every cited line supports it and no other line contradicts it; for a hipDNN contract, at the side DB-16 names |
   | process | The PR text, CI run or doc the claim needs is absent or contradicts it |

   A compile error, a skip or a failure for another reason proves nothing. SUGGESTION and FUTURE
   WORK findings get steps 1 and 2 only.
4. Give the verdict: CONFIRMED, PARTIAL (restate the narrower claim), DOWNGRADED or UPGRADED (with
   the reason), REFUTED, or UNVERIFIED (what blocked it). Write it to `r<k>/verify/<ID>.md` with the
   command, exit code and log path. Mutant diffs and logs go in `r<k>/verify/<ID>-evidence/`.

A REFUTED BLOCKING or IMPORTANT finding, and a verdict that moves a finding across the
IMPORTANT/SUGGESTION line, goes to a second fresh verifier. When the two differ, the second verdict
applies. REFUTED findings leave the report; UNVERIFIED ones stay in it, marked as such.

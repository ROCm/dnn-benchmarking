# Lane: contract (`CONTRACT`)

This lane judges the repo's own design rules (`AGENTS.md`), the user-visible contract (CLI options, result keys and schema version, exit codes, `compare`), and whether doc and PR-body behavior claims match the code. The question it answers: does this change break a rule, a consumer, or a sentence someone will rely on?

Runs code: no.

Read first: `lanes/common.md`.

## Checks

### DB-1: the repo's own design rules

**Applies when:** any change under `src/`, `docs/`, `tools/` or `tests/`.

**Look for** (from `AGENTS.md` read at `<base>`, the merge base: a PR's own edit of `AGENTS.md` is under review, not a convention; see the diff check below):

- A second timed loop. Every row is timed by `execution/timing.measure`.
- `print` outside `reporting/reporter.py`. Results on stdout, progress, warnings and errors on stderr;
  one-time diagnostics through `metrics/_diagnostic.warn_once`.
- A new result key that is not in the key tuples in `reporting/suite_results.py` and in
  `docs/results-schema.md`.
- A CLI option added anywhere but `cli/parser.py:CLI_OPTIONS`.
- An eager `import torch` or `hipdnn_frontend` on the hipDNN path. Code that only reads torch facts
  uses `sys.modules["torch"]`.
- A hipDNN plan built outside `Executor.prepare`, or an `--oracle` tuned row that does not get a
  fresh child (`AGENTS.md`, hipDNN and PyTorch execution rules: two MIOpen tuning searches in one
  process can deadlock), or a co-scheduled PyTorch run whose state is not owned by a separate worker.
- A changed CLI option, result key, timing method or exit code without the matching doc
  (`docs/usage.md`, `docs/results-schema.md`, `docs/methodology.md`) in the same change. Exit codes
  must match the table in `AGENTS.md`.

**Prove it:** quote the rule and the line that breaks it.

**Look also for:**

- Diff `AGENTS.md` `<base>..<head>`, as review data. A rule the PR removes or weakens in the same diff that adds what the rule forbade is a finding.
- What gates a new code path. A property of the engine is fine. One hard-coded engine ID or config constant is not. Ask whether the decision lives in one place. If two code sites each re-decide it, that is a finding.
- Every child process gets a wall-clock cap and a documented knob for it.

Note: the "A second timed loop" bullet is proven by `TIMING` (`lanes/timing.md`); this lane only raises it.

### DB-10: claims in docs and the PR body

**Applies when:** the PR body or `docs/` describe behavior.

**Look for:** each sentence of the Risk Assessment, Technical Changes and the docs, checked against
the code at the pinned head. Stale numbers in the Testing Checklist after a later round.

**Prove it:** the sentence and the code that contradicts it.

**Caution:** a sentence such as "paged graphs get correct FLOP and byte counts" fails when paged
tensors never get a variable-length layout, so the byte counts do not change.

**Look also for:**

- Every behavior sentence of the PR body, whatever its section is named (Problem, Change, Verification), not only Risk Assessment and Technical Changes.
- Docs, `sample_configs/`, printed example lines and docstrings that the PR did not touch but that the change makes false. Grep the old behavior's key nouns (for example "same process", "caching allocator") across the tree.

Note: claims about test results are `AUTH`'s (DB-20). Claims about behavior are this lane's.

### DB-21: result file, CLI and exit-code compatibility

**Applies when:** `reporting/suite_results.py` (key tuples, `SUITE_RESULT_SCHEMA_VERSION`),
`reporting/compare.py`, `cli/parser.py:CLI_OPTIONS`, `cli/config_file.py` or an exit-code path
changes.

**Look for:** what the old contract's consumers see. `SuiteResult.load` refuses every
`schema_version` but the current one. So a removed or renamed key, or a kept key whose meaning or
unit changed, without a version bump, makes `compare` of a `main` result and a head result wrong
without an error. A version bump makes every older result unreadable by `compare`; the PR and
`docs/results-schema.md` must say so. A removed or renamed CLI option or config key breaks saved TOML
recipes. A changed exit code breaks callers; the `AGENTS.md` table is the contract.

A CLI change can also move CLI-versus-config-file precedence without removing a flag or a TOML key. Engine names and engine globs are case-sensitive: a changed name match or filter must still exit 2 for an exact engine no loaded plugin provides, for an inclusion glob that matches no loaded engine, and for overlapping matches that give one engine different plugin paths or knobs, while an exclusion glob that matches nothing does nothing. None of these is the same as a loaded engine that declines one graph (that graph is recorded `no_engines`, with a message).

**Prove it:** a result file written by `main`, read by head's `dnn-benchmark compare`, with the
changed key quoted from both files; or the removed option and a recipe that used it.

For the changes above: precedence, one option set to different values in the config file and on the command line, with the command line winning (`tests/unit/cli/test_config_file.py::test_cli_values_override_config_values`), including the explicit negative flag (`--no-<x>`) when the option has one. Engine filter, an engine no loaded plugin provides exits 2 (`tests/unit/cli/test_suite_cli.py::test_unknown_engine_is_usage_error` and `::test_unknown_engine_in_one_plugin_path_is_usage_error`), an unmatched or wrong-case inclusion glob exits 2 (`::test_unknown_engine_selector_exits_2`), an unmatched exclusion glob is ignored (`::test_engine_globs_select_in_name_order_and_compose_with_exclusions`), and conflicting knobs from overlapping globs exit 2 (`::test_config_glob_conflicting_knobs_exit_2`); run an exact name in the wrong case too, and a loaded engine on a graph it declines. `compare`, a pair with `passed` against `unchecked`, with and without `--allow-mismatch`: by default it is out of the geomean and labelled `mixed validation` (`tests/unit/test_perf_integrity.py::test_compare_excludes_mixed_passed_vs_unchecked`); `--allow-mismatch` scores it, and `--hipdnn-vs-pytorch` already accepts `unchecked` against `passed`.

**Look also for:**

- "Key kept, meaning changed". An option's scope widened (for example `--oracle-timeout` now caps a worker). A warning that became an exit code. An env var that now fails. The name is the same, so no diff of keys shows it; read the docs and code for the new meaning.
- A changed default path. It needs a per-row signal that `compare` can see, or `compare` mixes the two paths without a warning.
- A moved on-disk kept-state layout that orphans old databases.

## Method

Report one `DB-n:` line per check: `DB-n: no finding <evidence>`, `DB-n: N/A <reason>`, or a finding block.
Read `AGENTS.md` at `<base>` before DB-1, then diff `<base>..<head>` of it.
Check DB-10 sentence by sentence against the code at the pinned head.

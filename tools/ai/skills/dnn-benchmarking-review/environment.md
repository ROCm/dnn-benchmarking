# Where dnn-benchmarking checks run, and the traps

Three hosts, named by the skill's inputs (`SKILL.md` § Inputs). Two more inputs set limits: `Agents:`
is the maximum number of concurrent agents, and `Cores:` is the CPU cores for tests. The skill
assumes no values for them.

- **Local**: the reviewer's machine. Assume Python with numpy and pytest and possibly no torch.
  Local runs stay within the `Cores:` the user or host gives.
- **`Run host:`** a Linux host with the unit-tier dependencies (Python 3.12, numpy, CPU torch,
  pytest). The unit tier, mutants and merged-tree runs go there. `local` when the local machine has
  torch and the user agrees.
- **`GPU host:`** where GPU runs go, each after the user approves the exact run. `none` means every
  GPU proof stays `untested recipe`.

## Where each kind of run goes

| Run | Where | Why |
|---|---|---|
| Reading, grep, `git`, `gh`, writing the review | local | light |
| One numpy-only test file (`test_varlen_storage.py`, `graph/test_varlen.py`, `test_varlen_inputs.py`, `test_correctness.py`, `validation/test_comparison.py`, `metrics/test_analytical.py`) | local, after the untrusted-code gate, `PYTHONPATH=src python -m pytest -q -p no:cacheprovider <file>` | needs no torch; files that `importorskip("torch")` skip silently on a torch-free Python |
| Unit tier `pytest tests/unit -m "not gpu"` | run host, CPU, after the untrusted-code gate | needs torch; short, a few thousand cases (count with `--collect-only -q`) |
| Mutation runs | run host, after the untrusted-code gate, the `Mutation:` runner (§ Mutants) | a mutation loop is heavy; this repo's tests need nothing from the local OS |
| GPU tier (`pytest -m gpu`, `dnn-benchmark --validate pytorch` on hipDNN engines) | GPU host (gfx942 or gfx950) | after the user approves the exact run |
| DB-22 leak sweep (`leak_sweep.py`) | local | light; it reads the files as text and runs none of them |
| `git diff -z --name-only --diff-filter=d <base> <head> \| xargs -0 pre-commit run --files` | local, after the untrusted-code gate | runs the hooks the PR's own `.pre-commit-config.yaml` names; `-z` and `-0` keep file names one argument each |
| `tools/check_deserialize.py --level json --src src graphs` (when `graphs/` or `graph/` changes) | local, after the untrusted-code gate, `python ...` | pure Python, no torch, fast. `--level opgraph` needs a hipDNN build: run host |
| DB-18 merged tree, DB-19 head tests over pre-fix `src/` | run host, after the untrusted-code gate, the recipe below with the merged or overlaid tree as the tar | same suite as the unit tier |
| DB-17 `impact.py report` (no `--emit`), run over the two `rocm_libraries_commit` values of one arch from `rocm-pin.json` (at the merge base and at head) | local | reads git objects only. Its emitter (`impact_emit.py`) builds every shipped variant twice: run host |
| Verifier (`lanes/verify.md`) mutants and reproductions | as for mutation runs and the GPU tier above | a verifier is a subagent: put this table's rule and the gate in its dispatch |

**Untrusted-code gate.** When the PR's author is not the user, no code from the PR runs, on any
host (local or run host), until all three hold:

1. The reviewer has inspected the diff of every changed file the run imports, executes or
   installs, in particular: each `conftest.py`, `pyproject.toml`, `setup_env.py`, `setup.py` if
   present, `.pre-commit-config.yaml`, `tests/`, `src/` (every changed module the run imports;
   `pytest tests/unit` with `PYTHONPATH=src` imports `src/dnn_benchmarking/` at collection), pytest
   configuration (`pytest.ini`, `setup.cfg`, `tox.ini`, the `[tool.pytest.ini_options]` table in
   `pyproject.toml`, including plugins and `addopts`), `.pth` files, `sitecustomize.py` and
   `usercustomize.py`, submodule gitlink bumps (e.g. `aiter`, whose code the install builds), and
   any script the run invokes. The inspection looks for network access, writes outside the tree,
   credential or environment reads, and subprocesses.
2. The inspection result is recorded in `r<k>/PIN.md`.
3. The user has approved the run plan: which commands, on which host.

`pytest` executes `conftest.py` and the tests, `pre-commit` executes the hooks the PR names, and
`pip install -e .` executes the build backend. GPU runs keep their own per-run approval on top.
Put this gate in every phase B and verifier dispatch.

A skipped torch file reads as "passed" in a local summary. Count the skips (`-ra`) before trusting a
local green.

## Lane placement

| Lane | Where its runs go |
|---|---|
| `CONTRACT`, `AUTH`, `PIN`, `LEAK`, `DESIGN` | local, read-only (`PIN` runs `impact.py report` without `--emit` locally; `LEAK` runs `leak_sweep.py`) |
| `SEM`, `INPUTS`, `METRICS`, `REPRO`, `PROC` | local, static review; a finding's proof runs on the run host by the verifier or the orchestrator, or from a phase A recipe in `r<k>/lanes/<LANE>-run/` that the orchestrator runs (`METRICS` hand-sized proofs in `tests/unit/metrics/test_analytical.py` import no torch and may run locally under the one-file carve-out) |
| `VERDICT` | run host (wrong-engine simulations with the tool's own inputs, CPU tier; DB-35 runs them at the old and the new tolerance); a float64 error-distribution measurement on GPU goes to the GPU host after approval |
| `TESTQ` | run host (mutants, DB-19 overlay runs); phase B of the two-phase rule; phase A starts with the dimension matrix |
| `DRIFT` | run host (DB-18 merged tree, unit tier) |
| `RUN` | run host (unit tier at the pinned head) |
| `TIMING` | static review local; GPU measurements go to the GPU host, only after the user approves the exact run |

Run lanes (`yes-host`: `RUN`, `DRIFT`, `TESTQ`, `VERDICT`) and any `proof` lane that writes a
`<LANE>-run/` recipe (`PROC`, `REPRO`, `TIMING`) follow the two-phase rule (`Phase A` → `Phase B` →
`<LANE>-f1`) in `lanes/common.md` § Placement, using the run-host recipe below for phase B.

## Run-host recipe (CPU tier and mutants)

1. Pack the tree under review into one tar with LF line endings (a Windows checkout may be CRLF):
   `git ls-files --cached --others --exclude-standard`, CRLF to LF for text files, entries under
   `src/`. For a PR you have not checked out, `git archive <pinned sha>` is enough.
2. Copy the tar, the mutant table and the run script to a work directory on the run host; record the
   tar's sha256 on both sides.
3. Python: one environment with numpy, CPU torch and pytest serves every review. Reuse it; do not
   rebuild per review.
4. Run with `OMP_NUM_THREADS` set to the run's share of `Cores:`, `PYTHONPATH=src`,
   `-p no:cacheprovider`, with `--junitxml` and `-rA` into a log; append `exit $?`.
5. Mutants: the `Mutation:` runner over the list in § Mutants.
6. Pack the evidence directory, copy it back into the round's `<LANE>-run/`, and note the run in an
   `INDEX.md`.

## Mutants

Each mutant names an id, the file, the exact text it replaces and the replacement, the tests that
must fail (with any `-k` filter), and what bug it models.

`Mutation:` runs the list when it names a recipe, in whatever input format that recipe takes.

With `Mutation: none`, apply each mutant by hand. First run its tests for a green baseline. Give
each mutant its own fresh bytecode cache directory (`python -X pycache_prefix=<fresh tmp dir>`, or
`PYTHONPYCACHEPREFIX`) and set `PYTHONDONTWRITEBYTECODE=1`. Check that the replaced text occurs
exactly once. Run the tests, then restore the file. Record per mutant the diff, the test log and
KILLED, SURVIVED or SKIP (SKIP when the baseline is red).

## Known baseline failures

- `tests/unit/cli/test_tarball_resolve.py::TestExtractTarball::test_nonexistent_path_raises_graph_load_error`
  fails on some shared Linux hosts with a `PermissionError`, also on `main`. Where it fails, it fails
  in every run; it is not a regression. A baseline-first runner SKIPs every mutant whose target has
  a red baseline, so a whole-tier target must deselect it:
  `tests/unit -k "not test_nonexistent_path_raises_graph_load_error"`.

## Harness traps

- **Stale bytecode in mutation runs.** Python reuses a `.pyc` when the source's mtime (whole
  seconds) and size match. Two mutants of one file with the same byte delta, written within one
  second, ran the first mutant's bytecode and blamed the wrong test.
  `PYTHONDONTWRITEBYTECODE=1` stops writes but not reads of a `.pyc` that already exists. Run each
  mutant with a fresh bytecode cache directory (`-X pycache_prefix=<fresh tmp dir>`, or
  `PYTHONPYCACHEPREFIX`) and keep `PYTHONDONTWRITEBYTECODE=1` in every mutation loop.
- **`sed` with a `$` anchor on a CRLF file changes nothing** and exits 0, so a "mutant" runs the
  original and reads as SURVIVED (or the pass reads as a fixed bug). Use a Python replace that
  prints the match count.
- **`git show <sha>:<path>` once per file is very slow on Windows** and long loops time out. Use one
  `git archive` and compare tars.
- **A review subagent may not reach the run host.** A verifier that must re-run mutants then runs
  them locally. There, without torch, `test_aiter_sdpa.py` and the other direct-runtime planner
  tests FAIL at collection or call time rather than skip: `sdpa_graph.dense_sdpa` imports
  `pytorch_ops`, which imports torch. A red baseline, not a skip count. A throwaway `MagicMock`
  torch module on `sys.path` serves planner-only files; say so in the verdict, and keep real-torch
  reruns for the run host.
- **All mutants SURVIVED is a harness question first.** Before reporting it, read `baselines.log`
  (green, with the expected count) and one mutant's `diff.patch` and `pytest.log` (the edit landed,
  same count passed). Survivors that pass this read are genuine.
- **pip hides a build backend's output.** A CI log of `pip install -e <pkg>` shows no `setup.py`
  prints, so it cannot show which branch a `setup.py` took (DB-24); use `pip -v` or a spike.
- **CI logs:** `gh run view <run-id> -R ROCm/dnn-benchmarking --log` returns all jobs of `setup.yml`
  (about 15k lines). The gpu-tests job prints the AITER prebuild per backend and the pytest `-ra`
  summary; save it under the round's evidence directory and grep it, never read it whole.
- **Test-filter mutants:** `-x` stops at the first failure, so the reported killer is the first
  failing test. When a verdict names a test the mutant cannot plausibly affect, suspect the harness
  (the bytecode trap above) before the code.
- **A plain Python file write during a local Windows mutation loop flips the repo's CRLF to LF.**
  `open(path, encoding="utf-8")` read + `open(path, "w", newline="")` write (needed to apply an
  exact-text mutant and restore it) normalizes line endings on both read and write, so after
  restoring the original string the file still reads as modified (`git status` shows it dirty, no
  real diff). `git checkout -- <path>` after the loop fixes it exactly; `git diff --stat` first to
  confirm there is no real content difference underneath.
- **Local mutation is viable for a small, CPU-only-torch diff**, skipping the run-host round trip: a
  scratch venv (`python -m venv`, CPU `torch` from `https://download.pytorch.org/whl/cpu`, `numpy`,
  `pytest`, `pip install --no-deps -e .`) runs the same unit tests the run-host recipe does, in
  seconds, for a 1-2 file diff. The install executes the PR's build
  backend, so the untrusted-code gate applies to it too. Use the run host when the mutant
  table is large, the repo's full unit tier is needed (not just the touched files), or the work
  needs a GPU.

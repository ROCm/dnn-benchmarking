# Lane: process model (`PROC`)

This lane judges the process side of the tool: child processes, timeouts, signals, crash isolation, OOM handling, environment and option forwarding across the child boundary, and how a child or process failure reaches the row status and the suite exit code. It answers: when a child fails, hangs, is killed or is cancelled, does the whole tree die, does the row say so, and does the exit code say what `AGENTS.md` promises. `INPUTS` (DB-13) owns how a refused graph is reported. `CONTRACT` (DB-21) owns the exit-code contract table. This lane owns the process-side behavior that feeds them, and cites them.

The lane also owns selection-state isolation: which selection or tuning store each runtime writes and reads, and whether two runtimes or two modes can see each other's records (DB-57). It also owns what crosses a process boundary (DB-58) and the persistent worker protocol (DB-59).

Runs code: proof. The lane itself never runs code. The repo's own tests are the oracles; mutants and fault injection run per `environment.md` (the run host for someone else's PR, locally for the torch-free unit tests named below). The lane writes the candidates plus the exact recipe or mutant table into `r<k>/lanes/PROC-run/` (phase A). The orchestrator runs it (phase B), and `PROC-f1` turns the phase B logs into verdicts. A real child kill, OOM or SIGTERM test needs a GPU: it goes in Approval requests, one run per approval. Trigger: see `## Trigger`. When the trigger does not hold, the lane returns only `N/A: <reason>`.

Read first: `lanes/common.md`.

Evidence tags: `untested recipe` = a recipe nobody has run yet. A reviewer who runs one for the first time says so in the finding.

Locate every code cite by path and symbol; lines drift. Re-check each at the pinned head (`git show <head>:<path>`) before citing it. Paths are relative to `src/dnn_benchmarking/` unless they start with `tests/`, `docs/`, `.github/` or `AGENTS.md`.

## Trigger

The lane runs when the diff changes any of these paths, or any hunk matches the pattern below.

Paths:

- `src/dnn_benchmarking/metrics/_subprocess.py`
- `src/dnn_benchmarking/cli/{hipdnn,pytorch,cudnn}_tuned_child.py`, `src/dnn_benchmarking/cli/internal_profiling.py`, `src/dnn_benchmarking/cli/suite_runner_cli.py`
- `src/dnn_benchmarking/execution/{oracle,knob_sweep}.py`
- `src/dnn_benchmarking/common/pytorch_tuning.py`
- `src/dnn_benchmarking/metrics/{arch,perf}.py` (plain `subprocess.run` probes)
- `src/dnn_benchmarking/execution/{suite_runner,correctness,cudnn_executor}.py` hunks that touch OOM handling (`OutOfMemoryError`, `MemoryError`, `_OUT_OF_MEMORY`)
- `AGENTS.md` exit-code table, `docs/usage.md` "Exit codes"
- `tests/unit/metrics/test_subprocess.py`, `tests/unit/cli/test_suite_cli.py`, `tests/unit/execution/test_oracle.py`, `tests/unit/common/test_pytorch_tuning.py`
- `.github/workflows/{unit-tests,setup}.yml` (OS matrix, GPU job)
- `src/dnn_benchmarking/execution/{worker_process,pytorch_worker}.py`, `src/dnn_benchmarking/cli/pytorch_worker_child.py`, `src/dnn_benchmarking/worker_entry.py`, `src/dnn_benchmarking/common/{work_dir,engine_ids}.py`

Code pattern (any file under `src/`):

```
rg -n "subprocess|Popen|multiprocessing|os\.(fork|spawn|exec|kill|_exit)|signal\.|set_wakeup_fd|SystemExit|sys\.exit|KeyboardInterrupt|BaseException|OutOfMemory|MemoryError|oracle_timeout|profiling_timeout|start_new_session|env=" src
```

Selection-state pattern (any file under `src/`): an env setter or reader of a selection or tuning store.

```
rg -n "MIOPEN_USER_DB_PATH|HIPDNN_CACHE_DIR|MIOPEN_FIND_MODE|MIOPEN_FIND_ENFORCE|PYTORCH_TUNABLEOP" src
```

Also: a diff that adds `print(` outside `reporting/reporter.py`, or a `skipif` on a process or signal test.

## Process inventory

No `multiprocessing` anywhere (`rg multiprocessing src` is empty). `AGENTS.md` exit table: 0, 1, 2, 3, 130, 143; computed in `_exit_code` (`cli/suite_runner_cli.py`).

| Process | Spawned by | Cap | Isolation | Result channel |
|---|---|---|---|---|
| tuned hipDNN child (`cli/hipdnn_tuned_child.py`) | `execution/oracle.py` | `--oracle-timeout` (1800 s; `0` = no cap) | per row; tuned env forced in `oracle.py` | `result.json`, `failure.json`, `output_<uid>.npy` in a temp dir |
| tuned cuDNN child (`cli/cudnn_tuned_child.py`) | `oracle.py` | same | per row | `result.json`, `failure.json` |
| tuned PyTorch child (`cli/pytorch_tuned_child.py`) | `oracle.py` | same | per row; runs the whole CLI `main(tuned_child=True)` | the child's own `--output` result file (schema v3) |
| persistent OOTB PyTorch worker (`worker_entry.py` -> `cli/pytorch_worker_child.py`), only when hipDNN and a PyTorch row or reference are co-scheduled | `cli/runtimes.py`; `execution/worker_process.py` (own `Popen`, new session on POSIX) | per request, `--oracle-timeout` (1800 s; `0` = no cap); on timeout or transport error the tree is killed and the next request restarts it (`worker_process.py`) | one process for all graphs; fixed selection state from `_ootb_state` (`pytorch_worker.py`); replies on a reserved fd, stdout redirected to stderr (`worker_entry.py`) | one JSON line per request on the reserved stdout (request metadata at most 4096 B), tensors in `.npy`/`.npz` files under the worker's temp dir; stderr to `worker.log` |
| profiler passes (rocprofv3, perf, rocprof-compute) around `--internal-profiling-run` | `metrics/_subprocess.py` (`run_tool`) | `--profiling-timeout` (600 s; `0` = no cap) | per pass | stdout and stderr tail only |
| `hipdnn_bench enumerate` | `execution/knob_sweep.py` | fixed 60 s, plain `subprocess.run(timeout=60)` | none | stdout JSON |
| `rocminfo` probe | `metrics/arch.py` | fixed 10 s, plain `subprocess.run` | none | stdout text |
| `perf --version` probe | `metrics/perf.py` | fixed 30 s, plain `subprocess.run` | none | return code |

The three tuned children and the profiler passes go through `run_capped` (`metrics/_subprocess.py`). The persistent worker has its own `Popen` and a queue timeout, not `run_capped`. The three plain `subprocess.run` calls are the exception. They run short, fixed tools that do not run a GPU workload.

Timeout `0` disables the cap (`oracle.py`, `_subprocess.py`, `worker_process.py`). A fault-injection recipe must use `1`, never `0`.

## Checks

### DB-49: Child failure, timeout and the suite exit code

**Applies when:** the diff touches `_exit_code` (`cli/suite_runner_cli.py`), `_record_error` or the `except Exception` blocks in `oracle.py`, `ProviderEngineResult.verdict` (`reporting/suite_results.py`), `oracle_error`, `_run_pytorch_tuned_child` or `pytorch_tuned_child.py` (`oracle.py`), child result parsing, the child's `--output` write path or `run.complete`; or adds a new tuned or child path; or a docs or test change edits "never fails the row" (`oracle.py` module docstring, `docs/usage.md`).

**Look for:**

1. A tuned child that crashes, times out or is OOM-killed sets only `row.oracle_error`. The suite still exits 0, so a CI gate on the exit status passes an `--oracle` run where every tuned run failed. `_exit_code` reads engine `verdict`, `g.error` and the write status, never `oracle_error`; `verdict` ignores `oracle`. This is documented policy, and `compare.py` treats `oracle_error` as an error status, so the two consumers disagree. The policy is pinned by `test_tuned_child_failure_is_an_oracle_error` and its timeout twin in `tests/unit/execution/test_oracle.py`.
2. `_run_pytorch_tuned_child` checks `output.is_file()` and the row `status`, never `proc.returncode` (`oracle.py`). The hipDNN and cuDNN paths require `returncode == 0` and a result file. A child that wrote a complete file and then crashed in teardown (exit 139, 3 or 1), or one that left only a periodic file (`suite_runner_cli.py`, `WRITE_INTERVAL_S`), passes as a good tuned row. The guards are the `len(rows) != 1` and `status != "success"` checks; `run.complete` of the document is not read. This is a code asymmetry; a ROCm teardown crash after the final write makes it plausible.

**Look also for:** a child or worker failure that is followed into the validation verdict and the suite exit code, not only into `oracle_error`. For a changed or new worker, name the row status, the verdict and the exit code that each failure class (timeout, crash, bad reply, refusal) produces. A path that sets only `oracle_error` or a row note, while the validation verdict still reads "match", is a finding. Keep a child failure (`oracle_error`, exit 0) apart from a refusal (`no_engines`, DB-13). The exit-code contract is DB-21.

**Prove it:**

- Local (numpy + pytest; the hipDNN and cuDNN child tests use a fake, no torch): run `pytest tests/unit/execution/test_oracle.py -q`. Mutant: delete the raise on `returncode != 0` in the hipDNN child path of `oracle.py`; `test_tuned_child_failure_is_an_oracle_error[...]` must go red.
- Changed policy: require a `run_suite_cli` test with a fake runner that returns a row with `oracle_error` set, asserting the exit code the PR claims, and the `AGENTS.md` and `docs/usage.md` tables updated (DB-21 owns the table).
- Item 2, `untested recipe` (local): monkeypatch `oracle_mod.run_capped` to write a valid one-row result file and return `CompletedProcess(returncode=139)`; assert the outcome the PR intends (today: accepted as success). Repeat with a document whose `run.complete` is false and one success row. Mutant: drop the `rows` length check; the existing one-row guard tests must go red.

**Tier:** IMPORTANT when the PR changes whether a child failure alters the exit code or the row status, or makes the PyTorch child asymmetry matter (a new child output, a changed periodic write). SUGGESTION when it only adds a new child that follows the existing `oracle_error` convention, or notes the asymmetry.

### DB-50: A spawn goes through `run_capped` and the timeout kills the whole tree

**Applies when:** the diff adds any `subprocess.run`, `call`, `check_output` or `Popen` in `src/` (`rg -n "Popen|subprocess\.(run|call|check_)" src`); edits `metrics/_subprocess.py`, `start_new_session`, `env=` or `_REAP_TIMEOUT_S`; changes a child's argv to a wrapper (`rocprofv3`, `numactl`, a shell); or edits `execution/knob_sweep.py`, `--sweep-knobs` or `--knob-candidates`.

**Look for:**

1. `subprocess.run(timeout=)` kills only the direct child. A grandchild keeps the pipes and the GPU, so the cap does not bound the wall clock (on Windows too: the wait ends only when the grandchild releases the pipes), and an orphan holds VRAM for the next row, which then reports OOM. `run_capped` kills the tree: `killpg` on POSIX via `start_new_session=True`, `taskkill /F /T` on Windows (`_kill_tree` and `run_capped` in `_subprocess.py`). A grandchild that makes its own `setsid` escapes; the reap is bounded at `_REAP_TIMEOUT_S = 5` and the call returns anyway.
2. A new spawn of a GPU workload, or of a tool that execs one, that does not use `run_capped`.
3. The knob sweep: `hipdnn_bench enumerate` runs under plain `subprocess.run(timeout=60)` (`knob_sweep.py`); the 60 s is not configurable. A timeout raises `TimeoutExpired`, a `SubprocessError`, which becomes `ExecutionError`. Whether that aborts the run (exit 2) or becomes a per-row error depends on the caller; trace it. The same defect class applies if that tool ever execs a grandchild. The `rocminfo` probe (`metrics/arch.py`) and the `perf --version` probe (`metrics/perf.py`) are plain `subprocess.run` with short caps and no GPU work; a PR that widens them to a longer or GPU-touching tool needs `run_capped`. The exit-code contract for a fatal `--knob` (exit 2) is DB-21.
4. A timeout of `0` in a new call path: it disables the cap (`oracle.py`, `_subprocess.py`). Check that a new option defaulting to `0`, or a computed `0`, does not remove the bound by accident.

**Look also for:** a NEW child or worker spawn. Name its capture mode (pipes, files, inherited), its timeout value (including a literal `None`, which removes the cap as `0` does), and what the failure message keeps (last line, stderr tail, nothing). Check that stderr redirected to a file is read back into the failure message and that the file is cleaned up.

**Prove it:**

- Existing tests are the oracle; they run locally and in the Windows CI leg: `python -m pytest tests/unit/metrics/test_subprocess.py -q` (`test_timeout_fires_despite_surviving_grandchild`, `...escapes_the_group`, `test_cancellation_kills_the_tool`). Mutants: (a) replace `Popen` + `_kill_tree` with `subprocess.run(..., timeout=)`; `test_timeout_fires_despite_surviving_grandchild` must go red (hang or over 15 s). (b) Delete `start_new_session=True`; the POSIX tests go red. (c) Make the post-kill `communicate` unbounded; `...escapes_the_group` goes red.
- A new call site: a test that spawns a sleeping grandchild through the new path with timeout `1` (not `0`), asserts return in under 15 s and `psutil.pid_exists(grandchild)` is false.
- Windows behavior of a new spawn path is proven only by the Windows leg (`.github/workflows/unit-tests.yml`), not by reasoning locally.
- Knob sweep, `untested recipe` (local): monkeypatch `subprocess.run` in `knob_sweep` to raise `TimeoutExpired`; assert the status or exit the PR claims (row skip against run abort).

**Tier:** BLOCKING for a new uncapped or plain-`subprocess.run` call that can run a GPU workload or a tool that execs one, and for a removed tree kill. IMPORTANT for other new plain spawns, and for a knob-sweep change that lets one engine's enumeration timeout abort a long suite. SUGGESTION for the existing probes with no change.

### DB-51: Signals reach children and `_Terminated` is not swallowed

**Applies when:** the diff adds an `except BaseException`, a bare `except:` or an `except (KeyboardInterrupt, ...)`; adds or edits a `signal.signal` handler or `set_wakeup_fd`; moves work into a thread; adds a `finally` that does blocking work before the final result write; or changes `_Terminated` (`cli/suite_runner_cli.py`), the handler install, the watchdog (`SIGTERM_GRACE_S = 30.0`) or the `except BaseException` in `run_capped` (`_subprocess.py`).

**Look for:** A child in its own session never sees the terminal's SIGINT. If the parent leaves `run_capped` without killing the tree, a tuned search keeps the GPU after the parent exits. `run_capped` kills the tree on `BaseException` and re-raises. `_Terminated` derives from `BaseException`, so the per-graph `except Exception` in `suite_runner_cli.py` and `oracle.py` do not swallow it. The watchdog `os._exit(143)` after the grace period skips `ExitStack` and handle teardown by design; confirm the child tree is not alive at that point (the watchdog fires only when the main thread is stuck in native code, so no `communicate` is running). A change that makes `_Terminated` or `KeyboardInterrupt` an `Exception`, or catches it, turns cancellation into a graph error and a continued run. Exit codes 130 and 143 are in the `AGENTS.md` contract (DB-21).

**Prove it:**

- Local, POSIX or CI: `pytest tests/unit/cli/test_suite_cli.py -k "interrupt or sigterm or signal"` and `pytest tests/unit/metrics/test_subprocess.py -k cancellation`. Mutants: change `_Terminated` to subclass `Exception`; the per-graph handler swallows it and the sigterm and interrupt tests must go red. Change `except BaseException` in `run_capped` to `except subprocess.TimeoutExpired`; `test_cancellation_kills_the_tool` must go red.
- Existing pins: `test_sigterm_ends_a_run_blocked_in_native_code` (`tests/unit/cli/test_suite_cli.py`, POSIX only; DB-55 and DB-20 confirm it ran on Linux) and `test_final_write_survives_a_second_signal`.
- End to end (GPU host, after approval, `untested recipe`): run `--oracle` on one graph, `kill -TERM` the parent while a tuned child is live. Expect exit 143, `run.complete == false` in the file, and no `dnn_benchmarking.cli.*tuned_child` process in `ps` after 10 s.

**Tier:** IMPORTANT. BLOCKING if the change lets `_Terminated` or `KeyboardInterrupt` be swallowed, or removes the tree kill.

### DB-52: Native crash and per-graph isolation of in-process rows

**Applies when:** a new runtime or engine path calls native code that can abort (rocKE, AITER, FlyDSL builds); or the diff changes `_run_one_graph`'s `except` clauses, or the routing of `UnsupportedGraphError` against `Exception` (`cli/suite_runner_cli.py`, including the `InvalidKnobError` clauses).

**Look for:**

1. `_run_one_graph` turns any `Exception` into a graph-level `error` (exit 1) and continues. A hang, a segfault or a native abort in the parent process is not isolated: only tuned and profiler work run in children, and timed hipDNN and PyTorch rows run in the parent (`docs/usage.md`). A crashing engine kills the whole suite, the exit status is the signal's, and the result file is at most as new as the last periodic write (`WRITE_INTERVAL_S` = 10 s). This is a known design choice: spawning each benchmark as its own subprocess, for control and no pollution, was proposed and not adopted (in-process by default, children only for the tuned state).
2. A refusal raised as a plain `Exception`. It becomes `graph.error` and exit 1 instead of `no_engines` (`UnsupportedGraphError`, exit 0). That is the mechanism behind DB-13's "not as `Input data generation failed:`"; DB-13 owns the status check, this check owns the except ladder.
3. Reordering the ladder so a broader clause precedes `InvalidKnobError`, which must abort with exit 2 (DB-21) and `run.complete = false`.

**Prove it:**

- Local: a runner raising `RuntimeError("boom")` for graph 2 of 3; expect graph 2 `error`, graph 3 present, exit 1, file `run.complete = true`. A runner raising `InvalidKnobError` must abort with exit 2 and `run.complete = false`. Mutant: move `except InvalidKnobError` below `except Exception`; the knob test must go red.
- Native crash, `untested recipe` (GPU host or run host only): for an in-process row, read the exit status (-11 or 139) and the last periodic file. `--oracle` rows are already isolated in children.

**Tier:** IMPORTANT for a change to the except ladder. SUGGESTION to note the unisolated surface when a PR adds a new native runtime.

### DB-53: OOM classification stays consistent

**Applies when:** the diff adds an `except torch.cuda.OutOfMemoryError` or `MemoryError`, a new allocation (workspace, rotating buffers, a GPU reference), or edits the `_OUT_OF_MEMORY` regex or `_failure_message` (`execution/suite_runner.py`); or touches the OOM branches in `suite_runner.py`, `execution/correctness.py` or `execution/cudnn_executor.py`.

**Look for:** the same condition ends three different ways, and a new site can pick the wrong one and flip the exit code or hide a failure.

- Timed row: an `error` row (exit 1). `_failure_message` matches `out ?of ?memory` and appends GPU free and cache figures (`suite_runner.py`); rows go through `_error_or_skip(fatal)`.
- Validation reference: OOM falls back to the host reference; any other error is a mismatch (`suite_runner.py`; `correctness.py`, `OutOfMemoryError` to a host compare).
- cuDNN executor: workspace OOM is `declined` (`cudnn_executor.py`).
- Tuned child: OOM surfaces only as `oracle_error` text (DB-49, DB-56).
- HIP's `hipErrorOutOfMemory` text is not a `torch.cuda.OutOfMemoryError`; a site that tests only the exception class misses it.
- `_gpu_memory_at_row_start` reads memory only when torch is already initialized (`suite_runner.py`), so a hipDNN-only run gets no memory note.

**Look also for:** a change that stops the suite process from importing torch (work moved into a child or worker). `_gpu_memory_at_row_start` then reads no torch state and the GPU-memory note on an OOM row goes silent. Check that the failure message still carries a memory figure, or that the loss is stated. Host-side memory estimates are DB-23 (`INPUTS`); this check covers only the GPU side and the classification.

**Prove it:** local, no torch needed (fake exception whose message is `"HIP out of memory"`): the row error message contains the memory note and the row is `error`. Existing sites: `rg "OutOfMemoryError" tests`. Mutant: widen the `_OUT_OF_MEMORY` regex, or drop the `isinstance` in the validation-reference OOM branch of `suite_runner.py`; a killing test must show OOM no longer falling back to the host reference. A real OOM is GPU only, `untested recipe` (a huge graph on a small GPU, or `PYTORCH_HIP_ALLOC_CONF`).

**Tier:** IMPORTANT when an OOM path changes status or exit code. SUGGESTION for message text.

### DB-54: Environment and option forwarding across the child boundary

**Applies when:** the diff adds or edits an `env=` argument or an `os.environ` read or write; edits `TUNED_CHILD_ENV` or `common/pytorch_tuning.py`; adds a child; adds a `HIP*`, `MIOPEN*`, `HSA*` or `PYTORCH*` variable; or a parent option stops reaching the child (`_pytorch_tuned_argv` in `oracle.py`, against `CLI_OPTIONS` in `cli/parser.py`).

**Look for:**

1. A child that inherits a wrong or stale environment, so the tuned run is untuned or the OOTB run gets tuned. hipDNN: `dict(os.environ)` plus a forced `HIPDNN_FORCE_BENCHMARKING=1` and tuned state (`oracle.py`); the child refuses a wrong env (`cli/hipdnn_tuned_child.py`). Providers read `HIPDNN_FORCE_BENCHMARKING` as `override.value_or(knob)`, and the CLI warns when it is set in the parent environment (`suite_runner_cli.py`). PyTorch: `common/pytorch_tuning.py`. Profiler passes: `run_capped(env=None)` passes `dict(os.environ)` (`_subprocess.py`) and deliberately not the C-level environ, because HIP's `setenv` makes rocprofv3 abort (rc=-6).
2. Device selection is carried only through `os.environ` (`HIP_VISIBLE_DEVICES` and friends); no device is passed as an argument, and `cudnn_tuned_child` uses `executor.device`.
3. A new option that changes timing or selection and is neither forwarded in `_pytorch_tuned_argv` nor dropped on purpose. A dropped option silently changes what the tuned row measures: a valid-looking wrong number. This overlaps TIMING (DB-32); this check owns the forwarding mechanism and the property test. A new option is DB-21; the one-source-of-truth rule is DB-1.

**Look also for:** an inherited-state check that cannot fail because the parent always sets the variables before the spawn (a child that "refuses a wrong environment" when the parent forces the right one). Ask what input makes the check fire, and run it. Also name the variables a new child inherits that the parent never sets (`MIOPEN_USER_DB_PATH`, `MIOPEN_FIND_MODE`, `MIOPEN_FIND_ENFORCE`); DB-57 owns what they select.

**Prove it:**

- Local: `pytest tests/unit/execution/test_oracle.py -k "env or argv"` and `pytest tests/unit/common/test_pytorch_tuning.py`. Pins: `test_the_child_refuses_an_environment_the_parent_did_not_set` (`test_oracle.py`) and `test_child_env_drops_natively_set_variables` (POSIX only).
- Option forwarding by property (the repo already parses the child argv in a unit test): for each timing-relevant `SuiteConfig` field, build the child argv, parse it with the CLI parser, and compare the field with the parent's. Mutant: drop `--pytorch-dispatch` or `--timing-block` from `_pytorch_tuned_argv`; a test must go red.
- GPU, `untested recipe`: `HIP_VISIBLE_DEVICES=1 dnn-benchmark --oracle ...`; check the child's `environment` block and the device in `rocm-smi --showpids`.

**Tier:** IMPORTANT.

### DB-55: Windows and Linux process behavior

**Applies when:** the diff adds a process or signal test with `skipif`; uses `os.killpg`, `os.getpgid`, `os.fork`, `signal.SIGKILL`, `fcntl`, `set_wakeup_fd` or `preexec_fn` (not available on Windows); uses `/dev/null`, `sh -c`, `ps` or `kill` in a test; or edits the Windows branch of `_kill_tree` (`_subprocess.py`), the win32 check in `suite_runner_cli.py`, or the CI matrix.

**Look for:** a POSIX-only test or behavior that silently does not run in the Windows leg, or a Windows kill path (`taskkill /T`) that nothing exercises. Facts: `start_new_session` is a no-op on Windows. Killing only the direct child on Windows leaves a grandchild holding the pipes, so a plain timeout waits far beyond its cap. SIGTERM on Windows terminates without running the handler, so there is no watchdog on win32 and exit 143 is Linux-only (`docs/usage.md`). `test_sigterm_ends_a_run_blocked_in_native_code` and `test_child_env_drops_natively_set_variables` are `skipif win32`. The unit CI matrix is `ubuntu-24.04` plus `windows-2022` (`.github/workflows/unit-tests.yml`); the GPU job is Linux only (`.github/workflows/setup.yml`). A unit-test skip on the leg that matters means that leg proves nothing.

**Prove it:** read the Windows job log of the PR for the skip count of the new tests (DB-20). Static: `rg -n "os\.(killpg|getpgid|fork)|SIGKILL|preexec_fn|fcntl" src tests` for unguarded POSIX-only calls. Windows behavior of a new spawn path is proven only by the Windows leg.

**Tier:** IMPORTANT for an unguarded POSIX-only call in code that tests import on Windows. SUGGESTION for a test skipped with a stated reason.

### DB-56: Child diagnostics and stdout hygiene

**Applies when:** the diff touches `_child_failure` (`oracle.py`), a child's stderr or `--quiet` behavior, or adds log lines to a child; adds `print(` in `src/` outside `reporting/reporter.py`; removes `stdout=` or `capture_output` from a spawn; adds a `Popen`; or edits `cli/internal_profiling.py` (the profiled inner run "prints nothing on success").

**Look for:**

1. `_child_failure` keeps only the last line that contains "error" (case-insensitive), or the last line. A benign warning with "error" in it can shadow the real cause. A signal death (SIGKILL by the OOM killer, `-9`; an HSA abort, `-6`) gives `exited -9: no output`. The row carries no stderr tail, unlike profiling's `error_tail` (`_subprocess.py`). Misleading shadowing is plausible.
2. A child or library that writes to the parent's stdout and corrupts the table or `-o -` output. `run_capped` captures both pipes, so children cannot reach the parent's stdout; in-process, results go to stdout and progress to stderr (`reporting/reporter.py`; `AGENTS.md`, "results on stdout"). A captured child's output is not lost on timeout: `run_capped` keeps `exc.output` and `exc.stderr`.
3. `run_capped` holds the whole stream in memory (`communicate`); a very chatty child grows the parent's memory.

**Look also for:** a new child or worker that redirects stderr to a file or inherits it. A crash then leaves no text in the row unless the failure path reads the file. Check that the first lines of the failure (the cause) survive, not only the last line.

**Prove it:**

- Local, `untested recipe`: feed `_child_failure` a `CompletedProcess` with stderr `["HIP error: out of memory", "warning: error budget low"]`; the expected observation today is the last line, not the OOM. Mutant: flip `[-1]` to `[0]`; a killing test must fail.
- Static: `rg -n "print\(" src/dnn_benchmarking | rg -v reporter` and `rg -n "Popen|subprocess\.(run|call|check_)" src`.
- Local: `dnn-benchmark ... > out.txt 2> err.txt` with a fake runtime that prints from a child; expect only the table in `out.txt`.

**Tier:** SUGGESTION. IMPORTANT if it breaks a machine-readable stdout use.

### DB-57: Selection and tuning state shared across runtimes

**Applies when:** the diff reads or writes `MIOPEN_USER_DB_PATH`, `HIPDNN_CACHE_DIR`, `MIOPEN_FIND_MODE`, `MIOPEN_FIND_ENFORCE`, a PyTorch TunableOp variable or file, or `torch.backends.cudnn.benchmark`; edits `common/work_dir.py` (`kept_state`, `SelectionState`) or `common/engine_ids.py`; adds a runtime, a mode (OOTB, tuned) or a worker that selects an engine. `MIOPEN_ENGINE_DETERMINISTIC` is a hipDNN engine name, not an environment variable; MIOpen keys determinism inside the problem key, so its records do not cross between deterministic and default selection.

**Look for:**

1. Shared stores. MIOpen writes a user FindDb (`*.ufdb.txt`) and a PerfDb (`*.udb`) under `MIOPEN_USER_DB_PATH`. hipDNN keeps a cache under `HIPDNN_CACHE_DIR`. PyTorch writes TunableOp files. `cudnn.benchmark` and MIOpen's in-process state hold selections for the life of the process. If two runtimes (tuned hipDNN and tuned PyTorch, both through MIOpen) point at one user DB, one runtime's tuned records feed the other's selection.
2. Keys. State is keyed by runtime, by mode and by Find settings (`MIOPEN_FIND_MODE`, `MIOPEN_FIND_ENFORCE`). A variable set for one runtime and inherited by another changes which engine the second runtime picks. A record written under one key must not be readable under another. The forwarding mechanism is DB-54; what the tuned row measures is TIMING DB-32.
3. OOTB rows. An OOTB row must read no tuned record. Name where each runtime's OOTB row reads from, and whether an earlier tuned row in the same run, or in a kept directory from a past run, can reach it.
4. Lifetime. In-process state (an MIOpen solver cache, `cudnn.benchmark`) outlives the row. A worker reused across rows or modes carries it over.

**Prove it:**

- Build a table: store x writer x reader, from `common/work_dir.py` (`kept_state`, `SelectionState`) and from every env setter (`rg -n "MIOPEN_USER_DB_PATH|HIPDNN_CACHE_DIR|MIOPEN_FIND_MODE|MIOPEN_FIND_ENFORCE|PYTORCH_TUNABLEOP|cudnn.benchmark" src`). Each cell cites the setter or the reader. An empty reader cell needs the cite that shows nobody reads it.
- Two-runtime run order test, `untested recipe` (GPU host, after approval): run tuned hipDNN, then tuned PyTorch, on the same graph in one work dir; then the reverse order; then an OOTB row of each runtime after each. Read each row's engine id and time against a run of the same row alone. A row that differs by order shares state. Assert that the user DB files differ per runtime and per mode.
- Local (no GPU): a unit test that builds `kept_state` for each runtime and mode and asserts distinct paths and distinct env, and that the OOTB state has no tuned store.

**Tier:** IMPORTANT when two runtimes or two modes can read each other's records. BLOCKING when the shared state changes a published number or engine silently and the PR claims isolation. SUGGESTION for a documented, harmless share.

### DB-58: What crosses a process boundary

**Applies when:** the diff adds or changes a child or worker (`execution/worker_process.py`, `execution/pytorch_worker.py`, `cli/pytorch_worker_child.py`, `worker_entry.py`, the tuned children), or changes what is sent to one or sent back.

**Look for:** for every new or changed child or worker, name:

1. What is sent: the inputs, or the recipe to regenerate them; references (paths, handles); `TimingPolicy`; config fields; env.
2. What the child rebuilds from partial fields. A field that is not sent takes the child's default, and the row measures something else. This is the DB-54 item 3 hazard at a new boundary.
3. What the child imports and initializes: torch, a second GPU context, plugins. Example: `buffer_device="cuda"` loaded torch in the child and opened a second context.
4. Who holds each copy and where: host or device, parent or child, temp files. Name the memory estimate that covers each copy (DB-23); a copy no estimate covers is a finding.
5. dtype, layout and precision of arrays on the way back (a float32 reply for a bfloat16 output, a transposed layout, an `.npy` round trip), and whether the validation compares the same thing as before.
6. How each failure class maps to a row status and a verdict: timeout, crash, bad reply, refusal. A refusal stays `no_engines`; a crash must not read as a match.

Owners of the consequences: `INPUTS` DB-13 and DB-23, `VERDICT` DB-5, `REPRO` DB-47, `TIMING` DB-31 and DB-32. Cite them; do not duplicate.

**Prove it:** write the boundary table (field, sender, receiver, default on the child side). Local: a fake child that returns each failure class; assert the row status, verdict and exit code. Mutant: drop one forwarded field from the request; a test must go red. GPU, `untested recipe`: check the child's `environment` block, its device list and its GPU memory use against the parent's.

**Tier:** IMPORTANT when a dropped field or a changed array type changes a number or a verdict without an error, or a failure class reads as success. SUGGESTION for a documented extra import or copy with no effect on results.

### DB-59: Persistent worker protocol

**Applies when:** the diff edits `execution/worker_process.py`, `execution/pytorch_worker.py`, `cli/pytorch_worker_child.py` or `worker_entry.py`, or adds a worker that serves more than one request.

**Look for:**

1. Framing: how a request and a reply are delimited, a cap on metadata size, and what a malformed or oversize frame does.
2. Stdout is reserved for replies. Library and plugin output must not reach it: redirect before the heavy imports, not after. Check that stray output cannot corrupt a frame.
3. Reply serialization sits inside error handling. A reply that fails to serialize must become an error reply, not a dead worker.
4. The reader thread and its join: a reader blocked on a dead pipe, a join with no timeout, a thread that outlives the worker.
5. Idle-worker death: a worker that dies between requests is found by `poll()` before the next send, not by a broken pipe in the middle of a request.
6. Stale replies: a reply to a timed-out request must not be taken as the answer to the next one. Check a request id.
7. Stop: a graceful stop with a timeout, then kill (the whole tree, DB-50). `subprocess.TimeoutExpired` from the stop or the read is handled, not leaked.
8. Temp roots: created per worker, removed on every exit path including a kill.

**Prove it:** local, torch-free, with a fake worker script (`tests/unit/execution/test_suite_workers.py` is the existing oracle): a worker that exits between requests; one that prints to stdout before its reply; one that replies late after a timeout; one whose reply cannot serialize; one that ignores the stop. Assert row status, no stale reply on the next request, no leftover process (`psutil.pid_exists`) and no leftover temp root. Mutant: remove the `poll()` check or the request id compare; a test must go red.

**Tier:** IMPORTANT for a stale or lost reply that can give one row another row's result, or for a leaked process or GPU context. SUGGESTION for a cleanup or message gap.

## Not checks

These hazards were examined and not kept. Do not re-raise them without new evidence.

- "Spawn every benchmark as its own subprocess" as a requirement: proposed in review and not adopted. The design is in-process by default, with children only for the tuned state (DB-52 reports the unisolated surface, not the design).
- Child exit-code mapping as a defect on its own: `oracle_error` leaving the exit code at 0 is documented intended policy (`oracle.py` module docstring, `docs/usage.md`). DB-49 fires on a change to the policy or on an undocumented asymmetry, not on the status quo.
- Refusal reporting (`no_engines` against `error`): `INPUTS` DB-13. A child failure is a different channel.
- The exit-code table itself and result-file compatibility: `CONTRACT` DB-21.
- Timing of the tuned child (mode, flush, stall state): `TIMING` DB-32.
- Host-memory estimates: `INPUTS` DB-23.
- No `multiprocessing` use exists, so pool, fork and spawn-start-method hazards do not apply.

## Method

For each changed spawn, signal or failure path, name before judging:

1. the process (the inventory row), its cap, and whether it goes through `run_capped`;
2. the channel that carries its failure: row `error`, `oracle_error`, `declined`, host fallback, the exit code, or nothing;
3. the OS legs on which its test runs (the Windows leg or Linux only) and, for the Linux-only tests, whether the PR's CI log shows them executed;
4. the GPU resources the parent holds while a child runs (a context, rotating buffers, a loaded plugin, device memory the child must also allocate), and whether the child's allocation can fail for that reason alone.

Re-check each cited line at the pinned head and place the diff on the inventory. Static findings need the cite plus a recipe. Fault injection uses a timeout of `1` (never `0`, which disables the cap) and these children: one that calls `os._exit(3)`; one that `kill -9`s itself; one that writes a valid result file and then exits 139; one that spawns a grandchild that sleeps. Read the exit code, `oracle_error`, the result file, and `psutil.pid_exists` of the grandchild. The repo's own tests are the oracles: `tests/unit/metrics/test_subprocess.py`, `tests/unit/cli/test_suite_cli.py`, `tests/unit/execution/test_oracle.py`. Torch-free unit tests run locally; mutants that need torch run on the run host; a real child kill, OOM or SIGTERM run needs an approval request (exact command, node class, expected duration) in the lane report's Approval requests section.

Report one line per check in `Checked, no finding`: `DB-49: no finding <evidence>` through `DB-59`, or `DB-n: N/A <reason>`.

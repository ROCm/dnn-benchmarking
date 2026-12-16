# Lane: design (`DESIGN`)

This lane judges the contract the change adds, who owns it, and the cheaper designs and extensions it rules out. It answers: is there a simpler way to get the same isolation, and does the chosen shape duplicate plumbing?

Runs code: no. Trigger: a non-doc change under `src/` that adds a module, a child process or worker, a new entry point, or a new kept-state or cache layout; or any change over ~500 changed lines under `src/`. When the trigger does not hold, the lane returns only `N/A: <reason>`.

Read first: `lanes/common.md`.

## Checks

### DB-60: Design alternatives and duplicated plumbing

**Applies when:** a non-doc change under `src/` adds a module, a child process or worker, a new entry point, or a new kept-state or cache layout; or the change is over ~500 changed lines under `src/`.

**Look for:**
- The contract the change adds (a protocol, a file layout, a result key) and who owns it.
- A second entry point that duplicates existing row plumbing, so every option must now be forwarded twice.
- Per-row process spawning where one persistent worker or an in-process split would isolate the same state at less cost (for example, one persistent worker instead of a fresh child per engine row).
- What the design forecloses: `--fast`, warm reuse, new knobs.

**Prove it:** name the alternative concretely. List the files it would touch and the cost each option pays: processes per suite, disk I/O, options forwarded. Ground every number in code at the pinned head.

**Tier:** IMPORTANT only when the chosen design breaks an existing feature or doubles a maintenance surface. Otherwise SUGGESTION or FUTURE WORK.

## Method

DB-60: read the new entry point beside the existing one, list the options each forwards, then price the alternative per suite.

## Not checks

- Style preferences.
- Naming.

# Lane: inputs (`INPUTS`)

This lane judges input generation, layouts, boundary values, storage widths, real-producer shapes, newly reachable graphs, refusal reporting and the host-memory estimate. The question it answers: does every graph the tool now accepts get correct inputs, and does every graph it refuses say so cleanly?

Runs code: proof.

Read first: `lanes/common.md`.

## Checks

### DB-7: boundary inputs

**Applies when:** shape, length, layout or mask logic changes.

**Look for:** a condition such as `batch > 1` that sends one batch or one sequence down another path;
lengths 0 and full; zero and negative strides (stride 0 on a size-1 axis is legal); an offset table
that ends in a gap; `Lq > Lkv` with bottom-right alignment, with a window and with sinks; rejected
attribute values (`left_bound = 0`); a Flash-attention backward with a head dimension not divisible by 8 (the forward probe picks the kernel, then `_prepare_fused_backward` pads or passes the graph's tensors to the native backward).

**Prove it:** the boundary graph, the wrong output or the crash.

For the head-dimension case, run the backward graph with the default backend and with `--pytorch-sdpa-backend flash` (strict, no fallback) at a head dimension divisible by 8 and one that is not (for example 64 and 63). On ROCm add `--pytorch-rocm-fa-library <name>` when the library is available; it is accepted only with the `default`, `flash` and `efficient` backends. Record per shape whether it runs, declines, or returns wrong dK or dV against `--validate pytorch`.

### DB-8: storage widths and mixed dtypes

**Applies when:** storage encode/decode, ragged views or byte-size code changes.

**Look for:** a hard-coded item size, tests only in float32, and tensors of different widths that
share one offset table (float32 `stats` beside a 2-byte Q). Host data is logical (bf16 and fp8 travel
as float32); device storage holds words (`uint16` for bf16, `uint8` for fp8).

**Prove it:** the same test in float16 and bfloat16; a mutant with `itemsize = 4` must fail it.

### DB-13: how a refused graph is reported

**Applies when:** a new refusal or a new input path.

**Look for:** a layout the tool cannot serve must surface as `status = no_engines` with a message
that names the tensor (`UnsupportedGraphError`), not as `Input data generation failed:` from a
crash in generation.

**Prove it:** run the graph and read `graph.status` and `graph.message` / `graph.error`.

**Look also for:** a planner that always offers a catch-all row (`aiter:auto`, a library's public
dispatch entry point) while gating the backend rows. The catch-all inherits the hard limits of its
last fallback: `aiter:auto` offered for head size 512 reaches AITER's last-resort CK path, which
`TORCH_CHECK`s `head_size <= 256`, so a legal graph becomes an error row (exit 1) instead of
`no_engines`. Read the library's dispatch to its last fallback before accepting an unconditional row.

**Look also for:** a refusal that must cross a worker transport. Follow `UnsupportedGraphError` from where it is raised, through the worker's reply and the parent's decoding, to every request site that can trigger it, not only the direct call. A site that reaches the worker by another request kind (prepare, reference, input generation) can turn the refusal into a generic worker error and an error row (exit 1) instead of `no_engines`. Use the DB-58 boundary inventory (`lanes/process.md`) to list the sites.

### DB-14: tensor-shape assumptions against the real producer

**Applies when:** code reads a specific `dims[i]` / `strides[i]` of an externally-produced tensor
(a page table, an offset table, any hipDNN-authored input) to mean something -- width, capacity,
count -- by position.

**Look for:** a fixed-index read (`table_dims[1]`) standing in for a shape rule that should be
computed from the tensor's actual rank and the one axis that is known (for example "everything but
the batch axis", `prod(dims[1:])`), especially when the same assumption is copied across several
call sites (`buffer_manager.py`, `varlen_inputs.py:_bound_paged`, `_plan_paged_sdpa`,
`pytorch_provider.py`'s host-memory estimate all read a page table's width the same way). Whether
every generated test graph in this repo happens to use the convention the code assumes is not
proof the assumption is right.

**Prove it:** read the real producer's validator (not the semantics prose) for the tensor's shape
contract, build or fetch a graph at that exact shape, and run it. For example, hipDNN's frontend
accepts only `[B, 1, W, 1]` page tables (`SdpaFwdNode::validatePagedKv`); a tool that reads the
width from `dims[1]`, which is 1 in that shape, crashes every hipDNN-produced paged graph with a
reshape `ValueError`, and no generated test graph in the repo exercises it.

Every hipDNN read in DB-14 follows `lanes/common.md` § Reading hipDNN (DB-16). The finding names the arch whose build commit it was read at.

### DB-15: a relaxed refusal or comparison rule reaches code that was never written for it

**Applies when:** a change widens what a refusal, a comparison rule or an input-generation path
accepts -- a case that used to be refused, skipped or unchecked now runs or is now fully compared.

**Look for:** every shape of graph that is newly reachable because of *this PR*, not only because
of the feature the PR is adding. A comparison-rule change (DB-5) can unlock a wrong *reference*
that an earlier refusal had hidden, on a shape the PR itself never generates. For example,
accepting padded (non-ragged) paged Q with `padding_mask` set, and comparing a padded output in
full instead of skipping it, together turn "this graph was always refused" into "this graph now
gets a wrong answer that passes" for hipDNN's own Decode/SpecDecode paged graphs (`B > 1`,
non-ragged Q): a shape distinct from the PR's own ragged-Q feature, and one its new tests never
build. A per-batch-addressing condition written as `if ragged:` is a tell: ask what else should
take the per-batch path and does not.

**Prove it:** the newly-unlocked shape as its own graph (built from the real producer's shapes
per DB-14, not just this repo's generators), run through the changed path, compared against an
independent per-sequence reference.

**Handoff:** when the comparison of a newly reachable graph changed, hand it to `VERDICT`: `INPUTS: <graph and path>`.

### DB-23: host-memory-estimate scaling, not just presence

**Applies when:** a change adds or edits a term in `validation/providers/pytorch_provider.py`'s
`_sdpa_scratch_bytes` / `estimate_reference_host_bytes` (or any other per-node host-memory
estimate).

**Look for:** not just whether a new feature's extra memory is counted at all (the common,
already-caught gap), but whether the added term's *multiplier* matches the real tensor's actual
axes. A per-block or per-node temporary that has no batch dimension (broadcasts across batch, like
an ALiBi bias shaped `[heads, block_rows, kv_len]`) must not be costed through
`rows = batch * heads`; a sibling term in the same function that gets this right (the forward ALiBi
term, which correctly uses `heads` alone) is the tell that the other one is wrong, not a false
reassurance.

**Prove it:** call the real estimate function twice, same graph shape except `batch`, and compare
the *delta* a new term adds against the real tensor's actual byte size at each batch. An exact
match at `batch=1` and a multiple of `batch` elsewhere is the bug (batch=1 cannot distinguish
`rows` from `heads`, so a test suite that only uses batch=1 will not catch it either — check the
new tests for this before trusting them).

**Caution:** an over-estimate (conservative) is not an OOM risk the way an under-estimate is: it
can only cause a graph that would actually fit to be declined. Grade accordingly: IMPORTANT (wrong,
and self-inconsistent with a sibling term in the same function), not BLOCKING, unless the direction
is permissive (under-counts), which carries an OOM risk and escalates to BLOCKING.

**Look also for:** memory held by data that moves between processes or from device to host. Examples: reference outputs copied to the parent's host, inputs regenerated in a worker. List each copy, and name the estimate that covers it. A copy that no estimate counts is the DB-23 gap in a new place. Use the DB-58 boundary inventory (`lanes/process.md`) to find the copies.

## Method

Report one `DB-n:` line per check: `DB-n: no finding <evidence>`, `DB-n: N/A <reason>`, or a finding block.
List every newly reachable graph shape for DB-15, even when it is clean.
Build real-producer shapes from hipDNN's own graphs, not this repo's generators.

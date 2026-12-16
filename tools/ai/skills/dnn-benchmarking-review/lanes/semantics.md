# Lane: semantics (`SEM`)

This lane judges semantic parity of the PyTorch reference and the analytical metrics with hipDNN, in both copies, plus node-key placement and semantics hipDNN has not settled. The question it answers: do the reference and the FLOP counts mean what hipDNN means?

Runs code: proof. Trigger: `src/dnn_benchmarking/execution/pytorch_ops/`, `src/dnn_benchmarking/metrics/analytical/`, `src/dnn_benchmarking/graph/` (including `graph/integrity.py`), `execution/{sdpa_graph,sdpa_dropout,sdpa_backward_inputs,rocke_sdpa,aiter_sdpa}.py`, `tools/{check_deserialize,check_graph_integrity,sdpa_fwd_to_bwd}.py`, `graphs/`. When the trigger does not hold, the lane returns only `N/A: <reason>`.

Read first: `lanes/common.md`.

Every hipDNN read follows `lanes/common.md` § Reading hipDNN (DB-16). The finding names the arch whose pin it was read at.

## Checks

### DB-2: semantic parity with hipDNN, in both copies

**Applies when:** the PyTorch reference (`execution/pytorch_ops/handlers/`) or the analytical metrics
(`metrics/analytical/`) read a node attribute: masks, bounds, alignment, scale, sinks, dropout,
padding, paging.

**Look for:** each attribute's meaning in the reference **and** in the FLOP count against the SEM
register and the CPU reference. The two are separate copies of the same rule (for SDPA:
`handlers/sdpa.py:_sdpa_derive_mask` and `metrics/analytical/sdpa.py:_nonmasked_pairs`), so a fix in
one and not the other is a finding. Also check what hipDNN rejects (for example `left_bound = 0`):
the reference should refuse it, not compute something.
A change that adds a third copy of the rule (a new handler or metric that re-derives the mask instead
of calling one of the two) is a finding too, even when the copy is right today.

**Prove it:** a hand-sized case (3 to 6 rows) with the expected mask written out from the SEM text,
compared with the reference output or the pair count.

**Caution:** hipDNN and cuDNN keep `left_bound` keys including the diagonal (SEM-001). A reference or
FLOP count that keeps `left_bound + 1` keys is off by one.

**Look also for:** a new consumer of the shared resolver `handlers/sdpa.py:_sdpa_derive_mask`
(a direct runtime's graph reader, a metric). It returns plain causal on `causal_mask` /
`causal_mask_bottom_right` before it reads `left_bound` or `diagonal_alignment`; hipDNN composes
them (`PlanUtils.hpp` `extractDiagonalBandParams`, at the pin and on develop; SEM-002). Each new
consumer extends the misreading, and the reference cannot catch it because it shares it. Ask the new
consumer to refuse a deprecated flag combined with a bound or an alignment. A PR body that claims the
opposite of hipDNN for a window graph is the same finding.

**Look also for (key parity):** `graph/integrity.py` computes keys that mirror MIOpen's: `miopen_conv_db_key` (`ProblemDescription::Serialize()`, per its comment after MIOpen's `MakeFwd/MakeBwd/MakeWrWCtxAndProblem` in `convolution_api.cpp`) and `miopen_batchnorm_db_key` (BatchNorm `MakeNetworkConfig()`). A changed field order, separator, dtype tag or layout string there changes which graphs the audit calls collisions. Prove it by reading the counterpart at `<pin-head>` per DB-16 and comparing a hand-sized graph's key with what the counterpart serializes; with no `rocm-libraries:` clone the check is `UNVERIFIED`.

### DB-6: where a node keeps its keys

**Applies when:** new code reads a node attribute or tensor UID.

**Look for:** a direct `node.get("attributes")`, `node["attributes"]` or `.get("parameters")`. hipDNN's
JSON writers disagree: SDPA forward nests keys under `attributes`, SDPA backward and convolution
under `parameters`, other nodes at the top level. Use the shared readers:
`graph/varlen.py:node_value`, `execution/pytorch_ops/_common.py:_node_param` / `_node_uid`,
`metrics/analytical/_common.py:node_param`.
Optional SDPA tensor UIDs and `max_seq_len_kv` are typical keys read from the wrong section.
A new private reader beside these (a helper that walks `attributes` or `parameters` itself) is a
finding even when it reads the right section today: it is the copy the next key move breaks.

**Prove it:** the same graph with the key moved to the other section changes the result.

### DB-9: semantics hipDNN has not settled

**Applies when:** the tool supports a key or behavior that is not in hipDNN yet, or whose meaning is
open.

**Look for:** generated inputs that are valid under only one reading. Example: `cu_seq_len` may be
read as batch starts (FlashAttention) or as lengths only; until hipDNN decides, a group whose only
length source is `cu_seq_len` has no gaps, so both readings are right. Rules copied from an open
upstream PR need a note to revisit when it lands.

**Prove it:** the upstream PR or register entry that leaves the question open, and an input that one
reading gets wrong.

## Method

Report one `DB-n:` line per check: `DB-n: no finding <evidence>`, `DB-n: N/A <reason>`, or a finding block.
Give each finding a hand-sized case, not a prose argument.
State the hipDNN contract side (both, develop only, pin only) and the arch of the pin.

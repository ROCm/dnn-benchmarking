# Graph store

The graph store holds the benchmark graphs of this project: one JSON object
for each graph, selected by the tags in the graph. The public store is:

```text
s3://therock-dvc/dnn-benchmarking-graphs/
https://therock-dvc.s3.amazonaws.com/dnn-benchmarking-graphs/<key>
```

Anyone can read current objects without credentials. Write access is restricted.
There is no manifest. To see the graphs, list the prefix and read the objects.
The bucket keeps prior object versions for rollback.
See [Correct metadata](#5-correct-metadata).

## Run graphs from the store

```bash
# All convolutions
dnn-benchmark -g s3://therock-dvc/dnn-benchmarking-graphs/ --tag operation=convolution

# The headline convolutions in bfloat16 or float16
dnn-benchmark -g s3://therock-dvc/dnn-benchmarking-graphs/ \
  --tag workload=headline --tag operation=convolution \
  --tag dtype=bfloat16 --tag dtype=float16
```

`--tag` terms of different keys must all match (AND). For one key, one
matching term is sufficient (OR). [usage.md](usage.md#graph-store) tells how
the tool keeps a local copy of the store.

## Rules

### 1. Object key

Each object has the key `<sha256>.json`, directly under the prefix:

1. Remove the top-level `name` and `metadata` from the graph.
2. Serialize the rest with
   `json.dumps(graph, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)`.
3. Compute the sha256 hex digest of the UTF-8 bytes.
4. Add `.json`.

`dnn_benchmarking.graph.store.geometry_key` implements the rule. Two graphs
with the same geometry thus have the same key, also when their names or tags
are different. A change to a name or a tag does not change the key.

### 2. Tags

- `metadata.<key>` is a sorted array of unique, lowercase tokens. A token
  matches `[a-z0-9][a-z0-9._+-]{0,63}`.
- `metadata.notes` is an object with free-form provenance. It is not a tag:
  `--tag` does not read it. `notes.sets` names the old `Workloads/` sets of
  a migrated graph.
- `name` is a label. It is not unique in the store.
- Each graph has exactly one `operation`, from its nodes, and one `dtype`,
  from its `io_data_type`.

### 3. Vocabulary

| Key | Values |
|---|---|
| `workload` | `headline`, `microbench`, `corpus`, `model`, `integration` |
| `source` | `bench_cases`, `synthetic`, `hipblaslt`, `cudnn_frontend`, `aiter`, `aotriton`, `conv_sweep`, `cudnn_attention_inference`, `cudnn_attention_training`, `cudnn_bench_moe`, `cudnn_gemm`, `hipkittens`, `pytorch`, `rocke`, `hf_config`, `mad`, `brad_corpus`, `sdpa_fwd_to_bwd`, `integration_tests` |
| `tier` | `quick`, `standard`, `full`, `comprehensive`. Only on `source=integration_tests` graphs. |
| `operation` | `convolution`, `sdpa`, `matmul`, `moe`, `norm`, `batchnorm`, `pointwise`, `reduction`, `resample`, `quantize` |
| `direction` | `fwd`, `bwd`, `dgrad`, `wgrad` |
| `dtype` | `float32`, `float16`, `bfloat16`, `fp8_e4m3` |
| `layout` | `nchw`, `nhwc`, `ncdhw`, `ndhwc`, `bshd`, `bhsd` |
| `mode` | `training`, `inference` |
| `phase` | `prefill`, `chunked_prefill`, `decode` |
| `model_family`, `model`, `use_case`, `capability`, `variant`, `priority`, `purpose`, `suite` | Open lowercase tokens |

`dnn_benchmarking.graph.store` holds the same lists (`CLOSED_TAGS`,
`OPEN_TAGS`). Put other keys in `metadata.notes`.

### 4. Upload

Use [`tools/upload_graphs.py`](../tools/upload_graphs.py) from an environment
with `dnn-benchmarking` installed. Install the uploader's AWS SDK dependency,
then pass tagged graph JSON files or directories containing `*.json` files.

```bash
python -m pip install -r tools/requirements.txt

# Preview against the public store without AWS credentials.
python tools/upload_graphs.py /path/to/graphs

# Write using the standard AWS credential chain.
python tools/upload_graphs.py /path/to/graphs --apply
```

The script computes the object key from each graph, not its filename. It
validates the input and reports `create`, `merge`, or `skip` for each key.
Use `--profile graph-writer` to select a named AWS credential profile. A
preview without `--profile` uses anonymous reads. Use `--store
s3://BUCKET/PREFIX/` to select another store. The reader needs permission to
get objects and list the destination prefix so S3 can distinguish a missing
key from denied access.

The script creates new objects with `If-None-Match: *`. For existing objects,
it keeps the stored name and notes, adds only missing tags, and writes with
`If-Match` using the ETag from the read. If another writer changes an object,
the script stops. Earlier writes remain in place; run the preview again
before you retry. The script does not remove tags or delete objects.

`tools/sdpa_fwd_to_bwd.py` writes tagged graph files into a local folder. Run
`dnn-benchmark -g <folder>` to check those graphs before you upload them.

### 5. Correct metadata

Use [`tools/replace_graph_metadata.py`](../tools/replace_graph_metadata.py)
to correct tags, graph names, or fields in `metadata.notes`. Install
`tools/requirements.txt` as for the uploader.

Create a JSON object keyed by existing `<sha256>.json` geometry keys. Each
key needs at least one edit. Replace the example key with the target key.

```json
{
  "0000000000000000000000000000000000000000000000000000000000000000.json": {
    "tags": {"model": {"from": ["old_model", "synthetic"], "to": ["new_model", "synthetic"]}},
    "name": {"from": "old-name", "to": "new-name"},
    "remove_notes": [["observed_failures", 0, "run_id"]]
  }
}
```

- `tags` compares each `from` array with the complete stored tag array.
  Set `from` to `null` to add an absent tag, or `to` to `null` to remove a tag.
  Use sorted, unique values in the `to` array.
- `name` compares `from` with the stored top-level name and sets it to `to`.
- `remove_notes` takes paths relative to `metadata.notes`. Use strings for
  field names and zero-based indices for array entries. End each path with
  a field name. The script removes that field, not its parent record.

1. Run the preview. It reads each object anonymously and makes no writes.
   It validates the result, checks that the geometry key stays the same,
   and reports each edit and the totals. It does not print removed notes values.

   ```bash
   python tools/replace_graph_metadata.py /path/to/changes.json
   ```

2. Review the diff. To confirm the corrections, use `--apply` with a named
   AWS profile. The profile needs permission to read and write those objects.

   ```bash
   python tools/replace_graph_metadata.py /path/to/changes.json \
     --apply --profile graph-writer
   ```

Use `--store s3://BUCKET/PREFIX/` for a different store. The script
preserves an exact, unchanged legacy `workload: ["invalid"]` tag.
It rejects other validation errors and edits that introduce this value.

Apply reads the current objects again. It refuses missing objects,
tombstones, and edits that do not match the stored values. Each write uses
`If-Match` with the ETag from that read. A concurrent change causes the write
to fail. The script never creates keys or deletes objects.

The script stops at the first error. Earlier writes stay in place.
Before you retry, remove completed entries and preview the remaining entries.
To roll back, have a store administrator restore the prior S3 object version
as the current version under the same key.

The [December 2026 change file](../tools/changes/2026-12-privacy.json)
contains the metadata corrections for the 227 reviewed graphs.

### 6. Duplicate and MIOpen DB injectivity check

Use [`tools/check_graph_integrity.py`](../tools/check_graph_integrity.py) to
verify that a directory or store prefix contains no canonical graph duplicates
(same structure under different tensor/node names, UIDs, or unused single-node
`intermediate_data_type`) and no standalone MIOpen FindDb/BatchNorm key
collisions:

```bash
# Check the checked-in sample graphs
python tools/check_graph_integrity.py graphs

# Audit the public S3 graph store
python tools/check_graph_integrity.py s3://therock-dvc/dnn-benchmarking-graphs/
```

Standalone conv vs fused-graph overlaps (where the same conv key also appears
inside a multi-node fused graph) are reported as informational; pass
`--strict-fusion-overlap` to fail on them as well. `tools/upload_graphs.py`
also runs this check on every incoming batch before uploading.

### 7. Tombstoning duplicate objects

When write credentials do not allow `s3:DeleteObject`, a duplicate object can
be retired after merging its tags into the canonical kept object by overwriting
the duplicate key with `{"tombstone": true}`. `store.sync()` records the
tombstone's ETag in `.etags` without caching a graph file or emitting a
mismatch warning, `dnn-benchmark` skips tombstone files, and
`tools/upload_graphs.py` refuses to overwrite a tombstoned key.

## Old `Workloads/` sets

The `Workloads/` DVC tarballs became store objects in a one-time migration,
done outside this repository. Duplicate geometries became one object with
the union of their tags. Each old set is the result of one tag query:

| Old set (`Workloads/...`) | Tag query |
|---|---|
| `headline/attn` | `workload=headline operation=sdpa` |
| `headline/bnorm` | `workload=headline operation=batchnorm` |
| `headline/conv` | `workload=headline operation=convolution` |
| `headline/hipblaslt` | `workload=headline source=hipblaslt` |
| `headline/moe` | `workload=headline source=bench_cases operation=moe\|matmul` |
| `headline/norm` | `workload=headline operation=norm` |
| `microbench/<source>` | `workload=microbench source=<source>` |
| `microbench/rocke` | `workload=microbench source=rocke operation=convolution` |
| `models/<set>` | `workload=model source=<source> model=<model>` (table below) |
| `corpus/Convolution` | `workload=corpus operation=convolution` |
| `corpus/SDPA` | `workload=corpus operation=sdpa direction=fwd` |
| `corpus/SDPABackward` | `workload=corpus operation=sdpa direction=bwd` |

`a|b` is two terms of one key: `--tag operation=moe --tag operation=matmul`.

| Old set (`Workloads/models/...`) | `source` | `model` |
|---|---|---|
| `auto_regressive_dit` | `cudnn_attention_training` | `auto_regressive_dit` |
| `dsv3` | `cudnn_attention_training` | `deepseek_v3` |
| `gpt_oss` | `cudnn_attention_training` | `gpt_oss` |
| `kimiK26` | `cudnn_attention_training` | `kimi_k2_6` |
| `llama3.1` | `cudnn_attention_training` | `llama3_1` |
| `ltx2` | `cudnn_attention_training` | `ltx2` |
| `qwen35` | `cudnn_attention_training` | `qwen3_5` |
| `wan22_a14b` | `cudnn_attention_training` | `wan2_2_a14b` |
| `glm_5_2_moe` | `hf_config` | `glm5_2` |
| `qwen3_235b_a22b_moe` | `hf_config` | `qwen3_235b_a22b` |
| `qwen3_30b_a3b_moe` | `hf_config` | `qwen3_30b_a3b` |
| `qwen3_32b` | `hf_config` | `qwen3_32b` |
| `qwen3_8b` | `hf_config` | `qwen3_8b` |
| `mad_llama3_1_8b_train` | `mad` | `llama3_1_8b` |

# Trie frontier compaction

For a three-level trie, let `W` be the reserved beam width and `R` the loaded
trie's `level_cardinalities[0]`. The compact D2 frontier has `A = min(W, R)`
parents. Codebook size `C` bounds per-row candidates. It does not determine
how many roots are present.

| Synthetic workload | W | C | R | Compact D2 rows | D3 rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| QRP | 1,800 | 256 | 256 | 256 | 1,800 |
| Sparse catalog | 2,000 | 8,192 | 800 | 800 | 2,000 |
| Sparse catalog | 2,000 | 8,192 | 1,500 | 1,500 | 2,000 |
| OneRec + RecIF | 2,000 | 8,192 | 6,847 | 2,000 | 2,000 |

The final workload exercises the full-width path. The two sparse cases both
compact even though `W < C`. These fixtures match the listed dimensions and use
synthetic edges and logits. They require no model weights or private catalogs.

## Request and selector contract

Set `SGLANG_ENABLE_BEAM_TRIE_FRONTIER_COMPACTION=1` to enable compaction.
By default, the first decode (D2) uses all `W` rows. In both cases, admission
reserves `W` rows and the first selection (D1, prefill) stores all `W` ordered
results. With compaction enabled, only the first `A` results provide inputs
for D2. No score threshold is used.

For each launch, `BeamTailEntry.active_width` snapshots the parent count
including the leader. The remaining inputs occupy tail slice `[start:end]`.
`BeamTailEntry.beam_width` gives the number of ordered outputs. A segmented
selector splits parent scores, prefixes and old KV by the input widths,
and winners and new KV by the output widths. Each parent index is local to
its request and less than `A`. After writing all destinations, call
`group.stage_kv_remap(tick, old_mapping, new_mapping)` to restore full width
and queue orphan reclamation. The launch's tail entry still describes its
original inputs. `group.first_decode_width` retains the first allocation for
KV accounting.

With beam decode graphs and shared-context attention enabled, either
`variable_width` or `variable_width_stream_k` consumes the sum of active
widths, including single-root requests. For example, a compact 800-row D2
and a full 1,200-row request use 2,000 rows together. Graph padding adds
no parents. A finished request has no tail entry.

## Fixed-logit equivalence and D2 timing

Run from a checkout with SGLang installed. By default the script runs all
four workloads on one CPU thread. Repeat `--case` to select a subset.

```sh
python benchmark/beam_search/bench_compact_frontier.py --device cpu
python benchmark/beam_search/bench_compact_frontier.py --device cuda \
  --case sparse-800 --case sparse-1500 --warmup 10 --iterations 50
```

The benchmark loads a temporary CSR trie through the production loader. The
small codebook has 248 second-level children per root and 16 third-level
children per prefix. The large codebook uses 64 and 4 respectively, with
sparse last-level lookup. D1 ranks the roots and retains the native `-inf`
padding. D2 scores the same live logits and normalizers twice, using either
`W` or `A` rows. Compact selection pads cumulative scores to the native
`W × min(W, C)` layout for tie handling and returns `W` ordered winners.
D3 uses all `W` rows.

Each JSON line reports the widths and two checks. Seeded random logits and
a separate all-tied cutoff must both reproduce the native ordered parent
indices, SID prefixes and FP32 score bits at D2 and D3 on the same device.
Any mismatch stops the run.

`native_d2_ms` and `compact_d2_ms` are median wall times for eager D2 masking,
local top-k, joint selection and prefix advancement on the random inputs.
The runs alternate order and synchronize CUDA around each sample. They
exclude fixture setup, D1, D3, model forward, graph replay, KV remapping and
request scheduling.

## End-to-end BF16 agreement

This benchmark makes no BF16 agreement or serving throughput claim. For a
separate serving comparison, run the same requests with
`SGLANG_ENABLE_BEAM_TRIE_FRONTIER_COMPACTION` set to `0` (native) and `1`
(compact). Keep the model, trie, device, graph settings and concurrency
constant. Report Top-1 agreement, full ordered SID agreement and score
differences by request separately from throughput. Different forward shapes
and batching can change floating-point reductions even when fixed-logit
selection is bitwise identical.

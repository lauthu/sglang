# SID beam selection

Depth counts generated semantic ID (SID) codes. D0 chooses A at prefill, D1 chooses B
given A, and D2 chooses C given AB. **K1** projects the LM head. **K2** selects
ordered winners per request and remaps KV for continuing decode.

A group is one request. `W` is its beam width, `C` the codebook size, `V` the vocabulary
size, `H` the hidden dimension, `R` the batch's physical rows and `T = ceil(V / 128)`
the number of vocabulary tiles per row.

## Predict the route

The [model contract](../../python/sglang/srt/beam_search/trie_config.py) requires
`beam_trie_output_head: true` and a three-level `trie_output_head.safetensors` catalog.
[Admission](../../python/sglang/srt/beam_search/coordinator.py) checks the three-token
budget, available rows, KV capacity and expandable frontier. Stop IDs inside SID
codebooks are invalid.

[Environment settings](../../python/sglang/srt/environ.py) use the `SGLANG_` prefix.
`ENABLE_BEAM_MEGA_SELECTION`, `ENABLE_BEAM_D1_PRUNING`,
`ENABLE_BEAM_DECODE_GRAPH`, `ENABLE_BEAM_TRIE_SELECTION_GRAPH` and
`ENABLE_BEAM_SHARED_CONTEXT_ATTENTION` default to false. `USE_BEAM_FAST_VOCAB_SELECTION` defaults to true.
`BEAM_DECODE_GRAPH_FIXED_WIDTH` is unset by default.

```mermaid
flowchart TD
  A[Batch forward] --> B{Eligible compact trie decode?}
  B -->|No, including prefill| C[Full logits]
  B -->|Yes| D{Fused K1 ready?}
  D -->|No| E[Active SID logits and chunked normalizer]
  D -->|Yes| F[Full K1 or conditional D1 projection]
  C --> G{Mega eligible?}
  F --> G
  G -->|Yes| H[Group by kernel, final step and KV length]
  H --> I{Segment accepted before launch?}
  I -->|Yes| J[Mega K2]
  I -->|No, multiple requests| K[Retry smaller segments]
  K --> I
  I -->|Declined singleton| L[Restore full K1 if needed and merge remaining statistics]
  G -->|No| L
  E --> M[Ordinary selection per request]
  L --> M
  J --> N[Relay tokens, commit history and reclaim orphan KV]
  M --> N
```

[Projection](../../python/sglang/srt/beam_search/trie_output_head.py) applies to the batch.
[Selection](../../python/sglang/srt/beam_search/mega_selection.py) preserves physical row indices
across segments. If K2 declines a pruned D1 request, the coordinator reruns full K1 once.
A [D2-only decline](../../test/registered/unit/beam_search/test_mega_selection.py) reuses complete
statistics. Never retry a launched selector that may have written KV.

## Path matrix

Mega requires cooperative CUDA launch, prepared kernels and
[SM90, SM100 or SM120](../../python/sglang/kernels/ops/sampling/beam/common.py).
Serving uses ordinary selection for `W <= 32` to preserve small-k tie ordering.
Incompatible layouts or insufficient workspace can trigger fallback before launch.

| Path | Mega eligibility and work | Mega off or declined |
|---|---|---|
| Trie D0 | [Root selection](../../python/sglang/kernels/ops/sampling/beam/mega/trie.py) from contiguous FP32 full logits. `33 <= W <= 2048`, `33 <= C <= 16384`, `2048 <= V <= 2^21`. | [Constrained row Top-K](../../python/sglang/srt/beam_search/trie_constraint.py) and ordinary selection. Spawn members after choosing A. |
| Dense trie D1, full projection | [Fused K1](../../python/sglang/kernels/ops/gemm/beam/trie_head_projection.py), persistent K2 and one remapped KV slot per parent. `33 <= W <= 2048`, `33 <= C <= 8192`. | Compact SID logits with merged normalizers or full logits. Select and remap KV per request. |
| Dense trie D1, single request | Optional [single-request D1 pruning](../../python/sglang/kernels/ops/sampling/beam/d1_pruning/graph.py) on SM90/100/120 for one unpadded group with `257 <= W <= 2048`. | Full K1 on a graph miss or unsafe input. |
| Dense trie D1, batched | Optional [batched D1 pruning](../../python/sglang/kernels/ops/sampling/beam/d1_pruning/batch.py) on SM90/100. Same D1 limits per request. Equal or mixed widths can share a batch with final D2. | Full K1 for an unprepared layout. |
| Final trie D2 | Same decode limits as full D1. [Dense children or CSR index](../../python/sglang/kernels/ops/sampling/beam/trie_metadata.py), full K1 and final K2 without KV remap. | Ordinary dense or CSR constrained selection and final Top-W. |
| No trie, prefill | Fast vocabulary selection enabled, [contiguous FP32 logits](../../python/sglang/kernels/ops/sampling/beam/mega/vocab.py), `8192 < V < 2^30`, `33 <= W <= 2048`, `2W <= V`, `W * V < 2^31`. Nonfinal stops require `W <= 1024`. | Full logits, row normalization, Top-K and [joint selection](../../python/sglang/srt/beam_search/joint_select.py). |
| No trie, decode | Same fast vocabulary setting and index bounds, `33 <= W <= 256`, up to 256 remapped KV slots. [Native K2](../../python/sglang/kernels/ops/sampling/beam/mega/vocab_kernel.py) accepts FP32 or supported shared-context BF16 logits, including padded row strides. | Ordinary selection on the model's output dtype. |

On [nonfinal vocabulary steps with stops](../../test/registered/kernels/ops/sampling/test_mega_beam_vocab.py),
K2 selects up to `2W` candidates and separates finished beams from survivors.
Otherwise it selects `W`. Final steps skip KV writes.

## Follow one SID request

```mermaid
flowchart TD
  A["D0 full logits [1,V]"] --> B["Root Top-W → A, prior scores and shared prompt KV"]
  B --> C["D1 hidden [W,H]"]
  C -->|Full| D["K1 active logits [W,C] and packed tile statistics [W,T]"]
  C -->|Pruning eligible| E[Project D1 SID tiles for every parent]
  E --> F[Rank upper bounds and complete retained parents]
  F --> G{Count scores above the cutoff}
  G -->|At least W| J[Mask omitted rows]
  G -->|Fewer than W| I[Complete only omitted rows and restore tile order]
  G -->|Invalid input| D
  D --> K[Score legal children and snapshot old KV]
  I --> K
  J --> K
  K --> L[Find global cutoff and rank winners within the request]
  L --> M["AB prefixes [W,2] and KV by winning parent"]
  M --> N[Full K1 and dense or CSR selection at D2]
  N --> O[Final ordered ABC beams, no KV remap]
```

**Projection.** The compact head requires CUDA, TP=1, no quantization or LoRA,
no RL on-policy target and no two-batch overlap. Fused K1 also checks the standard
logits processor, contiguous BF16 hidden states and weights, 16-byte alignment,
`H % 8 == 0`, no FP32 head or softcap, and `R * max(C,T) < 2^31`.

**D1 pruning.** Enable Mega selection and beam decode graphs. Require CUDA 12.8+,
PyTorch conditional graphs, unit scale,
`T <= 1536`, at least one tile outside the D1 band and finite weights with
`abs(weight) <= max(1, floor(2^20 / H))`. Hidden magnitudes above 128, NaNs in hidden
states or priors, and positive priors trigger full projection for that request.

1. [Bound each parent](../../python/sglang/kernels/ops/sampling/beam/d1_pruning/rank.py)
   using its prior, best legal logit and the denominator over **all** D1 codes.
   The partial denominator gives an upper bound. Add a `1/128` rounding margin
   before adding the prior. Uncertain active bounds become `+inf`.
2. Retain the `K` highest bounds, breaking ties by earlier parent. Round `W/2` to
   the nearest 256 rows on SM90/100 or 128 on SM120, ties to even.
   [Lane corrections](../../python/sglang/kernels/ops/gemm/beam/d1_projection.py)
   preserve the FP32 merge order when rows move on SM90/120. SM100 reduces
   each row in a single lane along N and needs no correction.
3. [Verify](../../python/sglang/kernels/ops/sampling/beam/d1_pruning/restore.py)
   that at least `W` finite legal child scores **strictly exceed** both the best
   omitted bound and `-1e9`. If the score at rank `W` ties the cutoff, complete the
   omitted rows. K2 receives the same tile layout on every route.

**Ranking and KV.** Trie decode scores all legal children. [Radix selection](../../python/sglang/kernels/ops/sampling/beam/radix.py)
orders by cumulative score descending, parent ascending, raw logit descending within
a parent, then code ascending. For ordinary finite inputs, normalization is monotone
within a parent. A child outside the parent's raw Top-W always has `W` siblings
ahead, even on a rounded tie. K2 can skip the local Top-W pass. Several winners
can share a parent, so K2 snapshots KV mappings before writing destinations.

HA (`W=2000, C=8192`) can have 2,000 live parents. QRP (`W=1800, C=256`) has at
most 256 after D0. The other rows start at `-inf`. K2 still returns 1,800 beams.

**Numerics.** Standalone K1, K2 and D1 verification share the [FP32 tile merge](../../python/sglang/kernels/ops/sampling/beam/online_lse.py).
Trie D0 and [native vocabulary selection](../../python/sglang/kernels/ops/sampling/beam/mega/native_row_norm.py)
use full-vocabulary FP32 reductions without startup calibration. Reduction order
can vary with batch size in D0 and differ from the reference in both paths.
Low score bits and close ties can change. Exact NaN ordering is unspecified.
See the [precision tests](../../test/registered/kernels/ops/sampling/test_mega_beam_reduction.py)
and [trie replay, pruning and KV tests](../../test/registered/kernels/ops/sampling/test_mega_beam_trie.py).

## Schedule K2

D0 and vocabulary selection use a fixed CTA team per request. Trie D1 and D2 share
one [persistent kernel](../../python/sglang/kernels/ops/sampling/beam/mega/persistent.py).
The [launcher](../../python/sglang/kernels/ops/sampling/beam/mega/trie.py) passes up to
eight equal-width decode records inline. Mixed or larger batches use a device table.
Each resident team gets one CTA, with remaining CTAs divided in proportion to `W`.
When requests outnumber resident CTAs, each CTA takes another request as it finishes.

Trie decode reserves 12 bytes per candidate across `sum(widths) * min(C, max_degree + 2)`
slots, plus per-request state and winners. Teams using the table reuse histogram
storage for winner keys. The graph pool owns pinned descriptors through replay.

## How the graphs interact

1. [Model decode graphs](../../python/sglang/srt/beam_search/beam_decode_cuda_graph_runner.py)
   replay compatible forwards. Fixed-width shared attention requires matching widths
   and exact captured rows. Variable-width attention and compact-head-only capture
   allow padding.
2. The beam decode runner prepares [D1 projection graphs](../../python/sglang/kernels/ops/sampling/beam/d1_pruning/plans.py)
   for exact layouts. They run after the forward with live priors and **unpadded** rows.
   Eager forwards, padded batches, D2-only batches and missing plans use full K1.
   Without beam decode graphs, the scheduler logs a warning and skips pruning.
3. [Per-request trie graphs](../../python/sglang/srt/beam_search/selection_cuda_graph.py)
   can replay ordinary decode selection when Mega declines, given device history,
   compact logits, normalizers and empty stop IDs. A miss can run eagerly.
   See the [model graph tests](../../test/registered/unit/beam_search/test_beam_decode_cuda_graph_runner.py)
   and [pruning lifecycle tests](../../test/registered/unit/beam_search/test_trie_pruning.py).

## Prepare D1 pruning

With Mega selection and beam decode graphs enabled, one D1 switch covers
single requests on SM90/100/120 and batches on SM90/100.

```sh
export SGLANG_ENABLE_BEAM_DECODE_GRAPH=1
export SGLANG_ENABLE_BEAM_MEGA_SELECTION=1
export SGLANG_ENABLE_BEAM_D1_PRUNING=1
```

**Layout keys.** The model graph uses the total physical row count. Projection
plans use `(widths, depths)` in request order. For example, one D1 request with
`((1024,), (1,))` and two with `((512, 512), (1, 1))` share a model graph but
need separate plans. On SM120, buckets above 2,048 rows or incompatible with
the configured single width keep full K1 inside the model graph.

**Automatic layouts.** For variable widths, leave `SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH`
unset and include each width and desired total in `--cuda-graph-bs-decode`.
For example, `512 1024 1536` makes both orders of the 512 and 1,024 pair
candidates. With shared-context attention, use a variable-width kernel such
as `variable_width_stream_k`. For a fixed width, include its multiples.

The [capture policy](../../python/sglang/kernels/ops/sampling/beam/d1_pruning/policy.py)
tries single requests first, widest first. On SM90/100 it then considers
equal-width D1 batches, ordered pairs of different widths and equal-width
batches with alternating D1 and final D2 requests. Only batches must meet
both savings thresholds `U >= 512` and `5 * U * (T - S) >= R * T`, where
`U = sum(W - K)` over D1 requests, `S` counts D1 tiles and `R` includes D2 rows.

**Memory and lifetime.** Once the trie and model graphs are ready, the runner
prepares up to 16 plans on the worker's forward stream. All plans share one
workspace sized for the largest admitted layout, capped at 1 GiB. Private
routing vectors and graph storage use additional memory. A preparation
failure discards the set. Weight updates invalidate all plans before the
first write. The worker uses full K1 until recapture. Releasing captured
outputs releases their plans.

**Replay.** Single requests keep the original row order. Batched graphs pack
D1 rows, rank each request independently, project retained rows together, run
full D2, repair affected D1 groups and restore physical row order. A layout,
stream, weight or frontier mismatch uses full K1. Live requests never capture
graphs. Launch errors propagate.

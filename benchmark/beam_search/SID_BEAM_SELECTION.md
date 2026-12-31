# SID beam selection

Depth counts generated semantic ID (SID) codes. D0 chooses A at prefill, D1 chooses B
given A, and D2 chooses C given AB. **K1** projects the LM head. **K2** selects
ordered winners per BeamGroup and remaps KV for continuing decode.

A **BeamGroup** shares one Top-K. Its width is `W`, the codebook size is `C`,
the vocabulary size is `V` and the hidden dimension is `H`. Each **BeamRow** is
one logical input to the step. A **VocabTile** covers up to 128 vocabulary
entries, with `T = ceil(V / 128)` tiles per row.

A segment contains `G` BeamGroups and `N` BeamRows. At D0, `N = G` root rows.
At D1/D2, `N = total_beam_width = sum(W_g)` parent rows. Both emit
`total_beam_width` outputs. Several segments can share a projection with
`R` physical rows, so `R` can exceed `N`.

## Predict the route

The [model contract](../../python/sglang/srt/beam_search/trie_config.py) requires
`beam_trie_output_head: true` and a three-level `trie_output_head.safetensors` catalog.
[Admission](../../python/sglang/srt/beam_search/coordinator.py) checks the three-token
budget, available rows, KV capacity and expandable frontier. Stop IDs inside SID
codebooks are invalid.

[Environment settings](../../python/sglang/srt/environ.py) use the `SGLANG_` prefix.
`ENABLE_BEAM_MEGA_SELECTION`, `ENABLE_BEAM_DECODE_GRAPH`,
`ENABLE_BEAM_TRIE_SELECTION_GRAPH` and `ENABLE_BEAM_SHARED_CONTEXT_ATTENTION` default
to false. Models without a trie keep their existing selection path.
`BEAM_DECODE_GRAPH_FIXED_WIDTH` is unset.

```mermaid
flowchart TD
  A[Batch forward] --> B{Eligible compact trie decode?}
  B -->|No, including prefill| C[Full logits]
  B -->|Yes| D{Fused K1 ready?}
  D -->|No| E[Active SID logits and chunked normalizer]
  D -->|Yes| F[Full K1]
  C --> G{Mega eligible?}
  F --> G
  G -->|Yes| H[Group by kernel, final step and KV length]
  H --> I{Segment accepted before launch?}
  I -->|Yes| J[Mega K2]
  I -->|No, multiple groups| K[Retry smaller segments]
  K --> I
  I -->|Declined singleton| L[Merge tile statistics if present]
  G -->|No| L
  E --> M[Ordinary selection per request]
  L --> M
  J --> N[Relay tokens, commit history and reclaim orphan KV]
  M --> N
```

[Projection](../../python/sglang/srt/beam_search/trie_output_head.py) applies to the batch.
[Selection](../../python/sglang/srt/beam_search/mega_selection.py) preserves physical row indices
across segments. For [declined requests](../../test/registered/unit/beam_search/test_mega_selection.py),
the coordinator merges any pending tile statistics once after the last Mega launch.
Never retry a launched selector that may have written KV.

## Path matrix

Mega requires cooperative CUDA launch, prepared kernels and
[SM90, SM100 or SM120](../../python/sglang/kernels/ops/sampling/beam/common.py).
Serving uses ordinary selection for `W <= 32` to preserve small-k tie ordering.
Incompatible layouts or insufficient workspace can trigger fallback before launch.

| Path | Mega eligibility and work | Mega off or declined |
|---|---|---|
| Trie D0 | [Root selection](../../python/sglang/kernels/ops/sampling/beam/mega/trie.py) from contiguous FP32 full logits. `33 <= W <= 2048`, `33 <= C <= 16384`, `2048 <= V <= 2^21`. | [Constrained row Top-K](../../python/sglang/srt/beam_search/trie_constraint.py) and ordinary selection. Spawn members after choosing A. |
| Dense trie D1, full projection | [Fused K1](../../python/sglang/kernels/ops/gemm/beam/trie_head_projection.py), cooperative K2 and one remapped KV slot per parent. `33 <= W <= 2048`, `33 <= C <= 8192`. | Compact SID logits with merged normalizers or full logits. Select and remap KV per request. |
| Final trie D2 | Same decode limits as full D1. [Dense children or CSR index](../../python/sglang/kernels/ops/sampling/beam/trie_metadata.py), full K1 and final K2 without KV remap. | Ordinary dense or CSR constrained selection and final Top-W. |

## Follow one SID request

```mermaid
flowchart TD
  A["D0 full logits [1,V]"] --> B["Root Top-W → A, prior scores and shared prompt KV"]
  B --> C["D1 hidden [W,H]"]
  C --> D["K1 active logits [W,C] and packed tile statistics [W,T]"]
  D --> K[Score legal children and snapshot old KV]
  K --> L[Find global cutoff and rank winners within the BeamGroup]
  L --> M["AB prefixes [W,2] and KV by winning parent"]
  M --> N[Full K1 and dense or CSR selection at D2]
  N --> O[Final ordered ABC beams, no KV remap]
```

**Projection.** The compact head requires CUDA, TP=1, no quantization or LoRA,
no RL on-policy target and no two-batch overlap. Fused K1 also checks the standard
logits processor, contiguous BF16 hidden states and weights, 16-byte alignment,
`H % 8 == 0`, no FP32 head or softcap, and `R * max(C,T) < 2^31`.

**Mega ranking.** D0 ranks root logits in descending order, breaking ties by
ascending code. At D1 and D2, [K2](../../python/sglang/kernels/jit/csrc/sampling/beam/trie.cuh)
generates every legal child. Each of the first `ceil(W / C)` parents also gets
the smallest missing codes needed to reach at least `min(W, C)` candidates.
These padding candidates score `-inf`. No other missing codes participate.

[Radix selection and exact ranking](../../python/sglang/kernels/jit/csrc/sampling/beam/radix.cuh)
compare one 64-bit key per decode candidate. The fields below are listed in priority order.

1. FP32 cumulative score, descending. For finite inputs, K2 computes
   `parent_score + ((logit - row_peak) - log_shifted_sum)`.
2. BeamGroup-local parent ID, ascending.
3. Candidate child code, ascending.

Distinct logits can round to the same FP32 score bits. The smaller child code then wins
within the parent, even at rank W. Ordinary selection can differ because it
first selects each row's Top-W by logit. A change to a D1 prefix can also
change the final recommendations.

**Writeback and KV.** After ranking, padding and legal children with a logit
of `-inf` emit the parent's first legal code, or zero for an empty row. A
parent score of `-inf` alone preserves the candidate code. For example, with
`W=3`, `C=8`, all parents dead and finite logits for parent 0's only legal
codes 5 and 7, the first three candidates are 0, 5, 7. Their output codes are
5, 5, 7. D1 writes these output codes to prefixes and snapshots KV before
remapping by winning parent. D2 returns the final beams.

HA (`W=2000, C=8192`) can have 2,000 live parents. QRP (`W=1800, C=256`) has at
most 256 after D0. The other rows start at `-inf`. K2 still returns 1,800 beams.

**Numerics.** The standalone CUDA reduction and K2 share the [FP32 tile merge](../../python/sglang/kernels/jit/csrc/sampling/beam/lse.cuh).
If the standalone kernel is unavailable or has not been prepared for graph capture,
PyTorch merges the tile statistics with FP64 accumulation. Low score bits can differ.
Trie D0 uses a full-vocabulary FP32 reduction without startup calibration.
Reduction order can vary with batch size and differ from the reference.
Low score bits and close ties can change. Exact NaN ordering is unspecified.
See the [precision tests](../../test/registered/kernels/ops/sampling/test_mega_beam_reduction.py)
and [trie replay and KV tests](../../test/registered/kernels/ops/sampling/test_mega_beam_trie.py).

## How K2 reads BeamGroups

Each arithmetic specialization has one CUDA entry point for both
[group layouts](../../python/sglang/kernels/jit/csrc/sampling/beam/params.cuh).
Each group record describes the physical logit rows, output offset and any borrowed
device pointers. Its beam width is independent of the record count.

* **Inline.** The launcher copies up to eight records into the kernel arguments
  by value and passes a null `beam_group_table`. Inline Trie decode requires equal
  beam widths and enough resident CTAs for every group.
* **Device table.** The launcher uploads one contiguous array of records and
  passes its device address. More than eight groups require this layout.
  Trie decode also uses it for mixed widths or an unavailable inline launch.
  The table and the tensors it references must stay alive through execution.
  A captured launch reuses its recorded addresses on every replay.

## How K2 assigns CTAs

A **CTAGroup** cooperates on one BeamGroup for the entire launch. With `G`
BeamGroups and `X = gridDim.x`, D0 and inline decode use a rectangular
`(X, G)` grid. Each group has X CTAs, so G can exceed X.

Device-table decode uses a flat `(X, 1)` grid. The
[launcher](../../python/sglang/kernels/ops/sampling/beam/mega/trie.py) reserves
one CTA per BeamGroup and divides the remaining CTAs in proportion to beam
width. Only this path appends `G + 1` strictly increasing int64 offsets to the
table. They partition `[0, X)` into fixed CTAGroups. When `G > X`, the selector
returns `None` before launching K2 or writing KV. SRT can split the declined
segment using its existing retry logic.

Trie decode reserves 8 bytes per candidate across `sum(widths) * min(C, max_degree + 2)`
slots. Each group has its own state and 2,048 eight-byte winner slots.
Device-table decode reuses the shared histogram storage for retained score keys.
The graph pool owns pinned descriptors through replay.

The [candidate generation paths](../../python/sglang/kernels/jit/csrc/sampling/beam/schedule.cuh)
name the threads generating **valid** children. CTAPerRow uses a CTA per BeamRow.
WarpPerRow uses one warp per BeamRow, up to eight rows per iteration. All warps
still participate in the first LSE reduction for every row. The CTAGroup shares
padding for parent 0 in WarpPerRow and selects the top k in both paths.
The radix cutoff may retain more than `W` candidates. Exact ranking determines
which of them win.

## Two independent graph decisions

1. [Model decode graphs](../../python/sglang/srt/beam_search/beam_decode_cuda_graph_runner.py)
   replay compatible forwards. Fixed-width shared attention requires matching widths
   and exact captured rows. Variable-width attention and compact-head-only capture
   allow padding.
2. [Per-request trie graphs](../../python/sglang/srt/beam_search/selection_cuda_graph.py)
   can replay ordinary decode selection when Mega declines, given device history,
   compact logits, normalizers and empty stop IDs. A miss can run eagerly.
   See the [model graph tests](../../test/registered/unit/beam_search/test_beam_decode_cuda_graph_runner.py).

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
`ENABLE_BEAM_MEGA_SELECTION`, `ENABLE_BEAM_DECODE_GRAPH`,
`ENABLE_BEAM_TRIE_SELECTION_GRAPH` and `ENABLE_BEAM_SHARED_CONTEXT_ATTENTION` default
to false. `USE_BEAM_FAST_VOCAB_SELECTION` defaults to true.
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
  I -->|No, multiple requests| K[Retry smaller segments]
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
| Dense trie D1, full projection | [Fused K1](../../python/sglang/kernels/ops/gemm/beam/trie_head_projection.py), persistent K2 and one remapped KV slot per parent. `33 <= W <= 2048`, `33 <= C <= 8192`. | Compact SID logits with merged normalizers or full logits. Select and remap KV per request. |
| Final trie D2 | Same decode limits as full D1. [Dense children or CSR index](../../python/sglang/kernels/ops/sampling/beam/trie_metadata.py), full K1 and final K2 without KV remap. | Ordinary dense or CSR constrained selection and final Top-W. |
| No trie, prefill | Fast vocabulary selection enabled, [contiguous FP32 logits](../../python/sglang/kernels/ops/sampling/beam/mega/vocab.py), `8192 < V < 2^30`, `33 <= W <= 2048`, `2W <= V`, `W * V < 2^31`. | Full logits, row normalization, Top-K and [joint selection](../../python/sglang/srt/beam_search/joint_select.py). |
| No trie, decode | Same fast vocabulary setting, width and index bounds as prefill. Up to 256 remapped KV slots per beam. [Native K2](../../python/sglang/kernels/jit/csrc/sampling/beam/vocab.cuh) accepts FP32 or supported shared-context BF16 logits, including padded row strides. | Ordinary selection on the model's output dtype. |

On [nonfinal vocabulary steps with stops](../../test/registered/kernels/ops/sampling/test_mega_beam_vocab.py),
K2 selects `2W` candidates and separates finished beams from survivors. Both prefill and decode require `W <= 1024` on these steps.
Otherwise it selects `W`. Final steps skip KV writes.

## Follow one SID request

```mermaid
flowchart TD
  A["D0 full logits [1,V]"] --> B["Root Top-W → A, prior scores and shared prompt KV"]
  B --> C["D1 hidden [W,H]"]
  C --> D["K1 active logits [W,C] and packed tile statistics [W,T]"]
  D --> K[Score legal children and snapshot old KV]
  K --> L[Find global cutoff and rank winners within the request]
  L --> M["AB prefixes [W,2] and KV by winning parent"]
  M --> N[Full K1 and dense or CSR selection at D2]
  N --> O[Final ordered ABC beams, no KV remap]
```

**Projection.** The compact head requires CUDA, TP=1, no quantization or LoRA,
no RL on-policy target and no two-batch overlap. Fused K1 also checks the standard
logits processor, contiguous BF16 hidden states and weights, 16-byte alignment,
`H % 8 == 0`, no FP32 head or softcap, and `R * max(C,T) < 2^31`.

**Ranking and KV.** Trie decode scores all legal children. [Radix selection](../../python/sglang/kernels/jit/csrc/sampling/beam/radix.cuh)
orders by cumulative score descending, parent ascending, raw logit descending within
a parent, then code ascending. For ordinary finite inputs, normalization is monotone
within a parent. A child outside the parent's raw Top-W always has `W` siblings
ahead, even on a rounded tie. K2 can skip the local Top-W pass. Several winners
can share a parent, so K2 snapshots KV mappings before writing destinations.

HA (`W=2000, C=8192`) can have 2,000 live parents. QRP (`W=1800, C=256`) has at
most 256 after D0. The other rows start at `-inf`. K2 still returns 1,800 beams.

**Numerics.** The standalone CUDA reduction and K2 share the [FP32 tile merge](../../python/sglang/kernels/jit/csrc/sampling/beam/lse.cuh).
If the standalone kernel is unavailable or has not been prepared for graph capture,
PyTorch merges the tile statistics with FP64 accumulation. Low score bits can differ.
Trie D0 and [native vocabulary selection](../../python/sglang/kernels/jit/csrc/sampling/beam/native_row_norm.cuh)
use full-vocabulary FP32 reductions without startup calibration. Reduction order
can vary with batch size in D0 and differ from the reference in both paths.
Low score bits and close ties can change. Exact NaN ordering is unspecified.
See the [precision tests](../../test/registered/kernels/ops/sampling/test_mega_beam_reduction.py)
and [trie replay and KV tests](../../test/registered/kernels/ops/sampling/test_mega_beam_trie.py).

## How K2 reads requests

Each arithmetic specialization has one CUDA entry point for both
[request layouts](../../python/sglang/kernels/jit/csrc/sampling/beam/params.cuh).
A request describes the physical logit rows, output offset and any borrowed
device pointers. Its beam width is independent of the record count.

* **Inline.** The launcher copies up to eight records into the kernel arguments
  by value and passes a null `request_table`. Inline Trie decode requires equal
  beam widths and enough resident CTAs for every request.
* **Device table.** The launcher uploads one contiguous array of records and
  passes its device address. More than eight requests require this layout.
  Trie decode also uses it for mixed widths or an unavailable inline launch.
  The table and the tensors it references must stay alive through execution.
  A captured launch reuses its recorded addresses on every replay.

## How K2 assigns CTAs

D0 and full-vocabulary selection use a fixed CTA team per request.
Only Trie decode with a device table appends group boundaries to the records.
The [launcher](../../python/sglang/kernels/ops/sampling/beam/mega/trie.py) puts
`min(num_requests, gridDim.x) + 1` int64 offsets at the end of the table.
They start at zero and end at `gridDim.x`. Consecutive offsets delimit each
team's range of CTA indices. Every resident team gets one CTA, then the
remaining CTAs are divided in proportion to beam width. Above capacity,
each CTA claims another request from the queue as it finishes.

Trie decode reserves 12 bytes per candidate across `sum(widths) * min(C, max_degree + 2)`
slots, plus per-request state and winners. Teams using the table reuse histogram
storage for winner keys. The graph pool owns pinned descriptors through replay.

## Two independent graph decisions

1. [Model decode graphs](../../python/sglang/srt/beam_search/beam_decode_cuda_graph_runner.py)
   replay compatible forwards. Fixed-width shared attention requires matching widths
   and exact captured rows. Variable-width attention and compact-head-only capture
   allow padding.
2. [Per-request trie graphs](../../python/sglang/srt/beam_search/selection_cuda_graph.py)
   can replay ordinary decode selection when Mega declines, given device history,
   compact logits, normalizers and empty stop IDs. A miss can run eagerly.
   See the [model graph tests](../../test/registered/unit/beam_search/test_beam_decode_cuda_graph_runner.py).

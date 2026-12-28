# MiniOneRec Latest Experimental Report

This page summarizes the current local reproduction branch of MiniOneRec. The
reported recommendation numbers are from the Industrial & Scientific historical
validation split, not a new blind test or an online experiment.

## Executive Summary

The current system is:

```text
Qwen3-Embedding-4B
    -> three-level RQ-VAE Semantic IDs
    -> collision-free final-code matching
    -> Qwen2.5-0.5B multi-task SFT
    -> state-aware GRPO
    -> full-history + last-two dual-window Beam 50
    -> packed batch decoding
```

The system keeps one recommendation backbone at inference time. The
collaborative teacher and the frozen reference policy are training-only
components. No online graph, ranking head, second model, or candidate union is
used at inference.

The headline validation results are:

| Configuration | HR@10 | NDCG@10 | HR@50 |
|---|---:|---:|---:|
| Strong supervised parent, full history | 0.15203 | 0.11843 | 0.23154 |
| State-aware GRPO, full history | 0.15549 | 0.12170 | 0.23500 |
| State-aware GRPO, dual window | **0.15865** | **0.12360** | **0.23934** |

The last row is `+4.37%` NDCG@10 relative to the supervised parent. This is a
combined training and decoding gain. It is not all attributable to GRPO.

With the same dual-window decoder, same supervised anchor and same KL term,
removing only the policy-gradient term gives `0.12061` NDCG@10. Adding the
state-aware policy gradient back gives `0.12360`, a relative gain of `+2.49%`.
The user-clustered 95% interval for the absolute difference is
`[+0.001682, +0.004338]`.

## Dataset And Protocol

The validation split contains 4,532 requests from 2,011 users. The training
split contains 36,259 requests. Three training seeds are used: `42`, `2024`,
and `3407`.

All methods use:

- the same Industrial catalog and the same unique SID mapping;
- the same seed-specific supervised parent;
- legal Trie-constrained generation;
- temperature 1 and Beam 50;
- validation checkpoints at steps 0, 36, 142 and 284;
- product-level HR@10, NDCG@10 and HR@50;
- user-clustered paired bootstrap with 10,000 resamples.

The current evidence is exploratory. The historical Industrial split has been
used during development, and the test split was not opened for this round.
There is no claim of online, cross-domain, or fresh-time-period improvement.

## Contribution One: Collision-Free Semantic IDs

Each catalog item is encoded from title and description with Qwen3-Embedding-4B
and quantized into three 256-way residual codebooks. A product is represented
by three tokens such as:

```text
<a_89><b_157><c_250>
```

The raw quantizer can assign the same complete code to multiple products. A
collision makes product-level evaluation ambiguous: the model may generate the
right SID string without identifying a unique product.

The current exporter keeps the first two codes fixed. For every colliding
`(a,b)` prefix bucket, it computes the residual distance from each item to each
third-level code and solves a minimum-cost one-to-one assignment. No fourth
token is added.

Industrial audit:

| Quantity | Value |
|---|---:|
| Catalog items | 3,686 |
| Unique SIDs after matching | **3,686** |
| Maximum prefix bucket | 24 / 256 |
| Collision items after matching | **0** |
| Reconstruction MSE of the final mapping | 0.137659 |

The reconstruction number is an index-quality measurement. It is not reported
as an independent recommendation gain.

Implementation entry points in this repository are
[`reproduction/unique_index.py`](../reproduction/unique_index.py) and
[`reproduction/collaborative_quantization.py`](../reproduction/collaborative_quantization.py).

## Contribution Two: State-Aware GRPO

### Failure Mode

For one prompt, the policy samples 16 legal SID paths. The original binary
reward assigns 1 to an exact item hit and 0 to every miss. If all 16 samples
miss, the reward group is constant and group-relative normalization has no
useful policy direction.

The fix is deliberately narrow: preserve binary exact-match feedback whenever
the group contains a hit. Only an all-miss group receives an additional relative
signal.

### State Teacher

The teacher is built from other users' training records using five-fold user
isolation. A history state includes both an item and its consecutive-repeat
count: `1`, `2`, or `3+`. Recent history positions receive larger weights, and a
training-only popularity prior smooths sparse transitions.

The teacher returns a top-64 distribution for prefix support and a top-8
distribution for the suffix supervision. It never inserts the true answer into
the policy rollout. The rollout remains an on-policy sample from the current
model.

### Policy Objective

The practical objective is:

```text
total loss = policy loss
           + 0.3 * supervised anchor
           + 0.03 * KL(current policy || frozen parent)
```

Only the last six Qwen2.5-0.5B layers are updated during UN11. Each seed
traverses all 36,259 training requests once with batch 128, for 284 updates.

The first-batch diagnostic shows the fraction of groups with a non-zero policy
signal rising from about `44.09%` for binary reward to about `91.22%` with the
state-aware feedback. This is an effective-group rate, not a hit rate.

## Dual-Window Decoding

The full view preserves long-term history. The `last2` view provides the most
recent two catalog items, including repeats. The same model reads both views;
the two cumulative path scores are combined before a shared legal Beam 50
pruning step. The candidate pools are not generated independently and merged.

Compared with D.full, D.last2 changes NDCG@10 from `0.12170` to `0.12360`, or
about `+1.57%`. The complete D.last2 result compared with A.full is `+4.37%`.

When every supervised method is allowed to choose its own best history view,
the strongest supervised control selects `last1`, and the D-versus-control
gap is only about `+0.98%` with a confidence interval crossing zero. Therefore
the project claims a positive fixed-control GRPO contribution, not universal
GRPO superiority.

## UN13 Packed Decoding

The original dual-window decoder repeatedly recomputes the same prompt history
while generating three SID levels. UN13 changes the computation path without
changing the model weights, Trie, Beam width, temperature, or scoring rule:

1. reuse history key/value states;
2. batch the shared instruction prefix;
3. project only active tokens;
4. skip final-level scoring when only one legal successor remains;
5. retain the original attention positions and branch masks.

On one RTX 5090, with batch 64 and 4,532 validation requests, each mode is
warmed up and measured three times per seed:

| Decoder | Reference | Packed | Change |
|---|---:|---:|---:|
| Full history | 9.53 s | **4.50 s** | -52.8% |
| Full + last two | 15.89 s | **7.67 s** | **-51.7%** |

The packed path produced exactly the same 50 item IDs in the same order for all
three seeds and all validation requests in the benchmark. The result is a
batch-validation throughput measurement, not a single-request p95 latency
claim. The packed path is validated for the current eval-mode Qwen2, CUDA BF16,
full-attention configuration; small CPU batches and unsupported models fall
back to the reference decoder.

The implementation is in
[`reproduction/un13_decode.py`](../reproduction/un13_decode.py), with the
benchmark harness in [`reproduction/un13.py`](../reproduction/un13.py).

## Ablation Reading

| Comparison | NDCG@10 relative difference | Interpretation |
|---|---:|---|
| D.last2 vs A.full | +4.37% | total training + decoding gain |
| D.last2 vs E.last2 | +2.49% | policy-gradient contribution under matched controls |
| D.last2 vs P.last2 | +1.98% | state reward over matched binary policy training |
| D.last2 vs W.last2 | +1.71% | state GRPO over a strong supervised control |
| D.best vs W.best | +0.98% | both methods choose their best view; interval crosses zero |

The clean project story is therefore:

> We fixed a product-identity problem in the SID index, diagnosed sparse
> all-miss groups in GRPO, added training-only state feedback for those groups,
> and then optimized the dual-window decoder without changing its results.

## Boundaries

- The `+4.37%` system gain is not a pure GRPO gain.
- The gain is concentrated on frequent transitions and popular products; it
  should not be described as a universal long-tail improvement.
- The experiments use a historical validation split that has been developed on.
- No test-set or online result is claimed here.
- The packed benchmark is batch inference, not a serving system with queues,
  concurrency, tokenizer latency, or p95 measurements.
- The model loads one selected seed for deployment; the three seeds are for
  reproduction and variance checking, not an ensemble.

## Suggested Resume Bullet

> Built a single-model generative recommender with Qwen3-Embedding-4B,
> collision-free three-token SIDs and Qwen2.5-0.5B; introduced a five-fold
> user-isolated repeat-state reward for all-miss GRPO groups, improving the
> effective policy-signal rate from 44% to 91% and achieving +4.37% validation
> NDCG@10 over a strong supervised parent with dual-window Beam 50; optimized
> packed batch decoding from 15.89s to 7.67s with exact Top-50 agreement.


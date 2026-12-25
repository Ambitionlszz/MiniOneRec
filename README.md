# MiniOneRec | Generative recommendation with unique semantic IDs

[Interactive project page](https://ambitionlszz.github.io/MiniOneRec/) · [中文项目主页](https://ambitionlszz.github.io/MiniOneRec/?lang=zh)

A single Qwen2.5-0.5B model recommends the next item by generating three tokens. Each valid sequence points to exactly one product. The model learns from item co-occurrence during training, so the main serving path needs **no graph lookup or reranker**.

On Amazon Industrial & Scientific, the full model reaches **0.10763 NDCG@10**, a **6.65%** lift over single-task supervised fine-tuning across three seeds. Among the legal-branch ablations, collaborative soft labels deliver the largest gain.

[Reproduce the experiments](docs/reproduction.md) · [Inspect the results](docs/results/) · [Run inference](reproduction/un_recommend.py)

## One recommendation, token by token

![For history 1, 2, 3, the top result follows a_209, b_106, c_176. The matching catalog narrows from 3,686 items to 35, 3 and finally one.](docs/figures/decoding.png)

The figure follows the winning path from a [CPU inference run](docs/results/trace.json). Each count is the number of catalog items that share the prefix so far. Beam search explores multiple paths in parallel, but every completed path resolves to a product.

## What changed

1. **One code per item.** Qwen3-Embedding-4B encodes product text. A three-level RQ-VAE quantizes the vectors. The [index builder](reproduction/unique_index.py) keeps the first two codes fixed and jointly assigns distinct final codes within each prefix. [The export audit](docs/results/index.json) shows **3,686 unique IDs for 3,686 products**, up from 3,675, with reconstruction MSE falling from 0.15521 to 0.13766.
2. **Collaborative training targets.** The [ItemCF teacher](reproduction/un02_teacher.py) splits users into five folds. For each training example it builds a target distribution from the other four folds, weighting recent interactions more heavily. Up to eight neighbors contribute 15% of the supervision; the observed item supplies the rest.
3. **Catalog-constrained generation.** [Training and decoding](reproduction/unique_data.py) share a prefix tree. The [post-training loop](reproduction/un02.py) samples 16 legal paths per request for GRPO and rewards an exact item match. At inference, one model searches the tree with beam width 50.

## What improves ranking?

Amazon Industrial & Scientific, 2016-10 to 2018-11. The historical test split contains **4,533 requests from 1,987 users**. Each row averages seeds 42, 2024 and 3407; checkpoints are selected on validation NDCG@10. All rows use the same index and graph-free decoder.

| Training recipe | HR@10 | NDCG@10 | HR@50 |
|:---|---:|---:|---:|
| Single-task SFT | 0.13611 | 0.10092 | 0.22119 |
| Multi-task SFT | 0.12869 | 0.09782 | 0.21671 |
| Multi-task SFT + continued supervision | 0.13339 | 0.10309 | 0.21303 |
| Legal-branch supervision | 0.13545 | 0.10396 | 0.21296 |
| Legal branches + GRPO | 0.13552 | 0.10420 | 0.21656 |
| Legal branches + soft labels | 0.14229 | 0.10728 | 0.22715 |
| **Legal branches + soft labels + GRPO** | **0.14273** | **0.10763** | **0.22766** |

![Paired NDCG@10 gains over five controls, with 95 percent intervals from user resampling.](docs/figures/ablation.png)

Adding soft labels to the GRPO run improves NDCG@10 in **all three seeds**. The mean gain is +0.00343, with a paired 95% interval of [+0.00218, +0.00474]. The soft-label model alone reaches 0.10728, making it a useful option when training cost matters.

[Per-seed scores](docs/results/industrial.csv) · [10,000 paired user resamples](docs/results/paired.csv) · [Scoring code](reproduction/un_scorecard.py)

### When a graph is available at inference

The [guided decoder](reproduction/un05_product.py) adds a directed transition prior **before** beam pruning. With the single-task checkpoint and a validation-selected prior weight of 1.2, it reaches **0.15045 HR@10** and **0.11358 NDCG@10**. This path trades an extra graph lookup for higher ranking quality. Compare [guided runs](docs/results/guided.csv) or explore [reward transfer from the soft-label model](docs/results/transfer.csv).

## Run it

Inspect the example with just Python, then follow the [setup and training guide](docs/reproduction.md) for dependencies, data, index construction and checkpoints.

```bash
git clone https://github.com/Ambitionlszz/MiniOneRec.git
cd MiniOneRec
python -m json.tool docs/results/trace.json
```

With the trained UN02 checkpoint, reproduce the prediction above:

```bash
python -m reproduction.un_recommend 1 2 3 --method teacher_pg --graph none --seed 42 --k 3
```

The [figure script](docs/figures/render.py) rebuilds both images from the included results with Matplotlib.

## Credits

This project extends [MiniOneRec by Kong et al.](https://github.com/AkaliKong/MiniOneRec/tree/5f4f733cfda387f7f6f8f158db0d300eed9471c6) with the unique-ID export, collaborative training targets, decoding experiments and matched evaluations described above. [Original paper](https://arxiv.org/abs/2510.24431) · [Apache 2.0 license](LICENSE)

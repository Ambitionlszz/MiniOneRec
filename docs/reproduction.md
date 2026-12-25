# Reproducing MiniOneRec and the Industrial UN experiments

This source distribution adapts [MiniOneRec](https://github.com/AkaliKong/MiniOneRec)
by Xiaoyu Kong, Leheng Sheng, Junfei Tan, Yuxin Chen, Jiancan Wu, An Zhang,
Xiang Wang and Xiangnan He ([paper](https://arxiv.org/abs/2510.24431)).
See [LICENSE](../LICENSE). Upstream also credits [ReRe](https://github.com/sober-clever/ReRe)
and [LC-Rec](https://github.com/zhengbw0324/LC-Rec). Changes include local
preprocessing, matched SFT and policy experiments, unique SIDs, training-only
graph priors, and foreground launchers. No datasets, predictions or weights are bundled.

## Environment and verified CPU checks

Use Linux and run from the repository root. The checks used Python 3.10,
PyTorch 2.8 and Transformers 4.57.1. Install a PyTorch build appropriate to your
machine first. For a new CPU environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

The following tests passed with CUDA hidden and no downloaded weights or data.
They exercise synthetic inputs, small randomly initialized networks, SID assignment,
training losses, teacher construction, priors and decoding. They do not measure
recommendation quality or verify an end-to-end training run.

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 python -B -m unittest discover -s reproduction/tests
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 python -B -m unittest reproduction.test_collaborative_signals reproduction.test_semantic_initialization reproduction.test_sid_generation
```

## State-aware GRPO and dual-window checks (UN11 and UN12)

Run the CPU checks for the state teacher, policy objective and shared-beam decoder:

```bash
python -m unittest discover -s reproduction/tests -p 'test_un11*.py'
```

The [validation scores](results/valid.csv) cover eight recipes and three input views. Start with the UN02 soft-label parent for the matching seed. Each updated recipe trains the last six layers for one epoch over 36,259 requests, batch 128, evaluating at steps 0, 36, 142 and 284. The released extension modules expose the teacher, objectives and decoder; the foreground jobs below cover the earlier UN01 through UN07 series.

The full window takes up to ten events. The second window takes a suffix of one or two, preserving repeats. The decoder tracks each view's cumulative log probability separately; log-sum-exp ranks prefixes by the equal-weight mixture. The constant divisor is common to every prefix. See [decoder](../reproduction/un12.py) and [group objective](../reproduction/un11_policy.py).

## Inputs

Obtain the processed Industrial category from the
[upstream Amazon directory](https://github.com/AkaliKong/MiniOneRec/tree/main/data/Amazon)
using the upstream project's distribution terms. For example, from this root:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/AkaliKong/MiniOneRec.git ../MiniOneRec-upstream
git -C ../MiniOneRec-upstream sparse-checkout set data/Amazon
cp -R ../MiniOneRec-upstream/data/Amazon data/
python -c 'from reproduction.common import audit; print(audit("Industrial_and_Scientific")["splits"])'
```

Check for real files rather than Git LFS pointers. Under `data/Amazon`, expect
`index/Industrial_and_Scientific.{item,index}.json`, one CSV each in `train`,
`valid`, `test`, and a catalog TXT in `info`. The CSV and TXT stems are
`Industrial_and_Scientific_5_2016-10-2018-11`. UN uses 3,686 zero-based items
and 36,259 / 4,532 / 4,533 train / validation / test rows. Keep row order
and the original item IDs; UN reconstructs SIDs from those IDs.
For a separate raw-data study, obtain reviews and metadata from
[Amazon 2018](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/) or
[Amazon 2023](https://amazon-reviews-2023.github.io/) and see
`data/amazon18_data_process.py`, `data/amazon23_data_process.py` and
`convert_dataset.py`. Different filtering and split settings are not drop-in
replacements for the historical UN split.

## Industrial index

From here on, commands are recipes requiring external assets, not CPU smoke tests.
Use CUDA-enabled PyTorch and a BF16-capable GPU for embedding and training.
Obtain the following public model snapshots under their respective terms:

```bash
hf download Qwen/Qwen3-Embedding-4B --local-dir reproduction/assets/models/Qwen3-Embedding-4B
hf download Qwen/Qwen2.5-0.5B --local-dir reproduction/assets/models/Qwen2.5-0.5B
python -m reproduction.industrial_index embed --batch-size 8
python -m reproduction.industrial_index rqvae
python -m reproduction.unique_index
```

The first stage encodes title and description with masked mean pooling and
builds collaborative features from training rows only. The second runs the
10,000-step R0 three-level RQ-VAE, selecting by raw collision rate. Under
`reproduction/experiments/industrial/IB01_20261215` the CPU exporter needs:

- `inputs/embedding/Industrial_and_Scientific.npy` and `inputs/embedding/item_order.json`
- `R0/train/best.pt` (RQ-VAE state dict)
- `R0/data/index/Industrial_and_Scientific.index.json` (R0 export)

It preserves the first two raw codes and minimizes total residual distance
within colliding prefixes. `UN01/index/items.json` and `audit.json` are
write-once outputs. Add `--strict-reference` to require the historical 3,406
raw unique SIDs and 294 changed items. Retraining can change these counts.
Never mix an index with models trained on other codes.

## Training and decoding

Run each command to completion. These are foreground jobs on the first visible
device, without a scheduler. Use one output tree per experiment; keep matching
protocols, tokenizer, model files and hashes together. Budget disk for multiple
full checkpoints, optimizer states and cached decoder scores.

```bash
python -m reproduction.unique_queue
python -m reproduction.un02
python -m reproduction.un03_graph
python -m reproduction.un04_decode
python -m reproduction.un05_product
python -m reproduction.un06
python -m reproduction.un07
```

- UN01: single- and multi-task SFT, continued supervision, ranking, binary and
  collaborative reward controls. Seeds 42, 2024 and 3407; beam width 50.
- UN02: same-seed multi-task parents, legal-path losses, policy updates and
  out-of-fold soft targets from `un02_teacher.py`.
- UN03: training graph, directed transitions and rank fusion on UN01 outputs.
- UN04: cache legal-edge scores and compare decoder priors. UN05 replays
  those caches on CPU and freezes product weights selected on validation.
- UN06: compare late-layer policy and supervised transfer from UN02 teacher
  checkpoints. UN07 uses shorter training prompts and gates test evaluation
  on full-history validation. A failed gate intentionally produces no test score.

See `reproduction/experiments/industrial/UN*/` for protocols and outputs.
Treat historical test comparisons as exploratory, not a fresh blind test.

## CPU recommendation

These commands require trained artifacts, the exact base model and metadata.
The integers are example item IDs, oldest first. The CLI uses the last ten IDs
and returns ranked IDs, SIDs and titles. The first two examples need only
the corresponding UN01 or UN02 checkpoint plus UN01 index and tokenizer.
The last uses UN05's frozen policy and graph weight and the training split.

```bash
python -m reproduction.un_recommend 1 2 3 --method multi --graph none --seed 42 --k 10
python -m reproduction.un_recommend 1 2 3 --method teacher --graph none --seed 42 --k 10
python -m reproduction.un_recommend 1 2 3 --graph directed --seed 42 --k 10
```

## Separate upstream baseline

The upstream SFT and RL scripts consume the original SID columns, not UN
checkpoints. With the same processed data, install DeepSpeed for the ZeRO-2
launcher and adjust batch sizes and process count to fit the hardware.
Optional variants use `bitsandbytes` (GPR/time series), `polars` and
`faiss-cpu` with `POT` (alternative quantizers).

```bash
python -m pip install deepspeed
export WANDB_MODE=disabled
BASE_MODEL=reproduction/assets/models/Qwen2.5-0.5B bash sft.sh
MODEL_PATH=outputs/sft bash rl.sh
MODEL_PATH=outputs/rl bash evaluate.sh
```

The evaluation script writes local predictions before calling `calc.py`.
Do not publish these files or per-user data.

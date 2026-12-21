"""UN01 evaluation: lock validation choices first, then measure item-level outcomes."""
import ast
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_model

from reproduction.collaborative_signals import CollaborativeScorer, train_graph
from reproduction.common import DATA, ROOT, SUFFIX, now, read_json, rows, sha256, write_json
from reproduction.unique_data import CATEGORY, RUN, examples
from reproduction.unique_train import CONFIG, METHODS, SEEDS, build_model, evaluate, item_metrics

GUIDANCE = .6
PAIRS = (("multi", "single"), ("continue", "multi"), ("ranking", "multi"),
         ("ranking", "continue"), ("binary", "ranking"), ("cf", "ranking"),
         ("cf", "binary"), ("cf", "multi"), ("cf", "continue"))
METRICS = ("HR@10", "NDCG@10", "HR@50", "coverage@10")


class Guidance:
    """Aggregate the training-only item prior along the same trie as the generator."""
    def __init__(self, trie, probabilities):
        self.edges = trie.edges
        self.probs = probabilities
        self.maps = []
        for edges in self.edges:
            parent, code = (edges >= 0).nonzero(as_tuple=True)
            self.maps.append(parent[edges[parent, code].argsort()])

    def __call__(self, start, stop):
        mass = torch.as_tensor(self.probs[start:stop], device=self.edges[0].device)
        levels = [mass]
        for parent, edges in reversed(list(zip(self.maps, self.edges))):
            total = mass.new_zeros((len(mass), len(edges)))
            total.scatter_add_(1, parent.expand(len(mass), -1), mass)
            levels.append(total)
            mass = total
        levels = [v.log() for v in reversed(levels)]

        def bias(depth, parents, edges):
            children = edges[parents]
            row = torch.arange(len(parents), device=parents.device)[:, None]
            return GUIDANCE * (levels[depth+1][row[:, :, None], children.clamp_min(0)]
                               - levels[depth][row, parents][:, :, None])
        return bias


def freeze(jobs):
    protocol = read_json(RUN / "protocol.json")
    if protocol["jobs"] != jobs or len(jobs) != len(METHODS)*len(SEEDS):
        raise RuntimeError("Incomplete registered queue")
    for name, digest in protocol["inputs"].items():
        if sha256(ROOT / name) != digest:
            raise RuntimeError(f"Changed input: {name}")
    frozen = dict(protocol=sha256(RUN / "protocol.json"), evaluator=sha256(Path(__file__)),
                  weight=GUIDANCE, pairs=PAIRS, bootstrap_users=10000, models={},
                  note="Historical Industrial split, previously examined. Not a fresh holdout.")
    for job in jobs:
        folder = RUN / job["id"]
        result = read_json(folder / "completed.json")
        if (not result or result["job"] != job or
                result["best"]["sha256"] != sha256(folder / "model.safetensors")):
            raise RuntimeError(f"Unverified checkpoint: {folder}")
        frozen["models"][job["id"]] = result["best"]
    path = RUN / "frozen.json"
    frozen = json.loads(json.dumps(frozen))
    if not path.exists():
        write_json(path, frozen)
    if read_json(path) != frozen:
        raise RuntimeError("Frozen settings changed")
    return frozen


def paired(data, candidates):
    _, user = np.unique([e.user for e in data], return_inverse=True)
    counts = np.bincount(user)
    targets = np.array([e.item for e in data])
    outcomes = {}
    for name, pred in candidates.items():
        hits = pred == targets[:, None]
        value = np.stack((hits[:, :10].sum(1), (hits[:, :10]/np.log2(np.arange(2, 12))).sum(1),
                          hits.sum(1)), 1)
        outcomes[name] = value
    groups = {}
    for method in METHODS:
        for suffix in ("", "_guided"):
            groups[method+suffix] = np.stack([outcomes[f"{method}_{s}{suffix}"] for s in SEEDS])
    pairs = [(a+s, b+s) for a, b in PAIRS for s in ("", "_guided")]
    pairs += [(a+"_guided", a) for a in METHODS]
    delta = np.stack([groups[a]-groups[b] for a, b in pairs], axis=2)
    sums = np.zeros((len(counts), len(pairs), 3))
    np.add.at(sums, user, delta.mean(0))
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(100):
        sampled = rng.integers(0, len(counts), size=(100, len(counts)))
        multiplicity = np.zeros((100, len(counts)))
        np.add.at(multiplicity, (np.arange(100)[:, None], sampled), 1)
        draws.append(multiplicity @ sums.reshape(len(counts), -1) / (multiplicity @ counts)[:, None])
    limits = np.percentile(np.concatenate(draws), [2.5, 97.5], axis=0).reshape(2, len(pairs), 3)
    per_seed = delta.mean(1)
    return {f"{a} vs {b}": {metric: dict(delta=float(per_seed[:, i, j].mean()),
                                        seeds=per_seed[:, i, j].tolist(),
                                        ci95=limits[:, i, j].tolist())
                            for j, metric in enumerate(METRICS[:3])} for i, (a, b) in enumerate(pairs)}


def report(scores, pairs, frozen):
    lines = ["# UN01 Industrial 商品级实验", "",
             "同一套三级唯一 SID、Beam 50、三种子 42 / 2024 / 3407。旧划分复测，非独立盲测。",
             "先按验证 NDCG@10、再按 HR@10 选点，0 表示回退到对应的多任务 SFT。", ""]
    for suffix, heading in (("", "单模型"), ("_guided", "同模型加固定协同引导，权重 0.6")):
        lines += [f"## {heading}", "", "|方法|验证选中步数|HR@10|NDCG@10|HR@50|覆盖率@10|",
                  "|---|---|---|---|---|---|"]
        for method in METHODS:
            ids = [f"{method}_{s}" for s in SEEDS]
            steps = " / ".join(str(frozen["models"][i]["step"]) for i in ids)
            stats = []
            for k in METRICS:
                v = np.array([scores[i+suffix][k] for i in ids])
                stats.append(f"{v.mean():.5f} ± {v.std(ddof=1):.5f}")
            lines.append("|" + "|".join([method, steps, *stats]) + "|")
        lines.append("")
    for name in ("popularity", "collaborative"):
        lines.append(f"- {name}: HR@10 {scores[name]['HR@10']:.5f}, NDCG@10 {scores[name]['NDCG@10']:.5f}")
    lines += ["", "## 配对增量", "", "先逐条平均三种子差值，再按用户整簇重采样 10000 次。"
              "95% 区间不包含重训或选型的不确定性。", "",
              "|前者减后者|HR@10|NDCG@10|HR@50|", "|---|---|---|---|"]
    for name, metrics in pairs.items():
        cols = [f"{v['delta']:+.5f} [{v['ci95'][0]:+.5f}, {v['ci95'][1]:+.5f}]"
                for v in metrics.values()]
        lines.append("|" + "|".join([name, *cols]) + "|")
    return "\n".join(lines) + "\n"


def finalize(data, trie, jobs):
    frozen = freeze(jobs)
    tokenizer, index = data[:2]
    test = examples(tokenizer, index, "test")
    if len(test) != 4533 or len({e.user for e in test}) != 1987:
        raise ValueError("Unexpected evaluation split")
    folder = RUN / "test"
    folder.mkdir(exist_ok=True)
    ids = list(map(str, range(len(index))))
    matrix, similarity, transition = train_graph(rows(CATEGORY, "train"), ids)
    scorer = CollaborativeScorer.__new__(CollaborativeScorer)
    scorer.ids, scorer.positions = ids, {v: i for i, v in enumerate(ids)}
    scorer.similarity, scorer.transition = similarity, transition
    probabilities = np.stack([scorer.probabilities(ast.literal_eval(r["history_item_id"]))
                              for r in rows(CATEGORY, "test")])
    guidance = Guidance(trie, probabilities)
    counts = np.asarray((matrix != 0).sum(0)).ravel()
    top = np.argsort(-counts, kind="stable")[:CONFIG["beam"]]
    candidates = {"popularity": np.tile(top, (len(test), 1)),
                  "collaborative": np.argsort(-probabilities, kind="stable")[:, :CONFIG["beam"]]}
    model = build_model(42, tokenizer).to(dtype=torch.bfloat16)
    for job in jobs:
        name = job["id"]
        load_model(model, str(RUN / name / "model.safetensors"))
        model.cuda().eval()
        for suffix, prior in (("", None), ("_guided", guidance)):
            dest = folder / f"{name}{suffix}.npy"
            if not dest.exists():
                _, pred = evaluate(model, trie, test, len(index), prior)
                tmp = dest.with_suffix(".tmp.npy")
                np.save(tmp, pred.astype(np.int32))
                tmp.replace(dest)
            candidates[name+suffix] = np.load(dest, allow_pickle=False)
        print(now(), "evaluated", name, flush=True)
        model.cpu()
    scores = {k: item_metrics(v, test, len(index)) for k, v in candidates.items()}
    pairs = paired(test, candidates)
    write_json(RUN / "results.json", dict(metrics=scores, paired=pairs,
                                          test_sha256=sha256(DATA / "test" / f"{CATEGORY}{SUFFIX}.csv")))
    (RUN / "results.md").write_text(report(scores, pairs, frozen))

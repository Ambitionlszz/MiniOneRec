"""Validation-only weight extension and frozen replay on UN04 legal-edge caches."""
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from reproduction.common import HOME, read_json, rows, sha256, write_json
from reproduction.un04_decode import (BASE, CATEGORY, CONTROLS, INDEX, KEYS, METHODS,
                                        POLICIES, RUN as CACHE, SEEDS, Prior, Tree,
                                        combine, graph_inputs, item_metrics, examples)
from reproduction.unique_report import clusters, measure

RUN = CACHE.parent / "UN05"
WEIGHTS = (.3, .6, 1.2, 1.8, 2.4)
TYPES = ("ordinary", "directed")


def replay(tree, raw, graph, recipes):
    outputs = {k: [] for k in recipes}
    for i in range(0, len(raw), 128):
        sl = slice(i, i+128)
        model = tree.model_mass(torch.tensor(raw[sl], dtype=torch.float32))
        priors = [tree.prior_mass(g[sl]) for g in graph]
        for key, (kind, weight) in recipes.items():
            values = combine(model, priors[TYPES.index(kind)], "product", weight)
            outputs[key].append(tree.decode(values).numpy())
    return {k: np.concatenate(v) for k, v in outputs.items()}


def select(valid):
    def metric(method, kind, weight):
        vs = valid[method][f"{kind}:{weight}"]
        return np.array([[v["NDCG@10"], v["HR@10"]] for v in vs]).mean(0)

    def pick(methods, kind):
        return max(WEIGHTS, key=lambda w: tuple(np.mean([metric(m, kind, w) for m in methods], 0)))

    shared = pick(METHODS, "directed")
    independent = {m: {k: pick([m], k) for k in TYPES} for m in METHODS}
    def rank(m):
        return tuple(metric(m, "directed", shared))
    return dict(policy=max(POLICIES, key=rank), control=max(CONTROLS, key=rank),
                shared=shared, independent=independent)


def benchmark(tree, prior, tokenizer, index, split, lock=None):
    records = examples(tokenizer, index, split)
    graph = graph_inputs(prior, split)
    scores, outcomes = {}, {}
    gold = np.array([e.item for e in records])
    for method in METHODS:
        if split == "valid":
            recipes = {f"{k}:{w}": (k, w) for k in TYPES for w in WEIGHTS}
        else:
            recipes = {k: (k, lock["independent"][method][k]) for k in TYPES}
            recipes.update({k+"_shared": (k, lock["shared"]) for k in TYPES})
        scores[method] = {k: [] for k in recipes}
        predictions = {k: [] for k in recipes}
        for seed in SEEDS:
            root = CACHE / split / f"{method}_{seed}"
            raw = np.load(root / "scores.npy", mmap_mode="r")
            pred = replay(tree, raw, graph, recipes)
            for k, x in pred.items():
                scores[method][k].append(item_metrics(x, records, len(index)))
                predictions[k].append(x)
        if split == "test":
            for k, group in predictions.items():
                pred = np.stack(group)
                np.save(RUN / f"{method}_{k}.npy", pred.astype(np.int32))
                outcomes[f"{method}/{k}"] = measure(pred, gold)
        print(split, method, flush=True)
    write_json(RUN / f"{split}.json", scores)
    if split == "valid":
        return scores
    policy = lock["policy"]
    pairs = [(f"{policy}/directed{suffix}", f"{m}/directed{suffix}")
             for suffix in ("", "_shared") for m in CONTROLS]
    pairs += [(f"{m}/directed{s}", f"{m}/ordinary{s}") for m in METHODS for s in ("", "_shared")]
    contrasts = np.stack([outcomes[a]-outcomes[b] for a, b in pairs], 2)
    intervals = clusters(contrasts.mean(0).reshape(len(records), -1), [e.user for e in records])
    intervals = intervals.reshape(2, len(pairs), 3)
    lines = ["# UN05 同预算乘积引导", "", f"按验证集选出的 GRPO 为 {policy}，监督对照为 {lock['control']}。"
             f"共享权重为 {lock['shared']}，普通图与修正图均使用这一权重；独立调参均评估同一组 {WEIGHTS}。",
             "历史 Industrial 复测，探索性对照。主干为单个 Qwen，图只使用训练用户，Beam 50，温度 1。"
             "ordinary 为共现与转移，directed 另外加入顺序、支持度和历史折扣；均在剪枝前加对数先验。", "",
             "| 模型 | 方法 | 权重 | HR@10 | NDCG@10 | HR@50 |", "|---|---|---:|---:|---:|---:|"]
    for method, variants in scores.items():
        for k, cells in variants.items():
            w = lock["shared"] if k.endswith("_shared") else lock["independent"][method][k]
            cols = []
            for metric in KEYS:
                v = [x[metric] for x in cells]
                cols.append(f"{np.mean(v):.5f} ± {np.std(v, ddof=1):.5f}")
            lines.append(f"| {method} | {k} | {w} | " + " | ".join(cols) + " |")
    lines += ["", "## 配对差异", "", "固定训练种子，按用户整簇抽样 10000 次，不含选型不确定性。", ""]
    for j, (a, b) in enumerate(pairs):
        cols = [f"{k} {v:+.5f} [{intervals[0,j,i]:+.5f}, {intervals[1,j,i]:+.5f}]"
                for i, (k, v) in enumerate(zip(KEYS, contrasts[:, :, j].mean((0, 1))))]
        lines.append(f"- {a} vs {b}：" + "；".join(cols))
    (HOME / "reports/UN05乘积引导.md").write_text("\n".join(lines) + "\n")


def main():
    RUN.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    tokenizer = AutoTokenizer.from_pretrained(BASE / "tokenizer", local_files_only=True)
    index = read_json(INDEX)
    tree = Tree(index, tokenizer, "cpu")
    prior = Prior(rows(CATEGORY, "train"), len(index))
    path = RUN / "frozen.json"
    config = dict(source=sha256(Path(__file__)), cache=sha256(CACHE / "frozen.json"),
                  weights=list(WEIGHTS), criteria="NDCG@10 then HR@10; report all methods")
    if not path.exists():
        valid = benchmark(tree, prior, tokenizer, index, "valid")
        write_json(path, dict(config=config, valid=sha256(RUN / "valid.json"), **select(valid)))
    lock = read_json(path)
    if lock["config"] != config or lock["valid"] != sha256(RUN / "valid.json"):
        raise RuntimeError("Invalid lock")
    print(lock, flush=True)
    if read_json(CACHE / "state.json")["status"] == "completed":
        benchmark(tree, prior, tokenizer, index, "test", lock)
    else:
        print("Validation frozen; rerun once UN04 finishes.")


if __name__ == "__main__":
    main()

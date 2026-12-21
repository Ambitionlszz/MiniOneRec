"""Matched temperature ablation on the UN01 checkpoint families."""
import argparse
import gc
from pathlib import Path
import traceback

import numpy as np
import torch
from safetensors.torch import load_model
from transformers import AutoTokenizer

from reproduction.common import ROOT, now, read_json, sha256, write_json
from reproduction.unique_data import INDEX, RUN, Trie, examples
from reproduction.unique_train import (CONFIG, SEEDS, build_model, evaluate, item_metrics, key)

OUT = RUN / "temperature"
GROUPS = ("multi", "ranking", "cf", "binary", "continue")
TEMPS = (1., .8, 1.25, 1.5)
SCORES = ("HR@10", "NDCG@10", "HR@50", "coverage@10")
PAIRS = (("ranking", "multi"), ("cf", "multi"), ("cf", "ranking"), ("cf", "binary"),
         ("cf", "continue"), ("ranking", "continue"), ("binary", "continue"))


class CalibratedTrie(Trie):
    temperature = 1.

    def distribution(self, model, state, parent, depth):
        logp = super().distribution(model, state, parent, depth)
        if self.temperature == 1.:
            return logp
        return torch.log_softmax(logp / self.temperature, dim=-1)


def aggregate(metrics):
    return {k: float(np.mean([v[k] for v in metrics])) for k in SCORES}


def select(grid):
    # Same temperature across seeds, no requirement to beat a reference method.
    means = {str(t): aggregate([grid[str(s)][str(t)] for s in SEEDS]) for t in TEMPS}
    return max(TEMPS, key=lambda t: key(means[str(t)])), means


def register():
    settings = dict(un01=sha256(RUN / "protocol.json"), evaluator=sha256(Path(__file__)),
                    methods=list(GROUPS), seeds=list(SEEDS), temperatures=list(TEMPS),
                    beam=CONFIG["beam"], pairs=list(map(list, PAIRS)),
                    select="per method: validation mean NDCG@10, HR@10, grid order",
                    role="Exploratory follow-up. Original decoder is unchanged. No guide.")
    file = OUT / "protocol.json"
    if not file.exists():
        if (RUN / "frozen.json").exists():
            raise RuntimeError("Cannot register this grid after main test unlock")
        write_json(file, settings)
    if read_json(file) != settings:
        raise RuntimeError("Temperature protocol changed")


def progress(stage, **fields):
    status = dict(stage=stage, at=now(), **fields)
    write_json(OUT / "state.json", status)
    print(status, flush=True)


def benchmark(model, trie, data, item_count, name, split, temperature):
    folder = OUT / split
    folder.mkdir(exist_ok=True)
    dest = folder / f"{name}_T{temperature}.npy"
    if not dest.exists():
        if split == "valid" and temperature == 1.:
            pred = np.load(RUN / name / "valid.npy", allow_pickle=False)
        else:
            trie.temperature = temperature
            _, pred = evaluate(model, trie, data, item_count)
        metrics = item_metrics(pred, data, item_count)
        tmp = dest.with_suffix(".tmp.npy")
        np.save(tmp, pred.astype(np.int32))
        tmp.replace(dest)
    else:
        metrics = item_metrics(np.load(dest, allow_pickle=False), data, item_count)
    return metrics


def summary(choices, split, scores=None):
    lines = ["# UN01 temperature: " + split, "",
             "Item-level Beam 50, no guidance. Same SFT parents and checkpoint choices as UN01.",
             "Temperature selected by the three-seed validation mean for each method.",
             "Exploratory validation is not independent evidence of generalization.", "",
             "| Method | T | HR@10 | NDCG@10 | HR@50 | Coverage@10 |",
             "|---|---:|---:|---:|---:|---:|"]
    for method, pick in choices.items():
        values = pick["means"] if scores is None else {str(pick["temperature"]): scores[method]}
        for t, metrics in values.items():
            star = " *" if float(t) == pick["temperature"] else ""
            lines.append(f"| {method}{star} | {t} | " +
                         " | ".join(f"{metrics[k]:.5f}" for k in SCORES) + " |")
    return lines


def save_report(split, lines):
    tmp = OUT / f"{split}.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(OUT / f"{split}.md")


def effects(data, preds):
    """Paired cluster bootstrap; each user contributes all rows and all three seeds."""
    _, users = np.unique([e.user for e in data], return_inverse=True)
    sizes = np.bincount(users)
    gold = np.array([e.item for e in data])
    outcomes = {}
    for method, group in preds.items():
        hit = np.stack(group) == gold[None, :, None]
        outcomes[method] = np.stack([hit[:, :, :10].sum(-1),
                                     (hit[:, :, :10]/np.log2(np.arange(2, 12))).sum(-1),
                                     hit.sum(-1)], -1)
    delta = np.stack([outcomes[a]-outcomes[b] for a, b in PAIRS], axis=2)
    sums = np.zeros((len(sizes), len(PAIRS)*3))
    np.add.at(sums, users, delta.mean(0).reshape(len(data), -1))
    rng = np.random.default_rng(42)
    samples = []
    for _ in range(100):
        idx = rng.integers(len(sizes), size=(100, len(sizes)))
        mult = np.zeros((100, len(sizes)))
        np.add.at(mult, (np.arange(100)[:, None], idx), 1)
        samples.append((mult @ sums)/(mult @ sizes)[:, None])
    ci = np.percentile(np.concatenate(samples), [2.5, 97.5], axis=0).reshape(2, len(PAIRS), 3)
    point = delta.mean(1)
    return {f"{a} vs {b}": {m: dict(delta=float(point[:, i, j].mean()),
                                     per_seed=point[:, i, j].tolist(), ci95=ci[:, i, j].tolist())
                             for j, m in enumerate(SCORES[:3])} for i, (a, b) in enumerate(PAIRS)}


def run():
    register()
    tokenizer = AutoTokenizer.from_pretrained(RUN / "tokenizer", local_files_only=True)
    index = read_json(INDEX)
    trie = CalibratedTrie(index, tokenizer, "cuda")
    valid = examples(tokenizer, index, "valid")
    model = build_model(42, tokenizer).bfloat16().eval()
    choices, weights = {}, {}
    for method in GROUPS:
        grid = {}
        for s in SEEDS:
            name = f"{method}_{s}"
            source = RUN / name
            if not (source / "completed.json").exists():
                raise RuntimeError(f"Missing checkpoint: {name}")
            result = read_json(source / "completed.json")["best"]
            weights[name] = sha256(source / "model.safetensors")
            if weights[name] != result["sha256"]:
                raise RuntimeError(f"Invalid weights: {name}")
            load_model(model, str(source / "model.safetensors"))
            model.cuda()
            grid[str(s)] = {}
            for temp in TEMPS:
                metrics = benchmark(model, trie, valid, len(index), name, "valid", temp)
                if temp == 1. and metrics != result["metrics"]:
                    raise RuntimeError("UN01 validation replay failed")
                grid[str(s)][str(temp)] = metrics
                progress("valid", job=name, temperature=temp, metrics=metrics)
            model.cpu()
            gc.collect()
            torch.cuda.empty_cache()
        temp, means = select(grid)
        choices[method] = dict(temperature=temp, means=means, grid=grid)
        write_json(OUT / "valid.json", choices)
        save_report("valid", summary(choices, "valid"))
    frozen = dict(protocol=sha256(OUT / "protocol.json"), choices=choices, weights=weights)
    path = OUT / "frozen.json"
    if not path.exists():
        if (RUN / "frozen.json").exists():
            raise RuntimeError("Temperature validation did not finish before test unlock")
        write_json(path, frozen)
    if read_json(path) != frozen:
        raise RuntimeError("Frozen validation choices changed")
    if not (RUN / "frozen.json").exists():
        progress("validation_frozen")
        return
    if read_json(RUN / "frozen.json")["protocol"] != read_json(OUT / "protocol.json")["un01"]:
        raise RuntimeError("Main protocol changed")
    test = examples(tokenizer, index, "test")
    scores, preds = {}, {}
    for method, pick in choices.items():
        group = {}
        preds[method] = []
        for s in SEEDS:
            name = f"{method}_{s}"
            temp = pick["temperature"]
            checkpoint = RUN / name / "model.safetensors"
            if sha256(checkpoint) != weights[name]:
                raise RuntimeError("Model changed after freeze")
            load_model(model, str(checkpoint))
            model.cuda()
            group[str(s)] = benchmark(model, trie, test, len(index), name, "test", temp)
            preds[method].append(np.load(OUT / "test" / f"{name}_T{temp}.npy", allow_pickle=False))
            model.cpu()
            progress("test", job=name)
        scores[method] = aggregate(group.values())
        write_json(OUT / "test" / f"{method}.json", group)
    pairs = effects(test, preds)
    write_json(OUT / "results.json", dict(means=scores, pairs=pairs))
    lines = summary(choices, "test", scores)
    lines.extend(["", "Paired user bootstrap, 95% CIs, 10,000 draws. Historical test split.", ""])
    for pair, values in pairs.items():
        lines.append("- " + pair + ": " + ", ".join(
            f"{k} {x['delta']:+.5f} [{x['ci95'][0]:+.5f}, {x['ci95'][1]:+.5f}]"
            for k, x in values.items()))
    save_report("results", lines)
    progress("completed")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    OUT.mkdir(exist_ok=True)
    run()

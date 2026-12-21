"""Validation-only progress and locked evaluation for the UN02 factorial design."""
import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_model

from reproduction.common import HOME, now, read_json, sha256, write_json
from reproduction.un02 import METHODS, PAIRS, PREVIOUS, RUN, SEEDS, protocol
from reproduction.unique_data import CATEGORY, examples
from reproduction.unique_report import clusters, measure
from reproduction.unique_train import build_model, evaluate, item_metrics

NAMES = {"single": "单任务 SFT", "multi": "多任务 SFT", "continue": "继续监督训练",
         "binary": "二值 GRPO", "ranking": "双奖励 GRPO", "cf": "双奖励 + 协同",
         "binary_cf": "二值 + 协同", "legal": "合法分支监督", "legal_pg": "合法监督 + GRPO",
         "teacher": "合法监督 + 协同软标签", "teacher_pg": "合法监督 + 协同软标签 + GRPO"}
METRICS = ("HR@10", "NDCG@10", "HR@50")
REPORT = HOME / "reports/UN02实验进展.md"


def source(method):
    return RUN if method in METHODS else PREVIOUS


def compare(predictions, gold, users):
    values = {m: measure(np.stack(ps), gold) for m, ps in predictions.items()}
    pairs = [(a, b) for a, b in PAIRS if a in values and b in values]
    if not pairs:
        return {}
    deltas = np.stack([values[a]-values[b] for a, b in pairs], axis=2)
    bounds = clusters(deltas.mean(0).reshape(len(gold), -1), users).reshape(2, len(pairs), 3)
    means = deltas.mean(1)
    return {f"{a} vs {b}": {k: dict(delta=float(means[:, i, j].mean()),
                                     seeds=means[:, i, j].tolist(), ci95=bounds[:, i, j].tolist())
                             for j, k in enumerate(METRICS)} for i, (a, b) in enumerate(pairs)}


def analyze(split, data, count):
    scores, predictions, steps = {}, {}, {}
    for method in NAMES:
        root = source(method)
        keys = [f"{method}_{s}" for s in SEEDS]
        if not all((root / name / "completed.json").is_file() for name in keys):
            if split == "test":
                raise RuntimeError("Incomplete experiment")
            continue
        scores[method], predictions[method], steps[method] = [], [], []
        for name in keys:
            best = read_json(root / name / "completed.json")["best"]
            path = root / name / "valid.npy" if split == "valid" else root / "test" / f"{name}.npy"
            pred = np.load(path, allow_pickle=False)
            metrics = item_metrics(pred, data, count)
            if split == "valid" and best["metrics"] != metrics:
                raise ValueError(f"Validation candidate mismatch: {name}")
            scores[method].append(metrics)
            predictions[method].append(pred)
            steps[method].append(best["step"])
    paired = compare(predictions, np.array([e.item for e in data]), [e.user for e in data])
    return dict(scores=scores, paired=paired, steps=steps)


def publish():
    state = read_json(RUN / "state.json")
    lines = ["# UN02 协同增强与 GRPO 消融", "",
             f"{now()} · {state['completed']}/{state['total']} 项 · {state['status']}", "",
             "三级唯一 SID、单模型 Beam 50、温度 1；以同种子多任务 SFT 为父模型。"
             "选择商品 NDCG@10 最优检查点，平局依次按 HR@10、较早步数。0 表示回退到父模型。",
             "", "二值 + 协同仅替换全错组奖励。合法监督只监督前缀树上的决策；软标签来自训练用户五折交叉构图，"
             "不含本折用户，按历史计算 Top 8，不使用目标组装候选。GRPO 仅对自己采样的路径打分。",
             "", "协议：三个下游种子 42、2024、3407。历史 Industrial 测试集曾用于先前研究，仅支持探索性结论。"]
    for split, title in (("test", "测试"), ("valid", "验证")):
        result = read_json(RUN / f"{split}_results.json")
        if not result:
            continue
        lines += ["", f"## {title}集", "", "| 方法 | 步数 | HR@10 | NDCG@10 | HR@50 |",
                  "|---|---|---:|---:|---:|"]
        for method, metrics in result["scores"].items():
            cols = []
            for key in METRICS:
                vals = [m[key] for m in metrics]
                cols.append(f"{np.mean(vals):.5f} ± {np.std(vals, ddof=1):.5f}")
            steps = "/".join(map(str, result["steps"][method]))
            lines.append(f"| {NAMES[method]} | {steps} | " + " | ".join(cols) + " |")
        lines += ["", "同种子、同用户配对增量。先对种子取均值，再按用户抽样 10000 次；区间不含选型不确定性。",
                  "", "| 前者减后者 | HR@10 | NDCG@10 | HR@50 |", "|---|---:|---:|---:|"]
        for pair, metrics in result["paired"].items():
            a, b = pair.split(" vs ")
            cols = [f"{v['delta']:+.5f} [{v['ci95'][0]:+.5f}, {v['ci95'][1]:+.5f}]"
                    for v in metrics.values()]
            lines.append(f"| {NAMES[a]} vs {NAMES[b]} | " + " | ".join(cols) + " |")
    temp = REPORT.with_suffix(".tmp")
    temp.write_text("\n".join(lines) + "\n")
    temp.replace(REPORT)


def finalize(data, trie, jobs):
    if protocol() != jobs:
        raise RuntimeError("Protocol changed")
    tokenizer, index, _, valid = data[:4]
    write_json(RUN / "valid_results.json", analyze("valid", valid, len(index)))
    publish()
    locked = dict(protocol=sha256(RUN / "protocol.json"), evaluator=sha256(Path(__file__)),
                  previous=sha256(PREVIOUS / "frozen.json"), weights={})
    for job in jobs:
        folder = RUN / job["id"]
        digest = sha256(folder / "model.safetensors")
        if digest != read_json(folder / "completed.json")["best"]["sha256"]:
            raise RuntimeError("Checkpoint mismatch")
        locked["weights"][job["id"]] = digest
    path = RUN / "frozen.json"
    if not path.exists():
        write_json(path, locked)
    if read_json(path) != locked:
        raise RuntimeError("Refuse changed settings after freeze")
    test = examples(tokenizer, index, "test")
    if len(test) != 4533 or len({e.user for e in test}) != 1987:
        raise RuntimeError("Unexpected evaluation data")
    (RUN / "test").mkdir(exist_ok=True)
    model = build_model(42, tokenizer).bfloat16().eval()
    for job in jobs:
        name = job["id"]
        dest = RUN / "test" / f"{name}.npy"
        if dest.exists():
            continue
        load_model(model, str(RUN / name / "model.safetensors"))
        model.cuda()
        _, pred = evaluate(model, trie, test, len(index))
        temp = dest.with_suffix(".tmp.npy")
        np.save(temp, pred.astype(np.int32))
        temp.replace(dest)
        model.cpu()
        print(now(), name, "evaluated", flush=True)
    write_json(RUN / "test_results.json", analyze("test", test, len(index)))
    publish()


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    publish()

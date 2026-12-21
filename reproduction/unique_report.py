"""Audit UN01's finished validation groups and publish a read-only training report."""
import argparse
import ast
from collections import defaultdict
import json
import os

import numpy as np

from reproduction.common import HOME, ROOT, now, read_json, rows
from reproduction.unique_temperature import OUT, SCORES, SEEDS
from reproduction.unique_data import CATEGORY, INDEX, RUN
from reproduction.unique_train import METHODS, item_metrics

REPORT = HOME / "reports/UN01实验进展.md"
NAMES = {"multi": "多任务 SFT", "single": "单任务 SFT", "continue": "继续监督训练",
         "ranking": "双奖励 GRPO", "cf": "协同奖励 GRPO", "binary": "二值 GRPO"}
COMPARISONS = (("ranking", "multi"), ("cf", "multi"), ("cf", "ranking"),
               ("cf", "binary"), ("cf", "continue"), ("ranking", "continue"),
               ("binary", "continue"), ("multi", "single"))


def measure(pred, gold):
    if pred.shape != (len(SEEDS), len(gold), 50):
        raise ValueError("Incomplete three-seed Beam 50 export")
    hits = pred == gold[None, :, None]
    return np.stack([hits[:, :, :10].sum(2), (hits[:, :, :10]/np.log2(np.arange(2, 12))).sum(2),
                     hits.sum(2)], 2)


def clusters(values, users):
    _, ix = np.unique(users, return_inverse=True)
    counts = np.bincount(ix)
    per_user = np.zeros((len(counts), values.shape[1]))
    np.add.at(per_user, ix, values)
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(100):
        sampled = rng.integers(len(counts), size=(100, len(counts)))
        weights = np.zeros((len(sampled), len(counts)))
        np.add.at(weights, (np.arange(len(sampled))[:, None], sampled), 1)
        draws.append((weights @ per_user)/(weights @ counts)[:, None])
    return np.percentile(np.concatenate(draws), [2.5, 97.5], axis=0)


def popularity():
    support = defaultdict(set)
    for row in rows(CATEGORY, "train"):
        for item in [*ast.literal_eval(row["history_item_id"]), row["item_id"]]:
            support[int(item)].add(row["user_id"])
    return {i: len(v) for i, v in support.items()}


def score_table(scores, suffix=""):
    lines = ["| 方法 | HR@10 | NDCG@10 | HR@50 | 覆盖率@10 |", "|---|---:|---:|---:|---:|"]
    for method in ("single", "multi", "continue", "binary", "ranking", "cf"):
        keys = [f"{method}_{s}{suffix}" for s in SEEDS]
        if not all(k in scores for k in keys):
            continue
        cells = []
        for metric in SCORES:
            vals = [scores[k][metric] for k in keys]
            cells.append(f"{np.mean(vals):.5f} ± {np.std(vals, ddof=1):.5f}")
        lines.append(f"| {NAMES[method]} | " + " | ".join(cells) + " |")
    return lines


def compare(lines, group, gold, users, support):
    pairs = [(a, b) for a, b in COMPARISONS if a in group and b in group]
    if not pairs:
        return
    values = np.stack([group[a] - group[b] for a, b in pairs], axis=2)
    mean = values.mean(0)
    bounds = clusters(mean.reshape(len(gold), -1), users).reshape(2, len(pairs), 3)
    lines += ["", "按用户整簇配对重采样 10000 次。绝对差和 95% 区间，固定三个种子，未计入选型和多重比较。", "",
              "| 前者减后者 | HR@10 | NDCG@10 | HR@50 |", "|---|---:|---:|---:|"]
    for j, (a, b) in enumerate(pairs):
        cells = [f"{v:+.5f} [{low:+.5f}, {high:+.5f}]"
                 for v, low, high in zip(mean[:, j].mean(0), *bounds[:, j])]
        lines.append(f"| {NAMES[a]} vs {NAMES[b]} | " + " | ".join(cells) + " |")
    if "cf" not in group:
        return
    lines += ["", "按目标商品在训练历史和标签中的去重用户数分组，净命中为三个种子的新增减丢失之和。", "",
              "| 协同奖励对照 | 用户支持度 | 记录 | 净命中@10 | 净命中@50 |",
              "|---|---|---:|---:|---:|"]
    freq = np.array([support.get(int(item), 0) for item in gold])
    for method in ("multi", "ranking", "continue"):
        if method not in group:
            continue
        diff = group["cf"] - group[method]
        for label, mask in (("0", freq == 0), ("1–5", (freq > 0) & (freq <= 5)),
                            ("6–20", (freq > 5) & (freq <= 20)), ("21+", freq > 20),
                            ("全部", freq >= 0)):
            x = diff[:, mask].sum((0, 1))
            lines.append(f"| {NAMES[method]} | {label} | {mask.sum()} | {x[0]:+.0f} | {x[2]:+.0f} |")


def read_completed(state):
    valid = rows(CATEGORY, "valid")
    gold = np.array([int(r["item_id"]) for r in valid])
    users = [r["user_id"] for r in valid]
    scores, group, steps, signal = {}, {}, [], []
    size = len(read_json(INDEX))
    for m in METHODS:
        folders = [RUN / f"{m}_{s}" for s in SEEDS]
        if not all((p / "completed.json").exists() for p in folders):
            continue
        pred, selected, reward_rows = [], [], []
        for p in folders:
            best = read_json(p / "completed.json")["best"]
            selected.append(best["step"])
            a = np.load(p / "valid.npy", allow_pickle=False)
            if a.min() < 0 or a.max() >= size or (np.diff(np.sort(a, axis=1), axis=1) == 0).any():
                raise ValueError(f"Invalid candidates: {p}")
            pred.append(a)
            scores[p.name] = best["metrics"]
            if m in ("cf", "ranking", "binary"):
                updates = {}
                with (p / "events.jsonl").open() as stream:
                    for event in map(json.loads, stream):
                        if event["kind"] == "optimizer_step":
                            updates[event["step"]] = event["metrics"]
                reward_rows.extend(updates.values())
        group[m] = measure(np.stack(pred), gold)
        actual = group[m].mean(1)
        expected = np.array([[scores[p.name][k] for k in SCORES[:3]] for p in folders])
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
        steps.append(f"- {NAMES[m]}：{' / '.join(map(str, selected))}")
        if reward_rows:
            rates = [np.mean([e[k] for e in reward_rows])
                     for k in ("active_group_rate", "cf_rescued_rate", "unique_rate")]
            signal.append(f"| {NAMES[m]} | " + " | ".join(f"{v:.2%}" for v in rates) + " |")
    lines = ["## 验证集", "", f"完整三种子复核：{len(valid)} 条记录、{len(set(users))} 位用户。验证集参与选点，不能替代测试集。",
             "", *score_table(scores), "", "验证选中步数按 42、2024、3407 排列；0 代表保留父 SFT。", "", *steps]
    support = popularity()
    compare(lines, group, gold, users, support)
    if signal:
        lines += ["", "## 训练信号", "", "有效组指奖励非恒定。辅助组占全部请求的比例。唯一率是组内不同候选数除以 16。",
                  "", "|方法|有效组|协同补充组|候选唯一率|", "|---|---:|---:|---:|", *signal]
    if state["status"] == "completed":
        if not (RUN / "frozen.json").exists():
            raise RuntimeError("Missing main freeze")
        scores = read_json(RUN / "results.json")["metrics"]
        records = rows(CATEGORY, "test")
        gold = np.array([int(r["item_id"]) for r in records])
        test = {}
        for m in METHODS:
            test[m] = measure(np.stack([np.load(RUN / "test" / f"{m}_{s}.npy") for s in SEEDS]), gold)
            np.testing.assert_allclose(test[m].mean(1),
                [[scores[f"{m}_{s}"][k] for k in SCORES[:3]] for s in SEEDS], atol=1e-10, rtol=0)
        final = ["## 测试集", "", "固定 Beam 50，唯一商品级；旧 Industrial 测试集已被历史实验使用，非全新盲测。",
                 "", *score_table(scores)]
        compare(final, test, gold, [r["user_id"] for r in records], support)
        final += ["", "### 固定协同引导（单列消融）", "", *score_table(scores, "_guided"), "",
                  "[完整测试、基线与配对结果](../experiments/industrial/UN01/results.md)", ""]
        lines = final + lines
    return lines


def update(state, cached):
    temp = read_json(OUT / "state.json", {})
    task = state.get("running")
    pos = read_json(RUN / task / "progress.json", {}) if task else {}
    title = f"{state['completed']}/{state['total']} 项训练完成 · {state['status']}"
    if task and pos:
        title += f" · {task} {pos['step']}/{pos['total_steps']}"
    lines = ["# UN01 实验进展", "", f"{now()} · {title}", "",
             "Qwen3-Embedding-4B → 三级 RQ-VAE → Qwen2.5-0.5B Base → 多任务 SFT → GRPO。",
             "3686 件商品、3686 个唯一编码，前两级未改变。仅汇总完成的三种子，均值 ± 样本标准差。",
             *cached, "", f"## 温度对照（探索性，{temp.get('stage', '等待')}）", ""]
    if (OUT / "valid.json").is_file():
        choices = read_json(OUT / "valid.json")
        lines += ["按每种方法的三种子验证均值独立选温度；同一模型，不加协同引导。", "",
                  "| 方法 | 温度 | 验证 HR@10 | 验证 NDCG@10 | 验证 HR@50 |", "|---|---:|---:|---:|---:|"]
        for name, entry in choices.items():
            t = entry["temperature"]
            metrics = entry["means"][str(t)]
            lines.append(f"| {NAMES[name]} | {t} | " +
                         " | ".join(f"{metrics[k]:.5f}" for k in SCORES[:3]) + " |")
        lines += ["", "[全部温度及验证结果](../experiments/industrial/UN01/temperature/valid.md)"]
    if (OUT / "results.md").is_file():
        lines += ["", "[冻结温度后的测试结果](../experiments/industrial/UN01/temperature/results.md)"]
    tmp = REPORT.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(REPORT)
    return temp.get("stage")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    REPORT.parent.mkdir(exist_ok=True)
    state = read_json(RUN / "state.json")
    update(state, read_completed(state))

"""Single auditable scorecard: frozen UN01 controls and UN02 post-training contrasts."""
import argparse
import ast
import csv
import json

import numpy as np

from reproduction.common import HOME, ROOT, now, read_json, rows, sha256, write_json
from reproduction.un02_eval import NAMES, METRICS, source
from reproduction.un02 import RUN, SEEDS, PREVIOUS
from reproduction.unique_data import CATEGORY
from reproduction.unique_report import clusters, measure

REPORT = HOME / "reports/主线与创新收益.md"
OUT = RUN / "scorecard"
CONTRASTS = (
    ("ranking", "multi", "原双奖励的总增量"),
    ("ranking", "continue", "原双奖励 vs 继续监督"),
    ("cf", "ranking", "双奖励中加入协同"),
    ("binary_cf", "multi", "新流程 vs 多任务 SFT"),
    ("binary_cf", "single", "新流程 vs 单任务 SFT"),
    ("binary_cf", "continue", "新流程 vs 继续监督"),
    ("binary_cf", "binary", "二值奖励中加入协同"),
    ("binary_cf", "cf", "协同奖励中去掉排名惩罚"),
    ("legal_pg", "legal", "合法分支监督中加入 GRPO"),
    ("teacher", "legal", "监督训练中加入协同软标签"),
    ("teacher_pg", "teacher", "软标签训练中加入 GRPO"),
    ("teacher_pg", "legal_pg", "混合训练中加入协同软标签"),
    ("teacher_pg", "continue", "混合训练 vs 继续监督"),
    ("teacher_pg", "single", "混合训练 vs 单任务 SFT"),
    ("teacher_pg", "multi", "混合训练 vs 多任务 SFT"),
)


def register():
    OUT.mkdir(exist_ok=True)
    file = OUT / "plan.json"
    if not file.exists():
        if (RUN / "frozen.json").exists():
            raise RuntimeError("UN02 test already unlocked")
        write_json(file, dict(created=now(), primary="NDCG@10", guardrails=["HR@10", "HR@50"],
                              protocol=sha256(RUN / "protocol.json"), seeds=list(SEEDS),
                              contrasts=list(map(list, CONTRASTS)), draws=10000,
                              known="UN01 results and partial UN02 validation; no UN02 test yet"))
    plan = read_json(file)
    if (plan["contrasts"] != list(map(list, CONTRASTS)) or
            plan["protocol"] != sha256(RUN / "protocol.json")):
        raise ValueError("Incompatible scorecard")


def compute(split):
    if split == "test" and not (RUN / "test_results.json").exists():
        return None
    result = read_json(RUN / f"{split}_results.json")
    if result is None:
        return None
    records = rows(CATEGORY, split)
    users = np.array([r["user_id"] for r in records])
    gold = np.array([int(r["item_id"]) for r in records])
    repeat = np.array([t in list(map(int, ast.literal_eval(r["history_item_id"])))
                       for t, r in zip(gold, records)])
    effects, scores = {}, {}
    for name, reference in result["scores"].items():
        data = []
        for seed in SEEDS:
            folder = source(name)
            key = f"{name}_{seed}"
            file = folder / key / "valid.npy" if split == "valid" else folder / "test" / f"{key}.npy"
            pred = np.load(file, allow_pickle=False)
            if pred.min() < 0 or pred.max() >= 3686 or not np.diff(np.sort(pred, axis=1), axis=1).all():
                raise ValueError(f"Invalid export: {file}")
            data.append(pred)
        effects[name] = measure(np.stack(data), gold)
        per_seed = effects[name].mean(1)
        np.testing.assert_allclose(per_seed, [[r[m] for m in METRICS] for r in reference],
                                   atol=1e-10, rtol=0)
        scores[name] = per_seed.mean(0).tolist()
    pairs = [(a, b, label) for a, b, label in CONTRASTS if a in effects and b in effects]
    deltas = np.stack([effects[a] - effects[b] for a, b, _ in pairs], axis=2)
    by_row = deltas.mean(0)
    ci = clusters(by_row.reshape(len(records), -1), users).reshape(2, len(pairs), 3)
    comparisons = {}
    for i, (a, b, label) in enumerate(pairs):
        avg = by_row[:, i].mean(0)
        comparisons[a+" vs "+b] = dict(
            label=label, absolute=avg.tolist(), percent=(100*avg/np.asarray(scores[b])).tolist(),
            ci=ci[:, i].tolist(), per_seed=deltas[:, :, i].mean(1).tolist(),
            net_hits=deltas[:, :, i, 0].sum(1).astype(int).tolist(),
            repeat_delta=by_row[repeat, i].mean(0).tolist(),
            novel_delta=by_row[~repeat, i].mean(0).tolist())
    output = dict(scores=scores, contrasts=comparisons, n=len(records),
                  repeat=int(repeat.sum()), users=len(set(users)), steps=result["steps"])
    write_json(OUT / f"{split}.json", output)
    return output


def verdict(v):
    low, high = v["ci"]
    if high[1] < 0:
        return "NDCG 下降"
    if low[1] <= 0:
        return "NDCG 增益未证实"
    if v["absolute"][0] < 0 or v["absolute"][2] < 0:
        return "NDCG 提高，召回有权衡"
    return "NDCG 提高，召回均值未降"


def table(result, title):
    lines = [f"## {title}集", "",
             f"{result['n']} 条 · {result['users']} 位用户 · 历史出现过目标的记录 {result['repeat']} 条。"
             "三个训练种子均值；无图引导、无重排、温度 1，按商品 ID 判断命中。",
             "", "| 方法 | HR@10 | NDCG@10 | HR@50 | 验证选中步数 |", "|---|---:|---:|---:|---|"]
    for name, v in result["scores"].items():
        steps = "/".join(str(s) for s in result["steps"][name])
        lines.append(f"| {NAMES[name]} | " + " | ".join(f"{x:.5f}" for x in v) + f" | {steps} |")
    lines += ["", "### 绝对差与 95% 区间", "",
              "| 比较 | HR@10 | NDCG@10 | HR@50 | 判读 |", "|---|---:|---:|---:|---|"]
    for v in result["contrasts"].values():
        values = [f"{x:+.5f} [{lo:+.5f}, {hi:+.5f}]" for x, lo, hi in zip(v["absolute"], *v["ci"])]
        lines.append(f"| {v['label']} | " + " | ".join(values) + f" | {verdict(v)} |")
    lines += ["", "### 稳健性", "", "新目标指历史中没有该商品，不代表商品冷启动。单位为 NDCG@10 绝对差。",
              "", "| 比较 | 42 / 2024 / 3407 | 重复目标 | 新目标 |", "|---|---|---:|---:|"]
    for v in result["contrasts"].values():
        means = " / ".join(f"{x[1]:+.5f}" for x in v["per_seed"])
        lines.append(f"| {v['label']} | {means} | {v['repeat_delta'][1]:+.5f} | {v['novel_delta'][1]:+.5f} |")
    return lines


def publish(state):
    valid = compute("valid")
    test = compute("test")
    lines = ["# MiniOneRec：完整流程与创新收益", "",
             f"截至 {now()}，UN01 18/18，UN02 {state['completed']}/{state['total']}，{state['status']}。",
             "", "Qwen3-Embedding-4B → 三级 RQ-VAE → Qwen2.5-0.5B Base → 多任务 SFT → GRPO。"
             "三级唯一匹配在 Industrial 上实现 3686 件商品对应 3686 个 SID，前两级未改。"
             "同一量化器、三个下游种子、Beam 50。历史 Industrial 测试集多轮使用，结论为探索性；没有全新独立盲测。",
             "", "主指标为商品级 NDCG@10，HR@10、HR@50 作为召回检查。先逐样本对训练种子取均值，"
             "再按用户成簇配对重采样 10000 次。区间不覆盖训练随机性和方案选择，不做跨域或线上承诺。"
             "训练步数 0 表示保留父模型；验证集参与选点，不是最终成绩。",
             "", "## 怎样看结果", "",
             "- 完整流程：比较二值 + 协同与多任务 SFT、单任务 SFT、等请求和等更新的继续监督训练。后者不等于等算力。",
             "- 奖励创新：固定二值 GRPO，只有全错组使用五折用户隔离的 ItemCF 信号。与双奖励 + 协同相比同时改变了排名项，不能混用。",
             "- 训练期蒸馏：比较有无协同软标签；有无 GRPO 的差另列。标签只用于监督路径，不能插入生成候选。",
             "- 推理解码：固定模型权重后单列。加入图候选会扩大候选预算，不能归因于 GRPO。", ""]
    if test:
        lines.extend(table(test, "测试"))
    else:
        lines += ["**新增训练尚未完成冻结评测。下方只有验证集结果。**"]
    if valid:
        lines += ["", *table(valid, "验证")]
    tmp = REPORT.with_suffix(".tmp")
    tmp.write_text("\n".join(lines)+"\n")
    tmp.replace(REPORT)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    REPORT.parent.mkdir(exist_ok=True)
    register()
    publish(read_json(RUN / "state.json"))

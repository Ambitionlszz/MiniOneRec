"""Validate, lock, and independently compare the UN06 alternatives."""
import numpy as np
import torch
from safetensors.torch import load_file, load_model

from reproduction.common import HOME, now, read_json, sha256, write_json
from reproduction.unique_data import CATEGORY, examples
from reproduction.unique_report import clusters, measure
from reproduction.un06 import (CFG, METHODS, RATES, RUN, SEEDS, base, name, parent,
                               register, restore_block)

KEYS = ("HR@10", "NDCG@10", "HR@50")
PAIRS = (("transfer_pg", "transfer_ce"), ("transfer_pg", "teacher"),
         ("transfer_pg", "hard_ce"), ("transfer_pg", "binary_pg"),
         ("binary_pg", "hard_ce"), ("binary_pg", "teacher"), ("transfer_ce", "teacher"))
LABELS = dict(teacher="原强监督起点", hard_ce="继续硬标签监督", transfer_ce="转移软标签监督",
              binary_pg="二值 GRPO", transfer_pg="转移奖励 GRPO")


def means(scores):
    return {k: float(np.mean([m[k] for m in scores])) for k in KEYS}


def select(valid, count):
    grid, picks = {}, {}
    for method in METHODS:
        options = []
        for lr in RATES:
            folders = [RUN / name(method, lr, s) for s in SEEDS]
            entries = []
            for seed, folder in zip(SEEDS, folders):
                result = read_json(folder / "completed.json")
                best = result["best"]
                if result["job"]["id"] != folder.name:
                    raise RuntimeError(f"Unexpected job {folder}")
                path = folder / "layers.safetensors" if best["step"] else parent(seed) / "model.safetensors"
                if sha256(path) != best["sha256"]:
                    raise RuntimeError(f"Invalid weights: {folder}")
                pred = np.load(folder / "valid.npy", allow_pickle=False)
                if base.item_metrics(pred, valid, count) != best["metrics"]:
                    raise ValueError("Validation replay failed")
                entries.append(best)
            options.append(dict(lr=lr, seeds=entries, mean=means([v["metrics"] for v in entries])))
        grid[method] = options
        picks[method] = max(options, key=lambda o: base.key(o["mean"]))
    write_json(RUN / "validation_grid.json", grid)
    return picks


def model_for(seed, tokenizer, folder):
    model = base.build_model(seed, tokenizer).bfloat16()
    load_model(model, str(parent(seed) / "model.safetensors"))
    best = read_json(folder / "completed.json")["best"]
    if best["step"]:
        path = folder / "layers.safetensors"
        if sha256(path) != best["sha256"]:
            raise RuntimeError("Wrong model block")
        restore_block(model, load_file(str(path)))
    return model.eval().requires_grad_(False)


def contrasts(predictions, data):
    targets = np.array([d.item for d in data])
    users = [d.user for d in data]
    group = {m: measure(np.stack(v), targets) for m, v in predictions.items()}
    delta = np.stack([group[a]-group[b] for a,b in PAIRS], axis=2)
    per_seed = delta.mean(1)
    ci = clusters(delta.mean(0).reshape(len(data), -1), users).reshape(2, len(PAIRS), 3)
    return {a+" vs "+b: {key: dict(absolute=float(per_seed[:, i, j].mean()),
                                      relative_pct=float(100*per_seed[:, i, j].mean()/group[b][:, :, j].mean()),
                                      seeds=per_seed[:, i, j].tolist(), ci95=ci[:, i, j].tolist())
                          for j, key in enumerate(KEYS)} for i, (a,b) in enumerate(PAIRS)}


def report(results, picks):
    lines = ["# UN06：从强监督模型继续做 GRPO", "",
             "Industrial 历史划分复测。三个种子 42、2024、3407，固定 UN02 teacher 父权重，"
             "各组只更新最后六层，均使用相同的 16384 条训练请求、128 次更新、两档学习率和四个验证点。"
             "选点包括第 0 步。按三种子的验证 NDCG@10 均值选择同一学习率，HR@10 破平局。"
             "未改动单模型推理：合法前缀树 Beam 50，温度 1，无推理图、无融合。", "",
             "转移信号由训练用户五折交叉图产生，历史衰减 0.8，转移占 0.65，保留 16 个有支持的候选。"
             "GRPO 在温度 1.25 下独立采样 32 次，二值命中优势加上 0.35 倍按分差缩放的图优势，KL 为 0.03。"
             "监督对照看到同样的图信号。各组等更新与请求数，不等计算量。", ""]
    for split, title in (("test", "测试"), ("valid", "验证")):
        if split not in results:
            continue
        lines += [f"## {title}集", "", "|方法|学习率|选中步数|HR@10|NDCG@10|HR@50|", "|---|---:|---|---:|---:|---:|"]
        for method, scores in results[split]["scores"].items():
            steps = "/".join(str(v["step"]) for v in picks[method]["seeds"]) if method in picks else "父模型"
            lr = picks[method]["lr"] if method in picks else ""
            cells = [f"{np.mean(x):.5f} ± {np.std(x,ddof=1):.5f}" for x in
                     [[s[k] for s in scores] for k in KEYS]]
            lines.append(f"|{LABELS[method]}|{lr}|{steps}|"+"|".join(cells)+"|")
        lines += ["", "先对同一条预测的三个种子取均值，再按用户配对抽样 10000 次。"
                  "括号为绝对差 95% 区间，仅反映固定种子下用户构成的不确定性。", "",
                  "|前者减后者|HR@10|NDCG@10|HR@50|", "|---|---:|---:|---:|"]
        for pair, values in results[split]["contrasts"].items():
            a, b = pair.split(" vs ")
            cells = [f"{v['relative_pct']:+.2f}% [{v['ci95'][0]:+.5f}, {v['ci95'][1]:+.5f}]"
                     for v in values.values()]
            lines.append(f"|{LABELS[a]} vs {LABELS[b]}|"+"|".join(cells)+"|")
        lines.append("")
    lines += ["预先设定：主指标 NDCG@10 对转移软标签监督、原强监督均至少相对 +2%，"
              "两个配对区间下界均为正且两项 HR 均值不降，才称为明显改善。"
              "历史测试集已被多次使用，不能替代独立盲测。", "",
              "[选择记录](../experiments/industrial/UN06/frozen.json) · "
              "[分种子结果](../experiments/industrial/UN06/results.json)"]
    (HOME / "reports/UN06强基线GRPO.md").write_text("\n".join(lines)+"\n")


def finalize(tokenizer, index, valid, trie):
    from pathlib import Path
    register()
    picks = select(valid, len(index))
    lock = dict(picks=picks, pairs=list(map(list, PAIRS)), protocol=sha256(RUN / "protocol.json"),
                eval=sha256(Path(__file__)))
    path = RUN / "frozen.json"
    if not path.exists():
        write_json(path, lock)
    if read_json(path) != lock:
        raise RuntimeError("Frozen recipe changed")
    results = {}
    for split in ("valid", "test"):
        data = valid if split == "valid" else examples(tokenizer, index, "test")
        if len(data) != (4532 if split == "valid" else 4533):
            raise RuntimeError("Unexpected split")
        scores, predictions = {}, {}
        for method in ("teacher", *METHODS):
            scores[method], predictions[method] = [], []
            for seed in SEEDS:
                if method == "teacher":
                    folder = parent(seed)
                    dest = (folder / "valid.npy" if split == "valid" else
                            folder.parent / "test" / f"teacher_{seed}.npy")
                else:
                    folder = RUN / name(method, picks[method]["lr"], seed)
                    dest = folder / f"{split}.npy"
                    if split == "test" and not dest.exists():
                        model = model_for(seed, tokenizer, folder).cuda()
                        _, pred = base.evaluate(model, trie, data, len(index))
                        tmp = dest.with_suffix(".tmp.npy")
                        np.save(tmp, pred.astype(np.int32))
                        tmp.replace(dest)
                        del model
                        print(now(), "evaluated", folder.name, flush=True)
                pred = np.load(dest, allow_pickle=False)
                predictions[method].append(pred)
                scores[method].append(base.item_metrics(pred, data, len(index)))
        results[split] = dict(scores=scores, contrasts=contrasts(predictions, data))
        write_json(RUN / "results.json", results)
        report(results, picks)

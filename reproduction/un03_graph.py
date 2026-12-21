"""Training-only directed ItemCF and a deterministic rank-based decoder control."""
import ast
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse

from reproduction.collaborative_signals import CollaborativeScorer, train_graph
from reproduction.common import HOME, read_json, rows, sha256, write_json
from reproduction.unique_data import CATEGORY, INDEX, RUN as BASE, TRAIN, VALID
from reproduction.unique_report import clusters, measure
from reproduction.unique_train import METHODS, SEEDS

RUN = BASE.parent / "UN03"
TYPES = ("model", "rerank", "union", "directed")
METRICS = ("HR@10", "NDCG@10", "HR@50")
PARAMS = dict(transition=.65, decay=.8, smooth=4., rrf=10, k=50)


def directions(train, count):
    pairs = defaultdict(set)
    for row in train:
        seq = list(map(int, ast.literal_eval(row["history_item_id"]))) + [int(row["item_id"])]
        user = row["user_id"]
        # Count each user's ordered pair once across overlapping windows.
        pairs[user].update((x, seq[-1]) for x in seq[:-1] if x != seq[-1])
    left, right = zip(*(edge for seq in pairs.values() for edge in seq))
    return sparse.csr_matrix((np.ones(len(left), np.float32), (left, right)), shape=(count, count))


class Prior(CollaborativeScorer):
    def __init__(self, train, count):
        self.ids = list(map(str, range(count)))
        self.positions = {s: int(s) for s in self.ids}
        users, self.similarity, self.transition = train_graph(train, self.ids)
        self.popularity = np.asarray((users != 0).sum(0)).ravel()
        directed = directions(train, count)
        coo = self.similarity.tocoo()
        a, b = coo.row, coo.col
        fwd = np.asarray(directed[a, b]).ravel()
        rev = np.asarray(directed[b, a]).ravel()
        smooth = PARAMS["smooth"]
        factor = np.sqrt(1 + self.popularity[b]) * (2 * fwd + smooth) / (fwd + rev + smooth)
        self.directed = sparse.csr_matrix(((coo.data * factor).astype(np.float32), (a, b)),
                                         shape=self.similarity.shape)

    def prior(self, history, corrected):
        if not corrected:
            return self.scores(history, PARAMS["decay"], PARAMS["transition"])
        hist = list(map(int, history))
        weights = np.power(PARAMS["decay"], np.arange(len(hist)-1, -1, -1, dtype=np.float32))
        cf = np.asarray(self.directed[hist].T @ weights).ravel()
        cf /= max(float(cf.max()), 1e-12)
        earlier = sorted(set(hist) - {hist[-1]})
        if earlier:
            cf[earlier] *= .5
        trans = self.transition[hist[-1]].toarray().ravel()
        trans /= max(float(trans.max()), 1e-12)
        return (1-PARAMS["transition"]) * cf + PARAMS["transition"] * trans


def top_graph(prior, histories, corrected):
    scores = np.stack([prior.prior(h, corrected) for h in histories])
    top = np.argsort(-scores, axis=1, kind="stable")[:, :PARAMS["k"]]
    supported = np.take_along_axis(scores, top, axis=1) > 0
    return top, supported


def fuse(model, top, supported, union, offset=10):
    """Deduplicate the union and prefer original model order on exact score ties."""
    n, width = model.shape
    if model.shape != top.shape or top.shape != supported.shape:
        raise ValueError("Both candidate budgets must match")
    rank = 1. / (offset + np.arange(1, width+1))
    candidates = np.concatenate((model, top), axis=1) if union else model
    score = np.zeros(candidates.shape)
    score[:, :width] = rank
    same = model[:, :, None] == top[:, None, :]
    i, j, k = np.nonzero(same & supported[:, None, :])
    score[i, j] += rank[k]
    if union:
        score[:, width:] = np.where(supported & ~same.any(1), rank, -1.)
    order = np.argsort(-score, axis=1, kind="stable")[:, :width]
    return np.take_along_axis(candidates, order, axis=1)


def calculate(split, prior):
    records = rows(CATEGORY, split)
    hist = [ast.literal_eval(r["history_item_id"]) for r in records]
    users = [r["user_id"] for r in records]
    normal = top_graph(prior, hist, False)
    directed = top_graph(prior, hist, True)
    gold = np.array([int(r["item_id"]) for r in records])
    metrics, values = {}, {}
    for method in METHODS:
        outcomes = defaultdict(list)
        for seed in SEEDS:
            name = f"{method}_{seed}"
            path = BASE / name / "valid.npy" if split == "valid" else BASE / "test" / f"{name}.npy"
            model = np.load(path, allow_pickle=False)
            outcomes["model"].append(model)
            outcomes["rerank"].append(fuse(model, *normal, False, PARAMS["rrf"]))
            outcomes["union"].append(fuse(model, *normal, True, PARAMS["rrf"]))
            outcomes["directed"].append(fuse(model, *directed, True, PARAMS["rrf"]))
        for kind, group in outcomes.items():
            key = method + "/" + kind
            matrix = np.stack(group)
            if (matrix.min() < 0 or matrix.max() >= len(prior.ids)
                    or not np.diff(np.sort(matrix, axis=2), axis=2).all()):
                raise ValueError(key)
            values[key] = measure(matrix, gold)
            metrics[key] = values[key].mean(1).tolist()
            if kind != "model":
                dest = RUN / split / method
                dest.mkdir(parents=True, exist_ok=True)
                np.save(dest / f"{kind}.npy", matrix.astype(np.int32))
    for kind, (candidates, supported) in [("graph", normal), ("directed_graph", directed)]:
        matrix = np.tile(np.where(supported, candidates, -1)[None], (len(SEEDS), 1, 1))
        values[kind] = measure(matrix, gold)
        metrics[kind] = values[kind].mean(1).tolist()
    comparisons = []
    for method in METHODS:
        comparisons += [(method+"/directed", method+"/"+other) for other in ("model", "rerank", "union")]
    for method in ("ranking", "cf", "binary"):
        comparisons += [(method+"/directed", other+"/directed")
                        for other in ("single", "multi", "continue")]
        comparisons.append((method+"/directed", "directed_graph"))
    comparisons.append(("cf/directed", "ranking/directed"))
    delta = np.stack([values[a]-values[b] for a, b in comparisons], axis=2)
    bounds = clusters(delta.mean(0).reshape(len(gold), -1), users).reshape(2, len(comparisons), 3)
    pairs = {}
    for j, (a, b) in enumerate(comparisons):
        pairs[a+" vs "+b] = {k: {"delta": float(delta[:, :, j, i].mean()),
                                 "ci95": bounds[:, j, i].tolist(),
                                 "seeds": delta[:, :, j, i].mean(1).tolist()}
                             for i, k in enumerate(METRICS)}
    return dict(metrics=metrics, comparisons=pairs, records=len(gold), users=len(set(users)))


def render(results, label, selected):
    lines = [f"## {label}集", "", "| 模型及策略 | HR@10 | NDCG@10 | HR@50 |",
             "|---|---:|---:|---:|"]
    for name, arr in results["metrics"].items():
        compact = [f"{v:.5f} ± {s:.5f}" for v, s in zip(np.mean(arr, 0), np.std(arr, 0, ddof=1))]
        if "/" not in name:
            compact = [f"{v:.5f}" for v in arr[0]]
        lines.append(f"| {name} | " + " | ".join(compact) + " |")
    lines += ["", "验证选中流程与对照的配对绝对差（按用户重采样 10000 次；区间不含选型偏差）：", ""]
    for name, metrics in results["comparisons"].items():
        if name.startswith(selected+"/directed vs "):
            lines.append("- " + name + "：" + "，".join(
                f"{k} {x['delta']:+.5f} [{x['ci95'][0]:+.5f}, {x['ci95'][1]:+.5f}]"
                for k, x in metrics.items()))
    return lines


def main():
    RUN.mkdir(exist_ok=True)
    config = dict(settings=PARAMS, methods=list(METHODS), seeds=list(SEEDS),
                  sources={str(p): sha256(p) for p in (TRAIN, VALID, INDEX, Path(__file__),
                                                       BASE / "frozen.json", HOME / "collaborative_signals.py")},
                  select="GRPO family on mean validation NDCG@10, then HR@10; report all controls",
                  prior="train-only; nonpositive graph entries cannot contribute or fill top K")
    protocol = RUN / "protocol.json"
    if not protocol.exists():
        write_json(protocol, config)
    if read_json(protocol) != config:
        raise RuntimeError("UN03 already registered with different settings")
    prior = Prior(rows(CATEGORY, "train"), len(read_json(INDEX)))
    valid = calculate("valid", prior)
    write_json(RUN / "valid.json", valid)
    def criterion(method):
        m = np.mean(valid["metrics"][method+"/directed"], axis=0)
        return m[1], m[0]
    selected = max(("binary", "ranking", "cf"), key=criterion)
    frozen = dict(selected=selected, protocol=sha256(protocol), valid=sha256(RUN / "valid.json"))
    path = RUN / "frozen.json"
    if not path.exists():
        write_json(path, frozen)
    if read_json(path) != frozen:
        raise RuntimeError("UN03 selection mismatch")
    test = calculate("test", prior)
    write_json(RUN / "test.json", test)
    lines = ["# UN03 训练图候选补充消融", "",
             f"验证选定的 GRPO 主干：{selected}。使用 UN01 同一商品级 Beam 50、温度 1 的预测。"
             "使用旧 Industrial 划分做后续探索，非独立盲测；不将图收益归给 GRPO。",
             "", "model：无图。rerank：仅重排模型候选。union：加入最多 50 个训练图候选。"
             "directed：同样的并集预算，但使用有方向的共现修正和历史去重折扣。"
             "两路按 1/(10+排名) 累加，图零分不补候选。纯图没有种子波动，缺位按未命中计算。",
             "", "训练图：每用户去重共现、Top 100 邻居、历史衰减 0.8、末项转移权重 0.65。"
             "方向修正按训练窗口内的用户有序商品对数，对相似度乘以 sqrt(1+目标支持度)"
             " × (2×正向计数+4)/(正反向计数之和+4)，较早历史商品再乘 0.5。"
             "方向、流行度和折扣同时变化，不能归因为单独的方向修正。", "",
             *render(test, "测试", selected), "", *render(valid, "验证", selected)]
    (HOME / "reports/UN03训练图对照.md").write_text("\n".join(lines) + "\n")
    print(selected, np.mean(test["metrics"][selected+"/directed"], 0))


if __name__ == "__main__":
    main()

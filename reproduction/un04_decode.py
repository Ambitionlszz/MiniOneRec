"""Beam-50 prior ablations with a single generator. Cache legal edges for replay."""
import argparse
import ast
import fcntl
import gc
from pathlib import Path
import traceback

import numpy as np
import torch
from safetensors.torch import load_model
from transformers import AutoTokenizer

from reproduction.common import HOME, ROOT, now, read_json, rows, sha256, write_json
from reproduction.guided_cache import Catalog, pack
from reproduction.un03_graph import Prior
from reproduction.unique_data import CATEGORY, INDEX, RUN as BASE, examples
from reproduction.unique_report import clusters, measure
from reproduction.unique_train import SEEDS, build_model, item_metrics

RUN = BASE.parent / "UN04"
CONTROLS = ("single", "multi", "continue")
POLICIES = ("binary", "ranking", "cf")
METHODS = CONTROLS + POLICIES
KEYS = ("HR@10", "NDCG@10", "HR@50")
MODES = ("plain", "product", "mix", "directed")
GRID = {"plain": [0.], "product": [.3, .6, 1.2], "mix": [.15, .35, .55],
        "directed": [.15, .35, .55]}


class Tree:
    def __init__(self, index, tokenizer, device):
        self.cat = c = Catalog(index)
        self.item_order = torch.tensor([c.items[str(i)] for i in range(len(index))], device=device)
        self.inverse = self.item_order.argsort()
        self.labels = [torch.as_tensor(z, device=device) for z in c.tokens(tokenizer)]
        self.parents = [torch.zeros_like(self.labels[0])] + [torch.as_tensor(z, device=device) for z in c.parents]
        self.multi = torch.as_tensor(c.multi, device=device)
        self.ambiguous = torch.as_tensor(c.ambiguous, device=device)
        self.device = device
        self.layout = {}

    def encode(self, model, prompts):
        # Score every legal edge once, masking out siblings. Beam pruning below
        # still happens before each expansion, never using a descendant's score.
        a, b, c = self.labels
        n, length = prompts.shape
        if length not in self.layout:
            parents = self.cat.parents[0][self.cat.ambiguous]
            mask, pos = pack(length, parents, len(a))
            self.layout[length] = mask.to(self.device), pos.to(self.device)
        mask, pos = self.layout[length]
        ids = torch.cat([prompts, a.expand(n, -1), b[self.ambiguous].expand(n, -1)], dim=1)
        h = model.model(input_ids=ids, attention_mask=mask, position_ids=pos,
                        use_cache=False).last_hidden_state
        output = []
        for state, label, row in (
                (h[:, length-1:length], a, self.parents[0]),
                (h[:, length:length+len(a)], b, self.parents[1]),
                (h[:, length+len(a):], c[self.multi],
                 torch.searchsorted(self.ambiguous, self.parents[2][self.multi]))):
            unique, inverse = label.unique(return_inverse=True)
            logits = torch.nn.functional.linear(state, model.lm_head.weight[unique])
            output.append(logits[:, row, inverse].float())
        return torch.cat(output, 1)

    def model_mass(self, raw):
        a, b, c = map(len, self.labels)
        last = raw.new_zeros((len(raw), c))
        last[:, self.multi] = raw[:, a+b:]
        levels = [raw[:, :a].log_softmax(1)]
        for current, parents in zip((raw[:, a:a+b], last), self.parents[1:]):
            ix = parents.expand(len(raw), -1)
            maxima = torch.full_like(levels[-1], -torch.inf)
            maxima.scatter_reduce_(1, ix, current, reduce="amax")
            shifted = current - maxima[:, parents]
            norm = torch.zeros_like(maxima).scatter_add_(1, ix, shifted.exp()).log()
            levels.append(shifted + (levels[-1]-norm)[:, parents])
        return levels

    def prior_mass(self, scores):
        # Graph temperature is fixed; the mixing weight is selected on validation.
        last = torch.as_tensor(scores, device=self.device)[:, self.inverse]
        mass = (last / .16).softmax(1)
        levels = [mass]
        for p, size in zip(reversed(self.parents[1:]), reversed(self.labels[:2])):
            mass = mass.new_zeros((len(mass), len(size))).scatter_add_(1, p.expand(len(mass), -1), mass)
            levels.append(mass)
        return [v.log() for v in reversed(levels)]

    def decode(self, values, width=50):
        active = None
        for level, (value, parents) in enumerate(zip(values, self.parents)):
            if level:
                value = value.masked_fill(~active[:, parents], -torch.inf)
            top, pos = value.topk(width, dim=1)
            active = torch.zeros_like(value, dtype=torch.bool).scatter_(1, pos, True)
        if not top.isfinite().all():
            raise ValueError("Beam escaped the SID catalog")
        return self.inverse[pos]


def combine(model, prior, mode, strength):
    if mode == "plain":
        return model
    if mode == "product":
        return [p+strength*q for p, q in zip(model, prior)]
    return [torch.logaddexp(p+np.log1p(-strength), q+np.log(strength)) for p, q in zip(model, prior)]


def graph_inputs(prior, split):
    histories = [ast.literal_eval(r["history_item_id"]) for r in rows(CATEGORY, split)]
    return [np.stack([prior.prior(x, corrected) for x in histories]) for corrected in (False, True)]


@torch.inference_mode()
def cache(model, tree, dataset, path):
    if path.exists():
        return np.load(path, mmap_mode="r", allow_pickle=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npy")
    groups = {}
    for i, e in enumerate(dataset):
        groups.setdefault(len(e.prompt), []).append(i)
    output = None
    for length, indices in sorted(groups.items()):
        for start in range(0, len(indices), 12):
            batch = indices[start:start+12]
            ids = torch.tensor([dataset[i].prompt for i in batch], device=tree.device)
            raw = tree.encode(model, ids)
            if not torch.isfinite(raw).all():
                raise ValueError("Invalid edge logit")
            if output is None:
                output = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16,
                                                   shape=(len(dataset), raw.shape[1]))
            output[batch] = raw.cpu().numpy()
    output.flush()
    del output
    tmp.replace(path)
    return np.load(path, mmap_mode="r", allow_pickle=False)


def predict(tree, raw, graph, recipes):
    groups = {k: [] for k in recipes}
    for start in range(0, len(raw), 256):
        sl = slice(start, start+256)
        p = tree.model_mass(torch.tensor(raw[sl], device=tree.device, dtype=torch.float32))
        q = [tree.prior_mass(g[sl]) for g in graph]
        for label, (kind, w) in recipes.items():
            mixed = combine(p, q[int(kind == "directed")], kind, w)
            groups[label].append(tree.decode(mixed).cpu().numpy())
    return {k: np.concatenate(v) for k, v in groups.items()}


def run_split(split, tree, model, dataset, graph, lock=None):
    all_scores = {}
    for method in METHODS:
        if split == "valid":
            recipes = {f"{kind}:{w}": (kind, w) for kind in MODES for w in GRID[kind]}
        else:
            recipes = {k: (k, lock["independent"][method][k]) for k in MODES}
            recipes.update({k+"_shared": (k, lock["shared"][k]) for k in MODES[1:]})
        scores = {label: [] for label in recipes}
        for s in SEEDS:
            name = f"{method}_{s}"
            folder = RUN / split / name
            checkpoint = BASE / name / "model.safetensors"
            if sha256(checkpoint) != read_json(BASE / "frozen.json")["models"][name]["sha256"]:
                raise RuntimeError(f"Model changed: {name}")
            progress(split, model=name)
            load_model(model, str(checkpoint))
            model.cuda()
            raw = cache(model, tree, dataset, folder / "scores.npy")
            outputs = predict(tree, raw, graph, recipes)
            for label, pred in outputs.items():
                scores[label].append(item_metrics(pred, dataset, len(tree.inverse)))
                np.save(folder / f"{label}.npy", pred.astype(np.int32))
            model.cpu()
            gc.collect()
            torch.cuda.empty_cache()
        all_scores[method] = scores
        write_json(RUN / f"{split}.json", all_scores)
    return all_scores


def select(scores):
    def choose(methods, k):
        def criteria(w):
            fields = [v for m in methods for v in scores[m][f"{k}:{w}"]]
            return tuple(np.mean([v[x] for v in fields]) for x in ("NDCG@10", "HR@10"))
        return max(GRID[k], key=criteria)
    independent = {m: {k: choose([m], k) for k in MODES} for m in METHODS}
    shared = {k: choose(METHODS, k) for k in MODES}
    def rank(m):
        vals = scores[m][f"directed:{shared['directed']}"]
        return tuple(np.mean([v[k] for v in vals]) for k in ("NDCG@10", "HR@10"))
    return dict(independent=independent, shared=shared, policy=max(POLICIES, key=rank),
                control=max(CONTROLS, key=rank), validation=sha256(RUN / "valid.json"),
                protocol=sha256(RUN / "protocol.json"))


def report(scores, lock, data):
    lines = ["# UN04 概率引导解码", "", "历史 Industrial 复测。以合法路径概率和图先验概率混合后逐层剪枝；"
             "缓存完整边分数用于离线复放，仍限制每层保留 50 个候选，但不是在线耗时基准。", "",
             f"验证选中的 GRPO：{lock['policy']}；监督对照：{lock['control']}。共享配方 {lock['shared']}。",
             "plain 无引导；product 乘积引导；mix 概率混合；directed 用方向修正图混合。"
             "shared 采用跨主干共享参数，其他行独立用验证集选参。", "",
             "| 主干 | 策略 | HR@10 | NDCG@10 | HR@50 |", "|---|---|---:|---:|---:|"]
    for m, table in scores.items():
        for k, entries in table.items():
            cols = []
            for metric in KEYS:
                a = [e[metric] for e in entries]
                cols.append(f"{np.mean(a):.5f} ± {np.std(a, ddof=1):.5f}")
            lines.append(f"| {m} | {k} | " + " | ".join(cols) + " |")
    gold = np.array([e.item for e in data])
    def values(m, k):
        return measure(np.stack([np.load(RUN / "test" / f"{m}_{s}" / f"{k}.npy")
                                 for s in SEEDS]), gold)
    p = lock["policy"]
    base = values(p, "directed_shared")
    diffs = {f"{p}/directed_shared vs {m}/directed_shared": base-values(m, "directed_shared") for m in CONTROLS}
    diffs.update({f"{p}/directed_shared vs {p}/{k}": base-values(p, k)
                  for k in ("plain", "product_shared", "mix_shared")})
    independent = values(p, "directed")
    diffs.update({f"{p}/directed vs {m}/directed": independent-values(m, "directed") for m in CONTROLS})
    stacked = np.stack(list(diffs.values()), axis=2)
    ci = clusters(stacked.mean(0).reshape(len(data), -1), [e.user for e in data]).reshape(2, len(diffs), 3)
    lines += ["", "## 用户配对差异", "", "区间仅覆盖用户重采样，未校正探索性多重比较。", ""]
    for j, (name, delta) in enumerate(diffs.items()):
        cols = [f"{k} {v:+.5f} [{ci[0,j,i]:+.5f}, {ci[1,j,i]:+.5f}]"
                for i, (k, v) in enumerate(zip(KEYS, delta.mean((0, 1))))]
        lines.append(f"- {name}：" + "；".join(cols))
    (HOME / "reports/UN04引导解码.md").write_text("\n".join(lines) + "\n")


def progress(status, **info):
    record = dict(status=status, at=now(), **info)
    write_json(RUN / "state.json", record)
    print(record, flush=True)


def worker():
    config = dict(grid=GRID, methods=list(METHODS), seeds=list(SEEDS), graph_temperature=.16,
                  goal="validation NDCG@10, HR@10 tie-break. No test-set selection.",
                  inputs={str(p): sha256(p) for p in (BASE / "frozen.json", INDEX, Path(__file__),
                          HOME / "un03_graph.py", HOME / "collaborative_signals.py", HOME / "guided_cache.py")})
    if read_json(RUN / "protocol.json", config) != config:
        raise RuntimeError("UN04 protocol changed")
    write_json(RUN / "protocol.json", config)
    tokenizer = AutoTokenizer.from_pretrained(BASE / "tokenizer", local_files_only=True)
    index = read_json(INDEX)
    tree = Tree(index, tokenizer, "cuda")
    prior = Prior(rows(CATEGORY, "train"), len(index))
    model = build_model(42, tokenizer).bfloat16().eval()
    valid = examples(tokenizer, index, "valid")
    lock = select(run_split("valid", tree, model, valid, graph_inputs(prior, "valid")))
    if read_json(RUN / "frozen.json", lock) != lock:
        raise RuntimeError("Frozen settings changed")
    write_json(RUN / "frozen.json", lock)
    test = examples(tokenizer, index, "test")
    scores = run_split("test", tree, model, test, graph_inputs(prior, "test"), lock)
    report(scores, lock, test)
    progress("completed")

if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    (HOME / "reports").mkdir(exist_ok=True)
    with (RUN / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            worker()
        except BaseException:
            progress("failed", error=traceback.format_exc())
            raise

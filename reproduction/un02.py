"""Matched UN02 ablations. UN01's frozen code and checkpoints stay immutable."""
import argparse
import copy
import fcntl
import gc
import math
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch
from transformers import get_cosine_schedule_with_warmup

from reproduction import unique_train as base
from reproduction.common import HOME, ROOT, now, read_json, sha256, write_json
from reproduction.hooks import emit
from reproduction.unique_data import RUN as PREVIOUS, TRAIN, Trie, batch_inputs
from reproduction.unique_reward import fold_id, group_advantages

RUN = PREVIOUS.parent / "UN02"
METHODS = ("binary_cf", "legal", "legal_pg", "teacher", "teacher_pg")
SEEDS = base.SEEDS
SETTINGS = dict(**base.CONFIG, teacher_topk=8, teacher_weight=.15, pg_weight=.3)
PAIRS = (("binary_cf", "binary"), ("binary_cf", "cf"), ("binary_cf", "continue"),
         ("binary_cf", "multi"), ("legal", "continue"), ("legal_pg", "legal"),
         ("teacher", "legal"), ("teacher_pg", "teacher"), ("teacher_pg", "legal_pg"),
         ("teacher_pg", "continue"), ("teacher_pg", "multi"), ("teacher_pg", "binary"))


def protocol():
    jobs = [dict(id=f"{name}_{seed}", method=name, seed=seed) for name in METHODS for seed in SEEDS]
    original = read_json(PREVIOUS / "protocol.json")
    for f, digest in original["inputs"].items():
        if sha256(ROOT / f) != digest:
            raise RuntimeError(f"Frozen source changed: {f}")
    sources = [Path(__file__), HOME / "un02_teacher.py", PREVIOUS / "protocol.json"]
    parents = {}
    for seed in SEEDS:
        p = PREVIOUS / f"multi_{seed}"
        parents[str(seed)] = sha256(p / "model.safetensors")
        if parents[str(seed)] != read_json(p / "completed.json")["best"]["sha256"]:
            raise RuntimeError("Bad SFT parent")
    config = dict(jobs=jobs, settings=SETTINGS, parents=parents, pairs=list(map(list, PAIRS)),
                  primary="item NDCG@10", secondary=["HR@10", "HR@50"],
                  decoding="temperature 1, Beam 50, no external prior",
                  scope="Industrial historical split; exploratory; confirm separately on fresh data",
                  inputs={str(p.relative_to(ROOT)): sha256(p) for p in sources})
    frozen = RUN / "protocol.json"
    if not frozen.exists():
        write_json(frozen, config)
    if config != read_json(frozen):
        raise ValueError("UN02 protocol mismatch")
    return jobs


def binary_cf_advantage(items, targets, folds, graphs):
    # On a hit, the only signal is the exact item. On a miss, use the UN01 CF rule.
    exact, _ = group_advantages(items, targets, folds, None, "binary")
    cf, metrics = group_advantages(items, targets, folds, graphs, "cf", SETTINGS["cf_weight"])
    hit = (items == targets[:, None]).any(1)
    cf[hit] = exact[hit]
    return cf, metrics


def path_loss(logps, paths):
    pieces = []
    for d, logp in enumerate(logps):
        codes = paths[:, :, d:d+1]
        pieces.append(logp.expand(-1, codes.size(1), -1).gather(2, codes).squeeze(2))
    return torch.stack(pieces, -1)


def objective(model, ref, trie, batch, mode, graphs, table, soft):
    device = model.device
    inputs = batch_inputs(batch, device)
    targets = np.array([e.item for e in batch])
    metrics = {}
    chunks = []
    use_pg = mode.endswith("_pg") or mode == "binary_cf"
    if use_pg:
        with torch.no_grad():
            items, rollout = trie.generate(model, inputs, SETTINGS["group"], sample=True)
            folds = np.array([fold_id(e.user) for e in batch])
            if mode == "binary_cf":
                adv, metrics = binary_cf_advantage(items.cpu().numpy(), targets, folds, graphs)
            else:
                adv, metrics = group_advantages(items.cpu().numpy(), targets, folds, None, "binary")
            advantage = torch.from_numpy(adv).to(device)
            ref_logps = list(trie.policy(ref, inputs, rollout))
            chunks.append(rollout)
    if mode != "binary_cf":
        # Append teacher-forced paths *after* generation; different branches cannot attend
        # to each other. Neither targets nor collaborative candidates enter the rollout.
        chunks.append(table[torch.as_tensor(targets, device=device)][:, None, :])
        if mode.startswith("teacher"):
            ids, weights = soft
            chunks.append(table[ids])
    paths = torch.cat(chunks, dim=1)
    logits = list(trie.policy(model, inputs, paths))
    taken = path_loss(logits, paths)
    offset = 0
    if use_pg:
        offset = SETTINGS["group"]
        sampled = taken[:, :offset]
        ratio = (sampled - sampled.detach()).exp()
        pg = -(ratio * advantage[:, :, None]).mean()
        kl = torch.stack([(p[:, :offset].exp() * (p[:, :offset]-q)).sum(-1).mean()
                          for p, q in zip(logits, ref_logps)]).mean()
        metrics["kl"] = kl.detach().item()
        if mode == "binary_cf":
            return pg + SETTINGS["beta"] * kl, metrics
    nll = -taken[:, offset:].mean(-1)
    ce = nll[:, 0]
    if mode.startswith("teacher"):
        diff = (weights * (nll[:, 1:] - ce[:, None])).sum(1)
        ce = ce + SETTINGS["teacher_weight"] * diff
    loss = ce.mean()
    metrics["legal_loss"] = loss.detach().item()
    if use_pg:
        loss = loss + SETTINGS["pg_weight"] * pg + SETTINGS["beta"] * kl
    return loss, metrics


def train(job, data, trie, table, teacher):
    tokenizer, index, train_set, valid, _, graphs = data
    method, seed = job["method"], job["seed"]
    folder = RUN / job["id"]
    folder.mkdir(exist_ok=True)
    os.environ["MINIONEREC_STAGE_DIR"] = str(folder)
    parent = PREVIOUS / f"multi_{seed}"
    best = dict(read_json(parent / "best.json"), step=0)
    model = base.build_model(seed, tokenizer)
    base.load_parent(model, parent / "model.safetensors")
    model.cuda()
    ref = (copy.deepcopy(model).requires_grad_(False).eval()
           if method.endswith("_pg") or method == "binary_cf" else None)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    size = SETTINGS["post_batch"]
    total = math.ceil(len(train_set) * SETTINGS["post_epochs"] / size)
    period = math.ceil(total / SETTINGS["evaluations"])
    opt = torch.optim.AdamW(model.parameters(), lr=SETTINGS["post_lr"], weight_decay=0., fused=True)
    schedule = get_cosine_schedule_with_warmup(opt, int(.03 * total), total)
    torch.manual_seed(seed)
    latest = RUN / "latest.pt"
    start, elapsed = 0, 0.
    if latest.exists():
        saved = torch.load(latest, map_location="cpu", weights_only=True, mmap=True)
        if saved["job"] == job:
            model.load_state_dict(saved["model"])
            opt.load_state_dict(saved["optimizer"])
            schedule.load_state_dict(saved["schedule"])
            start, elapsed = saved["step"], saved["elapsed"]
            best = read_json(folder / "best.json", saved["best"])
            torch.set_rng_state(saved["cpu_rng"])
            torch.cuda.set_rng_state(saved["gpu_rng"])
        del saved
    torch.cuda.reset_peak_memory_stats()
    emit("training", step=start, total_steps=total, parent=parent.name, effective_batch=size)
    indices, cache = range(len(train_set)), {}
    begin = time.monotonic()-elapsed
    for step in range(start+1, total+1):
        positions = base.batch_at(indices, seed, size, step-1, cache)
        batch = [train_set[i] for i in positions]
        soft = tuple(t[positions] for t in teacher) if method.startswith("teacher") else None
        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            loss, metrics = objective(model, ref, trie, batch, method, graphs, table, soft)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), .3, error_if_nonfinite=True)
        metrics.update(grad_norm=grad.item(), lr=opt.param_groups[0]["lr"])
        opt.step()
        schedule.step()
        emit("optimizer_step", step=step, metrics=metrics, elapsed_seconds=round(time.monotonic()-begin, 2),
             peak_gpu_gib=round(torch.cuda.max_memory_allocated()/base.GIB, 3))
        if step <= 3 or step % 50 == 0:
            print(now(), job["id"], step, metrics, flush=True)
        if step % period == 0 or step == total:
            opt.zero_grad(set_to_none=True)
            deployed = copy.deepcopy(model).bfloat16().eval()
            scores, predictions = base.evaluate(deployed, trie, valid, len(index))
            if base.key(scores) > base.key(best["metrics"]):
                best = base.save_best(folder, deployed, step, scores, predictions)
            del deployed
            emit("validation", step=step, valid=scores, best=best)
            print(now(), job["id"], "valid", step, scores, "best", best["step"], flush=True)
        if step == 4 or step % period == 0 or step == total:
            base.checkpoint(latest, job, step, model, opt, schedule, best, time.monotonic()-begin)
    if best["step"] == 0:
        for name in ("model.safetensors", "valid.npy"):
            if not (folder / name).exists():
                os.link(parent / name, folder / name)
        write_json(folder / "best.json", best)
    write_json(folder / "completed.json", dict(job=job, best=best, finished_at=now(), steps=total,
                                               elapsed_seconds=round(time.monotonic()-begin, 2)))


def worker():
    from reproduction.un02_teacher import build_teacher
    from reproduction.un_scorecard import register
    jobs = protocol()
    register()
    state = dict(total=len(jobs), completed=0, at=now(), status="starting")
    write_json(RUN / "state.json", state)
    try:
        torch.set_num_threads(3)
        data = base.load_data()
        tokenizer, index = data[:2]
        trie = Trie(index, tokenizer, "cuda")
        table = torch.tensor([[int(x[3:-1]) for x in index[str(i)]] for i in range(len(index))],
                             device="cuda")
        teacher = None
        for i, job in enumerate(jobs):
            folder = RUN / job["id"]
            done = read_json(folder / "completed.json")
            if done:
                if done["job"] != job or done["best"]["sha256"] != sha256(folder / "model.safetensors"):
                    raise ValueError("Invalid prior checkpoint")
                continue
            base.space(12)
            state.update(status="training", running=job["id"], at=now(), completed=i)
            write_json(RUN / "state.json", state)
            if job["method"].startswith("teacher") and teacher is None:
                ids, weights = build_teacher(TRAIN, len(index), topk=SETTINGS["teacher_topk"])
                if len(ids) != len(data[2]) or not np.isfinite(weights).all():
                    raise RuntimeError("Invalid teacher")
                teacher = (torch.as_tensor(ids, device="cuda", dtype=torch.long),
                           torch.as_tensor(weights, device="cuda", dtype=torch.float32))
            train(job, data, trie, table, teacher)
            gc.collect()
            torch.cuda.empty_cache()
        state.update(completed=len(jobs), status="evaluating", running=None, at=now())
        write_json(RUN / "state.json", state)
        from reproduction.un02_eval import finalize
        finalize(data, trie, jobs)
        state.update(status="completed", at=now())
        write_json(RUN / "state.json", state)
    except BaseException:
        state.update(status="failed", error=traceback.format_exc(), at=now())
        write_json(RUN / "state.json", state)
        raise

if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    (HOME / "reports").mkdir(exist_ok=True)
    with (RUN / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        worker()

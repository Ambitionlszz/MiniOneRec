"""UN06: short matched post-training from the strongest validation-only UN02 parent."""
import argparse
import copy
import fcntl
import gc
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers import get_cosine_schedule_with_warmup

from reproduction import hooks, unique_train as base
from reproduction.common import HOME, ROOT, now, read_json, sha256, write_json
from reproduction.un02 import RUN as PARENT, path_loss
from reproduction.un06_prior import build_prior
from reproduction.unique_data import INDEX, TRAIN, VALID, Trie, batch_inputs

RUN = PARENT.parent / "UN06"
SEEDS = base.SEEDS
METHODS = ("transfer_pg", "binary_pg", "transfer_ce", "hard_ce")
RATES = (1e-5, 3e-5)
CFG = dict(steps=128, eval_every=32, batch=128, group=32, layers=6, temperature=1.25,
           beta=.03, auxiliary=.35, warmup=8, k=16, beam=50, selection="valid NDCG@10, HR@10, earlier",
           effect_floor=.02, parent="UN02/teacher", test="single frozen historical Industrial replay")


def name(method, rate, seed):
    return f"{method}_{int(rate*1e6)}_{seed}"


def parent(seed):
    return PARENT / f"teacher_{seed}"


def jobs():
    return [dict(id=name(m, lr, s), method=m, lr=lr, seed=s)
            for lr in RATES for m in METHODS for s in SEEDS]


def register():
    sources = [Path(__file__), HOME / "un06_prior.py", HOME / "unique_train.py",
               HOME / "unique_data.py", HOME / "un02.py", HOME / "collaborative_signals.py",
               HOME / "unique_reward.py", PARENT / "frozen.json", TRAIN, VALID, INDEX]
    info = read_json(PARENT / "frozen.json")
    for s in SEEDS:
        files = [parent(s) / f for f in ("model.safetensors", "best.json", "valid.npy")]
        if sha256(files[0]) != info["weights"][f"teacher_{s}"]:
            raise RuntimeError("Unverified SFT parent")
        sources.extend(files)
    protocol = dict(config=CFG, jobs=jobs(), primary="transfer_pg vs transfer_ce and unchanged teacher",
                    other=["binary_pg vs hard_ce", "transfer_pg vs binary_pg", "transfer_pg vs hard_ce"],
                    inputs={str(p.relative_to(ROOT)): sha256(p) for p in sources})
    path = RUN / "protocol.json"
    if not path.exists():
        write_json(path, protocol)
    if read_json(path) != protocol:
        raise RuntimeError("Incompatible protocol")
    return protocol


class SamplingTrie(Trie):
    def distribution(self, model, state, parent_ids, depth):
        p = super().distribution(model, state, parent_ids, depth)
        return torch.log_softmax(p / CFG["temperature"], -1)


def strengths(hits, support, mode):
    # Bound the impact of weak similarities, even after within-group normalization.
    def normalize(v):
        return (v-v.mean(1, keepdim=True))/(v.std(1, keepdim=True)+1e-4)
    exact = normalize(hits.float())
    if mode == "binary_pg":
        return exact
    # Max-normalized graph scores are in [0,1]. Even a weak pair should not
    # outweigh a correct hit just because all the other scores are equal.
    spread = support.amax(1, keepdim=True)-support.amin(1, keepdim=True)
    return exact + CFG["auxiliary"] * spread * normalize(support)


def objective(model, ref, tree, batch, method, table, prior):
    inputs = batch_inputs(batch, model.device)
    labels = torch.tensor([v.item for v in batch], device=model.device)
    ids, weights = prior
    if method.endswith("_ce"):
        path = table[labels][:, None]
        if method == "transfer_ce":
            path = torch.cat([path, table[ids]], 1)
        nll = -path_loss(tree.policy(model, inputs, path), path).mean(2)
        value = nll[:, 0]
        if method == "transfer_ce":
            value = value + CFG["auxiliary"] * (weights * (nll[:, 1:]-value[:, None])).sum(1)
        return value.mean(), {"ce": value.detach().mean().item()}
    with torch.no_grad():
        items, path = tree.generate(model, inputs, CFG["group"], sample=True)
        hits = items == labels[:, None]
        scores = weights / weights.amax(1, keepdim=True).clamp_min(1e-8)
        support = ((items[:, :, None] == ids[:, None, :]) * scores[:, None, :]).sum(2)
        adv = strengths(hits, support, method)
        anchor = list(tree.policy(ref, inputs, path))
    dist = list(tree.policy(model, inputs, path))
    logp = path_loss(dist, path)
    # One optimizer update per fresh sample, so clipping is inactive at ratio 1.
    pg = -((logp-logp.detach()).exp() * adv[:, :, None]).mean()
    kl = torch.stack([(p.exp()*(p-q)).sum(-1).mean() for p, q in zip(dist, anchor)]).mean()
    metrics = dict(kl=kl.detach().item(), active=(adv.abs().amax(1)>0).float().mean().item(),
                   hits=hits.any(1).float().mean().item(),
                   distinct=(1+items.sort(1).values.diff(dim=1).ne(0).sum(1).float().mean().item())/items.size(1))
    return pg + CFG["beta"] * kl, metrics


def trainable(model):
    model.requires_grad_(False)
    model.model.layers[-CFG["layers"]:].requires_grad_(True)
    return {k: p for k, p in model.named_parameters() if p.requires_grad}


def restore_block(model, values):
    params = trainable(model)
    if params.keys() != values.keys():
        raise RuntimeError("Unexpected trainable block")
    with torch.no_grad():
        for k, p in params.items():
            if values[k].shape != p.shape:
                raise ValueError(k)
            p.copy_(values[k])


def train(job, data, model):
    train_rows, valid, plain, sampling, paths, prior = data
    folder = RUN / job["id"]
    folder.mkdir(exist_ok=True)
    os.environ["MINIONEREC_STAGE_DIR"] = str(folder)
    seed, method = job["seed"], job["method"]
    ref = copy.deepcopy(model).requires_grad_(False).eval() if method.endswith("_pg") else None
    params = trainable(model)
    opt = torch.optim.AdamW(params.values(), lr=job["lr"], weight_decay=0., fused=True)
    sched = get_cosine_schedule_with_warmup(opt, CFG["warmup"], CFG["steps"])
    torch.manual_seed(seed)
    start, last = 0, RUN / "resume.pt"
    best = dict(read_json(parent(seed) / "best.json"), step=0)
    if last.exists():
        ckpt = torch.load(last, weights_only=True, map_location="cpu", mmap=True)
        if ckpt["job"] == job:
            restore_block(model, ckpt["params"])
            opt.load_state_dict(ckpt["opt"])
            sched.load_state_dict(ckpt["sched"])
            torch.cuda.set_rng_state(ckpt["rng"])
            torch.set_rng_state(ckpt["cpu"])
            start, best = ckpt["step"], ckpt["best"]
        del ckpt
    begin = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    hooks.emit("training", step=start, total_steps=CFG["steps"], batch=CFG["batch"],
               trainable=sum(p.numel() for p in params.values()), parent=parent(seed).name)
    order = np.random.default_rng(seed).permutation(len(train_rows))
    for step in range(start+1, CFG["steps"]+1):
        model.train()
        opt.zero_grad(set_to_none=True)
        ix = order[(step-1)*CFG["batch"]:step*CFG["batch"]]
        batch = [train_rows[i] for i in ix]
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            loss, metrics = objective(model, ref, sampling, batch, method, paths, tuple(t[ix] for t in prior))
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params.values(), .3, error_if_nonfinite=True)
        metrics.update(grad=norm.item(), lr=opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
        hooks.emit("optimizer_step", step=step, metrics=metrics, seconds=time.monotonic()-begin,
                   peak_gib=torch.cuda.max_memory_allocated()/base.GIB)
        if step <= 3 or step % 16 == 0:
            print(now(), job["id"], step, metrics, flush=True)
        if step % CFG["eval_every"] == 0:
            base.space(3)
            opt.zero_grad(set_to_none=True)
            exported = copy.deepcopy(model).bfloat16().eval()
            scores, pred = base.evaluate(exported, plain, valid, len(paths))
            if base.key(scores) > base.key(best["metrics"]):
                tmp = folder / "layers.tmp"
                frozen = exported.state_dict()
                save_file({k: frozen[k].contiguous() for k in params}, str(tmp))
                tmp.replace(folder / "layers.safetensors")
                np.save(folder / "valid.npy", pred.astype(np.int32))
                best = dict(step=step, metrics=scores, sha256=sha256(folder / "layers.safetensors"))
                del frozen
            del exported
            hooks.emit("validation", step=step, valid=scores, best=best)
            print(now(), job["id"], "valid", step, scores, "best", best["step"], flush=True)
            tmp = last.with_suffix(".tmp")
            torch.save(dict(job=job, step=step, params={k: v.detach() for k, v in params.items()},
                            opt=opt.state_dict(), sched=sched.state_dict(), best=best,
                            cpu=torch.get_rng_state(), rng=torch.cuda.get_rng_state()), tmp)
            tmp.replace(last)
    if best["step"] == 0:
        np.save(folder / "valid.npy", np.load(parent(seed) / "valid.npy"))
    write_json(folder / "completed.json", dict(job=job, best=best, at=now(), seconds=time.monotonic()-begin))


def worker():
    queue = jobs()
    state = dict(status="preparing", at=now(), total=len(queue), completed=0)
    write_json(RUN / "state.json", state)
    try:
        torch.set_num_threads(3)
        register()
        tokenizer, index, train_rows, valid = base.load_data()[:4]
        ids, weights = build_prior(TRAIN, len(index), CFG["k"])
        if (not np.isfinite(weights).all() or len(ids) != len(train_rows) or
                ids.min() < 0 or ids.max() >= len(index)):
            raise ValueError("Bad OOF prior")
        torch.cuda.set_device(0)
        plain, sampling = [cls(index, tokenizer, "cuda") for cls in (Trie, SamplingTrie)]
        table = torch.tensor([[int(t[3:-1]) for t in index[str(i)]] for i in range(len(index))], device="cuda")
        prior = tuple(torch.as_tensor(x, device="cuda") for x in (ids, weights))
        data = train_rows, valid, plain, sampling, table, prior
        model = base.build_model(42, tokenizer)
        for i, job in enumerate(queue):
            folder = RUN / job["id"]
            if (folder / "completed.json").exists():
                continue
            base.space(3)
            state.update(status="training", at=now(), running=job["id"], completed=i)
            write_json(RUN / "state.json", state)
            if model is None:
                model = base.build_model(job["seed"], tokenizer)
            base.load_parent(model, parent(job["seed"]) / "model.safetensors")
            model.cuda()
            train(job, data, model)
            model = None
            gc.collect()
        state.update(status="validation", at=now(), completed=len(queue), running=None)
        write_json(RUN / "state.json", state)
        from reproduction.un06_eval import finalize
        finalize(tokenizer, index, valid, plain)
        state.update(status="completed", at=now())
        write_json(RUN / "state.json", state)
    except BaseException:
        state.update(status="failed", at=now(), error=traceback.format_exc())
        write_json(RUN / "state.json", state)
        raise

if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    (HOME / "reports").mkdir(exist_ok=True)
    with (RUN / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        worker()

"""UN01: matched next-item post-training and validation-only selection."""
from collections import Counter
import copy
import math
import os
import shutil
import time

import numpy as np
import torch
from safetensors.torch import load_model, save_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from reproduction.common import now, read_json, sha256, write_json
from reproduction.hooks import emit
from reproduction.unique_data import (BASE, INDEX, RUN, TOKENS, TRAIN, Trie, alignment,
                                      batch_inputs, ce_loss, examples)
from reproduction.unique_reward import build_cf, fold_id, group_advantages

SEEDS = (42, 2024, 3407)
METHODS = ("multi", "ranking", "cf", "binary", "continue", "single")
RL = {"ranking", "binary", "cf"}
CONFIG = dict(group=16, beam=50, cf_weight=.2, beta=.001, reference="fixed_same_seed_multi",
              sft_batch=1024, post_batch=64, sft_micro=128, sft_lr=3e-4, post_lr=1e-5,
              sft_epochs=10, post_epochs=2, eval_batch=64, evaluations=10,
              precision="fp32 master / bf16 autocast", selection="valid NDCG@10, HR@10, earlier",
              rollout="iid legal sampling with replacement, ranked by log probability")
GIB = 1024**3


def space(gib):
    if shutil.disk_usage(RUN).free < gib * GIB:
        raise OSError(f"Need {gib} GiB free for atomic checkpoint")


def build_model(seed, tokenizer):
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_pretrained(
        BASE, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa")
    model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    model.config.use_cache = False
    return model


def load_data():
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    if tokenizer.add_tokens(TOKENS) != len(TOKENS):
        raise RuntimeError("Unexpected base vocab")
    index = read_json(INDEX)
    if sha256(INDEX) != read_json(INDEX.with_name("audit.json"))["items_sha256"]:
        raise RuntimeError("Unverified SID mapping")
    train, valid = [examples(tokenizer, index, s) for s in ("train", "valid")]
    aux = alignment(tokenizer, index)
    if (len(train), len(valid), len(index)) != (36259, 4532, 3686):
        raise ValueError("Unexpected data release")
    if max(len(e.prompt) + len(e.answer) for e in train + aux + valid) > 512:
        raise ValueError("Input too long")
    return tokenizer, index, train, valid, aux, build_cf(TRAIN, len(index))


def item_metrics(candidates, data, item_count):
    targets = np.array([x.item for x in data])
    if (candidates.shape != (len(data), CONFIG["beam"]) or candidates.min() < 0 or
            candidates.max() >= item_count or not np.diff(np.sort(candidates, axis=1), axis=1).all()):
        raise ValueError("Illegal or duplicated item")
    hits = candidates == targets[:, None]
    metrics = {"rows": len(data), "coverage@10": len(np.unique(candidates[:, :10])) / item_count}
    for k in (5, 10, 50):
        metrics[f"HR@{k}"] = float(hits[:, :k].sum() / len(data))
        metrics[f"NDCG@{k}"] = float((hits[:, :k] / np.log2(np.arange(k)+2)).sum() / len(data))
    return metrics


@torch.no_grad()
def evaluate(model, trie, data, item_count, guidance=None):
    model.eval()
    out = []
    size = CONFIG["eval_batch"]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(data), size):
            batch = data[i:i+size]
            prior = None if guidance is None else guidance(i, i+len(batch))
            items, _ = trie.generate(model, batch_inputs(batch, model.device), CONFIG["beam"], prior=prior)
            out.append(items.cpu().numpy())
    candidates = np.concatenate(out)
    return item_metrics(candidates, data, item_count), candidates


def rl_loss(model, ref, trie, batch, mode, graphs):
    inputs = batch_inputs(batch, model.device)
    with torch.no_grad():
        items, path = trie.generate(model, inputs, CONFIG["group"], sample=True)
        advantage, metrics = group_advantages(
            items.cpu().numpy(), np.array([e.item for e in batch]),
            np.array([fold_id(e.user) for e in batch]), graphs, mode, CONFIG["cf_weight"])
        advantage = torch.from_numpy(advantage).to(model.device)
        reference = list(trie.policy(ref, inputs, path))
    # Same as the original trainer: a single on-policy update per rollout.
    # At the behavior policy the ratio is 1; clipping would not change its gradient.
    policy, kl = [], []
    for d, logp in enumerate(trie.policy(model, inputs, path)):
        log_taken = logp.expand(-1, path.size(1), -1).gather(2, path[:, :, d:d+1]).squeeze(2)
        policy.append(((log_taken - log_taken.detach()).exp() * advantage).mean())
        # The trie has <=256 legal choices, so the categorical KL is inexpensive.
        kl.append((logp.exp() * (logp - reference[d])).sum(-1).mean())
    divergence = torch.stack(kl).mean()
    metrics["kl"] = divergence.detach().item()
    return -torch.stack(policy).mean() + CONFIG["beta"] * divergence, metrics


def batch_at(data, seed, batch_size, step, cache):
    """Epoch permutations are independent of sampling RNG and resume points."""
    count = len(data)
    start = step * batch_size
    result = []
    while len(result) < batch_size:
        epoch, offset = divmod(start + len(result), count)
        if epoch not in cache:
            cache.clear()
            cache[epoch] = np.random.default_rng([seed, epoch]).permutation(count)
        result.extend(data[i] for i in cache[epoch][offset:offset+batch_size-len(result)])
    return result


def checkpoint(path, job, step, model, opt, schedule, best, elapsed):
    space(8)
    tmp = path.with_suffix(".tmp")
    torch.save(dict(job=job, step=step, model=model.state_dict(), optimizer=opt.state_dict(),
                    schedule=schedule.state_dict(), best=best, cpu_rng=torch.get_rng_state(),
                    gpu_rng=torch.cuda.get_rng_state(), elapsed=elapsed), tmp)
    tmp.replace(path)


def save_best(folder, model, step, scores, predictions):
    space(3)
    # Validate the exact BF16 deployment weights that are exported.
    temp = folder / "best.tmp"
    save_model(model, str(temp))
    path = folder / "model.safetensors"
    temp.replace(path)
    np.save(folder / "valid.npy", predictions.astype(np.int32))
    best = dict(step=step, metrics=scores, sha256=sha256(path))
    write_json(folder / "best.json", best)
    return best


def key(metrics):
    return metrics["NDCG@10"], metrics["HR@10"]


def load_parent(model, path):
    # Safetensors checks dtype as well as shape. Exports are BF16; train in FP32.
    load_model(model.bfloat16(), str(path), strict=True)
    model.float()


def train_job(job, data, trie, model=None):
    name, seed = job["method"], job["seed"]
    tokenizer, index, train, valid, aux, graphs = data
    folder = RUN / job["id"]
    folder.mkdir(exist_ok=True)
    os.environ["MINIONEREC_STAGE_DIR"] = str(folder)
    post = name in RL or name == "continue"
    parent = RUN / f"multi_{seed}"
    if model is None:
        model = build_model(seed, tokenizer)
    if post:
        path = parent / "model.safetensors"
        if sha256(path) != read_json(parent / "completed.json")["best"]["sha256"]:
            raise RuntimeError("Missing or invalid parent model")
        load_parent(model, path)
    model.cuda()
    ref = copy.deepcopy(model).requires_grad_(False).eval() if name in RL else None
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    dataset = train + aux if name == "multi" else train
    batch_size = CONFIG["post_batch" if post else "sft_batch"]
    total = (math.ceil(len(train) * CONFIG["post_epochs"] / batch_size) if post else
             math.ceil((len(train)+len(aux)) * CONFIG["sft_epochs"] / batch_size))
    period = max(1, math.ceil(total / CONFIG["evaluations"]))
    lr = CONFIG["post_lr" if post else "sft_lr"]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0., fused=True)
    schedule = get_cosine_schedule_with_warmup(opt, int(.03 * total) if post else 20, total)
    start, elapsed, best = 0, 0., None
    torch.manual_seed(seed)
    latest = RUN / "latest.pt"
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True, mmap=True)
        if state["job"] == job:
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            schedule.load_state_dict(state["schedule"])
            torch.set_rng_state(state["cpu_rng"])
            torch.cuda.set_rng_state(state["gpu_rng"])
            start, elapsed = state["step"], state["elapsed"]
            best = read_json(folder / "best.json", state["best"])
        del state
    torch.cuda.reset_peak_memory_stats()
    emit("training", step=start, total_steps=total, effective_batch=batch_size, samples=len(dataset),
         parent=parent.name if post else None)
    begin = time.monotonic() - elapsed
    cache = {}
    if post and not best:
        # Allow all four post-training methods the same zero-step fallback.
        b = read_json(parent / "best.json")
        best = dict(b, step=0)
    for step in range(start+1, total+1):
        model.train()
        batch = batch_at(dataset, seed, batch_size, step-1, cache)
        opt.zero_grad(set_to_none=True)
        metrics = Counter()
        used_lr = opt.param_groups[0]["lr"]
        if name in RL:
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                loss, details = rl_loss(model, ref, trie, batch, name, graphs)
            loss.backward()
            metrics.update(details)
        else:
            batch.sort(key=lambda e: len(e.prompt)+len(e.answer))
            tokens = sum(len(e.answer) for e in batch)
            for i in range(0, len(batch), CONFIG["sft_micro"]):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = ce_loss(model, batch[i:i+CONFIG["sft_micro"]]) / tokens
                loss.backward()
                metrics["loss"] += loss.detach().item()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), .3 if name in RL else 1.,
                                               error_if_nonfinite=True)
        opt.step()
        schedule.step()
        metrics.update(dict(grad_norm=grad.item(), lr=used_lr))
        elapsed = time.monotonic() - begin
        emit("optimizer_step", step=step, total_steps=total, metrics=dict(metrics),
             elapsed_seconds=round(elapsed, 2), peak_gpu_gib=round(torch.cuda.max_memory_allocated()/GIB, 3))
        if step <= 3 or step % 25 == 0:
            print(now(), job["id"], step, "/", total, dict(metrics), flush=True)
        if step % period == 0 or step == total:
            opt.zero_grad(set_to_none=True)
            exported = copy.deepcopy(model).to(dtype=torch.bfloat16).eval()
            scores, predictions = evaluate(exported, trie, valid, len(index))
            if best is None or key(scores) > key(best["metrics"]):
                best = save_best(folder, exported, step, scores, predictions)
            del exported
            emit("validation", step=step, valid=scores, best=best)
            print(now(), job["id"], "valid", step, scores, "best", best["step"], flush=True)
        if step == 4 or step % period == 0 or step == total:
            checkpoint(latest, job, step, model, opt, schedule, best, time.monotonic() - begin)
    if not best["step"]:
        for fname in ("model.safetensors", "valid.npy"):
            if not (folder / fname).exists():
                os.link(parent / fname, folder / fname)
        write_json(folder / "best.json", best)
    result = dict(job=job, best=best, finished_at=now(), steps=total,
                  elapsed_seconds=round(time.monotonic()-begin, 2))
    write_json(folder / "completed.json", result)
    return result

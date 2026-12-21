"""Single-item prompts for training only. Full-history validation gates any test use."""
import argparse
import ast
from dataclasses import replace
import fcntl
import gc
from pathlib import Path
import traceback

import numpy as np
import torch

from reproduction import un06 as trainer, un06_eval as evaluation
from reproduction.common import HOME, ROOT, now, read_json, rows, sha256, write_json
from reproduction.unique_data import CATEGORY, INDEX, TRAIN, VALID, Trie, encode, query

RUN = trainer.RUN.parent / "UN07"
METHODS = trainer.METHODS
RATES = (5e-6, 1e-5)
CFG = dict(trainer.CFG, train_history=1, prior_history="full, training side only",
           steps=64, warmup=4, eval_every=16, batch=128, temperature=1., auxiliary=.35,
           beta=.03, group=32)


def setup():
    # Use UN06's unchanged training loop in this dedicated process with a new
    # output namespace. Never update the previous run's files or configuration.
    trainer.RUN = evaluation.RUN = RUN
    trainer.RATES = evaluation.RATES = RATES
    trainer.CFG = CFG
    jobs = trainer.jobs()
    info = dict(settings=CFG, jobs=jobs, source={str(p.relative_to(ROOT)): sha256(p) for p in
                (Path(__file__), HOME / "un06.py", HOME / "un06_eval.py", HOME / "un06_prior.py",
                 HOME / "unique_train.py", HOME / "unique_data.py", TRAIN, INDEX, VALID,
                 trainer.PARENT / "frozen.json")}, primary="transfer_pg",
                gate=">=2% validation NDCG vs teacher and transfer_ce, no HR@10/50 decline, positive NDCG CI",
                historical_split=True)
    dest = RUN / "protocol.json"
    if not dest.exists():
        write_json(dest, info)
    if read_json(dest) != info:
        raise RuntimeError("UN07 protocol mismatch")
    return jobs


def last_only(tokenizer, index, original):
    codes = ["".join(index[str(i)]) for i in range(len(index))]
    queries = [query([i], codes) for i in range(len(codes))]
    tokens = encode(tokenizer, queries)
    short = []
    records = rows(CATEGORY, "train")
    if len(records) != len(original):
        raise RuntimeError("Training order changed")
    for row, sample in zip(records, original):
        if (sample.user, sample.item) != (row["user_id"], int(row["item_id"])):
            raise ValueError("Training labels reordered")
        last = int(ast.literal_eval(row["history_item_id"])[-1])
        short.append(replace(sample, prompt=tokens[last]))
    return short


def clears_gate(stats):
    for c in ("transfer_ce", "teacher"):
        delta = stats[f"transfer_pg vs {c}"]
        if (delta["NDCG@10"]["relative_pct"] < 100*CFG["effect_floor"] or
                delta["NDCG@10"]["ci95"][0] <= 0 or
                any(delta[k]["absolute"] < 0 for k in ("HR@10", "HR@50"))):
            return False
    return True


def finish(tokenizer, index, valid, trie):
    picks = evaluation.select(valid, len(index))
    summary = {}
    for split in ("valid", "test"):
        data = valid if split == "valid" else examples_for_test(tokenizer, index)
        preds, metrics = {}, {}
        for method in ("teacher", *METHODS):
            preds[method], metrics[method] = [], []
            for seed in trainer.SEEDS:
                if method == "teacher":
                    file = (trainer.parent(seed) / "valid.npy" if split == "valid" else
                            trainer.PARENT / "test" / f"teacher_{seed}.npy")
                else:
                    folder = RUN / trainer.name(method, picks[method]["lr"], seed)
                    file = folder / f"{split}.npy"
                    if split == "test" and not file.exists():
                        model = evaluation.model_for(seed, tokenizer, folder).cuda()
                        _, pred = trainer.base.evaluate(model, trie, data, len(index))
                        tmp = file.with_suffix(".tmp.npy")
                        np.save(tmp, pred.astype(np.int32))
                        tmp.replace(file)
                        del model
                pred = np.load(file, allow_pickle=False)
                preds[method].append(pred)
                metrics[method].append(trainer.base.item_metrics(pred, data, len(index)))
        contrasts = evaluation.contrasts(preds, data)
        summary[split] = dict(scores=metrics, contrasts=contrasts)
        if split == "valid":
            lock = dict(picks=picks, protocol=sha256(RUN / "protocol.json"), passed=clears_gate(contrasts))
            if read_json(RUN / "selection.json", lock) != lock:
                raise RuntimeError("Refusing to change locked validation")
            write_json(RUN / "selection.json", lock)
            if not lock["passed"]:
                break
    write_json(RUN / "results.json", summary)
    return "test" in summary


def examples_for_test(tokenizer, index):
    lock = read_json(RUN / "selection.json")
    if not lock["passed"] or lock["protocol"] != sha256(RUN / "protocol.json"):
        raise RuntimeError("Validation gate not met")
    return evaluation.examples(tokenizer, index, "test")


def worker():
    jobs = setup()
    state = dict(status="preparing", at=now(), total=len(jobs), completed=0)
    write_json(RUN / "state.json", state)
    try:
        torch.set_num_threads(3)
        tokenizer, index, original, valid = trainer.base.load_data()[:4]
        train = last_only(tokenizer, index, original)
        ids, weights = trainer.build_prior(TRAIN, len(index), CFG["k"])
        for seed in trainer.SEEDS:
            if sha256(trainer.parent(seed) / "model.safetensors") != read_json(
                    trainer.PARENT / "frozen.json")["weights"][f"teacher_{seed}"]:
                raise ValueError("Invalid parent")
        model = trainer.base.build_model(42, tokenizer)
        torch.cuda.set_device(0)
        plain = Trie(index, tokenizer, "cuda")
        table = torch.tensor([[int(t[3:-1]) for t in index[str(i)]] for i in range(len(index))],
                             device="cuda")
        data = train, valid, plain, plain, table, tuple(torch.as_tensor(v, device="cuda") for v in (ids, weights))
        for i, job in enumerate(jobs):
            if (RUN / job["id"] / "completed.json").exists():
                continue
            state.update(status="training", completed=i, at=now(), running=job["id"])
            write_json(RUN / "state.json", state)
            trainer.base.space(3)
            if model is None:
                model = trainer.base.build_model(job["seed"], tokenizer)
            trainer.base.load_parent(model, trainer.parent(job["seed"]) / "model.safetensors")
            model.cuda()
            trainer.train(job, data, model)
            model = None
            gc.collect()
        state.update(status="validation", completed=len(jobs), at=now(), running=None)
        write_json(RUN / "state.json", state)
        passed = finish(tokenizer, index, valid, plain)
        state.update(status="completed", test_evaluated=passed, at=now())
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

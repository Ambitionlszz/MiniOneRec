"""Launch or resume UN01 on the first visible CUDA device."""
import argparse
import fcntl
import gc
import traceback

from reproduction.common import HOME, ROOT, now, read_json, sha256, write_json

RUN = HOME / "experiments/industrial/UN01"
STATE = RUN / "state.json"


def worker():
    import torch
    from reproduction.unique_data import BASE, INDEX, META, TRAIN, VALID, Trie, batch_inputs
    from reproduction.unique_train import (CONFIG, METHODS, SEEDS, build_model, load_data,
                                           space, train_job)
    jobs = [dict(id=f"{method}_{seed}", method=method, seed=seed)
            for method in METHODS for seed in SEEDS]
    pending = [job for job in jobs if not (RUN / job["id"] / "completed.json").exists()]
    state = dict(status="preparing", at=now(), jobs=jobs,
                 total=len(jobs),
                 completed=len(jobs)-len(pending))
    write_json(STATE, state)
    try:
        paths = [INDEX, META, TRAIN, VALID, BASE / "model.safetensors", BASE / "tokenizer.json",
                 BASE / "config.json", BASE / "tokenizer_config.json",
                 *[HOME / f"unique_{s}.py" for s in ("data", "train", "reward", "index")]]
        protocol = dict(config=CONFIG, jobs=jobs, unit="item_id",
                        inputs={str(p.relative_to(ROOT)): sha256(p) for p in paths})
        if read_json(RUN / "protocol.json", protocol) != protocol:
            raise RuntimeError("Incompatible code/data for UN01")
        space(9)
        torch.set_num_threads(3)
        data = load_data()
        model = build_model(pending[0]["seed"] if pending else 42, data[0])
        torch.cuda.set_device(0)
        trie = Trie(data[1], data[0], "cuda")
        torch.cuda.synchronize()
        print(now(), "ready", state, flush=True)
        model.cuda().eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            batch = [data[2][0], max(data[2], key=lambda e: len(e.prompt))]
            inputs = batch_inputs(batch, "cuda")
            items, paths = trie.generate(model, inputs, 50)
            hidden = trie.hidden(model, inputs, paths[:, :, :2])
            for i, example in enumerate(batch):
                seq = example.prompt + [int(trie.tokens[d, paths[i, 0, d]]) for d in (0, 1)]
                check = model.model(input_ids=torch.tensor([seq], device="cuda")).last_hidden_state[0, -3:]
                packed = torch.stack([h[i, 0] for h in hidden])
                sim = torch.nn.functional.cosine_similarity(check.float(), packed.float())
                if sim.min().item() < .995 or len(set(items[i].tolist())) != 50:
                    raise RuntimeError(f"Packed inference diverged: {sim}")
        write_json(RUN / "protocol.json", protocol)
        data[0].save_pretrained(RUN / "tokenizer")
        for i, job in enumerate(pending):
            state.update(status="training", running=job["id"], at=now())
            write_json(STATE, state)
            result = train_job(job, data, trie, model if not i else None)
            model = None
            gc.collect()
            torch.cuda.empty_cache()
            state.update(completed=state["completed"]+1, last=result, at=now())
            write_json(STATE, state)
        state.update(status="trained", running=None, at=now())
        write_json(STATE, state)
        # The evaluator reads the frozen list, never ranking test-set trials for selection.
        from reproduction.unique_eval import finalize
        finalize(data, trie, jobs)
        state.update(status="completed", at=now())
        write_json(STATE, state)
    except BaseException:
        state.update(status="failed", error=traceback.format_exc(), at=now())
        write_json(STATE, state)
        raise

if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    (HOME / "reports").mkdir(exist_ok=True)
    with (RUN / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        worker()

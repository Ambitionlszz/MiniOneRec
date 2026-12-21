"""Matched RQ-VAE runs with train-only collaborative alignment, inspired by LETTER."""
import ast
import csv
from pathlib import Path
import random
import shutil

import numpy as np
import torch
from torch.nn import functional as F

from reproduction.common import audit, now, read_json, rows, sha256, write_json, SUFFIX
from reproduction.hooks import emit


def remap(source, destination, category, index):
    destination = Path(destination)
    write_json(destination / "index" / f"{category}.index.json", index)
    meta_file = Path(source) / "index" / f"{category}.item.json"
    shutil.copyfile(meta_file, destination / "index" / meta_file.name)
    for split in ("train", "valid", "test"):
        samples = rows(category, split, source)
        for sample in samples:
            sample["history_item_sid"] = repr(["".join(index[str(item)]) for item in ast.literal_eval(sample["history_item_id"])])
            sample["item_sid"] = "".join(index[str(sample["item_id"])])
        path = destination / split / f"{category}{SUFFIX}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(samples[0]))
            writer.writeheader()
            writer.writerows(samples)
    meta = read_json(meta_file)
    info = destination / "info" / f"{category}{SUFFIX}.txt"
    info.parent.mkdir(parents=True, exist_ok=True)
    info.write_text("".join(f"{''.join(code)}\t{str(meta[item].get('title', item)).replace(chr(9), ' ').replace(chr(10), ' ')}\t{item}\n"
                            for item, code in index.items()))
    return audit(category, destination)


def prefix_neighbor_agreement(codes, features):
    norms = np.linalg.norm(features, axis=1)
    valid = norms > 1e-8
    similarities = features @ features.T
    np.fill_diagonal(similarities, -np.inf)
    neighbors = np.argsort(similarities, axis=1, kind="stable")[:, -20:]
    return {f"teacher_top20_prefix@{level}": float(np.mean(np.all(codes[valid, None, :level] == codes[neighbors[valid], :level], axis=2)))
            for level in (1, 2, 3)}


def resolve_collisions(codes, residuals, codebook):
    from scipy.optimize import linear_sum_assignment
    codes = codes.copy()
    prefixes = {}
    for row, code in enumerate(codes):
        prefixes.setdefault(tuple(code[:2]), []).append(row)
    for group in prefixes.values():
        if len({int(codes[row, 2]) for row in group}) == len(group):
            continue
        if len(group) > len(codebook):
            raise ValueError("An SID prefix exceeds the capacity of the last codebook")
        costs = ((residuals[group, None, :] - codebook[None, :, :]) ** 2).sum(axis=2)
        items, assigned_codes = linear_sum_assignment(costs)
        codes[np.asarray(group)[items], 2] = assigned_codes
    return codes


def run(task, *, root, source, embeddings, category, original_export=False):
    from rq.models.rqvae import RQVAE
    RUN, DATA, EMB, CATEGORY = root, source, embeddings, category
    directory = RUN / task["id"] / "train"
    alpha = float(task["alignment_weight"])
    directory.mkdir(parents=True, exist_ok=True)
    random.seed(2024)
    np.random.seed(2024)
    torch.manual_seed(2024)
    vectors = np.load(EMB / f"{CATEGORY}.npy")
    order = read_json(EMB / "item_order.json")
    teacher = np.load(RUN / "inputs/collaborative/features.npy")
    metadata = read_json(RUN / "inputs/collaborative/metadata.json")
    if order != metadata["item_order"] or len(vectors) != len(teacher):
        raise ValueError("Collaborative teacher and content vectors are misaligned")
    model = RQVAE(in_dim=vectors.shape[1], num_emb_list=[256] * 3, e_dim=32,
                  layers=[2048, 1024, 512, 256, 128, 64], dropout_prob=0., bn=False,
                  loss_type="mse", quant_loss_weight=1., beta=.25, kmeans_init=True,
                  kmeans_iters=100, sk_epsilons=[0.] * 3, sk_iters=50).cuda()
    projection = torch.nn.Linear(32, teacher.shape[1], bias=False).cuda() if alpha or not original_export else None
    parameters = list(model.parameters()) + (list(projection.parameters()) if projection is not None else [])
    optimizer = torch.optim.AdamW(parameters, lr=1e-3, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1., step / 50))
    content = torch.as_tensor(vectors, dtype=torch.float32, device="cuda")
    targets = torch.as_tensor(teacher, device="cuda")
    eligible = targets.norm(dim=1) > 1e-8
    valid_items = eligible.nonzero().flatten()
    if len(valid_items) < 256:
        raise ValueError("Too few train-supported items for collaborative alignment")
    valid_targets = targets[valid_items]
    epochs = int(task.get("epochs", 10000))
    configuration = {"at": now(), "alpha": alpha, "temperature": .1, "epochs": epochs,
                     "contrastive_items_per_update": 512, "seed": 2024,
                     "selection": "Lowest raw collision rate, identical to S02 control",
                     "teacher_train_only": True, "teacher_train_sha256": metadata["train_sha256"],
                     "original_export": original_export,
                     "embedding_sha256": sha256(EMB / f"{CATEGORY}.npy")}
    write_json(directory / "effective_config.json", configuration)
    best, start = float("inf"), 0
    latest = directory / "latest.pt"
    if latest.exists():
        checkpoint = torch.load(latest, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        if projection is not None:
            projection.load_state_dict(checkpoint["projection"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        for layer in model.rq.vq_layers:
            layer.initted = True
        torch.set_rng_state(checkpoint["rng"])
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        np.random.set_state(checkpoint["numpy_rng"])
        random.setstate(checkpoint["python_rng"])
        best, start = checkpoint["best"], checkpoint["step"]
    for step in range(start, epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        order_gpu = torch.randperm(len(content), device="cuda")
        batch = content[order_gpu]
        encoded = model.encoder(batch)
        quantized, quantization_loss, _ = model.rq(encoded, use_sk=True)
        reconstruction = model.decoder(quantized)
        base_loss, mse = model.compute_loss(reconstruction, quantization_loss, xs=batch)
        alignment = base_loss.new_zeros(())
        if projection is not None:
            valid_positions = eligible[order_gpu].nonzero().flatten()[:512]
            logits = F.normalize(projection(quantized[valid_positions]), dim=1) @ valid_targets.T / .1
            labels = torch.searchsorted(valid_items, order_gpu[valid_positions])
            alignment = F.cross_entropy(logits, labels)
        loss = base_loss + alpha * alignment
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite collaborative quantization loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.)
        optimizer.step()
        scheduler.step()
        if (step + 1) % 50 == 0:
            model.eval()
            with torch.no_grad():
                codes = model.get_indices(content, use_sk=False).cpu().numpy()
            collision = 1. - len({tuple(code) for code in codes}) / len(codes)
            emit("optimizer_step", step=step + 1, total_steps=epochs, optimizer_updates=step + 1,
                 metrics={"loss": loss.item(), "reconstruction": mse.item(), "alignment": alignment.item(), "collision": collision})
            if collision < best:
                best = collision
                torch.save(model.state_dict(), directory / "best.tmp")
                (directory / "best.tmp").replace(directory / "best.pt")
            checkpoint = {"step": step + 1, "best": best, "model": model.state_dict(),
                          "projection": projection.state_dict() if projection is not None else None, "optimizer": optimizer.state_dict(),
                          "scheduler": scheduler.state_dict(), "rng": torch.get_rng_state(),
                          "cuda_rng": torch.cuda.get_rng_state_all(), "numpy_rng": np.random.get_state(),
                          "python_rng": random.getstate()}
            temporary = directory / "latest.tmp"
            torch.save(checkpoint, temporary)
            temporary.replace(latest)
    model.load_state_dict(torch.load(directory / "best.pt", weights_only=True))
    model.eval()
    with torch.no_grad():
        codes = model.get_indices(content, use_sk=False).cpu().numpy()
        reconstruction, quantization_loss, _ = model(content, use_sk=False)
        _, mse = model.compute_loss(reconstruction, quantization_loss, xs=content)
        model.rq.vq_layers[-1].sk_epsilon = .003
        for _ in range(20):
            groups = {}
            for i, code in enumerate(codes):
                groups.setdefault(tuple(code), []).append(i)
            collisions = [group for group in groups.values() if len(group) > 1]
            if not collisions:
                break
            for group in collisions:
                codes[group] = model.get_indices(content[group], use_sk=True).cpu().numpy()
        before_resolution = len(codes) - len({tuple(code) for code in codes})
        if not original_export:
            encoded = model.encoder(content)
            for level in range(2):
                encoded -= model.rq.vq_layers[level].embedding(torch.as_tensor(codes[:, level], device="cuda"))
            codes = resolve_collisions(codes, encoded.cpu().numpy(), model.rq.vq_layers[-1].embedding.weight.cpu().numpy())
    index = {item: [f"<{prefix}_{int(code)}>" for prefix, code in zip("abc", codes[i])] for i, item in enumerate(order)}
    destination = RUN / task["id"] / "data"
    report = remap(DATA, destination, CATEGORY, index)
    result = {"data": str(destination), "items": len(index), "unique_sids": len({tuple(code) for code in codes}),
              "best_raw_collision": best, "reconstruction_mse": float(mse),
              "collisions_before_final_assignment": before_resolution,
              "codebook_used": [len(np.unique(codes[:, level])) for level in range(3)],
              "collision_policy": "original_sinkhorn" if original_export else "Identical minimum-distance one-to-one third-level assignment for all variants",
              **prefix_neighbor_agreement(codes, teacher)}
    write_json(directory / "data_audit.json", report)
    write_json(directory / "result.json", result)
    emit("training_finished", step=epochs, total_steps=epochs, result=result)
    return result

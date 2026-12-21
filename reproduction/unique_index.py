"""Export the Industrial R0 checkpoint's prefix-preserving unique SIDs on CPU."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from reproduction.collaborative_quantization import resolve_collisions
from reproduction.common import read_json, sha256
from rq.models.rqvae import RQVAE


ROOT = Path(__file__).resolve().parent / "experiments/industrial"
SOURCE = ROOT / "IB01_20261215"
OUTPUT = ROOT / "UN01/index"
EMBEDDING = SOURCE / "inputs/embedding/Industrial_and_Scientific.npy"
ORDER = SOURCE / "inputs/embedding/item_order.json"
WEIGHTS = SOURCE / "R0/train/best.pt"
OLD_INDEX = SOURCE / "R0/data/index/Industrial_and_Scientific.index.json"


def tokens(code):
    return [f"<{level}_{value}>" for level, value in zip("abc", code)]


def align(vectors, order, old_index):
    ids = list(map(str, order))
    if len(ids) != len(vectors) or len(set(ids)) != len(ids) or set(ids) != set(old_index):
        raise ValueError("Embedding rows, item IDs and R0 index do not match")
    rows = sorted(range(len(ids)), key=lambda i: int(ids[i]))
    ids = [ids[i] for i in rows]
    old = np.array([[int(token[3:-1]) for token in old_index[item]] for item in ids], dtype=np.int64)
    if (old.shape != (len(ids), 3) or np.any((old < 0) | (old >= 256))
            or any(tokens(code) != old_index[item] for item, code in zip(ids, old))):
        raise ValueError("Invalid R0 SID")
    return ids, torch.as_tensor(vectors[rows], dtype=torch.float32, device="cpu"), old


def assign(raw, residuals, codebook):
    max_group = max(Counter(map(tuple, raw[:, :2])).values())
    if max_group > len(codebook):
        raise ValueError("Prefix group exceeds final codebook capacity")
    new = resolve_collisions(raw, residuals, codebook)
    if not np.array_equal(raw[:, :2], new[:, :2]):
        raise ValueError("Assignment changed a prefix")
    if np.any((new[:, 2] < 0) | (new[:, 2] >= len(codebook))):
        raise ValueError("Assigned code outside final codebook")
    if len(set(map(tuple, new))) != len(raw):
        raise ValueError("Assignment is not globally one-to-one")
    return new, max_group


@torch.inference_mode()
def metrics(model, content, raw, codes):
    counts = Counter(map(tuple, codes))
    # Decode the actual stored codes, including any reassigned last-level entries.
    latent = sum(layer.embedding(torch.from_numpy(codes[:, i]))
                 for i, layer in enumerate(model.rq.vq_layers))
    return {
        "unique_sids": len(counts),
        "collision_items": sum(n for n in counts.values() if n > 1),
        "changed_from_raw": int(np.any(codes != raw, axis=1).sum()),
        "decoded_mse": F.mse_loss(model.decoder(latent), content).item(),
    }


def publish(directory, index, audit):
    def encode(value):
        return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()

    data = encode(index)
    report = {**audit, "items_sha256": hashlib.sha256(data).hexdigest()}
    files = {directory / "items.json": data, directory / "audit.json": encode(report)}
    directory.mkdir(parents=True, exist_ok=True)
    missing = []
    for path, payload in files.items():
        if not path.exists():
            missing.append(path)
        elif path.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite different result: {path}")
    for path in missing:
        with path.open("xb") as stream:
            stream.write(files[path])
    return report


@torch.inference_mode()
def export(*, strict_reference=False):
    inputs = {str(p.relative_to(ROOT)): sha256(p) for p in (EMBEDDING, ORDER, WEIGHTS, OLD_INDEX)}
    ids, content, old = align(np.load(EMBEDDING, allow_pickle=False), read_json(ORDER), read_json(OLD_INDEX))
    model = RQVAE(in_dim=content.shape[1], num_emb_list=[256] * 3, e_dim=32,
                  layers=[2048, 1024, 512, 256, 128, 64], dropout_prob=0., bn=False,
                  loss_type="mse", quant_loss_weight=1., beta=.25, kmeans_init=True,
                  kmeans_iters=100, sk_epsilons=[0.] * 3, sk_iters=50)
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    model.eval()
    residual = model.encoder(content)
    _, _, indices = model.rq(residual, use_sk=False)
    layers = model.rq.vq_layers
    for i in range(2):
        residual = residual - layers[i].embedding(indices[:, i])
    raw = indices.numpy()
    book = layers[2].embedding.weight.numpy()
    new, max_group = assign(raw, residual.numpy(), book)
    results = {name: metrics(model, content, raw, codes)
               for name, codes in (("raw", raw), ("old", old), ("new", new))}
    observed = (len(ids), results["raw"]["unique_sids"], results["new"]["unique_sids"],
                results["new"]["changed_from_raw"])
    if strict_reference and observed != (3686, 3406, 3686, 294):
        raise ValueError(f"Unexpected Industrial R0 counts: {observed}")
    index = {item: tokens(code) for item, code in zip(ids, new)}
    return publish(OUTPUT, index, {
        "inputs_sha256": inputs, "items": len(ids), "device": "cpu",
        "assignment": "minimum squared residual distance per raw (a,b) prefix",
        "sinkhorn": False, "max_prefix_size": max_group, "prefix_capacity": len(book),
        "prefix_changes": 0, "changed_from_old": int(np.any(new != old, axis=1).sum()),
        **results,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict-reference", action="store_true", help="Require historical collision counts")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(export(strict_reference=args.strict_reference), indent=2))

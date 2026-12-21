"""Content-centroid initialization for newly added SID tokens."""
import json
from pathlib import Path

import numpy as np


def centroid_table(index, item_order, vectors, residual=False):
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or len(vectors) != len(item_order) or not np.isfinite(vectors).all():
        raise ValueError("Invalid item vectors/order")
    if len(set(item_order)) != len(item_order) or set(item_order) != set(index):
        raise ValueError("Item order and SID index must match exactly")
    codes = [index[item] for item in item_order]
    if any(len(code) != 3 for code in codes):
        raise ValueError("Expected three-level SIDs")
    remaining = vectors - vectors.mean(axis=0, keepdims=True)
    table = {}
    for level in range(3):
        tokens = sorted({code[level] for code in codes})
        update = np.zeros_like(remaining)
        source = remaining if residual else vectors - vectors.mean(axis=0, keepdims=True)
        for token in tokens:
            positions = np.array([i for i, code in enumerate(codes) if code[level] == token])
            centroid = source[positions].mean(axis=0)
            table[token] = centroid
            update[positions] = centroid
        if residual:
            remaining -= update
    tokens = sorted(table)
    return tokens, np.stack([table[token] for token in tokens])


def prepare(index_path, order_path, vector_path, output, residual=False):
    index = json.loads(Path(index_path).read_text())
    order = json.loads(Path(order_path).read_text())
    tokens, vectors = centroid_table(index, order, np.load(vector_path), residual=residual)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, tokens=np.asarray(tokens), vectors=vectors)


def initialize(model, tokenizer, path, original_vocab_size):
    import torch
    with np.load(path, allow_pickle=False) as data:
        tokens, vectors = data["tokens"].tolist(), data["vectors"].astype(np.float32)
    weight = model.get_input_embeddings().weight
    if vectors.shape != (len(tokens), weight.shape[1]) or not np.isfinite(vectors).all():
        raise ValueError("SID initializer dimension or values are invalid")
    token_ids = [tokenizer.convert_tokens_to_ids(token) for token in tokens]
    if len(set(token_ids)) != len(tokens) or any(i < original_vocab_size for i in token_ids):
        raise ValueError("Initialization may only update newly added SID tokens")
    with torch.no_grad():
        native = weight[:original_vocab_size].float()
        center = native.mean(dim=0)
        scale = (native - center).norm(dim=1).median()
        values = torch.as_tensor(vectors, device=weight.device)
        norms = values.norm(dim=1, keepdim=True)
        if (norms < 1e-12).any():
            raise ValueError("A SID centroid has no semantic direction")
        values = center + values / norms * scale
        ids = torch.as_tensor(token_ids, device=weight.device)
        weight.index_copy_(0, ids, values.to(weight.dtype))
        output = model.get_output_embeddings().weight
        if output.data_ptr() != weight.data_ptr():
            output.index_copy_(0, ids.to(output.device), values.to(output.device, output.dtype))
    return {"tokens": len(tokens), "hidden_size": vectors.shape[1], "native_centered_median_norm": float(scale)}

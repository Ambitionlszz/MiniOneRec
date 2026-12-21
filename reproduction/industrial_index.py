"""Build the Industrial R0 inputs from the upstream metadata and training split."""
import argparse

from reproduction.common import DATA, HOME, read_json, sha256, write_json
from reproduction.unique_data import CATEGORY
from reproduction.unique_index import SOURCE

MODEL_ID = "Qwen/Qwen3-Embedding-4B"
EMB = SOURCE / "inputs/embedding"
CF = SOURCE / "inputs/collaborative"


def item_texts(category):
    import html
    import re
    meta = read_json(DATA / "index" / f"{category}.item.json")
    ids = sorted(meta, key=int)
    texts = []
    for item in ids:
        fields = []
        for field in ("title", "description"):
            value = meta[item].get(field, "")
            if isinstance(value, list):
                value = " ".join(map(str, value))
            text = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", str(value)))).strip()
            if text:
                fields.append(text)
        texts.append(" ".join(fields) or "unknown item")
    return ids, texts


def encode(model, tokenizer, batch_size, *, category=CATEGORY, embeddings=EMB, graph=CF, item_count=3686):
    import numpy as np
    import torch
    from reproduction.hooks import emit
    from reproduction.collaborative_signals import prepare
    ids, texts = item_texts(category)
    if ids != list(map(str, range(item_count))):
        raise ValueError("Unexpected catalog or encoder")
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    inputs = tokenizer(texts, truncation=True, max_length=2048, padding=False)
    indices = sorted(range(len(ids)), key=lambda i: -len(inputs["input_ids"][i]))
    vectors = np.empty((len(ids), 2560), dtype="float32")
    model.requires_grad_(False).eval().cuda()
    with torch.inference_mode():
        for i in range(0, len(ids), batch_size):
            pos = indices[i:i + batch_size]
            tokens = tokenizer.pad([{"input_ids": inputs["input_ids"][j]} for j in pos],
                                   padding=True, return_tensors="pt").to("cuda")
            hidden = model(**tokens, use_cache=False).last_hidden_state
            mask = tokens.attention_mask.unsqueeze(-1).float()
            vectors[pos] = ((hidden.float() * mask).sum(1) / mask.sum(1).clamp_min(1)).cpu().numpy()
            del hidden, mask, tokens
            if i % 80 == 0 or i + len(pos) == len(ids):
                emit("embedding", items_done=i + len(pos), items_total=len(ids))
    if not np.isfinite(vectors).all() or not (np.linalg.norm(vectors, axis=1) > 0).all():
        raise ValueError("Invalid Qwen3 embeddings")
    embeddings.mkdir(parents=True, exist_ok=True)
    output = embeddings / f"{category}.npy"
    np.save(output, vectors)
    write_json(embeddings / "item_order.json", ids)
    meta = prepare(DATA, category, ids, graph)
    result = dict(encoder=MODEL_ID, shape=list(vectors.shape), sha256=sha256(output),
                  max_tokens=len(inputs["input_ids"][indices[0]]), pooling="masked_mean",
                  cf_train_hash=meta["train_sha256"], train_users=meta["users"])
    write_json(embeddings / "result.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("embed", "rqvae"))
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.stage == "embed":
        import torch
        from transformers import AutoModel, AutoTokenizer
        path = HOME / "assets/models/Qwen3-Embedding-4B"
        model = AutoModel.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True)
        print(encode(model, AutoTokenizer.from_pretrained(path, local_files_only=True), args.batch_size))
    else:
        from reproduction.collaborative_quantization import run
        print(run(dict(id="R0", alignment_weight=0., epochs=10000), root=SOURCE,
                  source=DATA, embeddings=EMB, category=CATEGORY, original_export=True))

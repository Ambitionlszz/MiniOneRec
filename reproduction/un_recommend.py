"""Serve one UN01/UN02 model with optional UN05 graph lookahead."""
import argparse
import json

import numpy as np
import torch
from safetensors.torch import load_model
from transformers import AutoTokenizer

from reproduction.common import read_json, rows, sha256
from reproduction.un02 import METHODS as EXTENDED_METHODS, RUN as EXTENDED
from reproduction.un03_graph import Prior
from reproduction.un05_product import BASE, CATEGORY, INDEX, METHODS, RUN, SEEDS
from reproduction.unique_data import META, Example, Trie, batch_inputs, encode, query
from reproduction.unique_eval import GUIDANCE, Guidance
from reproduction.unique_train import build_model


def graph_bias(trie, scores, strength):
    # The log conditional increments telescope to strength * log Q(prefix).
    mass = np.exp((scores-scores.max(axis=1, keepdims=True))/.16)
    mass /= mass.sum(axis=1, keepdims=True)
    prior = Guidance(trie, mass)(0, len(mass))
    def bias(depth, parent, edges):
        return (strength/GUIDANCE) * prior(depth, parent, edges)
    return bias


class Recommender:
    def __init__(self, seed=42, method=None, device="cpu"):
        frozen = read_json(RUN / "frozen.json", {})
        if method is None and "policy" not in frozen:
            raise ValueError("No UN05 selection. Specify --method and --graph none.")
        self.method = method or frozen["policy"]
        self.weight = frozen.get("shared")
        name = f"{self.method}_{seed}"
        root = EXTENDED if self.method in EXTENDED_METHODS else BASE
        path = root / name / "model.safetensors"
        info = read_json(root / name / "completed.json")
        if info is None or not path.is_file():
            raise ValueError(f"No completed model: {name}")
        lock = read_json(root / "frozen.json")
        digest = info["best"]["sha256"]
        if lock:
            digest = (lock["weights"][name] if root == EXTENDED else lock["models"][name]["sha256"])
        if sha256(path) != digest:
            raise ValueError("Unexpected model checkpoint")
        self.tokenizer = AutoTokenizer.from_pretrained(BASE / "tokenizer", local_files_only=True)
        self.model = build_model(seed, self.tokenizer).bfloat16().eval()
        load_model(self.model, str(path))
        self.model.to(device)
        self.index = read_json(INDEX)
        self.codes = ["".join(self.index[str(i)]) for i in range(len(self.index))]
        self.trie = Trie(self.index, self.tokenizer, device)
        self.graph = None

    @torch.inference_mode()
    def recommend(self, histories, k=10, graph="directed"):
        if not 1 <= k <= 50 or graph not in ("none", "ordinary", "directed"):
            raise ValueError("Invalid k or graph mode")
        if not histories or any(not h or any(i < 0 or i >= len(self.codes) for i in h)
                                for h in histories):
            raise ValueError("Expected nonempty histories of valid item IDs")
        histories = [h[-10:] for h in histories]
        prompts = encode(self.tokenizer, [query(h, self.codes) for h in histories])
        batch = [Example(p, [], "", -1) for p in prompts]
        prior = None
        if graph != "none":
            if self.method in EXTENDED_METHODS:
                raise ValueError("UN02 was evaluated without a graph. Use --graph none.")
            if self.weight is None:
                raise ValueError("Graph decoding requires UN05/frozen.json. Use --graph none.")
            if self.graph is None:
                self.graph = Prior(rows(CATEGORY, "train"), len(self.codes))
            scores = np.stack([self.graph.prior(h, graph == "directed") for h in histories])
            prior = graph_bias(self.trie, scores, self.weight)
        ids, _ = self.trie.generate(self.model, batch_inputs(batch, self.model.device), 50, prior=prior)
        return ids[:, :k].cpu().tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", nargs="+", type=int, help="Oldest to newest Industrial item IDs")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    parser.add_argument("--method", choices=METHODS+EXTENDED_METHODS)
    parser.add_argument("--graph", choices=("none", "ordinary", "directed"), default="directed")
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()
    model = Recommender(args.seed, args.method)
    ids = model.recommend([args.history], args.k, args.graph)[0]
    meta = read_json(META)
    print(json.dumps(dict(method=model.method, seed=args.seed, graph=args.graph,
                          weight=model.weight if args.graph != "none" else 0.,
                          items=[dict(rank=j, item=i, sid=model.codes[i], title=meta[str(i)]["title"])
                                 for j, i in enumerate(ids, 1)]), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

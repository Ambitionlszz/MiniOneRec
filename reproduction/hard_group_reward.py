"""Partial credit for legal candidates in GRPO groups with no exact hit."""
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from transformers import TrainerCallback


class HardGroupReward:
    __name__ = "hard_group_dense"

    def __init__(self, index, embeddings, item_order, prompt2history, history2target,
                 group_size=16, mode="hybrid", weight=0.2, prefix_weight=0.5):
        if mode not in ("monitor", "prefix", "cosine", "hybrid"):
            raise ValueError(f"Unknown dense reward mode: {mode}")
        if group_size < 2 or not 0 <= prefix_weight <= 1 or weight < 0:
            raise ValueError("Invalid group size or reward weights")
        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2 or len(vectors) != len(item_order):
            raise ValueError("Embedding rows and explicit item order must agree")
        if len(set(item_order)) != len(item_order) or set(item_order) != set(index):
            raise ValueError("Item order must cover the SID index exactly once")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(vectors).all() or np.any(norms <= 0):
            raise ValueError("Item embeddings must be finite and nonzero")
        buckets = defaultdict(list)
        tokens = {}
        for item, vector in zip(item_order, vectors / norms):
            parts = index[item]
            if len(parts) != 3 or any(not isinstance(x, str) for x in parts):
                raise ValueError("Expected three SID tokens per item")
            sid = "".join(parts)
            buckets[sid].append(vector)
            tokens[sid] = parts
        self.sids = sorted(buckets)
        self.sid2row = {sid: i for i, sid in enumerate(self.sids)}
        self.tokens = np.asarray([tokens[sid] for sid in self.sids])
        # SID-level evaluation cannot distinguish colliding items; aggregate them.
        self.vectors = np.stack([np.mean(buckets[sid], axis=0) for sid in self.sids])
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        if np.any(norms <= 0):
            raise ValueError("A colliding SID has a zero semantic centroid")
        self.vectors /= norms
        self.prompt2history = prompt2history
        self.history2target = history2target
        self.group_size = group_size
        self.mode, self.weight, self.prefix_weight = mode, weight, prefix_weight
        self.stats = Counter()

    @classmethod
    def from_files(cls, index_path, embedding_path, order_path, **kwargs):
        return cls(json.loads(Path(index_path).read_text()), np.load(embedding_path),
                   json.loads(Path(order_path).read_text()), **kwargs)

    @staticmethod
    def clean(value):
        return value.strip(' \n"')

    @lru_cache(maxsize=128)
    def similarities(self, target):
        row = self.sid2row[target]
        prefix = np.cumprod(self.tokens == self.tokens[row], axis=1).sum(axis=1) / 3
        cosine = np.clip(self.vectors @ self.vectors[row], -1, 1)
        return prefix, (cosine + 1) / 2

    def __call__(self, prompts, completions, **kwargs):
        if len(prompts) != len(completions) or len(prompts) % self.group_size:
            raise ValueError("Rewards require complete, contiguous candidate groups")
        result = []
        for start in range(0, len(prompts), self.group_size):
            group = prompts[start:start + self.group_size]
            if any(prompt != group[0] for prompt in group):
                raise ValueError("A candidate group contains different prompts")
            target = self.clean(self.history2target[self.prompt2history[group[0]]])
            if target not in self.sid2row:
                raise ValueError(f"Unknown target SID: {target}")
            candidates = [self.clean(x) for x in completions[start:start + self.group_size]]
            self.stats["groups"] += 1
            self.stats["candidates"] += len(candidates)
            invalid = sum(sid not in self.sid2row for sid in candidates)
            self.stats["invalid_candidates"] += invalid
            if invalid:
                raise ValueError("Constrained generation produced an unknown SID")
            if target in candidates:
                result.extend([0.0] * self.group_size)
                continue
            self.stats["hard_groups"] += 1
            prefix, cosine = self.similarities(target)
            ids = [self.sid2row[sid] for sid in candidates]
            prefix, cosine = prefix[ids], cosine[ids]
            self.stats["prefix_signal_groups"] += int(np.ptp(prefix) > 1e-8)
            self.stats["cosine_signal_groups"] += int(np.ptp(cosine) > 1e-8)
            if self.mode == "prefix":
                rewards = prefix
            elif self.mode == "cosine":
                rewards = cosine
            elif self.mode == "hybrid":
                rewards = self.prefix_weight * prefix + (1 - self.prefix_weight) * cosine
            else:
                rewards = np.zeros(self.group_size)
            rewards = rewards * self.weight
            self.stats["dense_signal_groups"] += int(np.ptp(rewards) > 1e-8)
            result.extend(rewards.tolist())
        return result

    def drain_metrics(self):
        counts = self.stats
        self.stats = Counter()
        groups, hard = counts["groups"], counts["hard_groups"]
        if not groups:
            return {}
        return {
            "dense/groups": groups,
            "dense/hard_group_fraction": hard / groups,
            "dense/hard_prefix_signal_fraction": counts["prefix_signal_groups"] / max(1, hard),
            "dense/hard_cosine_signal_fraction": counts["cosine_signal_groups"] / max(1, hard),
            "dense/hard_added_signal_fraction": counts["dense_signal_groups"] / max(1, hard),
            "dense/effective_signal_fraction": (groups - hard + counts["dense_signal_groups"]) / groups,
            "dense/invalid_candidates": counts["invalid_candidates"],
        }


class DenseRewardCallback(TrainerCallback):
    def __init__(self, reward):
        self.reward = reward

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None:
            logs.update(self.reward.drain_metrics())


class ReferenceCheckpointCallback(TrainerCallback):
    """Keep the synchronized KL reference recoverable with each new checkpoint."""
    def __init__(self, trainer):
        self.trainer = trainer

    def restore(self, checkpoint):
        if not checkpoint:
            return
        from safetensors.torch import load_file
        path = Path(checkpoint) / "ref_model/model.safetensors"
        if not path.is_file():
            raise ValueError("Resume requires the saved synchronized reference model")
        model = self.trainer.accelerator.unwrap_model(self.trainer.ref_model)
        weights = load_file(str(path), device="cpu")
        missing, unexpected = model.load_state_dict(weights, strict=False)
        if unexpected or any(key != "lm_head.weight" for key in missing):
            raise ValueError(f"Reference checkpoint mismatch: {missing}, {unexpected}")
        model.tie_weights()

    def on_save(self, args, state, control, **kwargs):
        model = self.trainer.accelerator.unwrap_model(self.trainer.ref_model)
        model.save_pretrained(Path(args.output_dir) / f"checkpoint-{state.global_step}" / "ref_model")


def select_variant(results):
    baseline = results["C00"]
    eligible = [(key, value) for key, value in results.items() if key != "C00"
                and value["NDCG@10"] > baseline["NDCG@10"]
                and value["HR@10"] >= baseline["HR@10"]]
    return max(eligible, key=lambda pair: (pair[1]["NDCG@10"], pair[1]["HR@10"], pair[0]))[0] if eligible else None


def select_finalists(results, limit=2):
    remaining = dict(results)
    selected = []
    for _ in range(limit):
        winner = select_variant(remaining)
        if winner is None:
            break
        selected.append(winner)
        del remaining[winner]
    return selected

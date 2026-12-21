"""Correct-SID supervision during ranking RL, optionally balanced by frequency."""
from collections import Counter
import csv
import math

import numpy as np
import torch

from minionerec_trainer import ReReTrainer


def target_counts(train_file):
    with open(train_file, newline="") as stream:
        return Counter(row["item_sid"].strip() for row in csv.DictReader(stream))


def balanced_weights(counts, catalog, beta=0.999):
    if not counts or not 0 < beta < 1:
        raise ValueError("Training counts and beta in (0, 1) are required")
    if not set(counts).issubset(catalog):
        raise ValueError("Training targets must belong to the SID catalog")
    raw = {sid: (1 - beta) / -math.expm1(max(1, counts.get(sid, 0)) * math.log(beta))
           for sid in catalog}
    median = float(np.median(list(raw.values())))
    raw = {sid: float(np.clip(value / median, .5, 3)) for sid, value in raw.items()}
    # Normalize over the training distribution, never over the current one-prompt batch.
    normalizer = sum(count * raw[sid] for sid, count in counts.items()) / sum(counts.values())
    return {sid: weight / normalizer for sid, weight in raw.items()}


def popularity_slices(predictions, catalog, counts):
    from reproduction.common import clean_sid, score
    median = float(np.median([counts.get(sid, 0) for sid in catalog]))
    tail = [row for row in predictions if counts.get(clean_sid(row["output"]), 0) <= median]
    head = [row for row in predictions if counts.get(clean_sid(row["output"]), 0) > median]
    return {"training_frequency_median": median,
            "tail": score(tail, catalog) if tail else {"samples": 0},
            "head": score(head, catalog) if head else {"samples": 0}}


class SupervisedAnchorMixin:
    def __init__(self, *args, anchor_weight=0.05, anchor_sid_weights=None, **kwargs):
        if anchor_weight <= 0:
            raise ValueError("The anchor coefficient must be positive")
        self.anchor_weight = anchor_weight
        self.anchor_sid_weights = anchor_sid_weights
        super().__init__(*args, **kwargs)

    def _prepare_inputs(self, inputs):
        prepared = super()._prepare_inputs(inputs)
        if not self.model.training:
            return prepared
        targets = []
        for start in range(0, len(inputs), self.num_generations):
            group = inputs[start:start + self.num_generations]
            if len(group) != self.num_generations or any(row["prompt"] != group[0]["prompt"] for row in group):
                raise ValueError("Supervised anchors require complete prompt groups")
            target = group[0]["completion"].strip(' \n"')
            if any(row["completion"].strip(' \n"') != target for row in group):
                raise ValueError("Candidate group has conflicting supervised targets")
            targets.append(target)
        encoded = self.processing_class(targets, add_special_tokens=False, padding=True,
                                        padding_side="right", return_tensors="pt")
        prepared["anchor_ids"] = encoded["input_ids"].to(self.accelerator.device)
        prepared["anchor_mask"] = encoded["attention_mask"].to(self.accelerator.device)
        prepared["anchor_weights"] = torch.tensor(
            [self.anchor_sid_weights[target] if self.anchor_sid_weights is not None else 1.0 for target in targets],
            dtype=torch.float32, device=self.accelerator.device)
        return prepared

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        policy_loss = super().compute_loss(model, inputs, return_outputs=return_outputs,
                                            num_items_in_batch=num_items_in_batch)
        if "anchor_ids" not in inputs:
            return policy_loss
        prompt_ids = inputs["prompt_ids"][::self.num_generations]
        prompt_mask = inputs["prompt_mask"][::self.num_generations]
        target_ids, target_mask = inputs["anchor_ids"], inputs["anchor_mask"]
        ids = torch.cat([prompt_ids, target_ids], dim=1)
        mask = torch.cat([prompt_mask, target_mask], dim=1)
        logps = self._get_per_token_logps(model, ids, mask, target_ids.size(1))
        ce = -(logps * target_mask).sum(dim=1) / target_mask.sum(dim=1).clamp_min(1)
        weighted = (ce * inputs["anchor_weights"]).mean()
        self._metrics["anchor/ce"].append(ce.detach().mean().item())
        self._metrics["anchor/weighted_ce"].append(weighted.detach().item())
        self._metrics["anchor/weight"].append(inputs["anchor_weights"].mean().item())
        return policy_loss + self.anchor_weight * weighted


class AnchoredReReTrainer(SupervisedAnchorMixin, ReReTrainer):
    pass

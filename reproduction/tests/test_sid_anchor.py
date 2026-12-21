from collections import Counter, defaultdict
from types import SimpleNamespace
import unittest

import torch

from reproduction.sid_anchor import SupervisedAnchorMixin, balanced_weights, popularity_slices


class FakeBase:
    def __init__(self):
        self._metrics = defaultdict(list)
        self.num_generations = 2

    def compute_loss(self, model, inputs, **kwargs):
        return model.parameter * 0

    def _get_per_token_logps(self, model, ids, mask, width):
        return model.parameter.expand(ids.shape[0], width)


class FakeAnchor(SupervisedAnchorMixin, FakeBase):
    pass


class SIDAnchorTests(unittest.TestCase):
    def test_rare_target_gets_larger_weight_with_unit_training_expectation(self):
        counts = Counter({"popular": 100, "rare": 2})
        weights = balanced_weights(counts, {"popular", "rare", "unseen"})
        self.assertGreater(weights["rare"], weights["popular"])
        self.assertGreaterEqual(weights["unseen"], weights["rare"])
        self.assertAlmostEqual(sum(counts[sid] * weights[sid] for sid in counts) / 102, 1)

    def test_weight_changes_gradient_even_with_one_prompt(self):
        trainer = FakeAnchor(anchor_weight=.05)
        model = SimpleNamespace(parameter=torch.tensor(-2.0, requires_grad=True))
        inputs = {"prompt_ids": torch.ones(2, 3, dtype=torch.long),
                  "prompt_mask": torch.ones(2, 3), "anchor_ids": torch.ones(1, 2, dtype=torch.long),
                  "anchor_mask": torch.tensor([[1, 0]]), "anchor_weights": torch.tensor([3.0])}
        loss = trainer.compute_loss(model, inputs)
        self.assertAlmostEqual(loss.item(), .3, places=6)
        loss.backward()
        self.assertAlmostEqual(model.parameter.grad.item(), -.15, places=6)

    def test_no_anchor_inputs_preserve_policy_loss(self):
        trainer = FakeAnchor()
        model = SimpleNamespace(parameter=torch.tensor(2.0, requires_grad=True))
        self.assertEqual(trainer.compute_loss(model, {}).item(), 0)
        self.assertEqual(dict(trainer._metrics), {})

    def test_popularity_slices_use_training_frequency(self):
        predictions = [{"output": "p", "predict": ["p", "r"]},
                       {"output": "r", "predict": ["p", "r"]}]
        slices = popularity_slices(predictions, {"p", "r"}, Counter({"p": 100, "r": 2}))
        self.assertEqual(slices["tail"]["samples"], 1)
        self.assertEqual(slices["tail"]["HR@1"], 0)
        self.assertEqual(slices["head"]["HR@1"], 1)


if __name__ == "__main__":
    unittest.main()

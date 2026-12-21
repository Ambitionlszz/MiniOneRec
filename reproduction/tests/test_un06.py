import copy
import unittest
from unittest.mock import patch

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from reproduction import un06, un07
from reproduction.tests.test_unique_train import Tokens
from reproduction.unique_data import Example


class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        cls.model = Qwen2ForCausalLM(Qwen2Config(
            hidden_size=32, intermediate_size=64, num_attention_heads=4,
            num_key_value_heads=2, num_hidden_layers=8, use_cache=False,
            vocab_size=800, attn_implementation="sdpa")).eval()
        index = {str(i): [f"<a_{i//4}>", f"<b_{i//2%2}>", f"<c_{i%2}>"] for i in range(8)}
        cls.table = torch.tensor([[int(x[3:-1]) for x in row] for row in index.values()])
        cls.tree = un06.SamplingTrie(index, Tokens(), "cpu")

    def test_weak_graph_does_not_replace_hit(self):
        hits = torch.tensor([[True, False, False], [False, False, False]])
        support = torch.zeros(2, 3)
        exact = un06.strengths(hits, support, "binary_pg")
        self.assertTrue(torch.equal(exact, un06.strengths(hits, support, "transfer_pg")))
        self.assertEqual(exact[1].abs().sum(), 0.)
        support[:, 1] = .01
        weak = un06.strengths(hits, support, "transfer_pg")
        self.assertLess(weak[1].max(), .01)
        self.assertEqual(weak[0].argmax(), 0)
        self.assertTrue(torch.equal(exact, un06.strengths(hits, support, "binary_pg")))

    def test_no_label_or_prior_in_generation(self):
        samples = [Example([1, 2, 3], [], "a", 2), Example([2, 1], [], "b", 4)]
        rollouts = []
        generate = self.tree.generate
        def record(*args, **kwargs):
            result = generate(*args, **kwargs)
            rollouts.append(result[0])
            return result
        with patch.object(self.tree, "generate", side_effect=record):
            for target in (0, 3):
                torch.manual_seed(32)
                samples[0].item = target
                prior = torch.full((2, 1), target), torch.ones(2, 1)
                un06.objective(self.model, self.model, self.tree, samples, "transfer_pg", self.table, prior)
        self.assertTrue(torch.equal(*rollouts))

    def test_four_objectives_and_frozen_layers(self):
        batch = [Example([2, 3, 1], [], "a", 0), Example([2, 1], [], "b", 6)]
        prior = (torch.tensor([[1, 4], [0, 0]]), torch.tensor([[.8, .2], [0., 0.]]))
        for mode in un06.METHODS:
            model = copy.deepcopy(self.model).train()
            trained = un06.trainable(model)
            loss, details = un06.objective(model, self.model, self.tree, batch, mode, self.table, prior)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(p.grad is None for p in model.model.layers[1].parameters()))
            self.assertGreater(sum(p.grad.abs().sum() for p in trained.values()), 0.)
            if mode.endswith("_pg"):
                self.assertAlmostEqual(details["kl"], 0., places=5)
        with self.assertRaises(RuntimeError):
            un06.restore_block(model, {})

    def test_short_history_only(self):
        data = [Example([101], [7], "a", 0), Example([102], [5], "b", 1)]
        rows = [dict(history_item_id=str(h), user_id=e.user, item_id=e.item)
                for h, e in zip(([0, 1], [2, 1]), data)]
        with patch.object(un07, "rows", return_value=rows), patch.object(un07, "encode", return_value=[[3],[4],[5]]):
            result = un07.last_only(None, {str(i): ["s"] for i in range(3)}, data)
        self.assertEqual([e.prompt for e in result], [[4],[4]])
        self.assertEqual([e.item for e in result], [0, 1])
        self.assertEqual(data[0].prompt, [101])

    def test_validation_gate(self):
        stats = {f"transfer_pg vs {control}": {
            "NDCG@10": {"relative_pct": 3., "ci95": [.001, .004]},
            "HR@10": {"absolute": .001}, "HR@50": {"absolute": 0.}}
            for control in ("teacher", "transfer_ce")}
        self.assertTrue(un07.clears_gate(stats))
        for metric, key, value in (("NDCG@10", "ci95", [-.001, .004]),
                                   ("NDCG@10", "relative_pct", 1.99), ("HR@50", "absolute", -.0001)):
            changed = copy.deepcopy(stats)
            changed["transfer_pg vs transfer_ce"][metric][key] = value
            self.assertFalse(un07.clears_gate(changed))
        with patch.object(un07, "read_json", return_value={"passed": False}):
            with self.assertRaises(RuntimeError):
                un07.examples_for_test(None, None)

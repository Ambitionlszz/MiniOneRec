"""CPU-only checks for the packed tree and training/evaluation contracts."""
import copy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from reproduction.unique_data import TOKENS, Example, Trie, batch_inputs, ce_loss
from reproduction.unique_eval import Guidance, GUIDANCE, METHODS, SEEDS, paired
from reproduction.unique_train import batch_at, item_metrics, load_parent, rl_loss, save_model


class Tokens:
    def convert_tokens_to_ids(self, labels):
        return [TOKENS.index(k)+16 for k in labels]

    def convert_ids_to_tokens(self, nums):
        return [TOKENS[i-16] for i in nums]


class PackedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        cls.model = Qwen2ForCausalLM(Qwen2Config(
            hidden_size=32, intermediate_size=64, num_attention_heads=4,
            num_key_value_heads=2, num_hidden_layers=2, use_cache=False,
            vocab_size=800, attn_implementation="sdpa")).eval()
        cls.index = {str(i): [f"<a_{i//4}>", f"<b_{i//2%2}>", f"<c_{i%2}>"] for i in range(8)}
        cls.trie = Trie(cls.index, Tokens(), "cpu")
        cls.batch = [Example([1, 2], [16, 272, 528], "a", 0),
                     Example([1, 3, 4, 5], [17, 273, 529], "b", 7)]

    def test_no_label_leak_and_packed_isolation(self):
        inputs = batch_inputs(self.batch, "cpu")
        other = batch_inputs([replace(e, item=7-e.item, answer=[3], user="other")
                              for e in self.batch], "cpu")
        items, path = self.trie.generate(self.model, inputs, 2)
        self.assertTrue(torch.equal(items, self.trie.generate(self.model, other, 2)[0]))
        hidden = self.trie.hidden(self.model, inputs, path[:, :, :2])
        for i, sample in enumerate(self.batch):
            for j in range(2):
                item = str(items[i, j].item())
                seq = sample.prompt + Tokens().convert_tokens_to_ids(self.index[item])[:2]
                isolated = self.model.model(input_ids=torch.tensor([seq])).last_hidden_state[0, -3:]
                packed = torch.stack([hidden[0][i, 0], hidden[1][i, j], hidden[2][i, j]])
                torch.testing.assert_close(isolated, packed, atol=1e-5, rtol=1e-5)

    def test_bf16_parent_to_fp32_training(self):
        source = copy.deepcopy(self.model).bfloat16()
        target = copy.deepcopy(self.model)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"
            save_model(source, str(path))
            load_parent(target, path)
        for actual, reference in zip(target.parameters(), source.parameters()):
            torch.testing.assert_close(actual, reference.float(), rtol=0, atol=0)

    def test_teacher_forcing(self):
        loss = ce_loss(self.model, self.batch)
        total = 0
        for row in self.batch:
            ids = torch.tensor([row.prompt + row.answer])
            labels = torch.tensor([[-100] * len(row.prompt) + row.answer])
            total += self.model(input_ids=ids, labels=labels).loss * len(row.answer)
        torch.testing.assert_close(loss, total)

    def test_on_policy_gradient(self):
        model = copy.deepcopy(self.model).train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        ref = copy.deepcopy(self.model).requires_grad_(False)
        torch.manual_seed(12)
        loss, details = rl_loss(model, ref, self.trie, self.batch * 8, "ranking", None)
        loss.backward()
        self.assertGreater(details["active_group_rate"], 0)
        self.assertLess(abs(details["kl"]), 1e-6)
        self.assertGreater(model.model.layers[0].self_attn.q_proj.weight.grad.norm().item(), 0)
        self.assertTrue(all(p.grad is None for p in ref.parameters()))

    def test_prior_telescopes(self):
        probabilities = np.arange(1, 9, dtype=np.float32)[None, :]/36
        bias = Guidance(self.trie, probabilities)(0, 1)
        parent = torch.tensor([[0]])
        score = 0.
        for d, token in enumerate([1, 0, 1]):
            edge = self.trie.edges[d]
            score += bias(d, parent, edge)[0, 0, token].item()
            parent = edge[parent, token]
        self.assertAlmostEqual(score, GUIDANCE*np.log(probabilities[0, 5]), places=5)

    def test_replay(self):
        cache = {}
        for i in range(5):
            self.assertEqual(batch_at(range(13), 42, 7, i, cache), batch_at(range(13), 42, 7, i, {}))

    def test_metrics_and_pairs(self):
        pred = np.tile(np.arange(50), (2, 1))
        self.assertEqual(item_metrics(pred, self.batch, 50)["HR@5"], .5)
        forecasts = {f"{name}_{s}{suffix}": pred for name in METHODS
                     for s in SEEDS for suffix in ("", "_guided")}
        for k in forecasts:
            if k.startswith("cf_"):
                forecasts[k] = pred + 9
        out = paired(self.batch, forecasts)
        self.assertEqual(out["cf vs ranking"]["HR@10"]["ci95"], [-1., -1.])
        self.assertEqual(out["ranking vs multi"]["NDCG@10"]["delta"], 0.)


if __name__ == "__main__":
    unittest.main()

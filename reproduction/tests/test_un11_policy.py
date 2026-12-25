import unittest

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from reproduction.un02 import path_loss
from reproduction.un11_policy import GROUP, advantages, draw, objectives
from reproduction.un12 import decode
from reproduction.unique_data import TOKENS, Trie


class Tokenizer:
    def convert_tokens_to_ids(self, tokens):
        return list(range(len(tokens)))

    def convert_ids_to_tokens(self, ids):
        return [TOKENS[i] for i in ids]


class PolicyTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        config = Qwen2Config(vocab_size=800, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                             attention_dropout=0., max_position_embeddings=128, use_cache=False)
        self.model = Qwen2ForCausalLM(config).eval()
        self.table = torch.tensor([[i//4, i//2 % 2, i % 2] for i in range(16)])
        index = {str(i): [TOKENS[j*256+c] for j, c in enumerate(p)] for i, p in enumerate(self.table)}
        self.trie = Trie(index, Tokenizer(), "cpu")
        self.inputs = (torch.tensor([[1, 2, 0], [1, 2, 3]]), torch.tensor([2, 3]))

    def test_cached_matches_packed_forward_and_gradient(self):
        dist, paths, items = draw(self.model, self.trie, self.inputs, self.table[:9].expand(2, -1, -1))
        torch.testing.assert_close(self.table[items], paths[:, :GROUP])
        reference = list(self.trie.policy(self.model, self.inputs, paths))
        for a, b in zip(dist, reference):
            torch.testing.assert_close(a, b)
        params = list(self.model.parameters())
        a, b = [torch.autograd.grad(path_loss(ds, paths).mean(), params) for ds in (dist, reference)]
        for x, y in zip(a, b):
            torch.testing.assert_close(x, y, atol=2e-6, rtol=1e-4)

    def test_supervision_does_not_change_rollouts(self):
        samples = []
        for offset in (0, 5):
            soft = torch.arange(8).expand(2, -1) + offset, torch.full((2, 8), 1/8)
            losses, stats, ids = objectives(self.model, self.model, self.trie, self.inputs, self.table,
                torch.tensor([0, 2])+offset, soft, "D", torch.Generator().manual_seed(45))
            self.assertLess(abs(stats["kl"]), 1e-6)
            torch.testing.assert_close(losses["D"]-losses["dense"], losses["E"])
            samples.append(ids)
        torch.testing.assert_close(*samples)

    def test_advantage_rescues_only_supported_all_misses(self):
        items = torch.tensor([[0, 1, 2], [2, 2, 2], [1, 1, 0], [0, 0, 0], [4, 5, 6]])
        ids = torch.tensor([[0, 1]]).expand(5, -1)
        b, a = advantages(items, torch.tensor([2, 2, 3, 3, 3]), ids, torch.tensor([[.8, .2]]).expand(5, -1))
        torch.testing.assert_close(a[0], b[0])
        self.assertEqual(b[1:].count_nonzero().item(), 0)
        self.assertGreater(a[2, 2], 0)
        self.assertLess(a[2, 0], 0)
        self.assertEqual(a[[1, 3, 4]].count_nonzero().item(), 0)

    def test_shared_beam_replays_single_view(self):
        expected = self.trie.generate(self.model, self.inputs, 4)[0]
        for views in (1, 2):
            actual, trace = decode(self.model, self.trie, [self.inputs]*views, width=4,
                                   gold=self.table[expected[:, 0]])
            torch.testing.assert_close(actual, expected)
            self.assertTrue(trace.all())

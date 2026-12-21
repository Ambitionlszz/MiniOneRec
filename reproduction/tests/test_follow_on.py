import copy
import unittest

import numpy as np
import torch
from scipy.sparse import csr_matrix
from transformers import Qwen2Config, Qwen2ForCausalLM

from reproduction.tests.test_unique_train import Tokens
from reproduction.unique_data import Example, Trie, batch_inputs
from reproduction.unique_reward import group_advantages
from reproduction.un02 import binary_cf_advantage, objective, path_loss
from reproduction.un03_graph import directions, fuse
from reproduction.un04_decode import Tree, combine


class FollowOnTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(17)
        torch.set_num_threads(1)
        cls.model = Qwen2ForCausalLM(Qwen2Config(
            hidden_size=32, intermediate_size=64, num_attention_heads=4,
            num_key_value_heads=2, num_hidden_layers=2, use_cache=False,
            vocab_size=800, attn_implementation="sdpa")).eval()
        # ID order deliberately differs from sorted SID order. One final branch is forced.
        cls.table = torch.tensor([[1, 1, 1], [0, 1, 0], [1, 1, 0], [0, 2, 1], [0, 2, 0]])
        cls.index = {str(i): [f"<{p}_{v}>" for p, v in zip("abc", path)]
                     for i, path in enumerate(cls.table)}
        cls.trie = Trie(cls.index, Tokens(), "cpu")
        cls.batch = [Example([1, 2, 3], [], "a", 1), Example([4, 5, 6], [], "b", 2)]

    def test_same_paths_after_attaching_teacher(self):
        inputs = batch_inputs(self.batch, "cpu")
        _, paths = self.trie.generate(self.model, inputs, 2)
        attached = torch.cat([paths, self.table[None].expand(len(self.batch), -1, -1)], 1)
        a = path_loss(self.trie.policy(self.model, inputs, paths), paths)
        b = path_loss(self.trie.policy(self.model, inputs, attached), attached)
        torch.testing.assert_close(a, b[:, :2], atol=1e-5, rtol=1e-5)

    def test_all_post_training_branches(self):
        ref = copy.deepcopy(self.model).requires_grad_(False)
        teacher = (torch.tensor([[4, 1], [0, 0]]), torch.tensor([[.4, .6], [0., 0.]]))
        for method in ("legal", "legal_pg", "teacher", "teacher_pg", "binary_cf"):
            model = copy.deepcopy(self.model).train()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            loss, metrics = objective(model, ref, self.trie, self.batch, method,
                                      [csr_matrix(np.eye(5))]*5, self.table, teacher)
            loss.backward()
            self.assertTrue(loss.isfinite())
            self.assertTrue(model.model.embed_tokens.weight.grad.isfinite().all())
            if method.endswith("_pg"):
                self.assertAlmostEqual(metrics["kl"], 0., places=5)
            if method != "binary_cf":
                self.assertGreater(model.model.embed_tokens.weight.grad.norm().item(), 0)

    def test_binary_cf_no_rank_penalty(self):
        x, y, f = np.array([[1, 3, 0], [0, 1, 2]]), np.array([0, 3]), np.zeros(2, dtype=int)
        graph = [csr_matrix(np.arange(16, dtype=float).reshape(4, 4))]
        a, _ = binary_cf_advantage(x, y, f, graph)
        b, _ = group_advantages(x, y, f, graph, "binary")
        c, _ = group_advantages(x, y, f, graph, "cf")
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], c[1])
        self.assertNotEqual(a[0, 0], c[0, 0])

    def test_graph_direction_counts_unique_users(self):
        seq = [{"user_id": "a", "history_item_id": "[0, 1]", "item_id": "2"}]*2
        seq.append({"user_id": "b", "history_item_id": "[2]", "item_id": "0"})
        graph = directions(seq, 3).toarray()
        self.assertEqual(graph[0, 2], 1)
        self.assertEqual(graph[2, 0], 1)
        self.assertEqual(graph[1, 2], 1)
        self.assertEqual(graph[2, 1], 0)

    def test_graph_fusion(self):
        args = np.array([[0, 1, 2]]), np.array([[3, 2, 4]]), np.array([[True, True, False]])
        np.testing.assert_array_equal(fuse(*args, True), [[2, 0, 3]])
        np.testing.assert_array_equal(fuse(*args, False), [[2, 0, 1]])

    def test_packed_replay(self):
        tree = Tree(self.index, Tokens(), "cpu")
        prompts = torch.tensor([e.prompt for e in self.batch])
        inputs = (prompts, torch.tensor([3, 3]))
        model = copy.deepcopy(self.model).bfloat16()
        raw = tree.encode(model, prompts)
        masses = tree.model_mass(raw)
        for level in masses:
            torch.testing.assert_close(level.exp().sum(1), torch.ones(2))
        pred = tree.decode(masses, 2)
        direct, _ = self.trie.generate(model, inputs, 2)
        self.assertTrue(torch.equal(pred, direct))
        prior = tree.prior_mass(np.array([[1., 0, 0, 0, 0], [0, 1., 0, 0, 0]], np.float32))
        mixed = combine(masses, prior, "directed", .55)
        for level in mixed:
            torch.testing.assert_close(level.exp().sum(1), torch.ones(2))
        self.assertEqual(tree.decode(mixed, 2)[:, 0].tolist(), [0, 1])

import unittest

import numpy as np

from reproduction.un11_teacher import build
from reproduction.unique_reward import fold_id


def row(user, history, target):
    return dict(user_id=str(user), history_item_id=str(history), item_id=str(target))


class RepeatTeacherTests(unittest.TestCase):
    def test_all_folds_and_output_contract(self):
        users = [next(u for u in range(100) if fold_id(u) == f) for f in (4, 1, 3, 0, 2)]
        samples = [row(u, [0], i) for i, u in enumerate(users)]
        ids, weights, confidence = build(samples, 5)
        self.assertEqual(ids.shape, (5, 64))
        self.assertEqual(weights.shape, ids.shape)
        self.assertEqual(confidence.shape, (5,))
        self.assertEqual(ids.dtype, np.int64)
        self.assertEqual(weights.dtype, np.float32)
        self.assertEqual(confidence.dtype, np.float32)
        for i in range(5):
            # Equal transition counts; the most recent retained target wins.
            np.testing.assert_array_equal(ids[i, :4], np.delete(np.arange(5), i)[::-1])
        np.testing.assert_array_equal(ids[:, 4:], 0)
        np.testing.assert_array_equal(weights[:, 4:], 0)
        np.testing.assert_allclose(weights.sum(1), 1, atol=1e-6)
        np.testing.assert_allclose(confidence, weights[:, 0], atol=1e-6)

    def test_same_fold_excluded_from_transitions_and_popularity(self):
        self.assertEqual(fold_id(1), fold_id(2))
        self.assertNotEqual(fold_id(1), fold_id(3))
        samples = [row(1, [0], 1), row(3, [0], 4), row(2, [0], 2),
                   row(1, [1], 3), row(3, [1], 5)]
        before = build(samples, 7)
        samples[0] = row(1, [0], 6)
        after = build(samples, 7)
        for original, changed in zip(before, after):
            np.testing.assert_array_equal(original[[0, 2, 3]], changed[[0, 2, 3]])
        self.assertIn(1, before[0][1])
        self.assertIn(6, after[0][1])

    def test_custom_histories_only_affect_their_own_queries(self):
        samples = [row(1, [0], 2), row(1, [1], 3), row(3, [0], 4), row(3, [1], 5)]
        original = build(samples, 6)
        custom = build(samples, 6, histories=[[1], [1], [0], [1]])
        np.testing.assert_array_equal(original[0][:, 0], [4, 5, 2, 3])
        for a, b in zip(original, custom):
            np.testing.assert_array_equal(a[1:], b[1:])
            np.testing.assert_array_equal(b[0], a[1])

    def test_run_cap_reset_decay_and_self_transition(self):
        samples = [row(1, [0, 0, 0, 0, 1, 0], 2), row(3, [0], 0),
                   row(3, [0, 0], 1), row(3, [0, 0, 0, 0], 2)]
        ids, weights, confidence = build(samples, 3, k=3)
        d = .55
        # Dense manual reference: rows are 0:first, 0:second, 0:3+, 1:first.
        counts = np.array([[1, d, d**3], [0, 1, d**2], [0, 0, 1+d], [0, 0, 0]])
        popularity = np.exp2(np.array([-2, -1, 0]) / 5000)
        popularity /= popularity.sum()
        transition = (counts + 10 * popularity) / (counts.sum(1, keepdims=True) + 10)
        scores = np.array([1+d**5, d**4, d**3+d**2, d]) @ transition
        expected = scores / scores.sum()
        np.testing.assert_array_equal(ids[0], np.argsort(-expected))
        np.testing.assert_allclose(weights[0], expected[ids[0]], rtol=1e-6)
        self.assertAlmostEqual(confidence[0], expected.max(), places=6)

    def test_confidence_precedes_top_k_and_unseen_state_uses_popularity(self):
        samples = [row(1, [3], 1), row(3, [0], 1), row(3, [0], 2), row(3, [0], 0)]
        full_ids, full_weights, full_conf = build(samples, 4)
        ids, weights, conf = build(samples, 4, k=2)
        np.testing.assert_array_equal(full_ids[0, :3], [0, 2, 1])
        np.testing.assert_array_equal(ids, full_ids[:, :2])
        np.testing.assert_allclose(conf, full_conf)
        np.testing.assert_allclose(weights[0], full_weights[0, :2] / full_weights[0, :2].sum())
        self.assertLess(conf[0], weights[0, 0])

    def test_empty_inputs_and_no_training_users(self):
        ids, weights, confidence = build([], 3, k=2)
        self.assertEqual(ids.shape, (0, 2))
        self.assertEqual(weights.shape, (0, 2))
        self.assertEqual(confidence.shape, (0,))
        for output in build([row(1, [0], 2), row(2, [1], 0)], 3):
            np.testing.assert_array_equal(output, 0)
        for output in build([row(1, [], 2), row(3, [0], 1)], 3):
            np.testing.assert_array_equal(output[0], 0)

    def test_invalid_ids_dimensions_and_alignment(self):
        for sample in (row(1, [-1], 0), row(1, [3], 0), row(1, [0], 3)):
            with self.assertRaises(ValueError):
                build([sample], 3, histories=[[0]])
        for kwargs in (dict(k=0), dict(histories=[]), dict(histories=[[-1]])):
            with self.assertRaises(ValueError):
                build([row(1, [0], 1)], 3, **kwargs)
        with self.assertRaises(ValueError):
            build([], 0)


if __name__ == "__main__":
    unittest.main()

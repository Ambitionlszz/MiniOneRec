import unittest

import numpy as np

from reproduction.hard_group_reward import HardGroupReward


class HardGroupRewardTests(unittest.TestCase):
    def build(self, mode="hybrid", **kwargs):
        index = {"0": ["a0", "b0", "c0"], "1": ["a0", "b0", "c1"],
                 "2": ["a0", "b1", "c0"], "3": ["a1", "b0", "c0"]}
        vectors = np.array([[1, 0], [.9, .1], [.5, .5], [0, 1]], dtype=float)
        return HardGroupReward(index, vectors, list(index), {"p": "h"}, {"h": "a0b0c0"},
                               group_size=3, mode=mode, weight=1, **kwargs)

    def test_longest_prefix_is_ordered(self):
        reward = self.build("prefix")
        values = reward(["p"] * 3, ["a0b0c1", "a0b1c0", "a1b0c0"])
        np.testing.assert_allclose(values, [2 / 3, 1 / 3, 0])

    def test_cosine_distinguishes_candidates_without_shared_prefix(self):
        reward = self.build("cosine")
        prefix, cosine = reward.similarities("a1b0c0")
        self.assertEqual(prefix[reward.sid2row["a0b0c1"]], 0)
        self.assertEqual(prefix[reward.sid2row["a0b1c0"]], 0)
        self.assertGreater(cosine[reward.sid2row["a0b1c0"]], cosine[reward.sid2row["a0b0c1"]])

    def test_hit_group_is_unchanged_and_group_boundary_is_respected(self):
        reward = self.build()
        values = reward(["p"] * 6, ["a0b0c0", "a0b0c1", "a1b0c0",
                                    "a0b0c1", "a0b1c0", "a1b0c0"])
        self.assertEqual(values[:3], [0, 0, 0])
        self.assertGreater(values[3], values[5])
        metrics = reward.drain_metrics()
        self.assertEqual(metrics["dense/hard_group_fraction"], .5)
        self.assertEqual(metrics["dense/hard_added_signal_fraction"], 1)
        self.assertEqual(reward.drain_metrics(), {})

    def test_monitor_preserves_original_reward(self):
        reward = self.build("monitor")
        self.assertEqual(reward(["p"] * 3, ["a0b0c1", "a0b1c0", "a1b0c0"]), [0, 0, 0])
        self.assertEqual(reward.drain_metrics()["dense/effective_signal_fraction"], 0)

    def test_unknown_sid_partial_and_mixed_groups_are_rejected(self):
        reward = self.build()
        for prompts, candidates in [(["p"], ["a0b0c1"]),
                                    (["p", "q", "p"], ["a0b0c1"] * 3),
                                    (["p"] * 3, ["invalid"] * 3)]:
            with self.assertRaises(ValueError):
                reward(prompts, candidates)

    def test_explicit_item_order_and_collision_centroid(self):
        index = {"8": ["a", "b", "c"], "2": ["a", "b", "c"], "5": ["x", "y", "z"]}
        reward = HardGroupReward(index, [[0, 1], [1, 0], [1, 0]], ["5", "8", "2"], {}, {}, group_size=2)
        np.testing.assert_allclose(reward.vectors[reward.sid2row["abc"]], [1, 0])
        np.testing.assert_allclose(reward.vectors[reward.sid2row["xyz"]], [0, 1])
        with self.assertRaises(ValueError):
            HardGroupReward(index, [[1, 0]] * 3, ["8", "2", "2"], {}, {})

    def test_hybrid_is_fixed_combination(self):
        candidates = ["a0b0c1", "a0b1c0", "a1b0c0"]
        prefix = np.array(self.build("prefix")(["p"] * 3, candidates))
        cosine = np.array(self.build("cosine")(["p"] * 3, candidates))
        hybrid = self.build(prefix_weight=.25)(["p"] * 3, candidates)
        np.testing.assert_allclose(hybrid, .25 * prefix + .75 * cosine)

    def test_selection_uses_validation_and_hr_guard(self):
        from reproduction.hard_group_reward import select_variant
        results = {"C00": {"HR@10": .13, "NDCG@10": .09},
                   "C01": {"HR@10": .12, "NDCG@10": .11},
                   "C02": {"HR@10": .14, "NDCG@10": .10},
                   "C03": {"HR@10": .13, "NDCG@10": .09}}
        self.assertEqual(select_variant(results), "C02")
        del results["C02"]
        self.assertIsNone(select_variant(results))

    def test_parallel_finalists_keep_the_same_validation_guard(self):
        from reproduction.hard_group_reward import select_finalists
        results = {"C00": {"HR@10": .13, "NDCG@10": .09},
                   "C01": {"HR@10": .14, "NDCG@10": .11},
                   "C02": {"HR@10": .13, "NDCG@10": .10},
                   "C03": {"HR@10": .12, "NDCG@10": .12}}
        self.assertEqual(select_finalists(results), ["C01", "C02"])


if __name__ == "__main__":
    unittest.main()

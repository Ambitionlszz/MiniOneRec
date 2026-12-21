import csv
import io
import math
import unittest
from pathlib import Path
from statistics import mean, stdev
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix

from reproduction.unique_reward import build_cf, fold_id, group_advantages


def synthetic_graphs(rows, item_count, folds=5):
    source = io.StringIO()
    writer = csv.writer(source)
    writer.writerow(("user_id", "history_item_id", "item_id"))
    writer.writerows(rows)
    source.seek(0)
    with patch.object(Path, "open", return_value=source):
        return build_cf(Path("synthetic.csv"), item_count, folds)


def standardize(scores):
    return np.array([(x - mean(scores)) / (stdev(scores) + 1e-4) for x in scores],
                    dtype=np.float32)


class ItemCFTests(unittest.TestCase):
    def test_stable_folds_and_user_level_exclusion(self):
        self.assertEqual([fold_id(i) for i in range(4)], [4, 0, 0, 1])
        self.assertEqual(fold_id("1"), fold_id(1))
        graphs = synthetic_graphs([
            (1, ["0", "0"], 1), (1, [1], 2), (1, [1], 2),
            (2, [2], 3), (3, [0], 3), (6, [0], 4),
        ], 6)
        self.assertEqual(len(graphs), 5)
        for graph in graphs:
            self.assertIsInstance(graph, csr_matrix)
            self.assertEqual(graph.shape, (6, 6))
            self.assertEqual((graph != graph.T).nnz, 0)
            self.assertFalse(graph.diagonal().any())
            self.assertEqual(graph[5].nnz, 0)
        # Excluding fold 0 removes both users 1 and 2, including all their rows.
        self.assertEqual(graphs[0].nnz, 4)
        self.assertEqual(graphs[0][1].nnz + graphs[0][2].nnz, 0)
        self.assertAlmostEqual(graphs[0][0, 3], 1 / math.sqrt(2))
        self.assertEqual(graphs[1][0, 3], 0)
        self.assertEqual(graphs[1][0, 1], 1)
        self.assertAlmostEqual(graphs[1][0, 2], 1 / math.sqrt(2))
        self.assertAlmostEqual(graphs[2][0, 2], 1 / math.sqrt(6))

    def test_no_top_k_and_empty_training_fold(self):
        graphs = synthetic_graphs([(1, list(range(110)), 110)], 111, folds=2)
        held_out = fold_id(1, 2)
        self.assertEqual(graphs[held_out].nnz, 0)
        self.assertEqual(graphs[1 - held_out][110].nnz, 110)
        self.assertTrue(all(g.nnz == 0 for g in synthetic_graphs([], 3)))

    def test_invalid_training_ids(self):
        for row in [(1, [-1], 0), (1, [0], 2)]:
            with self.assertRaises(ValueError):
                synthetic_graphs([row], 2)


class GroupAdvantagesTests(unittest.TestCase):
    def test_rule_and_ranking_with_duplicate_hits_and_misses(self):
        candidates = np.array([[3, 2, 3, 2], [0, 1, 2, 3], [1, 1, 1, 1]])
        args = candidates, np.array([2, 4, 1]), np.zeros(3, dtype=int), None
        binary, metrics = group_advantages(*args, "binary")
        ranking, _ = group_advantages(*args, "ranking")
        discounts = [1 / math.log2(i + 2) for i in range(4)]
        penalties = [-d / sum(discounts) for d in discounts]
        np.testing.assert_allclose(binary[0], standardize([0, 1, 0, 1]))
        np.testing.assert_allclose(ranking[0], standardize([penalties[0], 1, penalties[2], 1]))
        for result in (binary, ranking):
            self.assertEqual(result.dtype, np.float32)
            self.assertEqual(result.shape, candidates.shape)
            np.testing.assert_array_equal(result[1:], 0)
        self.assertEqual(metrics["hit_group_rate"], 2 / 3)
        self.assertEqual(metrics["active_group_rate"], 1 / 3)
        self.assertEqual(metrics["cf_rescued_rate"], 0)
        self.assertEqual(metrics["unique_rate"], 7 / 12)
        self.assertEqual(metrics["unique_group_rate"], 1 / 3)

    def test_cf_only_looks_up_misses_and_weights_after_normalizing(self):
        graphs = synthetic_graphs([(1, [0], 1), (3, [0], 2)], 4)
        candidates = np.array([[0, 1, 2], [1, 2, 1], [1, 2, 1], [0, 1, 2]])
        # The hit group's fold has no graph and must never be looked up.
        args = candidates, np.array([1, 0, 0, 3]), np.array([99, 0, 1, 0])
        ranking, _ = group_advantages(*args, None, "ranking")
        cf, metrics = group_advantages(*args, graphs, "cf")
        np.testing.assert_array_equal(cf[0], ranking[0])
        np.testing.assert_allclose(cf[1], .2 * standardize([0, 1, 0]))
        np.testing.assert_allclose(cf[2], .2 * standardize([1, 0, 1]))
        np.testing.assert_array_equal(cf[3], 0)
        self.assertEqual(metrics["hit_group_rate"], .25)
        self.assertEqual(metrics["active_group_rate"], .75)
        self.assertEqual(metrics["cf_rescued_rate"], .5)
        self.assertTrue(all(type(value) is float for value in metrics.values()))
        disabled, metrics = group_advantages(*args, graphs, "cf", weight=0)
        np.testing.assert_array_equal(disabled, ranking)
        self.assertEqual(metrics["cf_rescued_rate"], 0)

    def test_tied_scores_singletons_and_empty_batch(self):
        graph = csr_matrix(([.3, .3], ([0, 0], [1, 2])), shape=(3, 3))
        for candidates in (np.array([[1, 2, 1]]), np.array([[1], [0]]),
                           np.empty((0, 2), dtype=int)):
            zeros = np.zeros(len(candidates), dtype=int)
            adv, metrics = group_advantages(candidates, zeros, zeros, [graph], "cf")
            self.assertEqual(adv.shape, candidates.shape)
            np.testing.assert_array_equal(adv, 0)
            self.assertEqual(metrics["active_group_rate"], 0)
            self.assertTrue(all(math.isfinite(x) for x in metrics.values()))

    def test_invalid_mode_fold_or_group(self):
        ids = np.array([0])
        with self.assertRaises(ValueError):
            group_advantages(np.array([[1, 2]]), ids, ids, None, "unknown")
        with self.assertRaises(ValueError):
            group_advantages(np.empty((1, 0), dtype=int), ids, ids, None, "ranking")
        with self.assertRaises(ValueError):
            group_advantages(np.array([[1, 2]]), ids, ids, None, "cf")
        with self.assertRaises(ValueError):
            group_advantages(np.array([[1, 2]]), ids, np.array([-1]), [csr_matrix((3, 3))], "cf")


if __name__ == "__main__":
    unittest.main()

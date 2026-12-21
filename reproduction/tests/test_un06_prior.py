import csv
import io
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from reproduction.un06_prior import build_prior
from reproduction.unique_reward import fold_id


def synthetic(rows, item_count=8, **kwargs):
    source = io.StringIO()
    writer = csv.writer(source)
    writer.writerow(("user_id", "history_item_id", "item_id"))
    writer.writerows(rows)
    source.seek(0)
    path = Path("train.csv")
    with patch.object(Path, "open", autospec=True, return_value=source) as opened:
        result = build_prior(path, item_count, **kwargs)
        opened.assert_called_once_with(path, encoding="utf-8", newline="")
    return result


class PriorTests(unittest.TestCase):
    def test_all_folds_and_csv_order(self):
        users = [next(i for i in range(100) if fold_id(i) == f) for f in (4, 1, 3, 0, 2)]
        rows = [(user, [0], i + 1) for i, user in enumerate(users)]
        ids, weights = synthetic(rows)
        self.assertEqual(ids.dtype, np.int64)
        self.assertEqual(weights.dtype, np.float32)
        self.assertEqual(ids.shape, (5, 16))
        self.assertEqual(weights.shape, ids.shape)
        for i in range(5):
            np.testing.assert_array_equal(ids[i, :4], np.delete(np.arange(1, 6), i))
        np.testing.assert_allclose(weights[:, :4], .25)
        np.testing.assert_array_equal(weights[:, 4:], 0)
        np.testing.assert_array_equal(ids[:, 4:], 0)

    def test_same_fold_users_and_target_mutation(self):
        self.assertEqual(fold_id(1), fold_id(2))
        self.assertNotEqual(fold_id(1), fold_id(3))
        rows = [(1, [0], 1), (3, [0], 4), (1, [0], 2), (2, [0], 3)]
        with patch("reproduction.un06_prior._BLOCK_SIZE", 2):
            ids, weights = synthetic(rows)
        rows[0] = (1, [0], 5)
        changed_ids, changed_weights = synthetic(rows)
        same_fold = [0, 2, 3]
        np.testing.assert_array_equal(ids[same_fold, 0], 4)
        np.testing.assert_array_equal(weights[same_fold, 0], 1)
        np.testing.assert_array_equal(ids[same_fold], changed_ids[same_fold])
        np.testing.assert_array_equal(weights[same_fold], changed_weights[same_fold])
        self.assertIn(1, ids[1])
        self.assertIn(5, changed_ids[1])

    def test_decay_separate_maxima_and_top_k(self):
        # The last item has two equally likely successors, each with CF 1/sqrt(2).
        users = [i for i in range(100) if fold_id(i) != fold_id(1)]
        rows = [(1, [0, 1], 6), (users[0], [0], 2), (users[1], [1], 3), (users[2], [1], 4)]
        ids, weights = synthetic(rows, k=4)
        score = .65 + .35 / (np.sqrt(2) * .8)
        np.testing.assert_array_equal(ids[0], [3, 4, 2, 0])
        np.testing.assert_allclose(weights[0], np.array([score, score, .35, 0]) / (2 * score + .35),
                                   rtol=1e-6)
        ids, weights = synthetic(rows, k=2)
        np.testing.assert_array_equal(ids[0], [3, 4])
        np.testing.assert_allclose(weights[0], [.5, .5])

    def test_empty_history_no_edges_and_real_zero_id(self):
        rows = [(1, [], 1), (1, [2], 3), (1, ["1"], 3), (3, [0], 1)]
        ids, weights = synthetic(rows, item_count=4)
        np.testing.assert_array_equal(ids[:3], 0)
        np.testing.assert_array_equal(weights[:2], 0)
        np.testing.assert_array_equal(weights[2], [1] + [0] * 15)
        self.assertTrue(np.isfinite(weights).all())
        for rows in ([], [(1, [0], 1)]):
            ids, weights = synthetic(rows)
            self.assertEqual(ids.shape, (len(rows), 16))
            np.testing.assert_array_equal(ids, 0)
            np.testing.assert_array_equal(weights, 0)

    def test_invalid_ids(self):
        for row in [(1, [-1], 0), (1, [0], 8)]:
            with self.assertRaises(ValueError):
                synthetic([row])


if __name__ == "__main__":
    unittest.main()

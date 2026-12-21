import csv
import io
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from reproduction.un02_teacher import build_teacher
from reproduction.unique_reward import fold_id


def synthetic_teacher(rows, item_count=12, **kwargs):
    source = io.StringIO()
    writer = csv.writer(source)
    writer.writerow(("user_id", "history_item_id", "item_id"))
    writer.writerows(rows)
    with patch.object(Path, "open", side_effect=lambda **_: io.StringIO(source.getvalue())):
        return build_teacher(Path("synthetic_train.csv"), item_count, **kwargs)


class TeacherTests(unittest.TestCase):
    def test_all_folds_exclude_every_user_in_the_row_fold(self):
        users = [next(u for u in range(100) if fold_id(u) == f) for f in (4, 0, 2, 1, 3)]
        users.append(next(u for u in range(100) if fold_id(u) == 0 and u not in users))
        rows = [(user, [0], item) for item, user in enumerate(users, 1)]
        ids, weights = synthetic_teacher(rows)
        self.assertEqual(ids.shape, (len(rows), 8))
        self.assertEqual(weights.shape, ids.shape)
        self.assertEqual(ids.dtype, np.int64)
        self.assertEqual(weights.dtype, np.float32)
        for i, user in enumerate(users):
            expected = [item for other, _, item in rows if fold_id(other) != fold_id(user)]
            n = len(expected)
            np.testing.assert_array_equal(ids[i, :n], expected)
            np.testing.assert_allclose(weights[i, :n], 1 / n)
            np.testing.assert_array_equal(ids[i, n:], 0)
            np.testing.assert_array_equal(weights[i, n:], 0)

    def test_target_change_does_not_change_own_teacher(self):
        others = [(1, [4], 5), (2, [1], 6), (3, [1], 2)]
        before = synthetic_teacher([(1, [1], 7), *others])
        after = synthetic_teacher([(1, [1], 2), *others])
        for a, b in zip(before, after):
            np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(before[0][0], [2] + [0] * 7)
        np.testing.assert_array_equal(before[1][0], [1] + [0] * 7)

    def test_repeat_occurrences_and_history_items_are_retained(self):
        ids, weights = synthetic_teacher([(1, ["1", "1", "2"], 7), (3, [1], 2)])
        np.testing.assert_array_equal(ids[0, :2], [2, 1])
        scores = np.array([0.8 ** 2 + 0.8, 1])
        np.testing.assert_allclose(weights[0, :2], scores / scores.sum())

    def test_item_zero_can_have_positive_weight(self):
        ids, weights = synthetic_teacher([(1, [1], 7), (3, [1], 0)])
        np.testing.assert_array_equal(ids[0], 0)
        np.testing.assert_array_equal(weights[0], [1] + [0] * 7)

    def test_topk_normalizes_only_selected_items(self):
        rows = [(1, [0], 11), (3, list(range(10)), 10)]
        for k in (8, 3):
            ids, weights = synthetic_teacher(rows, topk=k)
            np.testing.assert_array_equal(ids[0], np.arange(1, k + 1))
            np.testing.assert_allclose(weights[0], 1 / k)

    def test_empty_history_no_neighbors_and_empty_csv(self):
        ids, weights = synthetic_teacher([(1, [], 2), (1, [3], 4), (3, [2], 0)])
        np.testing.assert_array_equal(ids[:2], 0)
        np.testing.assert_array_equal(weights[:2], 0)
        for output in synthetic_teacher([]):
            self.assertEqual(output.shape, (0, 8))


if __name__ == "__main__":
    unittest.main()

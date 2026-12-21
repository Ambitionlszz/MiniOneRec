import unittest
import numpy as np

from reproduction.collaborative_signals import train_graph


class GraphTests(unittest.TestCase):
    def test_overlapping_prefixes_do_not_duplicate_users_or_edges(self):
        sample = {"user_id": "u", "history_item_id": "['0', '1']", "item_id": "2"}
        short = {"user_id": "u", "history_item_id": "['0']", "item_id": "1"}
        first = train_graph([sample], ["0", "1", "2"])
        second = train_graph([short, sample, sample], ["0", "1", "2"])
        for a, b in zip(first, second):
            np.testing.assert_allclose(a.toarray(), b.toarray())
        np.testing.assert_allclose(first[2].toarray(), [[0, 1, 0], [0, 0, 1], [0, 0, 0]])

    def test_explicit_order(self):
        sample = {"user_id": "u", "history_item_id": "['0']", "item_id": "2"}
        _, _, transition = train_graph([sample], ["2", "1", "0"])
        self.assertEqual(transition[2, 0], 1)


if __name__ == "__main__":
    unittest.main()

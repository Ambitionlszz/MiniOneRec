import unittest
import numpy as np

from reproduction.semantic_initialization import centroid_table


class CentroidTests(unittest.TestCase):
    def test_explicit_item_order_and_residual(self):
        index = {"a": ["a0", "b0", "c0"], "b": ["a0", "b1", "c1"],
                 "c": ["a1", "b0", "c2"], "d": ["a1", "b1", "c3"]}
        order = ["d", "b", "a", "c"]
        vectors = np.array([[4., 2.], [2., 0.], [0., 0.], [4., 0.]])
        tokens, values = centroid_table(index, order, vectors)
        table = dict(zip(tokens, values))
        np.testing.assert_allclose(table["a0"], [-1.5, -.5])
        tokens, values = centroid_table(index, order, vectors, residual=True)
        table = dict(zip(tokens, values))
        reconstructed = np.stack([sum(table[token] for token in index[item]) for item in order])
        np.testing.assert_allclose(reconstructed, vectors - vectors.mean(axis=0))

    def test_reject_mismatched_order(self):
        with self.assertRaises(ValueError):
            centroid_table({"a": ["x", "y", "z"]}, ["b"], np.zeros((1, 2)))


if __name__ == "__main__":
    unittest.main()

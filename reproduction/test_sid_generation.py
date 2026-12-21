import math
import unittest
import torch

from reproduction.sid_generation import SIDTrieProcessor


class TrieTests(unittest.TestCase):
    def test_prefix_bias_telescopes_to_complete_sid_probability(self):
        processor = SIDTrieProcessor([[1, 2, 3, 9], [1, 4, 5, 9], [6, 7, 8, 9]],
                                    prompt_length=1, item_masses=[2., 1., 7.], weight=.5)
        for code, mass in [([1, 2, 3], 2.), ([1, 4, 5], 1.), ([6, 7, 8], 7.)]:
            bias = sum(processor.branch_bias(tuple(code[:j]), token) for j, token in enumerate(code))
            self.assertAlmostEqual(bias, .5 * math.log(mass / 10.))

    def test_masks_invalid_and_preserves_raw_model_scores(self):
        processor = SIDTrieProcessor([[1, 2, 3, 9], [1, 4, 5, 9]], prompt_length=1)
        logits = torch.arange(10, dtype=torch.float32).unsqueeze(0)
        scores = processor(torch.tensor([[0, 1]]), logits)
        self.assertEqual(torch.isfinite(scores).nonzero().tolist(), [[0, 2], [0, 4]])
        self.assertAlmostEqual(float(scores[0, 4] - scores[0, 2]), 2.)


if __name__ == "__main__":
    unittest.main()

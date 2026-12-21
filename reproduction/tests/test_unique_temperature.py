import unittest
from types import SimpleNamespace
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import torch

from reproduction import unique_temperature as sweep
from reproduction.unique_data import Trie
from reproduction.unique_report import clusters, measure
from reproduction.tests.test_unique_train import Tokens


class TemperatureTest(unittest.TestCase):
    def test_no_reopen_after_main_freeze(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "protocol.json").touch()
            (root / "frozen.json").touch()
            with patch.object(sweep, "RUN", root), patch.object(sweep, "OUT", root / "extra"):
                with self.assertRaisesRegex(RuntimeError, "after main test unlock"):
                    sweep.register()

    def test_common_choice_and_ties(self):
        grid = {str(seed): {str(t): dict.fromkeys(sweep.SCORES, .1)
                           for t in sweep.TEMPS} for seed in sweep.SEEDS}
        self.assertEqual(sweep.select(grid)[0], 1.)
        grid["42"]["1.5"]["NDCG@10"] = .25
        grid["2024"]["1.25"]["NDCG@10"] = .2
        self.assertEqual(sweep.select(grid)[0], 1.5)
        grid["3407"]["1.25"]["NDCG@10"] = .2
        self.assertEqual(sweep.select(grid)[0], 1.25)

    def test_temperature_preserves_mask_and_normalization(self):
        labels = {"0": ["<a_0>", "<b_0>", "<c_0>"], "1": ["<a_1>", "<b_0>", "<c_0>"]}
        calibrated = sweep.CalibratedTrie(labels, Tokens(), "cpu")
        weights = torch.arange(800.).view(800, 1)
        args = (SimpleNamespace(lm_head=SimpleNamespace(weight=weights)), torch.ones(1, 1, 1),
                torch.tensor([[0]]), 0)
        base = Trie(labels, Tokens(), "cpu").distribution(*args)
        self.assertTrue(torch.equal(calibrated.distribution(*args), base))
        calibrated.temperature = 1.5
        p = calibrated.distribution(*args).exp()
        self.assertTrue(torch.all(p[..., 2:] == 0))
        self.assertLess(p.max(), base.exp().max())
        self.assertAlmostEqual(float(p.sum()), 1., places=6)

    def test_pair_and_bootstrap(self):
        data = [SimpleNamespace(user="repeat", item=0), SimpleNamespace(user="repeat", item=50),
                SimpleNamespace(user="different", item=2)]
        predictions = {g: [np.tile(np.arange(50), (3, 1)) for _ in sweep.SEEDS] for g in sweep.GROUPS}
        predictions["cf"] = [np.tile(np.arange(50, 100), (3, 1)) for _ in sweep.SEEDS]
        result = sweep.effects(data, predictions)
        self.assertAlmostEqual(result["cf vs multi"]["HR@10"]["delta"], -1/3)
        self.assertEqual(result["cf vs multi"]["HR@10"]["ci95"], [-1., 0.])
        hits = measure(np.stack(predictions["cf"]), np.array([e.item for e in data]))
        self.assertEqual(hits[0, 1, 1], 1.)
        ci = clusters(np.array([[-1], [1], [-1]]), [e.user for e in data])
        np.testing.assert_array_equal(ci[:, 0], [-1., 0.])

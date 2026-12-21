from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from reproduction import unique_index as ui


class UniqueIndexTest(unittest.TestCase):
    def test_numeric_id_alignment(self):
        old = {"10": ["<a_1>", "<b_0>", "<c_10>"], "2": ["<a_0>", "<b_1>", "<c_2>"]}
        vectors = np.array([[100.], [20.]])
        ids, content, codes = ui.align(vectors, ["10", "2"], old)
        self.assertEqual(ids, ["2", "10"])
        self.assertEqual(content.device.type, "cpu")
        self.assertEqual(content.tolist(), [[20.], [100.]])
        self.assertEqual(codes.tolist(), [[0, 1, 2], [1, 0, 10]])
        with self.assertRaises(ValueError):
            ui.align(vectors, ["2", "2"], old)
        old["2"][-1] = "<c_256>"
        with self.assertRaises(ValueError):
            ui.align(vectors, ids, old)

    def test_minimum_cost_can_move_an_initially_unique_suffix(self):
        raw = np.array([[1, 2, 0], [1, 2, 0], [1, 2, 1], [1, 3, 0]])
        residuals = np.array([[4.], [0.], [11.], [1.]])
        book = np.array([[0.], [10.], [20.]])
        new, maximum = ui.assign(raw, residuals, book)
        self.assertEqual(maximum, 3)
        np.testing.assert_array_equal(new[:, :2], raw[:, :2])
        self.assertEqual(new[:, 2].tolist(), [1, 0, 2, 0])
        self.assertEqual(raw[:, 2].tolist(), [0, 0, 1, 0])
        with self.assertRaisesRegex(ValueError, "capacity"):
            ui.assign(raw, residuals, book[:2])

    def test_rejects_invalid_assignment(self):
        raw = np.zeros((2, 3), dtype=np.int64)
        for row, reason in [([1, 0, 1], "prefix"), ([0, 0, 0], "one-to-one"),
                            ([0, 0, 2], "outside")]:
            invalid = raw.copy()
            invalid[1] = row
            with self.subTest(row=row), patch.object(ui, "resolve_collisions", return_value=invalid):
                with self.assertRaisesRegex(ValueError, reason):
                    ui.assign(raw, np.zeros((2, 1)), np.zeros((2, 1)))

    def test_metrics_decode_final_embeddings(self):
        layers = [SimpleNamespace(embedding=torch.nn.Embedding.from_pretrained(torch.tensor(values)))
                  for values in ([[1.]], [[2.]], [[0.], [2.]])]
        model = SimpleNamespace(rq=SimpleNamespace(vq_layers=layers), decoder=lambda x: 2 * x)
        raw = np.zeros((2, 3), dtype=np.int64)
        new = raw.copy()
        new[1, 2] = 1
        content = torch.full((2, 1), 6.)
        before = ui.metrics(model, content, raw, raw)
        self.assertEqual(before["collision_items"], 2)
        self.assertEqual(before["decoded_mse"], 0.)
        self.assertEqual(ui.metrics(model, content, raw, new), {
            "unique_sids": 2, "collision_items": 0, "changed_from_raw": 1, "decoded_mse": 8.,
        })

    def test_conflicting_audit_blocks_even_missing_index(self):
        directory = MagicMock()
        items, audit = MagicMock(), MagicMock()
        directory.__truediv__.side_effect = {"items.json": items, "audit.json": audit}.__getitem__
        items.exists.return_value = False
        audit.exists.return_value = True
        audit.read_bytes.return_value = b"{}"
        with self.assertRaises(FileExistsError):
            ui.publish(directory, {}, {})
        items.open.assert_not_called()
        audit.open.assert_not_called()

"""CPU-only, user-held-out ItemCF teacher for UN02 training rows."""
import ast
import csv
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from reproduction.unique_reward import build_cf, fold_id


def build_teacher(train_csv: Path, item_count: int, topk=8) -> tuple[np.ndarray, np.ndarray]:
    """Return ranked item IDs and normalized weights in training CSV order."""
    if topk < 1:
        raise ValueError("topk must be positive")
    graphs = build_cf(train_csv, item_count, folds=5)
    folds, indices, values, indptr = [], [], [], [0]
    with train_csv.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            folds.append(fold_id(row["user_id"], len(graphs)))
            history = ast.literal_eval(row["history_item_id"] or "[]")
            for distance, item in enumerate(reversed(history)):
                indices.append(int(item))
                values.append(0.8 ** distance)
            indptr.append(len(indices))

    histories = csr_matrix((values, indices, indptr), shape=(len(folds), item_count),
                           dtype=np.float32)
    histories.sum_duplicates()
    ids = np.zeros((len(folds), topk), dtype=np.int64)
    weights = np.zeros(ids.shape, dtype=np.float32)
    folds = np.asarray(folds)
    for fold, graph in enumerate(graphs):
        rows = np.flatnonzero(folds == fold)
        # Bound the intermediate score matrix even for high-degree histories.
        for start in range(0, len(rows), 256):
            batch = rows[start:start + 256]
            scores = histories[batch] @ graph
            for i, row in enumerate(batch):
                lo, hi = scores.indptr[i:i + 2]
                if lo == hi:
                    continue
                items, data = scores.indices[lo:hi], scores.data[lo:hi]
                best = np.lexsort((items, -data))[:topk]
                selected = data[best]
                ids[row, :len(best)] = items[best]
                weights[row, :len(best)] = selected / selected.sum()
    return ids, weights

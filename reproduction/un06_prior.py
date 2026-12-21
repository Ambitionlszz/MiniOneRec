"""Train-only, user-cross-fitted graph priors for UN06."""
import ast
import csv
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from reproduction.collaborative_signals import train_graph
from reproduction.unique_reward import fold_id


_BLOCK_SIZE = 512


def _normalize(matrix):
    """Scale each nonempty CSR row by its maximum without densifying scores."""
    maxima = matrix.max(axis=1).toarray().ravel()
    matrix.data /= np.repeat(maxima, np.diff(matrix.indptr))
    return matrix


def _scores(histories, similarity, transition):
    lengths = np.array([len(h) for h in histories])
    ends = np.cumsum(lengths)
    items = np.concatenate(histories)
    # Offsets count backwards from the last event of each nonempty history.
    offsets = np.repeat(ends, lengths) - np.arange(1, len(items) + 1)
    decay = np.power(.8, offsets.astype(np.float32))
    history = csr_matrix((decay, items, np.r_[0, ends]),
                         shape=(len(histories), similarity.shape[0]))
    cf = _normalize(history @ similarity)
    last = _normalize(transition[items[ends - 1]])
    scores = .35 * cf + .65 * last
    scores.eliminate_zeros()
    scores.sort_indices()
    return scores


def build_prior(train_csv: Path, item_count: int, k: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Return top-k IDs and probability weights in CSV order; padding has zero weight."""
    if item_count < 1 or k < 1:
        raise ValueError("item_count and k must be positive")
    samples, histories, folds = [], [], []
    with train_csv.open(encoding="utf-8", newline="") as source:
        rows = csv.DictReader(source)
        if not {"user_id", "history_item_id", "item_id"}.issubset(rows.fieldnames or ()):
            raise ValueError("Expected user_id, history_item_id and item_id in train CSV")
        for row in rows:
            raw = ast.literal_eval(row["history_item_id"] or "[]")
            if not isinstance(raw, (list, tuple)):
                raise ValueError("Expected a list of history item IDs")
            history = list(map(int, raw))
            target = int(row["item_id"])
            if not 0 <= target < item_count or any(not 0 <= i < item_count for i in history):
                raise ValueError("Item ID outside [0, item_count)")
            user = row["user_id"]
            samples.append(dict(user_id=user, history_item_id=str(history), item_id=target))
            histories.append(history)
            folds.append(fold_id(user))

    ids = np.zeros((len(samples), k), dtype=np.int64)
    weights = np.zeros_like(ids, dtype=np.float32)
    item_order = list(map(str, range(item_count)))
    folds = np.asarray(folds)
    for fold in np.unique(folds):
        query = [i for i in np.flatnonzero(folds == fold) if histories[i]]
        train = np.flatnonzero(folds != fold)
        if not query or not train.size:
            continue
        _, similarity, transition = train_graph((samples[i] for i in train), item_order)
        for start in range(0, len(query), _BLOCK_SIZE):
            block = query[start:start + _BLOCK_SIZE]
            scores = _scores([histories[i] for i in block], similarity, transition)
            for j, i in enumerate(block):
                lo, hi = scores.indptr[j:j + 2]
                if lo == hi:
                    continue
                values = scores.data[lo:hi]
                # Sorted CSR indices break ties in favor of smaller item IDs.
                top = np.argsort(-values, kind="stable")[:k]
                selected = values[top]
                ids[i, :len(top)] = scores.indices[lo:hi][top]
                weights[i, :len(top)] = selected / selected.sum()
    return ids, weights

"""Train-only, user-cross-fitted repeat-state teacher for UN11."""
import ast

import numpy as np
from scipy import sparse

from reproduction.unique_reward import fold_id


_DECAY = .55
_HALF_LIFE = 5000
_SMOOTHING = 10.
_BLOCK_SIZE = 256


def _states(histories, count):
    """Encode each occurrence by item and consecutive run length (1, 2, 3+)."""
    indptr, indices, values = [0], [], []
    for history in histories:
        if not isinstance(history, (list, tuple)):
            raise ValueError("Expected a list of history item IDs")
        previous, run = None, 0
        for pos, raw in enumerate(history):
            item = int(raw)
            if not 0 <= item < count:
                raise ValueError("History item ID outside [0, count)")
            run = min(run + 1, 3) if item == previous else 1
            previous = item
            indices.append(3 * item + run - 1)
            values.append(_DECAY ** (len(history) - pos - 1))
        indptr.append(len(indices))
    return sparse.csr_matrix((values, indices, indptr), shape=(len(indptr) - 1, 3 * count),
                             dtype=np.float32)


def _fit(states, targets, count):
    n = len(targets)
    labels = sparse.csr_matrix((np.ones(n, np.float32), (np.arange(n), targets)),
                               shape=(n, count))
    transitions = (states.T @ labels).tocsr()
    # Recency is measured in retained training rows, not wall-clock time.
    recency = np.exp2((np.arange(n) - n + 1) / _HALF_LIFE).astype(np.float32)
    popularity = np.bincount(targets, weights=recency, minlength=count).astype(np.float32)
    popularity /= popularity.sum()
    return transitions, popularity


def build(samples, count, k=64, histories=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return top-k IDs, top-k probabilities and full-catalog top-1 probability.

    Optional histories replace queries only. Empty queries or missing training
    folds yield zero weights and confidence. Zero-weight IDs are padding.
    """
    if count < 1 or k < 1:
        raise ValueError("count and k must be positive")
    n = len(samples)
    if histories is not None and len(histories) != n:
        raise ValueError("Query histories must align with samples")
    targets = np.array([int(row["item_id"]) for row in samples], dtype=np.int64)
    if np.any((targets < 0) | (targets >= count)):
        raise ValueError("Target item ID outside [0, count)")
    folds = np.array([fold_id(row["user_id"]) for row in samples], dtype=np.intp)
    original = _states((ast.literal_eval(row["history_item_id"] or "[]")
                        for row in samples), count)
    queries = original if histories is None else _states(histories, count)
    ids = np.zeros((n, k), dtype=np.int64)
    weights = np.zeros((n, k), dtype=np.float32)
    confidence = np.zeros(n, dtype=np.float32)
    width = min(k, count)

    for fold in np.unique(folds):
        train = np.flatnonzero(folds != fold)
        if not train.size:
            continue
        transitions, popularity = _fit(original[train], targets[train], count)
        scale = sparse.diags(1. / (transitions.sum(axis=1).A1 + _SMOOTHING))
        rows = np.flatnonzero((folds == fold) & (np.diff(queries.indptr) > 0))
        for start in range(0, len(rows), _BLOCK_SIZE):
            block = rows[start:start + _BLOCK_SIZE]
            # Apply the dense popularity prior only to this block of queries.
            scaled = queries[block] @ scale
            scores = (scaled @ transitions).toarray()
            scores += _SMOOTHING * scaled.sum(axis=1).A * popularity
            top = np.argsort(-scores, axis=1, kind="stable")[:, :width]
            selected = np.take_along_axis(scores, top, axis=1)
            confidence[block] = selected[:, 0] / scores.sum(axis=1)
            ids[block, :width] = np.where(selected > 0, top, 0)
            weights[block, :width] = selected / selected.sum(axis=1, keepdims=True)
    return ids, weights, confidence

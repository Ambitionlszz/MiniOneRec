"""CPU group advantages and user-held-out ItemCF for GRPO."""
import ast
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix


def fold_id(user_id, folds=5) -> int:
    """Use the same fold for a CSV user ID and its integer representation."""
    if folds < 1:
        raise ValueError("folds must be positive")
    digest = hashlib.blake2b(str(user_id).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % folds


def _interactions(train_csv, item_count, folds):
    users = defaultdict(set)
    with train_csv.open(encoding="utf-8", newline="") as source:
        rows = csv.DictReader(source)
        if not {"user_id", "history_item_id", "item_id"}.issubset(rows.fieldnames or ()):
            raise ValueError("Expected user_id, history_item_id and item_id in train CSV")
        for row in rows:
            history = ast.literal_eval(row["history_item_id"] or "[]")
            if not isinstance(history, (list, tuple)):
                raise ValueError("Expected a list of history item IDs")
            items = users[row["user_id"]]
            items.update(map(int, history))
            items.add(int(row["item_id"]))

    indptr, indices, user_folds = [0], [], []
    for user, items in users.items():
        if min(items) < 0 or max(items) >= item_count:
            raise ValueError("Item ID outside [0, item_count)")
        indices.extend(sorted(items))
        indptr.append(len(indices))
        user_folds.append(fold_id(user, folds))
    data = np.ones(len(indices), dtype=np.float32)
    matrix = csr_matrix((data, indices, indptr), shape=(len(users), item_count))
    return matrix, np.asarray(user_folds, dtype=np.intp)


def build_cf(train_csv: Path, item_count: int, folds=5) -> list[csr_matrix]:
    """Graph f contains every nonzero item pair from users outside fold f."""
    if item_count < 1 or folds < 1:
        raise ValueError("item_count and folds must be positive")
    interactions, user_folds = _interactions(train_csv, item_count, folds)
    graphs = []
    for held_out in range(folds):
        train = interactions[user_folds != held_out]
        graph = train.T.tocsr() @ train
        counts = graph.diagonal()
        graph.setdiag(0)
        graph.eliminate_zeros()
        # Normalize stored co-occurrences only; never allocate an item-by-item array.
        norms = np.repeat(counts, np.diff(graph.indptr))
        norms *= counts[graph.indices]
        graph.data /= np.sqrt(norms, out=norms)
        graph.sort_indices()
        graphs.append(graph)
    return graphs


def group_advantages(candidates, targets, folds, graphs, mode, weight=0.2):
    """Return [B, G] float32 advantages and rates over the batch.

    cf_rescued_rate counts active all-miss groups divided by B. unique_rate
    is the mean fraction of distinct candidates within each group.
    """
    if mode not in ("binary", "ranking", "cf"):
        raise ValueError(f"Unknown reward mode: {mode}")
    if candidates.ndim != 2 or candidates.shape[1] == 0:
        raise ValueError("Expected candidates with shape [B, G] and G > 0")
    batch, size = candidates.shape
    if targets.shape != (batch,) or folds.shape != (batch,):
        raise ValueError("Expected targets and folds with shape [B]")
    if any(a.dtype.kind not in "iu" for a in (candidates, targets, folds)):
        raise ValueError("Expected integer item and fold IDs")
    if np.any(candidates < 0) or np.any(targets < 0):
        raise ValueError("Item IDs must be nonnegative")

    hits = candidates == targets[:, None]
    hit_groups = hits.any(axis=1)
    rewards = hits.astype(np.float64)
    if mode != "binary":
        # rl.ranking_rewards adds a position penalty only to misses in hit groups.
        discounts = 1.0 / np.log2(np.arange(size) + 2)
        rewards -= (hit_groups[:, None] & ~hits) * (discounts / discounts.sum())

    if mode == "cf" and weight and not hit_groups.all():
        if graphs is None:
            raise ValueError("CF needs held-out graphs for all-miss groups")
        for fold in np.unique(folds[~hit_groups]):
            if not 0 <= fold < len(graphs):
                raise ValueError("No graph for requested fold")
            rows = (~hit_groups) & (folds == fold)
            # Paired CSR indexing reads just the requested target/candidate entries.
            values = graphs[fold][targets[rows].repeat(size), candidates[rows].ravel()]
            rewards[rows] = np.asarray(values).reshape(-1, size)

    # Skip constant groups explicitly, including singletons and tied nonzero CF scores.
    active = np.ptp(rewards, axis=1) > 0
    advantages = np.zeros_like(rewards, dtype=np.float32)
    if active.any():
        scores = rewards[active]
        normalized = (scores - scores.mean(axis=1, keepdims=True)) / (
            scores.std(axis=1, ddof=1, keepdims=True) + 1e-4
        )
        if mode == "cf":
            normalized[~hit_groups[active]] *= weight
        advantages[active] = normalized

    distinct = 1 + np.count_nonzero(np.diff(np.sort(candidates, axis=1), axis=1), axis=1)
    groups = max(batch, 1)
    metrics = {
        "hit_group_rate": float(hit_groups.sum() / groups),
        "active_group_rate": float(active.sum() / groups),
        "cf_rescued_rate": float((active & ~hit_groups).sum() / groups),
        "unique_rate": float(distinct.sum() / (groups * size)),
        "unique_group_rate": float((distinct == size).sum() / groups),
    }
    return advantages, metrics

"""Train-only item co-occurrence, transitions, and low-rank teacher features."""
import ast
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse

from reproduction.common import now, read_json, rows, sha256, write_json, SUFFIX


def train_graph(samples, item_order, neighbors=100):
    item_to_row = {item: i for i, item in enumerate(item_order)}
    if len(item_to_row) != len(item_order):
        raise ValueError("Duplicate item IDs")
    users, edges = defaultdict(set), defaultdict(set)
    for sample in samples:
        sequence = [str(i) for i in ast.literal_eval(sample["history_item_id"])] + [str(sample["item_id"])]
        sequence = [item_to_row[item] for item in sequence]
        user = sample["user_id"]
        users[user].update(sequence)
        edges[user].update(zip(sequence[:-1], sequence[1:]))
    row_ids, columns, values = [], [], []
    for row, user in enumerate(sorted(users)):
        items = sorted(users[user])
        row_ids.extend([row] * len(items))
        columns.extend(items)
        values.extend([1. / np.sqrt(np.log2(2. + len(items)))] * len(items))
    matrix = sparse.csr_matrix((values, (row_ids, columns)), shape=(len(users), len(item_order)), dtype=np.float32)
    similarity = (matrix.T @ matrix).tocsr()
    diagonal = np.asarray(similarity.diagonal()).clip(1e-12)
    similarity = sparse.diags(diagonal ** -.5) @ similarity @ sparse.diags(diagonal ** -.5)
    similarity.setdiag(0)
    similarity.eliminate_zeros()
    similarity = similarity.tolil()
    for i in range(len(item_order)):
        if len(similarity.data[i]) > neighbors:
            keep = np.argsort(similarity.data[i], kind="stable")[-neighbors:]
            similarity.rows[i] = [similarity.rows[i][j] for j in keep]
            similarity.data[i] = [similarity.data[i][j] for j in keep]
    edge_rows, edge_columns = [], []
    for user in sorted(edges):
        for left, right in sorted(edges[user]):
            edge_rows.append(left)
            edge_columns.append(right)
    transition = sparse.csr_matrix((np.ones(len(edge_rows), dtype=np.float32), (edge_rows, edge_columns)),
                                   shape=(len(item_order), len(item_order)))
    normalization = np.asarray(transition.sum(axis=1)).ravel().clip(1)
    transition = sparse.diags(1. / normalization) @ transition
    return matrix, similarity.tocsr(), transition.tocsr()


def prepare(data, category, item_order, output):
    output = Path(output)
    if (output / "metadata.json").exists():
        meta = read_json(output / "metadata.json")
        if meta["item_order"] != item_order or meta["train_sha256"] != sha256(Path(data) / "train" / f"{category}{SUFFIX}.csv"):
            raise ValueError("Cached collaborative features belong to another dataset")
        return meta
    from sklearn.decomposition import TruncatedSVD
    output.mkdir(parents=True, exist_ok=True)
    matrix, similarity, transition = train_graph(rows(category, "train", data), item_order)
    svd = TruncatedSVD(n_components=min(64, min(matrix.shape) - 1), n_iter=7, random_state=42)
    svd.fit(matrix)
    features = svd.components_.T * np.sqrt(svd.singular_values_)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    features /= np.maximum(norms, 1e-12)
    np.save(output / "features.npy", features.astype(np.float32))
    sparse.save_npz(output / "similarity.npz", similarity)
    sparse.save_npz(output / "transition.npz", transition)
    np.save(output / "popularity.npy", np.asarray((matrix != 0).sum(axis=0)).ravel().astype(np.float32))
    meta = {"at": now(), "train_only": True, "item_order": item_order, "users": matrix.shape[0],
            "items": matrix.shape[1], "deduplicated_interactions": matrix.nnz,
            "teacher_dimension": features.shape[1], "graph_neighbors": 100,
            "zero_teacher_items": int((norms < 1e-12).sum()),
            "train_sha256": sha256(Path(data) / "train" / f"{category}{SUFFIX}.csv")}
    write_json(output / "metadata.json", meta)
    return meta


class CollaborativeScorer:
    def __init__(self, folder):
        folder = Path(folder)
        self.metadata = read_json(folder / "metadata.json")
        self.ids = self.metadata["item_order"]
        self.positions = {item: i for i, item in enumerate(self.ids)}
        self.similarity = sparse.load_npz(folder / "similarity.npz")
        self.transition = sparse.load_npz(folder / "transition.npz")

    def scores(self, history, decay=.8, transition_weight=.25):
        indices = [self.positions[str(item)] for item in history[-20:]]
        if not indices:
            return np.ones(len(self.ids), dtype=np.float32) / len(self.ids)
        weights = np.power(decay, np.arange(len(indices) - 1, -1, -1, dtype=np.float32))
        similarity = np.asarray(self.similarity[indices].T @ weights).ravel()
        transition = self.transition[indices[-1]].toarray().ravel()
        similarity /= max(float(similarity.max()), 1e-12)
        transition /= max(float(transition.max()), 1e-12)
        return ((1 - transition_weight) * similarity + transition_weight * transition).astype(np.float32)

    def probabilities(self, history, decay=.8, transition_weight=.25, temperature=.2):
        scores = self.scores(history, decay, transition_weight)
        mass = np.exp((scores - scores.max()) / temperature)
        return mass / mass.sum()

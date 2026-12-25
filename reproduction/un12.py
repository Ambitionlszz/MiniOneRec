"""Shared-beam inference for a single set of weights and multiple history windows."""
import torch

from reproduction.unique_data import Example, encode, query


def prompts(histories, index, tok):
    codes = ["".join(index[str(i)]) for i in range(len(index))]
    if not histories or any(not h or min(h) < 0 or max(h) >= len(index) for h in histories):
        raise ValueError("Expected nonempty sequences of catalog IDs")
    tokens = encode(tok, [query(h[-10:], codes) for h in histories])
    return [Example(seq, [], "", -1) for seq in tokens]


@torch.no_grad()
def decode(model, trie, inputs, width=50, gold=None):
    """Average joint sequence probabilities, not the token conditionals."""
    n = len(inputs[0][0])
    parent_ids = inputs[0][0].new_zeros((n, 1))
    path = parent_ids[:, :, None][:, :, :0]
    scores = [torch.zeros_like(parent_ids, dtype=torch.float) for _ in inputs]
    trace = []
    for d in range(3):
        joints = []
        for x, score in zip(inputs, scores):
            h = trie.hidden(model, x, path)[-1]
            p = trie.distribution(model, h, parent_ids, d)
            joints.append((p + score[:, :, None]).flatten(1))
        aggregate = joints[0] if len(joints) == 1 else torch.logsumexp(torch.stack(joints), 0)
        best = aggregate.topk(width, 1).indices
        scores = [j.gather(1, best) for j in joints]
        prev, code = best // 256, best % 256
        parent_ids = trie.edges[d][parent_ids.gather(1, prev), code]
        path = torch.cat([path.gather(1, prev[:, :, None].expand(-1, -1, d)), code[:, :, None]], 2)
        if gold is not None:
            trace.append(path.eq(gold[:, None, :d+1]).all(2).any(1))
    if (parent_ids < 0).any():
        raise ValueError("Invalid path")
    return parent_ids, torch.stack(trace, 1) if trace else None

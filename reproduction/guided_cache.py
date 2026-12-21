"""CPU scoring of legal SID edges, reusable across validation-only decoder sweeps."""
import numpy as np


class Catalog:
    def __init__(self, index):
        codes = sorted({tuple(code) for code in index.values()})
        self.sids = ["".join(code) for code in codes]
        self.lookup = {sid: i for i, sid in enumerate(self.sids)}
        self.items = {item: self.lookup["".join(code)] for item, code in index.items()}
        self.levels = [sorted({code[:n] for code in codes}) for n in (1, 2, 3)]
        self.parents = []
        for level, children in zip(self.levels, self.levels[1:]):
            positions = {code: i for i, code in enumerate(level)}
            self.parents.append(np.array([positions[c[:-1]] for c in children]))
        counts = np.bincount(self.parents[-1])
        self.ambiguous = np.flatnonzero(counts > 1)
        self.multi = counts[self.parents[-1]] > 1

    def tokens(self, tokenizer):
        ids = []
        for level in self.levels:
            tokens = [prefix[-1] for prefix in level]
            encoded = tokenizer.convert_tokens_to_ids(tokens)
            if tokenizer.convert_ids_to_tokens(encoded) != tokens:
                raise ValueError("SID token not covered by tokenizer")
            ids.append(np.array(encoded))
        return ids


def pack(prompt_len, parents, branches):
    """Pack sibling continuations in one attention mask; no sibling can see another."""
    import torch
    total = prompt_len + branches + len(parents)
    mask = torch.eye(total, dtype=torch.bool)
    mask[:, :prompt_len] = torch.ones(total, prompt_len, dtype=torch.bool).tril()
    mask[prompt_len + branches + torch.arange(len(parents)), prompt_len + torch.as_tensor(parents)] = True
    pos = [*range(prompt_len), *([prompt_len] * branches), *([prompt_len + 1] * len(parents))]
    bias = torch.zeros((1, 1, total, total), dtype=torch.bfloat16).masked_fill_(~mask, -torch.inf)
    return bias, torch.tensor([pos])


def packed_scores(model, catalog, tokens, prompts, check=False):
    import torch
    a, b, c = tokens
    ab_a, abc_ab = catalog.parents
    ambiguous = catalog.ambiguous
    bias, positions = pack(len(prompts[0]), ab_a[ambiguous], len(a))
    inputs = torch.tensor([list(p) + a.tolist() + b[ambiguous].tolist() for p in prompts])
    hidden = model.model(input_ids=inputs, attention_mask=bias, position_ids=positions,
                         use_cache=False).last_hidden_state
    base = len(prompts[0])
    if check:
        for j in (0, len(ambiguous) // 2, len(ambiguous) - 1):
            ix = ambiguous[j]
            isolated = torch.tensor([list(prompts[0]) + [a[ab_a[ix]], b[ix]]])
            single = model.model(input_ids=isolated, use_cache=False).last_hidden_state[0, -3:]
            packed = hidden[0, [base - 1, base + ab_a[ix], base + len(a) + j]]
            cos = torch.nn.functional.cosine_similarity(packed.float(), single.float())
            if cos.min() < .995:
                raise RuntimeError(f"Branch isolation mismatch {cos}")
    # Only legal next-token logits are needed for a conditionally normalized trie.
    values = []
    for states, labels, parent in (
        (hidden[:, base-1:base], a, np.zeros_like(a)),
        (hidden[:, base:base+len(a)], b, ab_a),
        (hidden[:, base+len(a):], c[catalog.multi], np.searchsorted(ambiguous, abc_ab[catalog.multi])),
    ):
        unique, inverse = np.unique(labels, return_inverse=True)
        matrix = model.lm_head.weight[torch.as_tensor(unique)]
        logits = torch.nn.functional.linear(states, matrix)
        values.append(logits[:, parent, inverse].float().numpy())
    return np.concatenate(values, axis=1)

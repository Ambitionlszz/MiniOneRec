"""Legal SID trie with optional collaborative probability at each branch."""
import math

import torch
from transformers import LogitsProcessor


class SIDTrieProcessor(LogitsProcessor):
    def __init__(self, sequences, prompt_length, item_masses=None, weight=0.):
        self.prompt_length = prompt_length
        self.weight = weight
        self.children, self.mass = {}, {}
        if item_masses is None:
            item_masses = [1.] * len(sequences)
        if len(item_masses) != len(sequences) or any(value <= 0 or not math.isfinite(value) for value in item_masses):
            raise ValueError("Item masses must be positive, finite and aligned")
        for sequence, value in zip(sequences, item_masses):
            for length, token in enumerate(sequence):
                prefix = tuple(sequence[:length])
                self.children.setdefault(prefix, set()).add(token)
                # Collaborative scores end after the three SID tokens.
                if length <= 3:
                    self.mass[prefix] = self.mass.get(prefix, 0.) + value
        self.children = {prefix: sorted(tokens) for prefix, tokens in self.children.items()}

    def branch_bias(self, prefix, token):
        if not self.weight or len(prefix) >= 3:
            return 0.
        return self.weight * (math.log(self.mass[prefix + (token,)]) - math.log(self.mass[prefix]))

    def __call__(self, input_ids, scores):
        prefixes = input_ids[:, self.prompt_length:].tolist()
        mask = torch.full_like(scores, -torch.inf)
        batch_rows, token_ids, biases = [], [], []
        for row, prefix in enumerate(prefixes):
            prefix = tuple(prefix)
            allowed = self.children.get(prefix)
            if not allowed:
                raise RuntimeError(f"Beam escaped the legal SID trie: {prefix}")
            for token in allowed:
                batch_rows.append(row)
                token_ids.append(token)
                biases.append(self.branch_bias(prefix, token))
        mask[batch_rows, token_ids] = torch.as_tensor(biases, dtype=scores.dtype, device=scores.device)
        return torch.log_softmax(scores, dim=-1) + mask


def catalog_sequences(tokenizer, index):
    sequences = []
    for code in index.values():
        token_ids = tokenizer.encode("".join(code), add_special_tokens=False)
        if len(token_ids) != 3:
            raise ValueError("SID must contain exactly three tokenizer tokens")
        sequences.append(token_ids + tokenizer.encode("\n", add_special_tokens=False) + [tokenizer.eos_token_id])
    return sequences

"""One item -> one three-token path, with the same prompt for all stages."""
import ast
from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from reproduction.common import DATA, HOME, SUFFIX, read_json, rows

CATEGORY = "Industrial_and_Scientific"

RUN = HOME / "experiments/industrial/UN01"
BASE = HOME / "assets/models/Qwen2.5-0.5B"
INDEX = RUN / "index/items.json"
META = DATA / "index" / f"{CATEGORY}.item.json"
TRAIN = DATA / "train" / f"{CATEGORY}{SUFFIX}.csv"
VALID = DATA / "valid" / f"{CATEGORY}{SUFFIX}.csv"
TOKENS = [f"<{p}_{i}>" for p in "abc" for i in range(256)]


@dataclass
class Example:
    prompt: list
    answer: list
    user: str
    item: int


def query(history, codes):
    sequence = ", ".join(codes[int(i)] for i in history)
    return ("### Instruction:\nPredict the next item in chronological order.\n\n"
            f"### User Input:\n{sequence}\n\n### Response:\n")


def encode(tokenizer, texts):
    return tokenizer(texts, add_special_tokens=False, return_attention_mask=False)["input_ids"]


def examples(tokenizer, index, split):
    codes = ["".join(index[str(i)]) for i in range(len(index))]
    records = rows(CATEGORY, split)
    prompts = encode(tokenizer, [query(ast.literal_eval(r["history_item_id"]), codes) for r in records])
    answers = encode(tokenizer, [code + "\n" for code in codes])
    if any(len(v) != 4 or v[:3] != tokenizer.convert_tokens_to_ids(index[str(i)])
           for i, v in enumerate(answers)):
        raise ValueError("SID encoding is not atomic")
    return [Example(p, answers[int(r["item_id"])] + [tokenizer.eos_token_id],
                    r["user_id"], int(r["item_id"])) for p, r in zip(prompts, records)]


def alignment(tokenizer, index):
    meta = read_json(META)
    titles = [meta[str(i)]["title"].strip() for i in range(len(index))]
    counts = Counter(titles)
    prompts, answers = [], []
    for i, title in enumerate(titles):
        code = "".join(index[str(i)])
        prompts.append(f"### User Input:\nWhat is the title of item {code}?\n\n### Response:\n")
        answers.append(title + "\n")
        if counts[title] == 1:
            prompts.append(f"### User Input:\nWhich item has the title: {title}?\n\n### Response:\n")
            answers.append(code + "\n")
    return [Example(p, a + [tokenizer.eos_token_id], "", -1)
            for p, a in zip(encode(tokenizer, prompts), encode(tokenizer, answers))]


def batch_inputs(batch, device, supervised=False):
    seq = [e.prompt + e.answer if supervised else e.prompt for e in batch]
    length = (max(map(len, seq)) + 7) // 8 * 8
    if length > 512:
        raise ValueError(f"Unexpected input length {length}")
    ids = np.zeros((len(batch), length), dtype=np.int64)
    for i, s in enumerate(seq):
        ids[i, :len(s)] = s
    sizes = [len(e.prompt) for e in batch]
    return torch.as_tensor(ids, device=device), torch.tensor(sizes, device=device)


def ce_loss(model, batch):
    ids, lengths = batch_inputs(batch, model.device, supervised=True)
    hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
    # Right padding is never visible to earlier positions. Project answers only.
    row, pos = zip(*[(i, p) for i, e in enumerate(batch)
                     for p in range(len(e.prompt)-1, len(e.prompt)+len(e.answer)-1)])
    row, pos = torch.tensor(row, device=ids.device), torch.tensor(pos, device=ids.device)
    logits = model.lm_head(hidden[row, pos])
    return F.cross_entropy(logits.float(), ids[row, pos+1], reduction="sum")


class Trie:
    def __init__(self, index, tokenizer, device):
        nums = tokenizer.convert_tokens_to_ids(TOKENS)
        if tokenizer.convert_ids_to_tokens(nums) != TOKENS:
            raise ValueError("Missing reserved SID tokens")
        self.tokens = torch.tensor(nums, device=device).view(3, 256)
        paths = {tuple(v) for v in index.values()}
        if len(paths) != len(index) or any(len(p) != 3 for p in paths):
            raise ValueError("Expected unique triples")
        parents = {(): 0}
        self.edges = []
        for d in range(3):
            child = ({tuple(v): int(k) for k, v in index.items()} if d == 2 else
                     {v: i for i, v in enumerate(sorted({p[:d+1] for p in paths}))})
            edges = np.full((len(parents), 256), -1, dtype=np.int64)
            for p, j in child.items():
                c = int(p[-1][3:-1])
                if TOKENS[d*256+c] != p[-1]:
                    raise ValueError("Unexpected SID token")
                edges[parents[p[:-1]], c] = j
            self.edges.append(torch.as_tensor(edges, device=device))
            parents = child

    def hidden(self, model, inputs, path):
        ids, lengths = inputs
        n, width, depth = path.shape
        rows = torch.arange(n, device=ids.device)
        if depth == 0:
            h = model.model(input_ids=ids, use_cache=False).last_hidden_state
            return [h[rows, lengths-1].unsqueeze(1)]
        # One shared prompt, with independent causal branches for each rollout.
        base = ids.size(1)
        seq = torch.cat([ids] + [self.tokens[j, path[:, :, j]] for j in range(depth)], 1)
        positions = torch.arange(seq.size(1), device=ids.device)
        mask = positions[None, :] <= positions[:, None]
        branches = positions[base:] % width
        mask[base:, base:] &= branches[:, None] == branches[None, :]
        mask = mask[None, None] & ((positions[None, :] >= base) |
                                 (positions[None, :] < lengths[:, None]))[:, None, None, :]
        pos = positions.expand(n, -1).clone()
        pos[:, base:] = lengths[:, None] + (positions[base:] - base) // width
        h = model.model(input_ids=seq, attention_mask=mask, position_ids=pos,
                        use_cache=False).last_hidden_state
        return [h[rows, lengths-1].unsqueeze(1), *h[:, base:].split(width, 1)]

    def distribution(self, model, state, parent, depth):
        logits = F.linear(state, model.lm_head.weight[self.tokens[depth]]).float()
        legal = self.edges[depth][parent] >= 0
        return F.log_softmax(logits.masked_fill(~legal, -1e9), dim=-1)

    @torch.no_grad()
    def generate(self, model, inputs, width, sample=False, prior=None):
        n = len(inputs[0])
        device = inputs[0].device
        parent = torch.zeros((n, 1), device=device, dtype=torch.long)
        path = parent.unsqueeze(-1)[:, :, :0]
        score = torch.zeros((n, 1), device=device)
        for d in range(3):
            state = self.hidden(model, inputs, path)[-1]
            logp = self.distribution(model, state, parent, d)
            if sample:
                if d == 0:
                    code = torch.multinomial(logp.squeeze(1).exp(), width, replacement=True)
                    path = path.expand(n, width, 0)
                    score = logp.squeeze(1).gather(1, code)
                else:
                    code = torch.multinomial(logp.exp().flatten(0, 1), 1).view(n, width)
                    score = score + logp.gather(2, code[:, :, None]).squeeze(2)
            else:
                joint = logp + score.unsqueeze(2)
                if prior is not None:
                    joint = joint + prior(d, parent, self.edges[d])
                score, best = joint.flatten(1).topk(width, dim=1)
                prev, code = best // 256, best % 256
                parent = parent.gather(1, prev)
                path = path.gather(1, prev[:, :, None].expand(-1, -1, d))
            parent = self.edges[d][parent, code]
            path = torch.cat([path, code[:, :, None]], 2)
        if sample:
            order = score.argsort(1, descending=True)
            parent = parent.gather(1, order)
            path = path.gather(1, order[:, :, None].expand(-1, -1, 3))
        if parent.min() < 0 or not torch.isfinite(score).all():
            raise ValueError("Invalid rollout")
        return parent, path

    def policy(self, model, inputs, path):
        parent = torch.zeros_like(path[:, :1, 0])
        states = self.hidden(model, inputs, path[:, :, :2])
        for d, h in enumerate(states):
            yield self.distribution(model, h, parent, d)
            parent = self.edges[d][parent, path[:, :, d]]

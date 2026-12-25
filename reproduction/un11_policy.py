"""UN11: legal sampling with a shared prompt KV cache and isolated SID branches."""
import torch

from reproduction.un02 import path_loss

GROUP = 16
KL = .03
ANCHOR = .3


def draw(model, trie, inputs, supervision, generator=None):
    """Sample before reading each next token. Reuse actual logits for one backward."""
    ids, lengths = inputs
    n, length = ids.shape
    width = GROUP + supervision.size(1)
    device = ids.device
    out = model.model(input_ids=ids, use_cache=True)
    hidden = out.last_hidden_state[torch.arange(n, device=device), lengths-1][:, None]
    parent = ids.new_zeros(n, 1)
    prompt = (torch.arange(length, device=device) < lengths[:, None])[:, None, :]
    branch = torch.eye(width, device=device, dtype=torch.bool).expand(n, -1, -1)
    visible = prompt.expand(n, width, length)
    actions, distributions = [], []
    for d in range(3):
        p = trie.distribution(model, hidden, parent, d)
        distributions.append(p)
        with torch.no_grad():
            if d == 0:
                sample = torch.multinomial(p[:, 0].exp(), GROUP, True, generator=generator)
            else:
                sample = torch.multinomial(p[:, :GROUP].flatten(0, 1).exp(), 1,
                                           generator=generator).reshape(n, GROUP)
            code = torch.cat((sample, supervision[:, :, d]), 1)
            actions.append(code)
            parent = trie.edges[d][parent, code]
        if d < 2:
            visible = torch.cat((visible, branch), 2)
            out = model.model(input_ids=trie.tokens[d, code], past_key_values=out.past_key_values,
                              position_ids=(lengths[:, None] + d).expand(-1, width),
                              attention_mask=visible[:, None], use_cache=True)
            hidden = out.last_hidden_state
    if (parent < 0).any():
        raise ValueError("Illegal rollout")
    return distributions, torch.stack(actions, -1), parent[:, :GROUP]


@torch.no_grad()
def advantages(items, labels, ids, weights):
    hits = (items == labels[:, None]).float()
    support = (items[:, :, None].eq(ids[:, None, :]) * weights[:, None, :]).sum(2)
    support /= weights.amax(1, keepdim=True).clamp_min(1e-8)

    def normalize(x):
        return (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-4)

    binary = normalize(hits)
    spread = support.amax(1, keepdim=True) - support.amin(1, keepdim=True)
    augmented = torch.where(hits.any(1, keepdim=True), binary, normalize(support) * spread)
    return binary, augmented


def distill(taken, root, teacher_paths, weights, original=False):
    # The root distribution is already available; no 64-branch forward needed.
    hard = -taken[:, 0]
    if original:
        return (hard.mean(1) + .15 * (weights * (-taken[:, 1:].mean(2)
                                                  - hard.mean(1, keepdim=True))).sum(1)).mean()
    mass = weights[:, :8]
    mass = mass / mass.sum(1, keepdim=True).clamp_min(1e-8)
    a = -(root[:, 0].gather(1, teacher_paths[:, :, 0]) * weights).sum(1)
    bc = -(taken[:, 1:, 1:] * mass[:, :, None]).sum((1, 2))
    soft = torch.where(weights.sum(1) > 0, (a + bc) / 3, hard.mean(1))
    return .5 * (hard.mean() + soft.mean())


def objectives(model, ref, trie, inputs, table, labels, teacher, method, generator=None):
    ids, weights = teacher
    supervision = torch.cat((table[labels][:, None], table[ids[:, :8]]), dim=1)
    if method in ("S", "W", "B"):
        dist = list(trie.policy(model, inputs, supervision))
        loss = distill(path_loss(dist, supervision), dist[0], table[ids], weights, method == "B")
        return {method: loss}, {}, None
    dist, paths, items = draw(model, trie, inputs, supervision, generator)
    with torch.no_grad():
        reference = list(trie.policy(ref, inputs, paths))
        binary, augmented = advantages(items, labels, ids, weights)
    taken = path_loss(dist, paths)
    scores = taken[:, :GROUP]
    ratio = (scores - scores.detach()).exp()
    regularizer = torch.stack([(p[:, :GROUP].exp() * (p[:, :GROUP] - q[:, :GROUP])).sum(-1).mean()
                               for p, q in zip(dist, reference)]).mean()
    ce = distill(taken[:, GROUP:], dist[0], table[ids], weights)
    binary_pg = -(ratio * binary[:, :, None]).mean()
    dense_pg = -(ratio * augmented[:, :, None]).mean()
    control = ANCHOR * ce + KL * regularizer
    losses = dict(E=control, P=control+binary_pg, D=control+dense_pg, C=binary_pg+KL*regularizer,
                  binary=binary_pg, dense=dense_pg, ce=ce, hard=-taken[:, GROUP].mean(),
                  signed=-(scores * binary[:, :, None]).mean())
    with torch.no_grad():
        distinct = 1 + items.sort(1).values.diff(dim=1).ne(0).sum(1)
        stats = dict(binary_active=binary.ne(0).any(1).float().mean().item(),
                     dense_active=augmented.ne(0).any(1).float().mean().item(),
                     distinct=distinct.float().mean().item(), kl=regularizer.item(),
                     miss=items.ne(labels[:, None]).all(1).float().mean().item(),
                     mean_ce=ce.item())
    return losses, stats, items

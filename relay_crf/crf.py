"""Linear-chain CRFs over short, independent blocks."""

import math
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F


class DynamicTransitionHead(nn.Module):
    """Contextual, centered bilinear edges adapted from structured-diffusion."""

    def __init__(self, vocab_size, hidden_size, rank, projection_size):
        super().__init__()
        self.rank = rank
        self.left_embeddings = nn.Embedding(vocab_size, rank)
        self.right_embeddings = nn.Embedding(vocab_size, rank)
        self.context_norm = nn.LayerNorm(2 * hidden_size)
        self.input_projection = nn.Linear(2 * hidden_size, projection_size)
        self.output_projection = nn.Linear(projection_size, rank * rank)
        nn.init.normal_(self.left_embeddings.weight, std=0.02)
        nn.init.normal_(self.right_embeddings.weight, std=0.02)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(self, hidden, ids, candidate_k):
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            context = torch.cat((hidden[:, :-1], hidden[:, 1:]), dim=-1).float()
            context = F.silu(self.input_projection(self.context_norm(context)))
            operators = self.output_projection(context).unflatten(
                -1, (self.rank, self.rank)
            )
            left = self.left_embeddings(ids[:, :-1]).float()
            right = self.right_embeddings(ids[:, 1:]).float()
            # Center over the proposal set so the training-only gold state
            # cannot change any score on the proposal lattice.
            left = left - left[..., :candidate_k, :].mean(dim=-2, keepdim=True)
            right = right - right[..., :candidate_k, :].mean(dim=-2, keepdim=True)
            return torch.einsum(
                "bsir,bsrt,bsjt->bsij", left, operators, right
            ) / math.sqrt(self.rank)


def k_best_paths(unary, edges, path_k):
    """Return candidate indices [blocks, positions, paths] and path log scores."""
    # Keep K partial paths per ending candidate. At the first position each
    # candidate has only one path, so unused ranks start at negative infinity.
    scores = F.pad(unary[:, 0, :, None], (0, path_k - 1), value=-torch.inf)
    backpointers = []
    for position in range(1, unary.shape[1]):
        extensions = scores[..., None] + edges[:, position - 1, :, None, :]
        extensions = extensions.flatten(1, 2).transpose(1, 2)
        scores, previous = extensions.topk(path_k, dim=-1)
        scores = scores + unary[:, position, :, None]
        backpointers.append(previous.flatten(1))

    scores, state = scores.flatten(1).topk(path_k, dim=-1)
    paths = [state // path_k]
    for previous in reversed(backpointers):
        state = previous.gather(1, state)
        paths.append(state // path_k)
    return torch.stack(list(reversed(paths)), dim=1), scores


def chain_nll(unary, edges, gold):
    """Sum the negative log likelihood over a batch of chains."""
    alpha = unary[:, 0]
    for position in range(1, unary.shape[1]):
        edge_scores = alpha[..., None] + edges[:, position - 1]
        alpha = unary[:, position] + edge_scores.logsumexp(dim=1)
    log_partition = alpha.logsumexp(dim=-1)
    gold_unary = unary.gather(-1, gold[..., None]).squeeze(-1)
    gold_edge_index = gold[:, :-1] * unary.shape[-1] + gold[:, 1:]
    gold_edges = edges.flatten(2).gather(-1, gold_edge_index[..., None]).squeeze(-1)
    return (log_partition - gold_unary.sum(dim=-1) - gold_edges.sum(dim=-1)).sum()


class BlockCRF(nn.Module):
    def __init__(self, vocab_size, hidden_size, block_size, candidate_k, path_k):
        super().__init__()
        if block_size < 1 or path_k < 1 or candidate_k < 2 or vocab_size < 2:
            raise ValueError("need positive block and path sizes and at least two candidates")
        self.block_size = block_size
        self.candidate_k = min(candidate_k, vocab_size)
        self.path_k = path_k
        self.transition_head = DynamicTransitionHead(
            vocab_size, hidden_size, rank=16, projection_size=128
        )

    def forward(self, logits, hidden, valid, targets=None, *, bptt=False):
        batch, length, _ = logits.shape
        width = min(self.block_size, length)
        padding = (-length) % width

        def pack(values):
            tail_shape = values.shape[2:]
            if padding:
                values = F.pad(values, (0, 0) * len(tail_shape) + (0, padding))
            return values.reshape(-1, width, *tail_shape)

        # Raw logits give the same CRF distribution as log-softmax unaries:
        # subtracting a constant at each position shifts every path equally.
        top_unary, ids = logits.topk(self.candidate_k, dim=-1)
        unary = top_unary.float()
        gold = None
        if targets is not None:
            matches = ids.eq(targets[..., None])
            has_gold = matches.any(dim=-1)
            gold_logit = logits.gather(-1, targets[..., None]).float()
            gold_logit = gold_logit.masked_fill(has_gold[..., None], -torch.inf)
            gold = torch.where(
                has_gold, matches.long().argmax(dim=-1), self.candidate_k
            )
            ids = torch.cat((ids, targets[..., None]), dim=-1)
            unary = torch.cat((unary, gold_logit), dim=-1)

        valid_blocks = pack(valid)
        ids = pack(ids)
        unary = pack(unary)
        # A padded site contributes exactly one zero-score dummy state and
        # has no incident edges, even when the whole block is padding.
        dummy = unary.new_full((unary.shape[-1],), -torch.inf)
        dummy[0] = 0
        unary = torch.where(valid_blocks[..., None], unary, dummy)
        edges = self.transition_head(pack(hidden), ids, self.candidate_k)
        edge_mask = valid_blocks[:, :-1] & valid_blocks[:, 1:]
        edges = edges.masked_fill(~edge_mask[..., None, None], 0)

        nll = None
        if gold is not None:
            gold = pack(gold).masked_fill(~valid_blocks, 0)
            nll = chain_nll(unary, edges, gold) / valid.sum().clamp_min(1)

        with nullcontext() if bptt else torch.no_grad():
            k = self.candidate_k
            states, scores = k_best_paths(
                unary[..., :k], edges[..., :k, :k], self.path_k
            )
            path_ids = ids.gather(-1, states).reshape(batch, -1, self.path_k)[:, :length]
            weights = scores.softmax(dim=-1)
            weights = weights[:, None, :].expand_as(states).reshape(batch, -1, self.path_k)
        return path_ids, weights[:, :length], nll

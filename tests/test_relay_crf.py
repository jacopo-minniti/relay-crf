import itertools
import math
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from relay_crf import DuoConfig, RelayCRF
from relay_crf.crf import BlockCRF, chain_nll, k_best_paths


def tiny_model(*, bptt_steps=0, randomize=False):
    torch.manual_seed(42)
    model = RelayCRF(
        11,
        duo=DuoConfig(hidden_size=16, cond_dim=8, n_blocks=1, n_heads=2, dropout=0),
        block_size=4,
        candidate_k=3,
        bptt_steps=bptt_steps,
    )
    if randomize:
        # Exercise the relay and CRF after the zero-initialized heads have moved.
        with torch.no_grad():
            model.backbone.output_layer.linear.weight.normal_(std=0.1)
            model.crf.transition_head.output_projection.weight.normal_(std=0.2)
    return model


def test_k_best_paths_and_crf_likelihood_match_enumeration():
    torch.manual_seed(7)
    unary = torch.randn(2, 4, 3)
    edges = torch.randn(2, 3, 3, 3)
    sequences = torch.tensor(list(itertools.product(range(3), repeat=4)))
    scores = unary[:, torch.arange(4), sequences].sum(-1)
    scores += edges[:, torch.arange(3), sequences[:, :-1], sequences[:, 1:]].sum(-1)
    best_scores, best_ids = scores.topk(5)

    states, actual_scores = k_best_paths(unary, edges, path_k=5)
    torch.testing.assert_close(states.transpose(1, 2), sequences[best_ids])
    torch.testing.assert_close(actual_scores, best_scores)
    gold = sequences[[2, 7]]
    torch.testing.assert_close(
        chain_nll(unary, edges, gold),
        (scores.logsumexp(dim=-1) - scores[[0, 1], [2, 7]]).sum(),
    )


def test_blocks_are_independent_and_gold_does_not_change_proposals():
    torch.manual_seed(3)
    crf = BlockCRF(7, 4, block_size=3, candidate_k=3, path_k=4)
    with torch.no_grad():
        crf.transition_head.output_projection.weight.normal_(std=0.2)
    logits = torch.randn(2, 8, 7)
    hidden = torch.randn(2, 8, 4)
    mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 0], [1, 0, 1, 0, 0, 0, 0, 0]]).bool()
    targets = logits.argmin(dim=-1)  # Absent from every original lattice.
    paths, weights, _ = crf(logits, hidden, mask)
    train_paths, train_weights, nll = crf(logits, hidden, mask, targets)
    active_paths = mask[..., None] & (weights > 0)
    torch.testing.assert_close(train_paths[active_paths], paths[active_paths])
    torch.testing.assert_close(train_weights, weights)
    assert torch.isfinite(nll)
    nll.backward()
    assert all(torch.isfinite(p.grad).all() for p in crf.parameters())

    changed_logits = logits.clone()
    changed_logits[:, :3] = torch.randn_like(changed_logits[:, :3])
    changed_hidden = hidden.clone()
    changed_hidden[:, :3] = torch.randn_like(changed_hidden[:, :3])
    other_paths, other_weights, _ = crf(changed_logits, changed_hidden, mask)
    active_paths[:, :3] = False
    torch.testing.assert_close(other_paths[active_paths], paths[active_paths])
    torch.testing.assert_close(other_weights[:, 3:], weights[:, 3:])
    torch.testing.assert_close(weights.sum(-1), torch.ones_like(logits[..., 0]))
    assert weights[0, 6, 3] == 0  # One valid position with only three candidates.
    assert weights[1, 6, 0] == 1  # Entirely padded block.


def test_fixed_time_superposition_flows_into_the_sampling_pass():
    model = tiny_model(randomize=True)
    clean = torch.tensor([[1, 3, 4, 5, 6, -100]])
    mask = clean.ge(0)
    seed = 8
    calls = []
    proposals = []
    backbone_hook = model.backbone.register_forward_hook(
        lambda module, args, kwargs, output: calls.append((args, kwargs, output)),
        with_kwargs=True,
    )
    crf_hook = model.crf.register_forward_hook(
        lambda module, args, output: proposals.append(output)
    )
    loss = model.training_loss(
        {"input_ids": clean, "attention_mask": mask},
        generator=torch.Generator().manual_seed(seed),
    )
    backbone_hook.remove()
    crf_hook.remove()
    (first_args, first_kwargs, _), (second_args, second_kwargs, logits) = calls
    assert first_kwargs["return_hidden"]
    generator = torch.Generator().manual_seed(seed)
    replace = torch.rand(clean.shape, generator=generator) < model.time
    random_ids = torch.randint(model.vocab_size, clean.shape, generator=generator)
    noisy = torch.where(replace, random_ids, clean)
    torch.testing.assert_close(first_args[0], noisy.masked_fill(~mask, 0))
    torch.testing.assert_close(first_args[0], second_args[0])
    torch.testing.assert_close(first_args[1], torch.tensor([math.log(2)]))
    torch.testing.assert_close(first_args[1], second_args[1])

    paths, weights, crf_loss = proposals[0]
    vectors = model.backbone.vocab_embed.embedding[paths]
    carry = (vectors * weights[..., None]).sum(dim=-2)
    expected_relay = model.relay_layer_norm(carry).masked_fill(~mask[..., None], 0)
    torch.testing.assert_close(second_kwargs["relay"], expected_relay)
    without_relay = model.backbone(*second_args, attention_mask=mask)
    assert not torch.allclose(logits[mask], without_relay[mask])
    torch.testing.assert_close(
        loss, crf_loss + F.cross_entropy(logits[mask], clean[mask])
    )

    model.eval()
    with patch("torch.multinomial", wraps=torch.multinomial) as sample:
        sampled = model.denoise_step(noisy, mask, generator=torch.Generator().manual_seed(4))
    torch.testing.assert_close(sample.call_args.args[0], logits.detach().flatten(0, 1).softmax(-1))
    assert sampled.shape == clean.shape
    torch.testing.assert_close(sampled[~mask], noisy[~mask])


@pytest.mark.parametrize("bptt_steps", [0, 1])
def test_gradient_through_carry_is_opt_in(bptt_steps):
    model = tiny_model(bptt_steps=bptt_steps, randomize=True)
    x = torch.randint(0, model.vocab_size, (2, 7))
    first_pass_logits = []
    hook = model.backbone.register_forward_hook(
        lambda module, args, output: (
            first_pass_logits.append(output[0]) if isinstance(output, tuple) else None
        )
    )
    logits = model(x)
    hook.remove()
    loss = F.cross_entropy(logits.flatten(0, 1), x.flatten())
    gradients = torch.autograd.grad(
        loss,
        (
            first_pass_logits[0],
            model.crf.transition_head.output_projection.weight,
            model.relay_layer_norm.weight,
        ),
        allow_unused=True,
    )
    for gradient in gradients[:2]:
        if bptt_steps:
            assert gradient is not None and gradient.abs().sum() > 0
        else:
            assert gradient is None
    assert gradients[2].abs().sum() > 0


def test_first_optimizer_step_on_a_1024_token_batch():
    model = tiny_model()
    model.crf.block_size = 32
    clean = torch.arange(1024).reshape(1, -1) % model.vocab_size
    with torch.inference_mode():
        model.denoise_step(clean)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    base = model.backbone.output_layer.linear.weight
    transitions = model.crf.transition_head.output_projection.weight
    loss = model.training_loss({"input_ids": clean})
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert base.grad.abs().sum() > 0
    assert transitions.grad.abs().sum() > 0
    optimizer.step()
    assert base.abs().sum() > 0
    assert transitions.abs().sum() > 0

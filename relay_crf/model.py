"""Fixed-time uniform denoising with a two-pass DUO relay."""

import math
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F

from .backbone import DIT, DuoConfig
from .crf import BlockCRF


class RelayCRF(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        *,
        duo: DuoConfig = DuoConfig(),
        time: float = 0.5,
        block_size: int = 32,
        candidate_k: int = 16,
        path_k: int = 4,
        bptt_steps: int = 0,
    ) -> None:
        super().__init__()
        if not 0 < time < 1:
            raise ValueError("fixed diffusion time must be in (0, 1)")
        if bptt_steps not in (0, 1):
            raise ValueError("two passes allow bptt_steps=0 or 1")
        self.vocab_size = vocab_size
        self.time = time
        self.sigma = -math.log1p(-time)
        self.bptt_steps = bptt_steps
        self.backbone = DIT(duo, vocab_size)
        self.crf = BlockCRF(
            vocab_size, duo.hidden_size, block_size, candidate_k, path_k
        )
        self.relay_layer_norm = nn.LayerNorm(duo.hidden_size)

    def _predict(self, noisy_tokens, valid, targets=None):
        x = noisy_tokens.masked_fill(~valid, 0)
        sigma = torch.full(
            (x.shape[0],), self.sigma, device=x.device, dtype=torch.float32
        )
        logits, hidden = self.backbone(
            x, sigma, return_hidden=True, attention_mask=valid
        )
        path_ids, weights, crf_loss = self.crf(
            logits, hidden, valid, targets, bptt=bool(self.bptt_steps)
        )
        with nullcontext() if self.bptt_steps else torch.no_grad():
            carry = self.backbone.vocab_embed(path_ids, weights)
        relay = self.relay_layer_norm(carry).masked_fill(~valid[..., None], 0)
        logits = self.backbone(x, sigma, relay=relay, attention_mask=valid)
        return logits, crf_loss

    def forward(
        self, noisy_tokens: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return the second pass's token logits for a given noisy sequence."""
        valid = (
            torch.ones_like(noisy_tokens, dtype=torch.bool)
            if attention_mask is None else attention_mask.bool()
        )
        logits, _ = self._predict(noisy_tokens, valid)
        return logits

    def training_loss(
        self, batch: dict[str, torch.Tensor], *, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Train on uniformly corrupted token IDs with optional padding masks."""
        clean = batch["input_ids"]
        valid = batch.get("attention_mask")
        valid = torch.ones_like(clean, dtype=torch.bool) if valid is None else valid.bool()
        clean = clean.masked_fill(~valid, 0)
        replace = torch.rand(clean.shape, device=clean.device, generator=generator) < self.time
        uniform = torch.randint(
            self.vocab_size, clean.shape, device=clean.device, generator=generator
        )
        noisy = torch.where(replace, uniform, clean)
        logits, crf_loss = self._predict(noisy, valid, clean)
        assert crf_loss is not None
        labels = clean.masked_fill(~valid, -100)
        token_loss = F.cross_entropy(
            logits.float().transpose(1, 2), labels, reduction="sum", ignore_index=-100
        )
        return token_loss / valid.sum().clamp_min(1) + crf_loss

    @torch.no_grad()
    def denoise_step(
        self,
        noisy_tokens: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample new IDs directly from the second pass's softmax."""
        logits = self(noisy_tokens, attention_mask)
        probs = logits.float().flatten(0, 1).softmax(dim=-1)
        sampled = torch.multinomial(probs, num_samples=1, generator=generator)
        sampled = sampled.reshape_as(noisy_tokens)
        if attention_mask is not None:
            sampled = torch.where(attention_mask.bool(), sampled, noisy_tokens)
        return sampled

"""DUO DDiT with an additive relay at the token embeddings.

Adapted from structured-diffusion and s-sahoo/duo (Apache-2.0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F


def modulate(
    x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    return x * (1 + scale) + shift


def bias_dropout_add_scale(
    x: torch.Tensor,
    scale: torch.Tensor,
    residual: Optional[torch.Tensor],
    probability: float,
    training: bool,
) -> torch.Tensor:
    output = scale * F.dropout(x, p=probability, training=training)
    return output if residual is None else residual + output


class Rotary(nn.Module):
    def __init__(self, dim: int, base: int = 10_000) -> None:
        super().__init__()
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2).float() / dim)
        )
        self.register_buffer("inv_freq", inv_freq)
        self.seq_len_cached: Optional[int] = None
        self.cos_cached: Optional[torch.Tensor] = None
        self.sin_cached: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sequence_length = x.shape[1]
        if (
            sequence_length != self.seq_len_cached
            or self.cos_cached is None
            or self.cos_cached.device != x.device
            or self.cos_cached.dtype != self.inv_freq.dtype
        ):
            # A cache populated during sampling must also work in backward.
            with torch.inference_mode(False):
                positions = torch.arange(
                    sequence_length, device=x.device, dtype=self.inv_freq.dtype
                )
                frequencies = torch.einsum(
                    "i,j->ij", positions, self.inv_freq.to(x.device)
                )
                self.cos_cached = frequencies.cos()[None, :, None, :]
                self.sin_cached = frequencies.sin()[None, :, None, :]
            self.seq_len_cached = sequence_length
        assert self.cos_cached is not None and self.sin_cached is not None
        return self.cos_cached, self.sin_cached


def _apply_rotary(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply the non-interleaved rotary convention used by flash-attn."""
    first, second = x.chunk(2, dim=-1)
    cos = cos.to(dtype=x.dtype)
    sin = sin.to(dtype=x.dtype)
    return torch.cat(
        (first * cos - second * sin, second * cos + first * sin), dim=-1
    )


class LayerNorm(nn.Module):
    """Duo's bias-free, FP32 layer normalization."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            normalized = F.layer_norm(x.float(), [self.dim])
        return normalized * self.weight[None, None, :]


class TimestepEmbedder(nn.Module):
    def __init__(
        self, hidden_size: int, frequency_embedding_size: int = 256
    ) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(
        timesteps: torch.Tensor, dim: int, max_period: int = 10_000
    ) -> torch.Tensor:
        half = dim // 2
        frequencies = torch.exp(
            -math.log(max_period)
            * torch.arange(
                start=0,
                end=half,
                dtype=torch.float32,
                device=timesteps.device,
            )
            / half
        )
        arguments = timesteps[:, None].float() * frequencies[None]
        embedding = torch.cat(
            [torch.cos(arguments), torch.sin(arguments)], dim=-1
        )
        if dim % 2:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
            )
        return embedding

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        frequencies = self.timestep_embedding(
            timesteps, self.frequency_embedding_size
        )
        return self.mlp(frequencies)


class EmbeddingLayer(nn.Module):
    def __init__(self, dim: int, vocab_size: int) -> None:
        super().__init__()
        self.embedding = nn.Parameter(torch.empty(vocab_size, dim))
        nn.init.kaiming_uniform_(self.embedding, a=math.sqrt(5))

    def forward(
        self, token_ids: torch.Tensor, weights: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if weights is None:
            return self.embedding[token_ids]
        batch, length, width = token_ids.shape
        embedded = F.embedding_bag(
            token_ids.reshape(-1, width),
            self.embedding.float(),
            per_sample_weights=weights.reshape(-1, width).float(),
            mode="sum",
        )
        return embedded.view(batch, length, -1)


class DDiTBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        cond_dim: int,
        dropout: float = 0.1,
        mlp_ratio: int = 4,
    ) -> None:
        super().__init__()
        if dim % n_heads:
            raise ValueError("hidden size must be divisible by head count")
        self.n_heads = n_heads
        self.norm1 = LayerNorm(dim)
        self.attn_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.attn_out = nn.Linear(dim, dim, bias=False)
        self.norm2 = LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_ratio * dim, bias=True),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_ratio * dim, dim, bias=True),
        )
        self.dropout = dropout
        self.adaLN_modulation = nn.Linear(cond_dim, 6 * dim)
        self.adaLN_modulation.weight.data.zero_()
        self.adaLN_modulation.bias.data.zero_()

    def forward(
        self,
        x: torch.Tensor,
        rotary_cos_sin: tuple[torch.Tensor, torch.Tensor],
        c: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        residual = x
        normalized = self.norm1(x)
        (
            shift_attention,
            scale_attention,
            gate_attention,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = self.adaLN_modulation(c)[:, None].chunk(6, dim=2)
        normalized = modulate(normalized, shift_attention, scale_attention)

        batch_size, sequence_length, hidden_size = normalized.shape
        head_dim = hidden_size // self.n_heads
        qkv = self.attn_qkv(normalized).view(
            batch_size, sequence_length, 3, self.n_heads, head_dim
        )
        query, key, value = qkv.unbind(dim=2)
        cos, sin = rotary_cos_sin
        with torch.autocast(device_type=x.device.type, enabled=False):
            query = _apply_rotary(query, cos, sin)
            key = _apply_rotary(key, cos, sin)
        attention = F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
        )
        attention = attention.transpose(1, 2).reshape(
            batch_size, sequence_length, hidden_size
        )
        x = bias_dropout_add_scale(
            self.attn_out(attention),
            gate_attention,
            residual,
            self.dropout,
            self.training,
        )
        mlp_output = self.mlp(
            modulate(self.norm2(x), shift_mlp, scale_mlp)
        )
        return bias_dropout_add_scale(
            mlp_output, gate_mlp, x, self.dropout, self.training
        )


class DDiTFinalLayer(nn.Module):
    def __init__(
        self, hidden_size: int, out_channels: int, cond_dim: int
    ) -> None:
        super().__init__()
        self.norm_final = LayerNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, out_channels)
        self.linear.weight.data.zero_()
        self.linear.bias.data.zero_()
        self.adaLN_modulation = nn.Linear(
            cond_dim, 2 * hidden_size, bias=True
        )
        self.adaLN_modulation.weight.data.zero_()
        self.adaLN_modulation.bias.data.zero_()

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        return_hidden: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        hidden = self.norm_final(x)
        shift, scale = self.adaLN_modulation(c)[:, None].chunk(2, dim=2)
        hidden = modulate(hidden, shift, scale)
        logits = self.linear(hidden)
        if return_hidden:
            return logits, hidden
        return logits


@dataclass(frozen=True)
class DuoConfig:
    hidden_size: int = 768
    cond_dim: int = 128
    n_blocks: int = 12
    n_heads: int = 12
    dropout: float = 0.1


class DIT(nn.Module):
    """Duo's bidirectional diffusion transformer."""

    def __init__(self, config: DuoConfig, vocab_size: int) -> None:
        super().__init__()
        if config.hidden_size % (2 * config.n_heads):
            raise ValueError("each attention head needs an even rotary dimension")
        self.vocab_embed = EmbeddingLayer(config.hidden_size, vocab_size)
        self.sigma_map = TimestepEmbedder(config.cond_dim)
        self.rotary_emb = Rotary(config.hidden_size // config.n_heads)
        self.blocks = nn.ModuleList(
            [
                DDiTBlock(
                    dim=config.hidden_size,
                    n_heads=config.n_heads,
                    cond_dim=config.cond_dim,
                    dropout=config.dropout,
                )
                for _ in range(config.n_blocks)
            ]
        )
        self.output_layer = DDiTFinalLayer(
            hidden_size=config.hidden_size,
            out_channels=vocab_size,
            cond_dim=config.cond_dim,
        )

    def forward(
        self,
        x: torch.Tensor,
        sigma: torch.Tensor,
        *,
        relay: Optional[torch.Tensor] = None,
        return_hidden: bool = False,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        hidden = self.vocab_embed(x)
        if relay is not None:
            hidden = hidden + relay.to(hidden.dtype)
        conditioning = F.silu(self.sigma_map(sigma))
        rotary = self.rotary_emb(hidden)
        if attention_mask is not None:
            # Give wholly padded examples one dummy key for SDPA backends
            # that require a nonempty attention row.
            attention_mask = attention_mask.clone()
            attention_mask[:, 0] |= ~attention_mask.any(dim=1)
            attention_mask = attention_mask[:, None, None, :]
        with torch.autocast(
            device_type=hidden.device.type,
            dtype=torch.bfloat16,
            enabled=hidden.is_cuda,
        ):
            for block in self.blocks:
                hidden = block(
                    hidden, rotary, c=conditioning, attention_mask=attention_mask
                )
            return self.output_layer(
                hidden, c=conditioning, return_hidden=return_hidden
            )

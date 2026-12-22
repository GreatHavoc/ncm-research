"""A small, CPU-trainable implementation of Next-Concept Modeling (NCM).

Architecture source: Kumbong et al., arXiv:2610.14162.
This is an educational adaptation, not the official Stanford implementation.
"""

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


def resize(x, length, mode):
    if x.shape[1] == length:
        return x
    return F.interpolate(x.transpose(1, 2), size=length, mode=mode).transpose(1, 2)


def area_resize(x, length):
    return resize(x, length, "area")


def linear_resize(x, length):
    return resize(x, length, "linear")


@dataclass
class NCMConfig:
    seq_len: int = 128
    levels: tuple = (1, 8, 24, 48, 80, 128)
    latent_dim: int = 64
    codebook_size: int = 256
    decoder_layers: int = 1
    generator_dim: int = 128
    generator_layers: int = 3
    heads: int = 4
    dropout: float = 0.1
    commitment: float = 0.25
    ema_decay: float = 0.95
    nested_dropout: float = 0.5
    corruption_start: float = 0.20
    corruption_end: float = 0.05

    def __post_init__(self):
        if not self.levels or self.levels[0] != 1 or self.levels[-1] != self.seq_len:
            raise ValueError("levels must start at 1 and end at seq_len")
        if any(b <= a for a, b in zip(self.levels, self.levels[1:])):
            raise ValueError("levels must be strictly increasing")
        if min(self.seq_len, self.latent_dim, self.generator_dim, self.codebook_size) <= 0:
            raise ValueError("dimensions and codebook_size must be positive")
        if self.heads <= 0:
            raise ValueError("heads must be positive")
        if not 0 <= self.ema_decay < 1:
            raise ValueError("ema_decay must be in [0, 1)")
        if not 0 <= self.corruption_start <= 1 or not 0 <= self.corruption_end <= 1:
            raise ValueError("corruption probabilities must be in [0, 1]")
        if self.commitment < 0:
            raise ValueError("commitment must be non-negative")
        if self.latent_dim % self.heads or (self.latent_dim // self.heads) % 2:
            raise ValueError("latent_dim / heads must be even")
        if self.generator_dim % self.heads or (self.generator_dim // self.heads) % 2:
            raise ValueError("generator_dim / heads must be even")
        if not 0 <= self.dropout <= 1:
            raise ValueError("dropout must be in [0, 1]")
        if not 0 <= self.nested_dropout <= 1:
            raise ValueError("nested_dropout must be in [0, 1]")

    def to_dict(self):
        return asdict(self)


class Attention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.dropout = dropout

    def forward(self, x, allowed=None, positions=None):
        batch, length, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        if positions is not None:
            q = apply_rope(q, positions)
            k = apply_rope(k, positions)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=allowed,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(batch, length, -1)
        return self.proj(y)


def apply_rope(x, positions):
    dim = x.shape[-1]
    half = dim // 2
    inv_freq = 1.0 / (10000 ** (torch.arange(half, device=x.device).float() / half))
    angles = positions.float()[:, None] * inv_freq[None, :]
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1).to(x.dtype)
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1).to(x.dtype)
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rotated * sin


class Block(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim), nn.Dropout(dropout)
        )

    def forward(self, x, allowed=None, positions=None):
        x = x + self.attn(self.norm1(x), allowed, positions)
        return x + self.mlp(self.norm2(x))


class ResidualVQ(nn.Module):
    """Progressive residual quantization with one EMA codebook per scale."""

    def __init__(self, config):
        super().__init__()
        self.levels = config.levels
        self.length = config.seq_len
        self.dim = config.latent_dim
        self.vocab = config.codebook_size
        self.decay = config.ema_decay
        self.commitment = config.commitment
        self.codebooks = nn.ModuleList([
            nn.Embedding(self.vocab, self.dim) for _ in self.levels
        ])
        for codebook in self.codebooks:
            nn.init.normal_(codebook.weight, std=0.02)
            codebook.weight.requires_grad_(False)
        for k, codebook in enumerate(self.codebooks):
            self.register_buffer(f"ema_count_{k}", torch.ones(self.vocab))
            self.register_buffer(f"ema_sum_{k}", codebook.weight.detach().clone())

    @torch.no_grad()
    def _update_codebook(self, k, vectors, indices):
        flat = vectors.reshape(-1, self.dim).float()
        ids = indices.reshape(-1)
        counts = torch.zeros(self.vocab, device=flat.device)
        sums = torch.zeros(self.vocab, self.dim, device=flat.device)
        counts.index_add_(0, ids, torch.ones_like(ids, dtype=torch.float))
        sums.index_add_(0, ids, flat)
        ema_count = getattr(self, f"ema_count_{k}")
        ema_sum = getattr(self, f"ema_sum_{k}")
        ema_count.mul_(self.decay).add_(counts, alpha=1 - self.decay)
        ema_sum.mul_(self.decay).add_(sums, alpha=1 - self.decay)
        smooth = (ema_count + 1e-5) / (ema_count.sum() + self.vocab * 1e-5) * ema_count.sum()
        self.codebooks[k].weight.copy_(ema_sum / smooth.clamp_min(1e-12).unsqueeze(1))

    def quantize(self, z, update_ema=False):
        residual = z.detach().clone()
        cumulative = torch.zeros_like(residual)
        codes, partials, vq_terms = [], [], []
        for k, length in enumerate(self.levels):
            vectors = area_resize(residual, length)
            distances = (
                vectors.square().sum(-1, keepdim=True)
                + self.codebooks[k].weight.square().sum(-1)
                - 2 * vectors @ self.codebooks[k].weight.t()
            )
            indices = distances.argmin(-1)
            if update_ema:
                self._update_codebook(k, vectors, indices)
            contribution = linear_resize(self.codebooks[k](indices), self.length)
            cumulative = cumulative + contribution
            residual = residual - contribution
            codes.append(indices)
            partials.append(cumulative)
            vq_terms.append(
                self.commitment * F.mse_loss(cumulative.detach(), z)
                + F.mse_loss(cumulative, z.detach())
            )
        return codes, partials, vq_terms

    @torch.no_grad()
    def encode(self, z):
        codes, _, _ = self.quantize(z)
        return codes

    @torch.no_grad()
    def cumulative_from_codes(self, codes):
        cumulative = torch.zeros(
            codes[0].shape[0], self.length, self.dim, device=codes[0].device
        )
        partials = []
        for k, indices in enumerate(codes):
            cumulative = cumulative + linear_resize(self.codebooks[k](indices), self.length)
            partials.append(cumulative)
        return partials


class TextDecoder(nn.Module):
    def __init__(self, vocab, config):
        super().__init__()
        self.blocks = nn.ModuleList([
            Block(config.latent_dim, config.heads, config.dropout)
            for _ in range(config.decoder_layers)
        ])
        self.norm = nn.LayerNorm(config.latent_dim)
        self.head = nn.Linear(config.latent_dim, vocab, bias=False)

    def forward(self, z):
        for block in self.blocks:
            z = block(z)
        return self.head(self.norm(z))


class Tokenizer(nn.Module):
    def __init__(self, vocab, config):
        super().__init__()
        self.config = config
        self.token = nn.Embedding(vocab, config.latent_dim)
        self.position = nn.Parameter(torch.empty(1, config.seq_len, config.latent_dim))
        self.latent_norm = nn.LayerNorm(config.latent_dim, elementwise_affine=False)
        self.vq = ResidualVQ(config)
        self.decoder = TextDecoder(vocab, config)
        nn.init.normal_(self.token.weight, std=0.02)
        nn.init.normal_(self.position, std=0.02)

    def latent(self, ids):
        return self.latent_norm(self.token(ids) + self.position)

    def forward(self, ids):
        z = self.latent(ids)
        codes, partials, vq_terms = self.vq.quantize(z, update_ema=self.training)
        cutoff = len(self.config.levels)
        if self.training and torch.rand(()).item() < self.config.nested_dropout:
            cutoff = int(torch.randint(1, cutoff + 1, ()).item())
        vq_loss = torch.stack(vq_terms[:cutoff]).mean()
        partial = partials[cutoff - 1]
        latent = z + (partial - z).detach()
        logits = self.decoder(latent)
        ce = F.cross_entropy(logits.flatten(0, 1), ids.flatten())
        return ce, vq_loss, logits, codes

    @property
    def levels(self):
        return self.config.levels

    @torch.no_grad()
    def encode(self, ids):
        return self.vq.encode(self.latent(ids))

    @torch.no_grad()
    def decode(self, latent):
        return self.decoder(latent).argmax(-1)


class CodeHead(nn.Module):
    """Project hidden states into a frozen codebook and score by negative distance."""

    def __init__(self, dim, latent_dim, codebook):
        super().__init__()
        self.proj = nn.Linear(dim, latent_dim, bias=False)
        nn.init.normal_(self.proj.weight, std=0.02)
        self.register_buffer("codebook", codebook.detach().clone())
        self.register_buffer("codebook_norm", codebook.detach().square().sum(-1))
        self.register_buffer("scale", codebook.detach().square().sum(-1).mean().clamp_min(1.0))
        self.log_inverse_temperature = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        z = self.proj(x)
        logits = 2 * z @ self.codebook.t() - self.codebook_norm
        return logits / self.scale * self.log_inverse_temperature.exp()


class Generator(nn.Module):
    def __init__(self, tokenizer, config):
        super().__init__()
        self.config = config
        self.levels = config.levels
        self.dim = config.generator_dim
        self.input_proj = nn.Linear(config.latent_dim, self.dim)
        nn.init.normal_(self.input_proj.weight, std=0.02)
        self.prefix = nn.Parameter(torch.empty(1, 1, config.latent_dim))
        self.level_embedding = nn.Embedding(len(self.levels), self.dim)
        self.blocks = nn.ModuleList([
            Block(self.dim, config.heads, config.dropout)
            for _ in range(config.generator_layers)
        ])
        self.norm = nn.LayerNorm(self.dim)
        self.heads = nn.ModuleList([
            CodeHead(self.dim, config.latent_dim, tokenizer.vq.codebooks[k].weight)
            for k in range(len(self.levels))
        ])
        nn.init.normal_(self.prefix, std=0.02)
        nn.init.normal_(self.level_embedding.weight, std=0.02)

    def _stack(self, batch, chunks):
        prefix = self.input_proj(self.prefix).expand(batch, -1, -1)
        target = torch.cat([
            self.input_proj(x) + self.level_embedding(torch.tensor(k, device=x.device))
            for k, x in chunks
        ], dim=1)
        x = torch.cat((prefix, target), dim=1)
        positions = torch.cat([
            torch.zeros(1, device=x.device, dtype=torch.long),
            *[torch.arange(part.shape[1], device=x.device) for _, part in chunks],
        ])
        level_ids = [-1] + [k for k, part in chunks for _ in range(part.shape[1])]
        level_ids = torch.tensor(level_ids, device=x.device)
        query = level_ids[:, None]
        key = level_ids[None, :]
        allowed = (query == -1) & (key == -1)
        allowed = allowed | ((query >= 0) & ((key == -1) | (query == key)))
        for block in self.blocks:
            x = block(x, allowed[None, None], positions)
        return self.norm(x)[:, 1:]

    def conditions(self, tokenizer, ids, corrupt=False):
        clean = tokenizer.encode(ids)
        used = [code.clone() for code in clean]
        if corrupt:
            for k in range(len(used) - 1):
                fraction = k / max(len(used) - 2, 1)
                probability = self.config.corruption_start + fraction * (
                    self.config.corruption_end - self.config.corruption_start
                )
                mask = torch.rand(used[k].shape, device=used[k].device) < probability
                random_codes = torch.randint(
                    self.config.codebook_size, used[k].shape, device=used[k].device
                )
                used[k] = torch.where(mask, random_codes, used[k])
        partials = tokenizer.vq.cumulative_from_codes(used)
        batch = ids.shape[0]
        zero = torch.zeros(
            batch, self.config.seq_len, self.config.latent_dim, device=ids.device
        )
        conditioning = [area_resize(zero, self.levels[0])]
        conditioning.extend(
            area_resize(partials[k - 1], self.levels[k]) for k in range(1, len(self.levels))
        )
        return conditioning, clean

    def forward(self, conditioning):
        hidden = self._stack(
            conditioning[0].shape[0], list(enumerate(conditioning))
        )
        logits, offset = [], 0
        for k, length in enumerate(self.levels):
            logits.append(self.heads[k](hidden[:, offset:offset + length]))
            offset += length
        return logits

    def loss(self, logits, codes):
        total = sum(length for length in self.levels)
        loss = sum(
            F.cross_entropy(logit.flatten(0, 1), code.flatten()) * length
            for logit, code, length in zip(logits, codes, self.levels)
        )
        return loss / total

    @staticmethod
    def sample(logits, temperature=0.0, top_k=0):
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and non-negative")
        if top_k < 0:
            raise ValueError("top_k must be non-negative")
        if temperature == 0:
            return logits.argmax(-1)
        logits = logits / temperature
        if top_k:
            cutoff = logits.topk(min(top_k, logits.shape[-1]), dim=-1).values[..., -1, None]
            logits = logits.masked_fill(logits < cutoff, float("-inf"))
        return torch.multinomial(logits.flatten(0, 1).softmax(-1), 1).view(logits.shape[:-1])

    @torch.no_grad()
    def generate(self, tokenizer, batch=1, temperature=0.0, top_k=0, trajectory=False):
        self.eval()
        tokenizer.eval()
        latent = torch.zeros(
            batch, self.config.seq_len, self.config.latent_dim,
            device=self.prefix.device,
        )
        codes, decoded = [], []
        for k, length in enumerate(self.levels):
            condition = area_resize(latent, length)
            hidden = self._stack(batch, [(k, condition)])
            logits = self.heads[k](hidden)
            indices = self.sample(logits, temperature, top_k)
            codes.append(indices)
            contribution = tokenizer.vq.codebooks[k](indices)
            latent = latent + linear_resize(contribution, self.config.seq_len)
            if trajectory:
                decoded.append(tokenizer.decode(latent))
        tokens = decoded[-1] if trajectory else tokenizer.decode(latent)
        return tokens, codes, decoded


def parameter_count(*models):
    return sum(sum(p.numel() for p in model.parameters()) for model in models)

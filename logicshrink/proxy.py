"""Differentiable gate-count proxies and a fake-quantised linear layer (torch)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .csd import csd_cost_table


def max_level(bits: int) -> int:
    """bits=2 means ternary {-1,0,1}; bits=4 means int4 {-7..7} (symmetric)."""
    return 1 if bits == 2 else (1 << (bits - 1)) - 1


class FakeQuantLinear(nn.Module):
    """y = x @ (s * q(w/s)).T + b, with a straight-through estimator.

    Latent fp weights are trained; the forward pass sees integer levels times a
    per-output-row scale. An optional fixed mask implements pruning.

    allowed: restrict weights to this set of integer levels (restricted-value-set
    baseline). Each weight snaps to the nearest allowed level, and the scale maps
    a row's largest |w| to the largest allowed level.
    tern_scale: ternary only; scale = tern_scale * mean|w|, so the zero threshold
    is 0.5 * tern_scale * mean|w| (larger -> sparser).
    """

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None, bits: int,
                 mask: torch.Tensor | None = None, allowed: list[int] | None = None,
                 tern_scale: float = 1.4):
        super().__init__()
        self.bits = bits
        self.L = max_level(bits)
        w = weight.detach().clone().float()
        if allowed is not None:
            lv = torch.tensor(sorted(set(allowed)), dtype=torch.float32)
            assert lv.abs().max() <= self.L, "allowed levels exceed the bit width"
            scale = w.abs().amax(dim=1, keepdim=True) / lv.abs().max()
        elif bits == 2:   # TWN-style: default threshold ~0.7*mean|w| -> scale ~1.4*mean|w|
            scale = w.abs().mean(dim=1, keepdim=True) * tern_scale
        else:
            scale = w.abs().amax(dim=1, keepdim=True) / self.L
        self.weight = nn.Parameter(w)
        self.register_buffer("scale", scale.clamp_min(1e-8))
        self.bias = nn.Parameter(bias.detach().clone().float()) if bias is not None else None
        self.register_buffer("mask", mask.float() if mask is not None else torch.ones_like(w))
        self.register_buffer("levels", torch.arange(-self.L, self.L + 1).float())
        self.register_buffer("cost", torch.tensor(csd_cost_table(self.L)).float())
        if allowed is not None:
            self.register_buffer("allowed", lv)
            self.register_buffer("allowed_mid", (lv[1:] + lv[:-1]) / 2)
        else:
            self.allowed = None

    def int_weight(self) -> torch.Tensor:
        z = self.weight / self.scale
        if self.allowed is not None:   # nearest allowed level
            q = self.allowed[(z.unsqueeze(-1) - self.allowed).abs().argmin(-1)]   # nearest level; ~25x faster than bucketize on MPS
        else:
            q = torch.round(z).clamp(-self.L, self.L)
        return q * self.mask

    def qweight(self) -> torch.Tensor:
        wq = self.int_weight() * self.scale
        return self.weight * self.mask + (wq - self.weight * self.mask).detach()

    def forward(self, x):
        return F.linear(x, self.qweight(), self.bias)

    # --- proxies -------------------------------------------------------------

    def adder_proxy(self, tau: float = 0.3) -> torch.Tensor:
        """Expected CSD nonzeros per weight under a soft level assignment."""
        d = (self.weight / self.scale).unsqueeze(-1) - self.levels
        p = F.softmax(-d.pow(2) / tau, dim=-1)
        return ((p * self.cost).sum(-1) * self.mask).mean()


class ChunkCodebook(nn.Module):
    """VQ-style pull of k-column row chunks toward shared integer patterns.

    Hardware can only share a partial sum between rows whose chunks match (up
    to sign) in the SAME column block, since a block's sum depends on which
    inputs it reads. So each column block gets its own codebook of K patterns,
    and a chunk is only ever matched against its own block's patterns.
    """

    def __init__(self, layer: FakeQuantLinear, k: int = 8, K: int = 16,
                 beta: float = 0.25, sample: int = 1024):
        super().__init__()
        self.k, self.beta, self.sample = k, beta, sample
        R, C = layer.weight.shape
        assert C % k == 0, f"in_features {C} not divisible by chunk {k}"
        assert K <= R, f"codebook size {K} exceeds rows {R}"
        with torch.no_grad():
            chunks = self._chunks(layer)                         # (nb, R, k)
            nb = chunks.shape[0]
            idx = torch.rand(nb, R, device=chunks.device).argsort(1)[:, :K]
            init = torch.gather(chunks, 1, idx[..., None].expand(-1, -1, k)).clone()
        self.codebook = nn.Parameter(init)                       # (nb, K, k)
        self.L = layer.L

    def _chunks(self, layer: FakeQuantLinear) -> torch.Tensor:
        z = (layer.weight * layer.mask) / layer.scale          # (R, C) in level units
        return z.reshape(z.shape[0], -1, self.k).transpose(0, 1)   # (nb, R, k)

    def forward(self, layer: FakeQuantLinear) -> torch.Tensor:
        c = self._chunks(layer)
        if self.sample and c.shape[1] > self.sample:           # sample rows, all blocks
            rows = torch.randint(0, c.shape[1], (self.sample,), device=c.device)
            c = c[:, rows]
        cb = self.codebook.clamp(-self.L, self.L)
        cb = cb + (torch.round(cb) - cb).detach()               # integer patterns
        cb2 = torch.cat([cb, -cb], 1)                           # sign-shared, (nb, 2K, k)
        idx = torch.cdist(c.detach(), cb2.detach()).argmin(-1)  # (nb, n) per-block match
        nearest = torch.gather(cb2, 1, idx[..., None].expand(-1, -1, self.k))
        # codebook loss moves patterns, commitment loss moves weights
        return F.mse_loss(nearest, c.detach()) + self.beta * F.mse_loss(c, nearest.detach())

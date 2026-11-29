"""Adapter-native Muon optimizer (Newton-Schulz polar orthogonalized momentum).

Applies 5-step quintic Newton-Schulz polar orthogonalization to Nesterov momentum:
- 2D matrices (LoKr W1/W2, LoRA up/down): grouped by `(shape, device, dtype)` and orthogonalized
  with batched `torch.bmm` (sync-free, scaled by `sqrt(max(m, n))` so entry RMS is ~1.0, matching
  AdamW's LR scale while giving uniform singular-value steps across the Kronecker product).
- 3D square OFT blocks `(k, b, b)`: projected to the skew-symmetric Lie algebra `so(b)` before
  batched polar orthogonalization (Geodesic Skew-Muon).
- 1D / other tensors: sync-free RMS-normalized Nesterov momentum fallback.
"""

from __future__ import annotations

from collections import defaultdict
import math

import torch

_MAX_BUCKET_ELEMS = 64_000_000  # cap stacked fp32 workspace per bmm chunk (~256 MB)


def _ns5_batched_2d(g: torch.Tensor) -> torch.Tensor:
    """5-step quintic Newton-Schulz polar orthogonalization on `(B, r, c)` fp32 matrices."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.float()
    transposed = x.shape[1] > x.shape[2]
    if transposed:
        x = x.transpose(1, 2)
    nrm = x.flatten(1).norm(dim=1).view(-1, 1, 1)
    x = torch.where(nrm > 1e-12, x / (nrm + 1e-7), torch.zeros_like(x))
    for _ in range(5):
        aa = torch.bmm(x, x.transpose(1, 2))
        x = a * x + torch.bmm(b * aa + c * torch.bmm(aa, aa), x)
    return x.transpose(1, 2) if transposed else x


def _ns5_2d(g: torch.Tensor) -> torch.Tensor:
    """Single-matrix 2D Newton-Schulz helper (exact match with `_ns5_batched_2d`)."""
    return _ns5_batched_2d(g.float().unsqueeze(0)).squeeze(0)


def _ns5_batched_skew(g: torch.Tensor) -> torch.Tensor:
    """5-step quintic Newton-Schulz on `(N, b, b)` skew-symmetric OFT blocks."""
    a, b, c = 3.4445, -4.7750, 2.0315
    gf = g.float()
    x = 0.5 * (gf - gf.transpose(1, 2))
    nrm = x.flatten(1).norm(dim=1).view(-1, 1, 1)
    x = torch.where(nrm > 1e-12, x / (nrm + 1e-7), torch.zeros_like(x))
    for _ in range(5):
        aa = torch.bmm(x, x.transpose(1, 2))
        x = a * x + torch.bmm(b * aa + c * torch.bmm(aa, aa), x)
    return 0.5 * (x - x.transpose(1, 2))


def _iter_chunks(plist: list[torch.Tensor], numel: int):
    step = max(1, _MAX_BUCKET_ELEMS // max(numel, 1))
    for i in range(0, len(plist), step):
        yield plist[i : i + step]


class Muon(torch.optim.Optimizer):
    """Pure-PyTorch Newton-Schulz orthogonalized momentum for LoKr, LoRA and OFT."""

    def __init__(self, params, lr: float = 3.0e-4, momentum: float = 0.92, weight_decay: float = 0.01):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))

    def _bufs(self, plist: list[torch.Tensor], shape: torch.Size, dev: torch.device) -> list[torch.Tensor]:
        bufs = []
        for p in plist:
            st = self.state[p]
            buf = st.get("buf")
            if buf is None:
                buf = torch.zeros(shape, device=dev, dtype=torch.float32)
                st["buf"] = buf
            elif buf.device != dev or buf.dtype != torch.float32:
                buf = buf.to(device=dev, dtype=torch.float32)
                st["buf"] = buf
            bufs.append(buf)
        return bufs

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = float(group["lr"])
            beta = float(group["momentum"])
            wd = float(group["weight_decay"])

            buckets_2d: dict[tuple, list[torch.Tensor]] = defaultdict(list)
            buckets_oft: dict[tuple, list[torch.Tensor]] = defaultdict(list)
            other: list[torch.Tensor] = []

            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.ndim == 3 and p.shape[1] == p.shape[2] and p.shape[1] >= 2:
                    buckets_oft[(p.shape, p.device, p.dtype)].append(p)
                elif p.ndim == 2 and min(p.shape) >= 2:
                    buckets_2d[(p.shape, p.device, p.dtype)].append(p)
                else:
                    other.append(p)

            # 2D matrices (LoRA / LoKr): batched bmm Newton-Schulz with zero CPU-GPU syncs
            for (shape, dev, dt), plist in buckets_2d.items():
                scale_u = math.sqrt(max(shape))
                for chunk in _iter_chunks(plist, math.prod(shape)):
                    bufs = self._bufs(chunk, shape, dev)
                    G = torch.stack([p.grad.data for p in chunk], dim=0).float()
                    B = torch.stack(bufs, dim=0)
                    g_nz = (G.flatten(1).norm(dim=1) >= 1e-12).view(-1, 1, 1)
                    B_new = torch.where(g_nz, B * beta + G, B)
                    N = G + beta * B_new
                    U = _ns5_batched_2d(N) * scale_u
                    torch._foreach_copy_(bufs, list(B_new.unbind(0)))
                    U = torch.where(g_nz, U, 0.0)
                    pdata = [p.data for p in chunk]
                    if wd > 0.0:
                        P_raw = torch.stack(pdata, dim=0)
                        P_upd = (P_raw.float() * (1.0 - lr * wd) - lr * U).to(dt)
                        P_out = torch.where(g_nz, P_upd, P_raw)
                        torch._foreach_copy_(pdata, list(P_out.unbind(0)))
                    else:
                        torch._foreach_add_(pdata, list(U.to(dt).unbind(0)), alpha=-lr)

            # 3D square OFT blocks: batched skew-symmetric Newton-Schulz with zero CPU-GPU syncs
            for (shape, dev, dt), plist in buckets_oft.items():
                k_blk, b_dim = shape[0], shape[1]
                scale_u = math.sqrt(b_dim)
                for chunk in _iter_chunks(plist, math.prod(shape)):
                    bufs = self._bufs(chunk, shape, dev)
                    G_raw = torch.stack([p.grad.data for p in chunk], dim=0).float()
                    g_nz = (G_raw.flatten(1).norm(dim=1) >= 1e-12).view(-1, 1, 1, 1)
                    G = 0.5 * (G_raw - G_raw.transpose(-2, -1))
                    B = torch.stack(bufs, dim=0)
                    B_new = torch.where(g_nz, B * beta + G, B)
                    N = G + beta * B_new
                    U = _ns5_batched_skew(N.reshape(-1, b_dim, b_dim)).reshape(len(chunk), k_blk, b_dim, b_dim) * scale_u
                    torch._foreach_copy_(bufs, list(B_new.unbind(0)))
                    U = torch.where(g_nz, U, 0.0)
                    pdata = [p.data for p in chunk]
                    P_raw = torch.stack(pdata, dim=0)
                    P_upd = P_raw.float() * (1.0 - lr * wd) - lr * U if wd > 0.0 else P_raw.float() - lr * U
                    P_upd = 0.5 * (P_upd - P_upd.transpose(-2, -1))
                    P_out = torch.where(g_nz, P_upd.to(dt), P_raw)
                    torch._foreach_copy_(pdata, list(P_out.unbind(0)))

            # 1D / fallback tensors: branchless RMS-normalized Nesterov momentum
            for p in other:
                g = p.grad.data.float()
                g_nz = g.norm() >= 1e-12
                st = self.state[p]
                buf = st.get("buf")
                if buf is None:
                    buf = torch.zeros_like(g)
                    st["buf"] = buf
                buf_new = torch.where(g_nz, buf * beta + g, buf)
                buf.copy_(buf_new)
                nesterov = g.add(buf_new, alpha=beta)
                u = nesterov / nesterov.pow(2).mean().sqrt().clamp_min(1e-8)
                pf = p.data.float()
                p_upd = (pf * (1.0 - lr * wd) - lr * u).to(p.dtype) if wd > 0.0 else (pf - lr * u).to(p.dtype)
                p.data.copy_(torch.where(g_nz, p_upd, p.data))
        return loss

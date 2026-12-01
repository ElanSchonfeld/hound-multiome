"""Convex head with the across-cell profile part of its Poisson loss up-weighted (v2 rung 1)."""
import math
import numpy as np
import torch
from convex_head import ConvexHead


class ProfileHead(ConvexHead):
    def __init__(self, h, offset, z_blocks, counts, lam=1.0, **kw):
        super().__init__(h, offset, z_blocks, counts, **kw)
        assert lam >= 1, 'lam < 1 would make the loss non-convex'
        self.lam = float(lam)
        cols = np.asarray(counts.sum(0), dtype=np.float64).ravel()
        edges = np.cumsum([0] + [len(z) for z in z_blocks])
        self.Y = [torch.as_tensor(cols[a:b], dtype=self.dt, device=self.dev) for a, b in zip(edges[:-1], edges[1:])]

    def objective(self, theta):
        b, u, v, W = self.unpack(theta); s = self.stats; scale = math.sqrt(self.k); extra = self.lam - 1
        t = lambda a: torch.as_tensor(a, dtype=self.dt, device=self.dev)
        Wt, ut, vt = t(W), t(u), t(v); cell = self.o + float(b) + self.h @ ut
        pois = mult = 0.; self.clamped = 0
        gu = np.zeros(self.k); gv = np.zeros(self.F); gW = np.zeros((self.k, self.F)); gb = 0.
        with torch.no_grad():
            for z, Y in zip(self.z, self.Y):
                eta = self.h @ (Wt @ z.T) / scale + cell[:, None] + (z @ vt)[None, :]
                self.clamped += int(((eta < self.bounds[0]) | (eta > self.bounds[1])).sum())
                w = eta.clamp(*self.bounds).exp()                      # Poisson weights, as ConvexHead
                pois += float(w.sum(dtype=self.dt))
                if extra:
                    lse = torch.logsumexp(eta, 0)
                    mult += float((Y * lse).sum())
                    w = w + extra * torch.exp(eta - lse[None, :]) * Y[None, :]
                gb += float(w.sum()); rows = w.sum(1); colsum = w.sum(0)
                gu += (self.h.T @ rows).cpu().double().numpy(); gv += (z.T @ colsum).cpu().double().numpy()
                gW += ((self.h.T @ w) @ z).cpu().double().numpy() / scale
        linear = b * s['total'] + s['offset'] + u @ s['h'] + v @ s['z'] + np.sum(W * s['hz']) / scale
        loss = (pois - linear + extra * (mult - linear)) / self.N + self.penalty / 2 * (u @ u + v @ v + np.sum(W * W))
        lam = 1 + extra
        grad = np.concatenate([[gb - lam * s['total']], gu - lam * s['h'], gv - lam * s['z'], (gW - lam * s['hz'] / scale).ravel()]) / self.N
        grad[1:] += self.penalty * theta[1:]
        return loss, grad

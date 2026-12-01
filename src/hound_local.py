"""Trainable local DNA encoders with the existing RNA coordinates and count link."""
import numpy as np
import torch
from torch import nn


def insert_pool(x, length, stride):
    """Overlap-weighted pooling of the centered 501-bp target at a known stride."""
    left = length//2-250; right = left+501
    starts = torch.arange(x.shape[-1], device=x.device)*stride
    overlap = (torch.minimum(starts+stride, torch.tensor(right, device=x.device))-
               torch.maximum(starts, torch.tensor(left, device=x.device))).clamp_min(0)
    assert overlap.sum() > 0
    return (x*overlap[None, None]).sum(-1)/overlap.sum()


class LocalSequence(nn.Module):
    def __init__(self, length, width, bias, tower=None):
        super().__init__(); self.length = length; self.stride = 16 if tower is None else 32
        self.encoder = tower if tower is not None else nn.Sequential(
            nn.Conv1d(4, width, 15, padding=7), nn.GELU(), nn.MaxPool1d(4),
            nn.Conv1d(width, width, 7, padding=3), nn.GELU(), nn.MaxPool1d(4),
            nn.Conv1d(width, width, 5, padding=2), nn.GELU())
        channels = width if tower is None else 1280
        self.norm = nn.LayerNorm(channels)
        self.projection = nn.Linear(channels, 29)
        nn.init.normal_(self.projection.weight, std=.001); nn.init.zeros_(self.projection.bias)
        with torch.no_grad(): self.projection.bias[0] = bias
        self.requires_grad_(True)

    def coefficients(self, x):
        assert x.shape[-1] == self.length
        z = self.encoder(x)
        assert z.shape[-1] == self.length//self.stride
        a = self.projection(self.norm(insert_pool(z, self.length, self.stride)))
        return a[:, 0], a[:, 1:]


def split_microstate_gate(ya, yb, exposure_a, exposure_b, counts_floor, r_floor, sd_floor):
    """Training-only split-cell agreement of smoothed microstate log fold changes.

    Exposure fractions use each fitting cell's total counts across TRAINING peaks.
    They set the reliability diagnostic's mean baseline, never model offsets.
    """
    profiles = []
    for y, exposure in ((ya, exposure_a), (yb, exposure_b)):
        expected = exposure[:, None]/exposure.sum()*y.sum(0)
        z = np.log((y+.5)/(expected+.5)); z -= z.mean(0)
        profiles.append(z)
    a, b = profiles
    r = (a*b).sum(0)/np.sqrt(np.maximum((a*a).sum(0)*(b*b).sum(0), 1e-20))
    gate = np.clip((r-r_floor)/(1-r_floor), 0, 1)
    gate[(np.minimum(ya.sum(0), yb.sum(0)) < counts_floor/2) |
         (np.minimum(a.std(0), b.std(0)) < sd_floor)] = 0
    return gate.astype(np.float32)


def epoch_gate(initial, current, tolerance):
    return bool(current['mean_factor_r'] > initial['mean_factor_r']+tolerance and
                current['reliable']['mean_factor_r'] > initial['reliable']['mean_factor_r']+tolerance)

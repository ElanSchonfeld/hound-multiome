"""HOUND diagnostics. Cell x peak counts remain raw; no implicit depth removal."""
from pathlib import Path
import hashlib
import json
import math
import numpy as np
import torch
from scipy.optimize import linprog


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save_json(value, path):
    path = Path(path)
    tmp = path.with_suffix('.pending.json')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def require_split(split):
    if split not in ('train', 'validation'):
        raise ValueError('HOUND never exposes fold 3 or test-cell outcomes')


def poisson_parts(eta, y, mask=None):
    """Exact 325 clamped-eta mean NLL, decomposed across the fixed cell set.

    Masked cells contribute to neither totals nor the denominator. Empty peaks
    contribute zero. At lambda=1, both value and autograd match 325, even at clamps.
    """
    eta = eta.clamp(-18, 12)
    if mask is None:
        mask = torch.ones_like(y, dtype=torch.bool)
    n = mask.sum().clamp_min(1)
    Y = (y * mask).sum(0)
    valid = mask.any(0)
    safe_eta = eta.masked_fill(~mask, -torch.inf)
    safe_eta = torch.where(valid[None, :], safe_eta, torch.zeros_like(safe_eta))
    logM = torch.logsumexp(safe_eta, 0)
    logM = torch.where(valid, logM, torch.zeros_like(logM))
    total = torch.where(valid, logM.exp(), torch.zeros_like(logM)) - Y * logM
    profile = Y * logM - (y * eta * mask).sum(0)
    return total / n, profile / n


def profile_loss(eta, y, weight=1., reliability=None, mask=None):
    total, profile = poisson_parts(eta, y, mask)
    # Reliability only adjusts the *extra* profile term: weight=1 is exact NLL.
    w = 1 + (weight - 1) * (1 if reliability is None else reliability)
    return (total + w * profile).sum()


class Bilinear(torch.nn.Module):
    def __init__(self, theta, k, features):
        super().__init__()
        self.k = k
        self.b = torch.nn.Parameter(torch.tensor(theta[:1], dtype=torch.float32))
        self.u = torch.nn.Parameter(torch.tensor(theta[1:1+k], dtype=torch.float32))
        self.v = torch.nn.Parameter(torch.tensor(theta[1+k:1+k+features], dtype=torch.float32))
        self.W = torch.nn.Parameter(torch.tensor(theta[1+k+features:].reshape(k, features), dtype=torch.float32))

    def forward(self, h, z):
        return (h @ self.W) @ z.T / math.sqrt(self.k) + (self.b + h @ self.u)[:, None] + (z @ self.v)[None, :]


class ResidualHead(torch.nn.Module):
    """Exactly baseline at initialization. Nonlinear biological input omits depth,
    which remains in the unchanged baseline. Chunk peaks to bound memory.
    """
    def __init__(self, base, features, width=32):
        super().__init__()
        self.base = base
        self.dna = torch.nn.Linear(features, width)
        self.rna = torch.nn.Sequential(torch.nn.Linear(27, width), torch.nn.GELU(), torch.nn.Linear(width, width))
        self.out = torch.nn.Linear(width * 3, 1)
        torch.nn.init.zeros_(self.out.weight)
        torch.nn.init.zeros_(self.out.bias)

    def forward(self, h, z):
        a, b = self.rna(h[:, :27]), self.dna(z)
        aa = a[:, None].expand(-1, len(b), -1)
        bb = b[None].expand(len(a), -1, -1)
        return self.base(h, z) + self.out(torch.tanh(torch.cat([aa, bb, aa * bb], -1))).squeeze(-1)


def validate_request(request, cells):
    """No default complement. Every cell must have an explicit role.
    Soft target/off-target weights may coexist, but allowed/uncertain cells
    cannot contribute an optimization penalty. Known fraction is metadata.
    """
    if len(set(request['cell_ids'])) != len(request['cell_ids']):
        raise ValueError('Duplicate cell IDs')
    if request['cell_ids'] != list(map(str, cells)):
        raise ValueError('Request cell order differs from the model order')
    if not request.get('provenance') or not request.get('off_target_universe'):
        raise ValueError('Definition provenance and off-target universe are required')
    arrays = {k: np.asarray(request[k]) for k in ('target', 'off_target', 'allowed', 'uncertain')}
    for k, v in arrays.items():
        if v.shape != (len(cells),) or not np.isfinite(v).all():
            raise ValueError(f'Invalid {k}')
    t, o = arrays['target'], arrays['off_target']
    a, u = arrays['allowed'], arrays['uncertain']
    if not np.isin(a, [0, 1]).all() or not np.isin(u, [0, 1]).all():
        raise ValueError('Flags must be Boolean')
    if np.any((t < 0) | (o < 0) | (t + o > 1 + 1e-9)):
        raise ValueError('Membership weights must be nonnegative and sum to at most one')
    a, u = a.astype(int), u.astype(int)
    if np.any((a + u > 1) | (((a + u) > 0) & ((t + o) > 0))):
        raise ValueError('Allowed/uncertain cells cannot be penalized')
    if np.any((t + o + a + u) == 0) or t.sum() == 0 or o.sum() == 0:
        raise ValueError('Specify every role and nonempty target and off-target sets')
    return arrays


def request_scores(mu, request, thresholds, tail_quantile=.9):
    a = validate_request(request, request['cell_ids'])
    t, o = a['target'].astype(float), a['off_target'].astype(float)
    target = t @ mu / t.sum()
    off = o @ mu / o.sum()
    # Weighted tail, not the maximum of noisy subtypes. Report small groups separately.
    tail = []
    for col in mu.T:
        order = np.argsort(col)
        w = o[order] / o.sum()
        upper = np.maximum(0, np.cumsum(w) - tail_quantile)
        mass = np.diff(np.r_[0., upper])
        tail.append(float(mass @ col[order] / (1 - tail_quantile)))
    return dict(target_rate=target, off_target_rate=off, off_target_tail=np.array(tail),
                utility=target - np.array(tail),
                frontier=[dict(threshold=float(q), coverage=t @ (mu >= q) / t.sum(),
                               leakage=o @ (mu >= q) / o.sum()) for q in thresholds],
                target_effective_n=float(t.sum()**2 / (t @ t)),
                off_target_effective_n=float(o.sum()**2 / (o @ o)))


def distinguishability(z, request, confidence=.95, tolerance=1e-8, seed=42, subsamples=5):
    """L1-normalized maximum margin; separately verify intersecting convex hulls.
    Standardized external exposure is required; preserve the RNA-depth coordinate
    when it is part of the supplied representation.
    A hull witness certifies a representation restriction, not biological failure.
    """
    a = validate_request(request, request['cell_ids'])
    t, o = z[a['target'] >= confidence], z[a['off_target'] >= confidence]
    if min(len(t), len(o)) < 2:
        return dict(status='insufficient high-confidence cells', target_n=len(t), off_target_n=len(o))
    def margin(t, o):
        x = np.r_[t, o]; y = np.r_[np.ones(len(t)), -np.ones(len(o))]; d = x.shape[1]
        # variables w+, w-, intercept, margin; ||w||1 <= 1
        A = np.c_[-y[:, None]*x, y[:, None]*x, -y, np.ones(len(x))]
        A = np.r_[A, [np.r_[np.ones(2*d), 0., 0.]]]
        c = np.r_[np.zeros(2*d+1), -1.]
        fit = linprog(c, A_ub=A, b_ub=np.r_[np.zeros(len(x)), 1.],
                      bounds=[(0, None)]*(2*d) + [(None, None), (0, None)], method='highs',
                      options={'primal_feasibility_tolerance': tolerance, 'dual_feasibility_tolerance': tolerance})
        return fit
    result = margin(t, o)
    if not result.success:
        return dict(status='solver failure', message=result.message)
    m = float(result.x[-1])
    hull = linprog(np.zeros(len(t)+len(o)), A_eq=np.r_[np.c_[t.T, -o.T],
        [np.r_[np.ones(len(t)), np.zeros(len(o))]], [np.r_[np.zeros(len(t)), np.ones(len(o))]]],
        b_eq=np.r_[np.zeros(z.shape[1]), 1., 1.], bounds=(0, None), method='highs',
        options={'primal_feasibility_tolerance': tolerance, 'dual_feasibility_tolerance': tolerance})
    witness_error = float(np.max(abs(t.T @ hull.x[:len(t)] - o.T @ hull.x[len(t):]))) if hull.success else None
    rng = np.random.default_rng(seed)
    sens = []
    for _ in range(subsamples):
        r = margin(t[rng.choice(len(t), max(2, int(.8*len(t))), False)],
                   o[rng.choice(len(o), max(2, int(.8*len(o))), False)])
        sens.append(float(r.x[-1]) if r.success else None)
    return dict(status=('linearly separable; DNA realizability unproven' if m > 10*tolerance else
                        'restricted representation for perfect separation' if hull.success and witness_error <= 10*tolerance else
                        'numerically unresolved'), normalized_margin=m, hull_feasible=bool(hull.success),
                hull_witness_error=witness_error, target_n=len(t), off_target_n=len(o),
                tolerance=tolerance, subsample_margins=sens, confidence=confidence, seed=seed,
                scope='fixed supplied representation with its RNA-depth coordinate preserved, standardized external exposure, common monotonic link; useful partial targeting remains possible')

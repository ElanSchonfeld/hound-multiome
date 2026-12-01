"""Hyperbolic pieces for arm N4, reimplemented in PyTorch from source (docs/HOUND_IMPLEMENTATION_SPEC.md, N4)."""
import math
import torch

EPS = 1e-6
MAX_SIGMA_SQUARE = 1e10
BN_SCALE = 1 / math.sqrt(1 + 1e-3)


def clip_min(x, eps=EPS):
    return torch.relu(x - eps) + eps


def lorentz_product(x, y):
    return (x[..., 1:] * y[..., 1:]).sum(-1, keepdim=True) - x[..., :1] * y[..., :1]


def polar_project(x):
    norm = torch.sqrt(clip_min((x * x).sum(1, keepdim=True)))
    unit = x / norm
    norm = norm.clamp(0, 32)
    return torch.cat([torch.cosh(norm), torch.sinh(norm) * unit], 1)


def parallel_transport(x, m1, m2):
    alpha = -lorentz_product(m1, m2)
    coef = lorentz_product(m2, x) / (alpha + 1.0)
    return x + coef * (m1 + m2)


def exp_map(x, mu):
    r = torch.sqrt(clip_min(lorentz_product(x, x))).clamp(0, 32)
    return torch.cosh(r) * mu + torch.sinh(r) * x / r


def lorentz_distance(x, y):
    res = clip_min(-lorentz_product(x, y), 1 + 1e-6)
    return torch.log(res + torch.sqrt(res + 1) * torch.sqrt(res - 1))


def inv_exp_map(x, mu):
    alpha = clip_min(-lorentz_product(x, mu), 1 + 1e-6)
    return lorentz_distance(x, mu) / torch.sqrt(alpha + 1) / torch.sqrt(alpha - 1) * (x - alpha * mu)


def origin_like(scale):
    return torch.cat([torch.ones_like(scale[:, :1]), torch.zeros_like(scale)], 1)


def wn_sample(loc, scale):
    zn = torch.randn_like(scale) * scale
    z0 = torch.cat([torch.zeros_like(scale[:, :1]), zn], 1)
    return exp_map(parallel_transport(z0, origin_like(scale), loc), loc)


def wn_log_prob(x, loc, scale):
    dim = loc.shape[1] - 1
    v = inv_exp_map(x, loc)
    norm = torch.sqrt(clip_min(lorentz_product(v, v))).clamp(0, 32)
    res = (dim - 1.0) * torch.log(torch.sinh(norm) / norm)
    v1 = parallel_transport(v, loc, origin_like(scale))
    base = torch.distributions.Normal(torch.zeros_like(scale), scale).log_prob(v1[:, 1:]).sum(-1, keepdim=True)
    return base - res


def log_likelihood_nb(x, mu, sigma, eps=1e-10):
    log_mu_sigma = torch.log(mu + sigma + eps)
    ll = (torch.lgamma(x + sigma) - torch.lgamma(sigma) - torch.lgamma(x + 1) + sigma * torch.log(sigma + eps)
          - sigma * log_mu_sigma + x * torch.log(mu + eps) - x * log_mu_sigma)
    return ll.sum(-1)


class AffineBN(torch.nn.Module):
    """Keras BatchNormalization in inference mode with untouched moving statistics (see module docstring)."""
    def __init__(self, n):
        super().__init__()
        self.gamma = torch.nn.Parameter(torch.ones(n))
        self.beta = torch.nn.Parameter(torch.zeros(n))

    def forward(self, x):
        return self.gamma * x * BN_SCALE + self.beta


def dense(n_in, n_out):
    layer = torch.nn.Linear(n_in, n_out)
    torch.nn.init.xavier_uniform_(layer.weight)
    torch.nn.init.zeros_(layer.bias)
    return layer


class ScPhereWN(torch.nn.Module):
    def __init__(self, n_gene, z_dim, n_batch=1, encoder_layer=(128, 64, 32), decoder_layer=(32, 128)):
        super().__init__()
        self.n_batch = n_batch
        enc, d = [], n_gene + n_batch
        for width in encoder_layer:
            enc += [dense(d, width), torch.nn.ELU(), torch.nn.BatchNorm1d(width, eps=1e-3, momentum=0.01)]
            d = width
        self.encoder = torch.nn.Sequential(*enc)
        self.loc_layer, self.scale_layer = dense(d, z_dim), dense(d, z_dim)
        dec, d = [], z_dim + 1 + n_batch
        for width in decoder_layer:
            dec += [dense(d, width), torch.nn.ELU(), torch.nn.BatchNorm1d(width, eps=1e-3, momentum=0.01)]
            d = width
        self.decoder = torch.nn.Sequential(*dec)
        self.mu_layer, self.sigma_layer = dense(d, n_gene), dense(d, n_gene)

    def encode(self, x, batch):
        h = self.encoder(torch.cat([torch.log1p(x), batch], 1))
        return polar_project(self.loc_layer(h)), torch.nn.functional.softplus(self.scale_layer(h))

    def loss(self, x, batch):
        library = x.sum(1, keepdim=True)
        loc, scale = self.encode(x, batch)
        z = wn_sample(loc, scale)
        h = self.decoder(torch.cat([z, batch], 1))
        mu = torch.softmax(self.mu_layer(h), 1) * library
        sigma = torch.nn.functional.softplus(self.sigma_layer(h)).mean(0).clamp(EPS, MAX_SIGMA_SQUARE)
        ll = log_likelihood_nb(x, mu, sigma).mean()
        prior_loc = polar_project(torch.zeros_like(scale))
        kl = (wn_log_prob(z, loc, scale) - wn_log_prob(z, prior_loc, torch.ones_like(scale))).mean()
        thinned = torch.relu(x - torch.poisson(x * 0.2))
        depth = ((loc - self.encode(thinned, batch)[0]) ** 2).sum(1).mean()
        return -(ll - kl) + depth, dict(log_likelihood=float(ll), kl=float(kl), depth=float(depth))


def to_poincare(x):
    return x[:, 1:] / (1 + x[:, :1])


# ---------------------------------------------------------------- N4 readout: Ganea et al. 2018 hyperbolic MLR
# Poincare ball, c = 1 (geoopt curvature k = -1). Functions follow geoopt d2c542d7 manifolds/stereographic/math.py
# (_mobius_add 504-522, _lambda_x 349-350, _dist2plane 1564-1585, project, expmap0) with k = -1, in float64.
BALL_EPS64 = 1e-5   # geoopt BALL_EPS[torch.float64]


def project_ball(x, eps=BALL_EPS64):
    norm = x.norm(dim=-1, keepdim=True).clamp_min(1e-15)
    maxnorm = 1 - eps
    return torch.where(norm > maxnorm, x / norm * maxnorm, x)


def expmap0_ball(u):
    norm = u.norm(dim=-1, keepdim=True).clamp_min(1e-15)
    return project_ball(torch.tanh(norm) * u / norm)


def mobius_add_ball(x, y):
    x2, y2 = x.pow(2).sum(-1, keepdim=True), y.pow(2).sum(-1, keepdim=True)
    xy = (x * y).sum(-1, keepdim=True)
    num = (1 + 2 * xy + y2) * x + (1 - x2) * y
    denom = 1 + 2 * xy + x2 * y2
    return num / denom.clamp_min(1e-15)


def lambda_ball(x):
    return 2 / (1 - x.pow(2).sum(-1, keepdim=True)).clamp_min(1e-15)


def mlr_logits(cells, p, a_prime):
    """Ganea Eq 25: logit(z; p, a) = lambda_p ||a_p|| asinh(2 <(-p)+z, a_p> / ((1 - ||(-p)+z||^2) ||a_p||)),
    a_p = (lambda_0 / lambda_p) a' (parallel transport of a' from the origin). cells (C, d), p and a' (P, d)
    -> logits (C, P)."""
    a = a_prime * (2 / lambda_ball(p))
    diff = mobius_add_ball(-p[:, None, :], cells[None, :, :])          # (P, C, d)
    diff_norm2 = diff.pow(2).sum(-1).clamp_min(1e-15)
    a_norm = a.norm(dim=-1, keepdim=True)                               # (P, 1)
    num = 2 * (diff * a[:, None, :]).sum(-1)
    denom = (1 - diff_norm2) * a_norm
    denom = torch.where(denom.abs() < 1e-15, torch.full_like(denom, 1e-15), denom)   # geoopt clamp_abs
    distance = torch.asinh(num / denom)
    return (lambda_ball(p) * a_norm * distance).T

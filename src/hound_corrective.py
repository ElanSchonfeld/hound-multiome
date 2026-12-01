"""Training-only oracle targets and exact microstate supervision for HOUND."""
import numpy as np
import torch
from sklearn.cluster import KMeans
from hound import profile_loss, poisson_parts


def microstates(h, libraries, groups, seed):
    """Disjoint within-library clusters; standardized fitting RNA, no ATAC."""
    libraries = np.asarray(libraries)
    unique = np.unique(libraries)
    assert groups >= len(unique)
    result = np.empty(len(h), int); offset = 0
    for i, name in enumerate(unique):
        ids = np.flatnonzero(libraries == name)
        k = groups//len(unique) + int(i < groups % len(unique))
        labels = KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(h[ids, :27])
        result[ids] = labels + offset; offset += k
    return result


def microstate_loss(eta, y, groups, gate, weight):
    """Original Poisson plus gated extra aggregate allocation supervision.

    Group probabilities sum individual expected counts, preserving RNA depth.
    The reduction remains per original cell x peak entry, not per group.
    """
    eta = eta.clamp(-18, 12)
    mu = eta.exp()
    mg = torch.zeros((int(groups.max())+1, y.shape[1]), device=y.device, dtype=y.dtype)
    yg = torch.zeros_like(mg)
    mg.index_add_(0, groups, mu); yg.index_add_(0, groups, y)
    logp = mg.clamp_min(torch.finfo(mg.dtype).tiny).log() - mu.sum(0).log()
    extra = -(yg*logp).sum(0)
    return profile_loss(eta, y) + ((weight-1)*gate*extra).sum()/y.numel()


def coefficient_loss(w, target, precision, center, cosine_weight):
    """Diagonal split-fit precision, capped and train-normalized by the caller.

    All 28 slopes are retained, including the original RNA-depth coordinate.
    Centering is fixed across training peaks, never the current minibatch.
    """
    mse = ((w-target).square()*precision).mean()
    a = (w-center)*precision.sqrt(); b = (target-center)*precision.sqrt()
    cosine = 1-torch.nn.functional.cosine_similarity(a, b, dim=1, eps=1e-8)
    valid = b.square().sum(1) > 1e-8
    return mse + cosine_weight*(cosine*valid).sum()/valid.sum().clamp_min(1)


def reliability(a, b, h, gain, counts, correlation_floor, variance_floor, min_counts):
    # Biological profile agreement retains the original correlated RNA factors.
    # Depth is preserved in the model and oracle but cannot alone open this gate.
    cov = np.cov(h[:, :27], rowvar=False, ddof=0)
    aa, bb = a[:, :27], b[:, :27]
    va = np.einsum('ij,jk,ik->i', aa, cov, aa)
    vb = np.einsum('ij,jk,ik->i', bb, cov, bb)
    cross = np.einsum('ij,jk,ik->i', aa, cov, bb)
    corr = cross/np.sqrt(np.maximum(va*vb, 1e-20))
    gate = np.clip((corr-correlation_floor)/(1-correlation_floor), 0, 1)
    gate[(np.minimum(va, vb) < variance_floor**2) | (gain <= 0) | (counts < min_counts)] = 0
    return gate


def fit_oracle(h, y, steps, learning_rate, l2):
    """Regularized per-peak raw-count Poisson, intercept unpenalized."""
    w = torch.nn.Parameter(torch.zeros((y.shape[1], h.shape[1]), device=h.device))
    b = torch.nn.Parameter((y.mean(0)+1e-6).log())
    opt = torch.optim.Adam([w, b], lr=learning_rate)
    history = []
    for step in range(steps):
        opt.zero_grad()
        loss = profile_loss(h@w.T+b, y) + l2*w.square().mean()
        loss.backward(); opt.step()
        if step % 50 == 0 or step == steps-1: history.append(float(loss.detach()))
    return w.detach(), b.detach(), history


def crossfit_gain(h, y, halves, weights, biases):
    """Out-of-half Poisson gain over a peak-mean-only model, fitting cells only."""
    gain = torch.zeros(y.shape[1], device=y.device)
    for i in (0, 1):
        train, held = halves == i, halves != i
        eta = (h[held]@weights[i].T+biases[i]).clamp(-18, 12)
        mean = y[train].mean(0).clamp_min(1e-6)
        gain += ((mean-y[held]*mean.log())-(eta.exp()-y[held]*eta)).sum(0)
    return (gain/len(y)).cpu().numpy()


def slopes(head, z):
    return head.u + z@head.W.T/np.sqrt(head.k)


def selectivity(w, target, center, gate):
    """Per-factor across-peak correlation plus centered profile recovery.

    Correlations alone do not establish explained biological signal. Also
    report slope/amplitude and a peak-permutation null on this fixed panel.
    """
    a = np.asarray(w)[:, :27]-center[:27]
    b = np.asarray(target)[:, :27]-center[:27]
    def score(x, y):
        r = [float(np.corrcoef(x[:, k], y[:, k])[0, 1])
             if min(x[:, k].std(), y[:, k].std()) > 1e-12 else 0. for k in range(27)]
        return dict(factor_r=r, mean_factor_r=float(np.mean(r)),
                    centered_profile_cosine=float(np.mean(np.sum(x*y, 1)/np.maximum(
                        np.linalg.norm(x, axis=1)*np.linalg.norm(y, axis=1), 1e-12))),
                    recovery_slope=float(np.sum(x*y)/max(np.sum(y*y), 1e-12)))
    answer = score(a, b)
    keep = gate > 0
    answer['reliable_peaks'] = int(keep.sum())
    answer['reliable'] = score(a[keep], b[keep]) if keep.sum() >= 10 else None
    answer['peak_permutation_null'] = score(a[np.random.default_rng(42).permutation(len(a))], b)
    return answer

"""Empirical-Bayes specificity ranking, validated on held-out animals. Pre-registered in configs/eb_specificity.json."""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
from scipy import sparse, stats

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
import core_data, heldout_animals as HA, eb_specificity as EB

CFG = json.loads((ROOT / 'configs/eb_specificity.json').read_text())
OUT = ROOT / 'runs/EB_SPECIFICITY'; OUT.mkdir(parents=True, exist_ok=True)
NPICK, MIN_REC = 6, .05


def take(score, recall, u):
    """top NPICK by score among recall >= MIN_REC; fill with the highest recall if fewer qualify."""
    q = np.flatnonzero(recall >= MIN_REC)
    sel = list(q[np.argsort(-score[q], kind='stable')][:NPICK])
    for j in np.argsort(-recall, kind='stable'):
        if len(sel) >= NPICK: break
        if j not in sel: sel.append(j)
    return u[np.array(sel, int)]


def counts_by_group(X, masks):
    """detecting nuclei per group (len(masks) x peaks), all detecting nuclei, fragments, nuclei per group."""
    D = (X > 0).astype(np.float32)
    M = sparse.csr_matrix(np.stack(masks).astype(np.float32))
    return (np.asarray((M @ D).todense()).astype(np.int64), np.asarray(D.sum(0)).ravel().astype(np.int64),
            np.asarray(X.sum(0)).ravel(), np.stack(masks).sum(1).astype(np.int64))


def preflight(k_real, K, rng):
    """KNOWN ANSWER on simulated peaks with the real K: recover the prior tail and beat raw ranking."""
    share = k_real.sum() / K.sum()
    spec = rng.random(len(K)) < .05
    theta = np.where(spec, rng.beta(8, 2, len(K)), share)
    k = rng.binomial(K, theta)
    w = EB.npmle(k, K)
    est, true = float(w[EB.GRID >= .5].sum()), float((theta >= .5).mean())
    pm = EB.posterior(k, K, w); raw = k / K
    top_pm, top_raw = np.argsort(-pm, kind='stable')[:50], np.argsort(-raw, kind='stable')[:50]
    r = dict(mass_above_half_est=est, mass_above_half_true=true, top50_true_eb=float(theta[top_pm].mean()),
             top50_true_raw=float(theta[top_raw].mean()))
    assert abs(est - true) <= .02 and r['top50_true_eb'] > r['top50_true_raw'], r
    return r


def paired(U, a_, b_):
    w = U[[a_, b_]].dropna(); dl = (w[a_] - w[b_]).to_numpy()
    bs = dl[np.random.default_rng(42).integers(0, len(dl), (4000, len(dl)))].mean(1)
    pv = stats.wilcoxon(dl).pvalue if np.any(dl != 0) else 1.0
    return dict(mean_diff=dl.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), units=len(dl),
                better=int((dl > 0).sum()), worse=int((dl < 0).sum()), wilcoxon_p=pv)


def main():
    C = core_data.load(); S = HA.setup(C); groups, gm, fold = S['groups'], S['gm'], S['fold']
    Y = C['counts']; H = C['hound']; hgi = {g: i for i, g in enumerate(H['groups'])}
    rng = np.random.default_rng(42); picks, decon, pre = [], [], None
    for f in range(4):
        t = fold != f; hm = fold == f
        kG, K, tot, nG = counts_by_group(Y[t], [m[t] for m in gm])
        kH, KH, _, nH = counts_by_group(Y[hm], [m[hm] for m in gm])
        nt = int(t.sum())
        for i, g in enumerate(groups):
            k = kG[i]; rest = (K - k) / (nt - nG[i])
            u = np.flatnonzero(((k / nG[i] >= .01) | (rest >= .01)) & (tot >= 3))
            k, Ku, n = k[u], K[u], np.full(len(u), nG[i])
            if pre is None: pre = preflight(k, Ku, rng)
            wp = EB.npmle(k, Ku); prec = EB.posterior(k, Ku, wp)
            wr = EB.npmle(k, n); rec = EB.posterior(k, n, wr)
            arms = {'EB': take(prec, rec, u), 'raw precision': take(k / Ku, k / n, u)}
            hp = H['hp'][hgi[g], u]; assert np.isfinite(hp).all(); qb = np.searchsorted(np.nanquantile(hp, [.2, .4, .6, .8]), hp)
            precH = np.empty(len(u))
            for b in range(5):
                s_ = qb == b
                precH[s_] = EB.posterior(k[s_], Ku[s_], EB.npmle(k[s_], Ku[s_]))
            arms['EB + HOUND prior'] = take(precH, rec, u)
            ho = kH[i, u] / np.maximum(KH[u], 1)
            arms['oracle (held-out)'] = take(np.where(KH[u] > 0, ho, -1), kH[i, u] / max(nH[i], 1), u)
            for arm, regs in arms.items():
                picks += [dict(fold=f, arm=arm, target=g, gi=i, region=int(r)) for r in regs]
            decon.append(dict(fold=f, target=g, universe=len(u), share=float(k.sum() / Ku.sum()),
                              peaks_prec_ge_0_5=float(len(u) * wp[EB.GRID >= .5].sum()),
                              peaks_prec_ge_0_9=float(len(u) * wp[EB.GRID >= .9].sum())))
        print('fold', f, 'done', flush=True)

    old = pd.read_csv(ROOT / 'runs/ALT3_LEAVE_ANIMALS_OUT/picks.csv')
    old = old[old.arm.isin(['ALT3 full depth', 'ALT2 full depth'])][['fold', 'arm', 'target', 'gi', 'region']]
    T = HA.score_table(S, pd.concat([pd.DataFrame(picks), old], ignore_index=True))
    T.to_csv(OUT / 'picks.csv', index=False)

    t_ = T[T.testable == True].copy()
    for c in ['good', 'precision', 'recall', 'precision_chance']: t_[c] = t_[c].astype(float)
    U = {m: t_.groupby(['fold', 'target', 'arm'])[m].mean().unstack('arm') for m in ['precision', 'good', 'recall']}
    U['precision'].to_csv(OUT / 'units_precision.csv')
    rows = []
    for name, (a_, b_) in {'EB vs ALT3': ('EB', 'ALT3 full depth'), 'EB vs ALT2': ('EB', 'ALT2 full depth'),
                           'shrinkage': ('EB', 'raw precision'), 'HOUND prior': ('EB + HOUND prior', 'EB')}.items():
        for m in ['precision', 'good', 'recall']:
            rows.append(dict(contrast=name, measure=m, **paired(U[m], a_, b_)))
    Cn = pd.DataFrame(rows); Cn.to_csv(OUT / 'contrasts.csv', index=False)
    summ = t_.groupby('arm').agg(picks=('good', 'size'), composite_pass=('good', 'sum'), precision_mean=('precision', 'mean'),
                                 precision_median=('precision', 'median'), recall_mean=('recall', 'mean'),
                                 chance=('precision_chance', 'mean'))
    Dc = pd.DataFrame(decon).groupby('target').mean(numeric_only=True).drop(columns='fold')
    Dc.to_csv(OUT / 'deconvolution.csv')
    p_ = Cn[(Cn.contrast == 'EB vs ALT3') & (Cn.measure == 'precision')].iloc[0]
    c_ = Cn[(Cn.contrast == 'EB vs ALT3') & (Cn.measure == 'good')].iloc[0]
    adopt = bool(p_.lo > 0 and c_.mean_diff >= 0)
    print('\npreflight:', json.dumps(pre)); print('\n', summ.round(3).to_string()); print('\n', Cn.round(4).to_string())
    print('\n', Dc.round(1).to_string()); print('\nADOPT EB:', adopt)
    (OUT / 'summary.json').write_text(json.dumps(dict(preflight=pre, summary=summ.reset_index().to_dict('records'),
        contrasts=Cn.to_dict('records'), adopt=adopt), indent=2, default=float) + '\n')


if __name__ == '__main__':
    main()

"""Comprehensive benchmark: every arm on every metric the field uses, plus this project's own."""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import alt3_candidates as A3
import alt_benchmark as BM
import alt4_candidates as A4
import alt5_candidates as A5
OUT = ROOT / 'runs/ALT_BENCHMARK'

ARMS = ['alt5_jeffreys', 'alt4_margin_term', 'alt4_alt2_term', 'alt5', 'alt5_beta_geometry',
        'alt3_published', 'wilcoxon', 'logfc']


def average_precision(score, lab):
    """Area under precision-recall by the step-wise sum, as sklearn computes it."""
    lab = np.asarray(lab, bool)
    if lab.sum() == 0:
        return np.nan
    o = np.argsort(-score); y = lab[o]
    tp = np.cumsum(y); prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / lab.sum())


def auroc(score, lab):
    lab = np.asarray(lab, bool); n1, n0 = int(lab.sum()), int((~lab).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(score).rank().to_numpy()
    return float((r[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def tau(x):
    """Yanai specificity index over a per-subtype profile; 1 = exclusive to one subtype."""
    m = x.max(0)
    return np.where(m > 0, (1 - x / np.maximum(m, 1e-12)).sum(0) / (x.shape[0] - 1), 0.0)


def gini(x):
    """Gini coefficient down each column of a non-negative profile matrix."""
    s = np.sort(x, axis=0); n = s.shape[0]
    idx = np.arange(1, n + 1)[:, None]
    tot = np.maximum(s.sum(0), 1e-12)
    return (2 * (idx * s).sum(0) / (n * tot)) - (n + 1) / n


def jsd_specificity(x, gi):
    """1 - sqrt(JSD) between the normalised subtype profile and a one-hot at the target."""
    p = x / np.maximum(x.sum(0), 1e-12)
    q = np.zeros_like(p); q[gi] = 1.0
    m = .5 * (p + q)
    kl = lambda a, b: np.where(a > 0, a * np.log2(np.maximum(a, 1e-12) / np.maximum(b, 1e-12)), 0).sum(0)
    return 1 - np.sqrt(np.clip(.5 * kl(p, m) + .5 * kl(q, m), 0, 1))


def main():
    p = json.loads((ROOT / 'configs/alt5_candidates.json').read_text())
    D = A3.load(p); sub = D['sub']
    groups = [g for g in np.unique(sub) if (sub == g).sum() >= p['min_subtype_nuclei']]
    masks = {g: sub == g for g in groups}; R = D['Y'].shape[1]; N = len(sub)

    H = A4.hound_predicted(D, groups, p)
    MUm, pooled, hscore = A4.hound_terms(D, groups, p)
    hp = {g: np.log2(MUm[g] / pooled) for g in groups}
    Xd = np.c_[np.ones(N), D['h']]
    beta, *_ = np.linalg.lstsq(Xd, D['LH'], rcond=None)
    Bu = beta[1:].T / np.maximum(np.linalg.norm(beta[1:].T, axis=1, keepdims=True), 1e-12)
    del D['LH']
    dvec = {g: D['h'][masks[g]].mean(0) - D['h'][~masks[g]].mean(0) for g in groups}
    H['beta_align'] = {g: Bu @ (dvec[g] / np.linalg.norm(dvec[g])) for g in groups}

    gate_z, resid_A = A3.moran_gate(D, p['knn_k']); gate = gate_z >= p['gate_z']
    eA = {g: A3.enrichment(D['A'], masks[g]) for g in groups}
    eB = {g: A3.enrichment(D['B'], masks[g]) for g in groups}
    wil, _ = BM.standard_scores(D, groups, p)
    univ = {g: BM.universe(D, g, p) for g in groups}

    L = D['L376']; Bf = D['B'].astype(np.float64)
    dep = Bf.sum(1); rate = Bf.sum(0) / dep.sum()
    Rr = L.residuals(Bf, dep, rate); Rr -= Rr.mean(0, keepdims=True)
    moran_B = L.moran_z(Rr, L.knn_weights(D['Zh'], p['knn_k']),
                        *L.moran_constants(L.knn_weights(D['Zh'], p['knn_k'])))[1]
    del Bf, Rr

    # half-B pseudobulk CPM profile per subtype, for tau / gini / JSD
    P = np.stack([D['B'][masks[g]].sum(0) for g in groups]).astype(np.float64)
    P = P / np.maximum(P.sum(1, keepdims=True), 1) * 1e6
    tau_all, gini_all = tau(P), gini(P)
    jsd_all = {g: jsd_specificity(P, i) for i, g in enumerate(groups)}

    # half-B specificity labels (what no selection statistic can see)
    detB = D['B'] > 0; posB = detB.sum(0).astype(np.float64); alpha = .05 / R
    lab, ORB, PB = {}, {}, {}
    for g in groups:
        m = masks[g]; nt = int(m.sum()); nr = N - nt
        a = detB[m].sum(0).astype(np.float64); b = nt - a; c = posB - a; d = nr - c
        orr = ((a + .5) * (d + .5)) / ((b + .5) * (c + .5))
        pv = np.ones(R); keep = np.zeros(R, bool)
        for r in np.flatnonzero((orr >= 5) & (a >= 4)):
            pv[r] = fisher_exact([[a[r], b[r]], [c[r], d[r]]], alternative='greater')[1]
            keep[r] = pv[r] < alpha
        lab[g], ORB[g], PB[g] = keep, orr, pv

    tot = D['Y'].sum(0); order = np.argsort(tot)
    rank_of = np.empty_like(order); rank_of[order] = np.arange(len(order))
    C = dict(H=H, hscore=hscore, hp=hp, eA=eA, wil=wil,
             jlb=A4.jeffreys_lb(D, groups, 'A', p['jeffreys_z']), margin_A=A4.margins(eA, groups),
             resid={g: resid_A[masks[g]].mean(0) for g in groups}, eB=eB, gate_z=gate_z,
             moran_B=moran_B, order=order, rank_of=rank_of,
             AM={g: BM.animal_matrix(D, g, D['B'], p) for g in groups})

    rank_rows, pick_rows = [], []
    for g in groups:
        gi = groups.index(g); u0 = univ[g]; y0 = lab[g][u0]
        for arm in ARMS:
            u = u0[gate[u0]] if arm in A5.GATED else u0
            s = A5.rank_scores(arm, C, g, u); y = lab[g][u]
            picks = u[np.argsort(-s)[:6]]
            if y.sum() >= 3:
                rank_rows.append(dict(arm=arm, target=g, positives=int(y.sum()), universe=len(u),
                                      average_precision=average_precision(s, y), auroc=auroc(s, y),
                                      precision_at_6=float(y[np.argsort(-s)[:6]].mean()),
                                      precision_at_10=float(y[np.argsort(-s)[:10]].mean())))
            rng = np.random.default_rng(p['seed'])
            for row in A4.score_picks(D, g, picks, C, p, rng):
                r = row['region']
                row.update(arm=arm, is_specific_B=bool(lab[g][r]), odds_ratio_B=float(ORB[g][r]),
                           fisher_p_B=float(PB[g][r]), tau=float(tau_all[r]), gini=float(gini_all[r]),
                           jsd_specificity=float(jsd_all[g][r]), wilcoxon_z_A=float(wil[g][r]))
                pick_rows.append(row)
    RK = pd.DataFrame(rank_rows); PK = pd.DataFrame(pick_rows)
    RK.to_csv(OUT / 'full_suite_ranking.csv', index=False); PK.to_csv(OUT / 'full_suite_picks.csv', index=False)

    agg = []
    for arm in ARMS:
        r = RK[RK.arm.eq(arm)]; k = PK[PK.arm.eq(arm)]
        agg.append(dict(arm=arm,
                        average_precision=r.average_precision.median(), auroc=r.auroc.median(),
                        p_at_6=r.precision_at_6.mean(), p_at_10=r.precision_at_10.mean(),
                        precision=k.precision.median(), recall=k.recall.median(), f1=k.f1.median(),
                        tau=k.tau.median(), gini=k.gini.median(), jsd=k.jsd_specificity.median(),
                        odds_ratio=k.odds_ratio_B.median(),
                        frac_specific=float(k.is_specific_B.mean()),
                        above_competitor=float((k.margin_log2_B > 0).mean()),
                        animals=float(k.animals_enriched.mean(skipna=True)),
                        moran_z_B=k.moran_z_B.median(),
                        frac_incoherent=float((k.moran_z_B < 1).mean()),
                        penetrance=k.penetrance_target.median()))
    A = pd.DataFrame(agg).set_index('arm')
    A.to_csv(OUT / 'full_suite_summary.csv')
    pd.set_option('display.width', 250)
    print('\nRANKING QUALITY over the whole universe (median across subtypes):')
    print(A[['average_precision', 'auroc', 'p_at_6', 'p_at_10']].round(4).to_string())
    print('\nENHANCER-AAV FIELD METRICS, half B (published vectors: precision ~0.90, recall ~0.45):')
    print(A[['precision', 'recall', 'f1', 'penetrance']].round(4).to_string())
    print('\nSPECIFICITY INDICES on the half-B subtype profile:')
    print(A[['tau', 'gini', 'jsd', 'odds_ratio', 'frac_specific']].round(4).to_string())
    print('\nTHIS PROJECT\'S STANDING CHECKS:')
    print(A[['above_competitor', 'animals', 'moran_z_B', 'frac_incoherent']].round(4).to_string())
    print('\nwrote', OUT / 'full_suite_summary.csv')


if __name__ == '__main__':
    main()

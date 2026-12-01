"""If HOUND resolves the FAMILY axis, it should win at family-level nomination. Testing that."""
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


def average_precision(s, lab):
    lab = np.asarray(lab, bool)
    if lab.sum() == 0: return np.nan
    y = lab[np.argsort(-s)]
    return float((np.cumsum(y) / np.arange(1, len(y) + 1) * y).sum() / lab.sum())


def main():
    p = json.loads((ROOT / 'configs/alt5_candidates.json').read_text())
    D = A3.load(p)
    D['sub'] = np.array([s.split(':')[0] for s in D['sub']])        # FAMILY, by prefix
    sub = D['sub']; N = len(sub); R = D['Y'].shape[1]
    groups = [g for g in np.unique(sub) if (sub == g).sum() >= p['min_subtype_nuclei']]
    masks = {g: sub == g for g in groups}
    print('family sizes:', {g: int(masks[g].sum()) for g in groups}, flush=True)

    H = A4.hound_predicted(D, groups, p)
    MUm, pooled, hscore = A4.hound_terms(D, groups, p)
    hp = {g: np.log2(MUm[g] / pooled) for g in groups}
    Xd = np.c_[np.ones(N), D['h']]
    beta, *_ = np.linalg.lstsq(Xd, D['LH'], rcond=None)
    Bu = beta[1:].T / np.maximum(np.linalg.norm(beta[1:].T, axis=1, keepdims=True), 1e-12)
    del D['LH']
    dv = {g: D['h'][masks[g]].mean(0) - D['h'][~masks[g]].mean(0) for g in groups}
    H['beta_align'] = {g: Bu @ (dv[g] / np.linalg.norm(dv[g])) for g in groups}

    gate_z, resid_A = A3.moran_gate(D, p['knn_k']); gate = gate_z >= p['gate_z']
    eA = {g: A3.enrichment(D['A'], masks[g]) for g in groups}
    eB = {g: A3.enrichment(D['B'], masks[g]) for g in groups}
    wil, _ = BM.standard_scores(D, groups, p)
    univ = {g: BM.universe(D, g, p) for g in groups}

    L = D['L376']; Bf = D['B'].astype(np.float64)
    dep = Bf.sum(1); rate = Bf.sum(0) / dep.sum()
    Rr = L.residuals(Bf, dep, rate); Rr -= Rr.mean(0, keepdims=True)
    W = L.knn_weights(D['Zh'], p['knn_k'])
    moran_B = L.moran_z(Rr, W, *L.moran_constants(W))[1]; del Bf, Rr

    detB = D['B'] > 0; posB = detB.sum(0).astype(np.float64); alpha = .05 / R
    lab = {}
    for g in groups:
        m = masks[g]; nt = int(m.sum()); nr = N - nt
        a = detB[m].sum(0).astype(np.float64); b = nt - a; c = posB - a; d = nr - c
        orr = ((a + .5) * (d + .5)) / ((b + .5) * (c + .5))
        keep = np.zeros(R, bool)
        for r in np.flatnonzero((orr >= 5) & (a >= 4)):
            if fisher_exact([[a[r], b[r]], [c[r], d[r]]], alternative='greater')[1] < alpha: keep[r] = True
        lab[g] = keep
        print(f'  {g:8s} {int(keep.sum()):4d} half-B specific regions', flush=True)

    tot = D['Y'].sum(0); order = np.argsort(tot)
    rank_of = np.empty_like(order); rank_of[order] = np.arange(len(order))
    C = dict(H=H, hscore=hscore, hp=hp, eA=eA, eB=eB, wil=wil, gate_z=gate_z, moran_B=moran_B,
             jlb=A4.jeffreys_lb(D, groups, 'A', p['jeffreys_z']), margin_A=A4.margins(eA, groups),
             resid={g: resid_A[masks[g]].mean(0) for g in groups}, order=order, rank_of=rank_of,
             AM={g: BM.animal_matrix(D, g, D['B'], p) for g in groups})

    ARMS = ['alt5_jeffreys', 'alt4_margin_term', 'alt5', 'alt5_beta_geometry',
            'alt3_published', 'wilcoxon', 'logfc']
    rows, pk = [], []
    for g in groups:
        u0 = univ[g]
        for arm in ARMS:
            u = u0[gate[u0]] if arm in A5.GATED else u0
            s = A5.rank_scores(arm, C, g, u); y = lab[g][u]
            picks = u[np.argsort(-s)[:6]]
            rows.append(dict(arm=arm, target=g, positives=int(y.sum()),
                             average_precision=average_precision(s, y),
                             p_at_6=float(y[np.argsort(-s)[:6]].mean())))
            rng = np.random.default_rng(p['seed'])
            for row in A4.score_picks(D, g, picks, C, p, rng):
                row['arm'] = arm; pk.append(row)
    RK = pd.DataFrame(rows); PK = pd.DataFrame(pk)
    A = pd.DataFrame([dict(arm=a,
                           average_precision=RK[RK.arm.eq(a)].average_precision.median(),
                           p_at_6=RK[RK.arm.eq(a)].p_at_6.mean(),
                           precision=PK[PK.arm.eq(a)].precision.median(),
                           recall=PK[PK.arm.eq(a)].recall.median(),
                           f1=PK[PK.arm.eq(a)].f1.median(),
                           beats_rival=float((PK[PK.arm.eq(a)].margin_log2_B > 0).mean()),
                           moran_z_B=PK[PK.arm.eq(a)].moran_z_B.median(),
                           animals=PK[PK.arm.eq(a)].animals_enriched.mean(skipna=True))
                      for a in ARMS]).set_index('arm')
    A.to_csv(OUT / 'family_level_summary.csv'); PK.to_csv(OUT / 'family_level_picks.csv', index=False)
    pd.set_option('display.width', 250)
    print('\nFAMILY-LEVEL nomination (Calb1 / Sox6 / Gad2). Same machinery, only the grouping changed.\n')
    print(A.round(4).to_string())
    print('\nwrote', OUT / 'family_level_summary.csv')


if __name__ == '__main__':
    main()

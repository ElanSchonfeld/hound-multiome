"""Can HOUND's embedding geometry act as a precision gate?."""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import alt3_candidates as A3
import alt_benchmark as BM
import alt4_candidates as A4

OUT = ROOT / 'runs/ALT_BENCHMARK'


def auroc(score, label):
    """Rank-based AUROC; ties get average ranks."""
    label = np.asarray(label, bool)
    n1, n0 = int(label.sum()), int((~label).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(score).rank().to_numpy()
    return (r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def main():
    assert Path('/HOUND_DATA').is_dir(), 'external volume not mounted'
    p = json.loads((ROOT / 'configs/alt5_candidates.json').read_text())
    D = A3.load(p)
    sub = D['sub']
    groups = [g for g in np.unique(sub) if (sub == g).sum() >= p['min_subtype_nuclei']]
    masks = {g: sub == g for g in groups}
    R = D['Y'].shape[1]

    # geometric statistics, chunked over regions
    geo = {g: np.empty(R) for g in groups}
    for a in range(0, R, p['chunk']):
        e = min(a + p['chunk'], R)
        blk = D['LH'][:, a:e]                      # ranking nuclei by this == ranking by beta_r . h_i
        ordr = np.argsort(-blk, axis=0)
        for g in groups:
            ng = int(masks[g].sum())
            top = ordr[:ng]                        # top n_g nuclei for each region in the chunk
            geo[g][a:e] = masks[g][top].mean(0)    # precision-at-n_g, purely geometric

    H = A4.hound_predicted(D, groups, p)
    Xd = np.c_[np.ones(len(sub)), D['h']]
    beta, *_ = np.linalg.lstsq(Xd, D['LH'], rcond=None)
    B = beta[1:]; nb = np.linalg.norm(B, axis=0)
    cent = {g: D['h'][masks[g]].mean(0) for g in groups}
    cos = {g: (cent[g] @ B) / np.maximum(nb * np.linalg.norm(cent[g]), 1e-12) for g in groups}
    geo_cent = {g: cos[g] - np.max([cos[h] for h in groups if h != g], axis=0) for g in groups}
    del D['LH']

    _, _, hscore = A4.hound_terms(D, groups, p) if False else (None, None, None)
    jlb = A4.jeffreys_lb(D, groups, 'A', p['jeffreys_z'])
    eA = {g: A3.enrichment(D['A'], masks[g]) for g in groups}
    univ = {g: BM.universe(D, g, p) for g in groups}

    inv = pd.read_csv(OUT / 'specific_peaks_inventory.csv')
    spec = {g: set(inv[inv.target.eq(g)].region) for g in groups}

    rows = []
    for g in groups:
        u = univ[g]
        lab = np.array([r in spec[g] for r in u])
        if lab.sum() < 5:
            continue
        rows.append(dict(target=g, positives=int(lab.sum()), universe=len(u),
                         geo_topk=auroc(geo[g][u], lab),
                         geo_centroid=auroc(geo_cent[g][u], lab),
                         hound_precision=auroc(H['precision'][g][u], lab),
                         beta_align=auroc(H['beta_align'][g][u], lab),
                         observed_jeffreys=auroc(jlb[g][u], lab),
                         observed_logfc=auroc(eA[g][u], lab)))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / 'hound_geometry_auroc.csv', index=False)

    print('AUROC for separating the 434 known-specific peaks from the rest of each subtype universe.')
    print('0.5 = no information. HOUND-geometry statistics use NO fragment count in the target.\n')
    print(T.round(3).to_string(index=False))
    cols = ['geo_topk', 'geo_centroid', 'hound_precision', 'beta_align',
            'observed_jeffreys', 'observed_logfc']
    print('\nmedian AUROC over the', len(T), 'subtypes with at least 5 positives:')
    for c in cols:
        v = T[c]
        print(f'  {c:20s} {v.median():.3f}   (>0.5 in {int((v > .5).sum())}/{len(v)} subtypes)')
    print('\nwrote', OUT / 'hound_geometry_auroc.csv')


if __name__ == '__main__':
    main()

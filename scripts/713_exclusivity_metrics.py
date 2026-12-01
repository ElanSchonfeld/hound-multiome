"""Metrics for "is this peak open ONLY in that subtype", which is what the user reads off the UMAP."""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import alt3_candidates as A3
import alt3_views as AV
OUT = ROOT / 'runs/ALT_BENCHMARK'

SETS = {'alt3_published': ROOT / 'runs/ALT3_candidates/candidates.csv',
        'alt5_jeffreys': ROOT / 'runs/ALT5_candidates/all_arms.csv',
        'alt4_margin_term': ROOT / 'runs/ALT5_candidates/all_arms.csv',
        'wilcoxon': ROOT / 'runs/ALT5_candidates/all_arms.csv',
        'logfc': ROOT / 'runs/ALT5_candidates/all_arms.csv'}


def main():
    p = json.loads((ROOT / 'configs/alt5_candidates.json').read_text())
    D = A3.load(p); sub = D['sub']
    groups = [g for g in np.unique(sub) if (sub == g).sum() >= p['min_subtype_nuclei']]
    masks = {g: sub == g for g in groups}
    det = D['B'] > 0
    rate = {g: det[masks[g]].mean(0) for g in groups}          # detection rate per subtype, half B
    nn = {g: int(masks[g].sum()) for g in groups}
    umap = pd.read_csv(AV.UMAP, index_col=0)
    xy = umap.reindex(D['cid'])[['UMAP1', 'UMAP2']].to_numpy()
    ok_xy = np.isfinite(xy).all(1)

    def extent(idx):
        q = xy[idx]; q = q[np.isfinite(q).all(1)]
        if len(q) < 3: return np.nan
        c = q.mean(0); return float(np.sqrt(((q - c) ** 2).sum(1)).mean())
    base = {g: extent(np.flatnonzero(masks[g] & ok_xy)) for g in groups}

    rows = []
    for arm, path in SETS.items():
        t = pd.read_csv(path)
        if 'arm' in t.columns:
            t = t[t.arm.eq(arm)]
        if 'list' in t.columns:
            t = t[t['list'].eq('subtype')]
        for _, r in t.iterrows():
            g = r.target; reg = int(r.region)
            if g not in rate: continue
            tr = rate[g][reg]
            riv = {h: rate[h][reg] for h in groups if h != g}
            mx = max(riv.values())
            pos = np.flatnonzero(det[:, reg] & ok_xy)
            rows.append(dict(arm=arm, target=g, region=reg, det_target=tr, det_max_rival=mx,
                             exclusivity=1 - mx / max(tr, 1e-9),
                             n_rivals_half=int(sum(v >= .5 * tr for v in riv.values())),
                             n_rivals_quarter=int(sum(v >= .25 * tr for v in riv.values())),
                             spread=float(sum(v * nn[h] for h, v in riv.items()) /
                                          max(tr * nn[g] + sum(v * nn[h] for h, v in riv.items()), 1e-9)),
                             umap_extent=extent(pos) / base[g] if base[g] else np.nan))
    T = pd.DataFrame(rows); T.to_csv(OUT / 'exclusivity_metrics.csv', index=False)
    A = T.groupby('arm').agg(exclusivity=('exclusivity', 'median'),
                             n_rivals_half=('n_rivals_half', 'median'),
                             n_rivals_quarter=('n_rivals_quarter', 'median'),
                             spread=('spread', 'median'),
                             umap_extent=('umap_extent', 'median'),
                             frac_exclusive=('n_rivals_half', lambda v: float((v == 0).mean())),
                             det_target=('det_target', 'median'))
    pd.set_option('display.width', 250)
    print('\n"ONLY in that subtype", half B. exclusivity 1.0 = silent in every rival;')
    print('n_rivals_half = rivals detected at >=50% of the target rate (0 = exclusive);')
    print('spread = share of detection mass outside the target; umap_extent <1 = tighter than the subtype.\n')
    print(A.sort_values('exclusivity', ascending=False).round(3).to_string())
    print('\nwrote', OUT / 'exclusivity_metrics.csv')


if __name__ == '__main__':
    main()

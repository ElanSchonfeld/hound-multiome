"""ALT3 with full-depth selection, validated on held-out animals (4 folds of 4 animals)."""
from pathlib import Path
import json, runpy, sys
import numpy as np
import pandas as pd
from scipy import sparse, stats

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
import alt3_candidates as A3
import alt3_views as AV
from hound import save_json

DATA = Path('/HOUND_DATA/cross_species')
TP = DATA / 'hound_train_peaks/v1'
OUT = ROOT / 'runs/ALT3_LEAVE_ANIMALS_OUT'
REG = json.loads((ROOT / 'configs/alt3_leave_animals_out.json').read_text())
E736 = runpy.run_path(str(ROOT / 'scripts/736_alt3_all_peaks.py'))
CUT, CHUNK = 1.5, 2048
SMOKE = '--smoke' in sys.argv
if SMOKE: OUT = OUT / 'smoke'
SUMMITS = '--summits' in sys.argv     # step 2: add per-fold subtype-summit windows (configs/alt3_subtype_summits.json)
SUMMIT_DIR = DATA / 'subtype_summits/v1'; SUMMIT_HOUND = DATA / 'hound_subtype_summits/v1'
if SUMMITS: OUT = OUT / 'with_summits'; REG = {**REG, 'contrasts': {**REG['contrasts'], **json.loads((ROOT / 'configs/alt3_subtype_summits.json').read_text())['contrasts']}}


def ext_w(wt, pts):
    tot = np.maximum(wt.sum(0), 1e-12); c = (wt.T @ pts) / tot[:, None]
    d = np.sqrt((pts[:, :1] - c[:, 0][None]) ** 2 + (pts[:, 1:] - c[:, 1][None]) ** 2)
    return (wt * d).sum(0) / tot


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = json.loads((ROOT / 'configs/alt5_candidates.json').read_text())
    L = A3._import(ROOT / 'scripts/376_v2_local_autocorrelation.py', ['376', p['arm'], str(p['knn_k'])]); V = L.V
    d = V.R.restrict(V.H.load(), 'primary'); idx = d['cells'].index.astype(str)
    prep = np.load(p['hound_prepared'], allow_pickle=True); pid = prep['cell_ids'].astype(str)
    rows = idx.get_indexer(pid); assert (rows >= 0).all()
    Zh = np.asarray(V.R.design('schpf', 'intact', d)['h'], dtype=np.float64)[rows][:, :27]
    sub = d['cells'].primary_subtype.to_numpy()[rows]
    ani = pd.read_csv(p['doublets'], sep='\t', index_col=0).animal.reindex(pid).to_numpy()
    xy = pd.read_csv(AV.UMAP, index_col=0).reindex(pid)[['UMAP1', 'UMAP2']].to_numpy(); assert np.isfinite(xy).all()
    yv = d['y']['validation'].tocsr()[rows]; ytr = d['y']['train'].tocsr()[rows]; n4 = yv.shape[1]
    Y = sparse.hstack([yv, ytr]).tocsc().astype(np.float64); R0 = Y.shape[1]
    elig = None
    if SUMMITS:   # appended AFTER the universe, so the CSC data order (and every thinning draw) of the universe is unchanged
        U = pd.read_csv(SUMMIT_DIR / 'windows.csv.gz'); g_ = U[U.gated_any].reset_index(drop=True)
        assert (pd.read_csv(SUMMIT_HOUND / 'peaks.csv.gz').window.to_numpy() == g_.window.to_numpy()).all()
        assert all((SUMMIT_HOUND / f'complete_worker{k}.json').exists() for k in range(2))
        Xs = sparse.load_npz(SUMMIT_DIR / 'counts.npz').tocsc()[:, g_.window.to_numpy()].astype(np.float64)
        assert Xs.shape[0] == len(pid)
        Y = sparse.hstack([Y, Xs]).tocsc()
        ok = np.load(SUMMIT_HOUND / 'valid.npy')
        elig = [g_[f'in_fold{f}'].to_numpy() & ok for f in range(4)]
        print('subtype-summit windows appended:', Xs.shape[1], {f: int(e_.sum()) for f, e_ in enumerate(elig)}, flush=True)
    R = Y.shape[1]
    Hh = Y.copy(); Hh.data = np.random.default_rng(42).binomial(Hh.data.astype(np.int64), .5).astype(np.float64)
    del d, yv, ytr
    groups = [g for g in np.unique(sub) if (sub == g).sum() >= 25 and g != 'Gad2:Ebf2']
    G = len(groups); gm = [sub == g for g in groups]
    print('nuclei', len(pid), '| peaks', R, '| subtypes', G, flush=True)

    # folds: 2 DA2 + 2 DA3 animals each
    rng = np.random.default_rng(42); folds = {}
    for pool in ['da2', 'v']:
        an = sorted(a for a in pd.unique(ani[pd.notna(ani)]) if a.startswith(pool + ('_' if pool == 'da2' else '')))
        an = list(rng.permutation(an))
        for i, a in enumerate(an): folds[a] = i % 4
    assert len(folds) == 16 and all(sum(v == f for v in folds.values()) == 4 for f in range(4))
    fold_of = np.array([folds.get(a, -1) if pd.notna(a) else -1 for a in ani])
    train = [fold_of != f for f in range(4)]; test = [fold_of == f for f in range(4)]
    save_json({a: int(f) for a, f in folds.items()}, OUT / 'folds.json')

    # fixed pieces per fold
    Wk = [L.knn_weights(Zh[t], p['knn_k']) for t in train]; Kc = [L.moran_constants(w) for w in Wk]
    dep = {'full': np.asarray(Y[:, :n4].sum(1)).ravel(), 'half': np.asarray(Hh[:, :n4].sum(1)).ravel()}
    coef4 = E736['fold4_pooled'](); coefT = np.load(TP / 'pooled.npy', mmap_mode='r')
    coefS = np.load(SUMMIT_HOUND / 'pooled.npy', mmap_mode='r') if SUMMITS else None
    h = prep['h'].astype(np.float64); hfit = prep['fit']

    S = {(f, v): dict(z=np.full(R, np.nan, np.float32), alt2=np.full((G, R), np.nan, np.float32),
                      univ=np.zeros((G, R), bool)) for f in range(4) for v in ['full', 'half']}
    HP = {f: np.full((G, R), np.nan, np.float32) for f in range(4)}
    DET = {f: np.full((G, R), np.nan, np.float32) for f in range(4)}      # training full-count detection (rival choice)
    blocks = ([(a, min(a + CHUNK, n4)) for a in range(0, n4, CHUNK)] + [(a, min(a + CHUNK, R0)) for a in range(n4, R0, CHUNK)]
              + [(a, min(a + CHUNK, R)) for a in range(R0, R, CHUNK)])
    if SMOKE: blocks = blocks[:2] + [b for b in blocks if b[0] >= n4][:2]
    for k_, (a, e) in enumerate(blocks):
        w = coef4[:, a:e] if e <= n4 else (np.asarray(coefT[:, a - n4:e - n4]) if e <= R0 else np.asarray(coefS[:, a - R0:e - R0]))
        q = np.zeros((len(h), e - a))
        for v in range(6):
            eta = h @ w[v].astype(np.float64).T
            lse = np.log(np.exp(eta[hfit] - eta[hfit].max(0)).sum(0)) + eta[hfit].max(0)
            q += np.exp(eta - lse) / 6
        X = {'full': Y[:, a:e].toarray(), 'half': Hh[:, a:e].toarray()}
        for f in range(4):
            t = train[f]
            qt = q[t]; qm = qt.mean(0)
            for i, m in enumerate(gm):
                HP[f][i, a:e] = np.log2(np.maximum(q[t & m].mean(0), 1e-30) / np.maximum(qm, 1e-30))
                DET[f][i, a:e] = (X['full'][t & m] > 0).mean(0)
            for v in ['full', 'half']:
                x = X[v][t]; dp = dep[v][t]
                rate = x.sum(0) / dp.sum()
                Rz = L.residuals(x, dp, rate); Rz -= Rz.mean(0, keepdims=True)
                st = S[(f, v)]; st['z'][a:e] = L.moran_z(Rz, Wk[f], *Kc[f])[1]
                det = x > 0; tot = x.sum(0); mt_ = gm
                for i, m in enumerate(mt_):
                    mm = m[t]
                    st['alt2'][i, a:e] = Rz[mm].mean(0)
                    st['univ'][i, a:e] = ((det[mm].mean(0) >= p['min_pct']) | (det[~mm].mean(0) >= p['min_pct'])) & (tot >= p['min_fragments'])
                    if a >= R0: st['univ'][i, a:e] &= elig[f][a - R0:e - R0]
        if k_ % 10 == 0: print(f'  {e}/{R}', flush=True)

    # picks
    rk = lambda v: pd.Series(v).rank().to_numpy()
    picks = []
    for f in range(4):
        for i, g in enumerate(groups):
            arms = [('ALT3 full depth', 'full', True, False), ('ALT3 half depth', 'half', True, False), ('ALT2 full depth', 'full', False, False)]
            if SUMMITS: arms += [('ALT3 full depth + summits', 'full', True, True), ('ALT2 full depth + summits', 'full', False, True)]
            for arm, v, use_h, with_s in arms:
                st = S[(f, v)]; u = np.flatnonzero(st['univ'][i] & (st['z'] >= p['gate_z']))
                if not with_s: u = u[u < R0]
                if len(u) < 6: continue
                s_ = rk(st['alt2'][i, u]) + (rk(HP[f][i, u]) if use_h else 0)
                for r in u[np.argsort(-s_, kind='stable')[:6]]:
                    picks.append(dict(fold=f, arm=arm, target=g, gi=i, region=int(r), train_peak=bool(r >= n4), summit=bool(r >= R0)))
    T = pd.DataFrame(picks)

    # scoring on held-out animals, full counts
    held_val = np.zeros(len(pid), bool); held_val[prep['val']] = True
    dep4 = dep['full']
    def composite(t, m_score):
        f, i, r = int(t.fold), int(t.gi), int(t.region)
        hm = test[f] & m_score
        col = Y[:, r].toarray().ravel(); det = col > 0
        rates = np.array([det[hm & m].mean() if (hm & m).sum() >= 3 else np.nan for m in gm])
        if not np.isfinite(rates[i]): return pd.Series(dict(testable=False))
        tr = rates[i]; mx = np.nanmax(np.delete(rates, i))
        pos = np.flatnonzero(hm & det)
        base = ext_w((hm & gm[i])[:, None].astype(float), xy)[0]
        ex = ext_w(np.ones((len(pos), 1)), xy[pos])[0] / base if len(pos) >= 3 else np.nan
        exc, con, pen = tr > mx, bool(np.isfinite(ex) and ex < CUT), tr >= .05
        return pd.Series(dict(testable=True, exclusive=exc, constrained=con, penetrant=pen, good=exc and con and pen,
                              penetrance=tr, extent=ex))
    FL = ['testable', 'exclusive', 'constrained', 'penetrant', 'good']
    T = pd.concat([T, T.apply(lambda t: composite(t, np.ones(len(pid), bool)), axis=1)], axis=1); T[FL] = T[FL].astype(float)
    Tv = T[['fold', 'arm', 'target', 'gi', 'region']].copy()
    Tv = pd.concat([Tv, Tv.apply(lambda t: composite(t, held_val), axis=1)], axis=1); Tv[FL] = Tv[FL].astype(float)
    T.to_csv(OUT / 'picks.csv', index=False); Tv.to_csv(OUT / 'picks_heldval_only.csv', index=False)

    def unit_table(TT):
        t = TT[TT.testable == True]
        return t.groupby(['fold', 'target', 'arm']).good.mean().unstack('arm')
    def paired(U, a_, b_):
        w = U[[a_, b_]].dropna(); dl = (w[a_] - w[b_]).to_numpy()
        bs = dl[np.random.default_rng(42).integers(0, len(dl), (4000, len(dl)))].mean(1)
        pv = stats.wilcoxon(dl).pvalue if np.any(dl != 0) else 1.0
        return dict(mean_diff=dl.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), units=len(dl),
                    better=int((dl > 0).sum()), worse=int((dl < 0).sum()), wilcoxon_p=pv)
    U = unit_table(T); Uv = unit_table(Tv)
    summ = T[T.testable == True].groupby('arm').agg(pass_rate=('good', 'mean'), good=('good', 'sum'), exclusive=('exclusive', 'sum'),
                                                    constrained=('constrained', 'sum'), penetrant=('penetrant', 'sum'),
                                                    median_penetrance=('penetrance', 'median'), testable=('good', 'size'),
                                                    on_train_peaks=('train_peak', 'sum'), on_summits=('summit', 'sum'))
    C = []
    for name, c in REG['contrasts'].items():
        a_, b_ = c.split(' - ')
        C.append(dict(contrast=name, scoring='held-out animals, all nuclei', **paired(U, a_, b_)))
        C.append(dict(contrast=name, scoring='held-out animals, HOUND-held nuclei only', **paired(Uv, a_, b_)))
    C = pd.DataFrame(C)

    # secondary: per held-out animal pooled exclusivity
    rows_ = []
    for t in T[T.testable == True].itertuples():
        f, i, r = t.fold, t.gi, t.region
        hrv = int(np.nanargmax(np.where(np.arange(G) == i, -np.inf, DET[f][:, r])))
        col = Y[:, r].toarray().ravel()
        for a in [x for x, ff in folds.items() if ff == f]:
            ma = ani == a; mt, mh = ma & gm[i], ma & gm[hrv]
            if mt.sum() < 3 or mh.sum() < 3: continue
            rate = col[ma].sum() / dep4[ma].sum()
            rows_.append(dict(arm=t.arm, animal=a, O_t=col[mt].sum(), E_t=dep4[mt].sum() * rate, O_h=col[mh].sum(), E_h=dep4[mh].sum() * rate))
    PA = pd.DataFrame(rows_).groupby(['arm', 'animal']).sum()
    PA['pooled_exclusivity'] = np.log2((PA.O_t + .5) / (PA.E_t + .5)) - np.log2((PA.O_h + .5) / (PA.E_h + .5))
    PA = PA.reset_index(); PA.to_csv(OUT / 'per_animal.csv', index=False)
    W_ = PA.pivot(index='animal', columns='arm', values='pooled_exclusivity')
    C2 = []
    for name, c in REG['contrasts'].items():
        a_, b_ = c.split(' - '); C2.append(dict(contrast=name, **paired(W_, a_, b_)))
    C2 = pd.DataFrame(C2)
    C.to_csv(OUT / 'contrasts_composite.csv', index=False); C2.to_csv(OUT / 'contrasts_animals.csv', index=False)

    if SUMMITS and (OUT.parent / 'picks.csv').exists():   # registered check: arms without summits reproduce the base run
        base = pd.read_csv(OUT.parent / 'picks.csv'); k_ = ['fold', 'arm', 'target', 'region']
        mine = T[~T.arm.str.contains('summits')][k_].sort_values(k_).reset_index(drop=True)
        assert mine.equals(base[k_].sort_values(k_).reset_index(drop=True)), 'arms without summits do not reproduce script 741'
        print('check: arms without summits reproduce the base run exactly', flush=True)
    pd.set_option('display.width', 250)
    print('\nPRIMARY: composite on held-out animals (4 folds, full counts)\n'); print(summ.round(3).to_string())
    print('\nPAIRED over (fold, subtype) units\n'); print(C.round(4).to_string(index=False))
    print('\nSECONDARY: per held-out animal pooled exclusivity, paired over animals\n'); print(C2.round(4).to_string(index=False))
    print('\nper-arm median pooled exclusivity over animals:', W_.median().round(3).to_dict())
    save_json(json.loads(json.dumps(dict(summary=summ.reset_index().to_dict('records'), composite=C.to_dict('records'),
                                         animals=C2.to_dict('records'), registration='configs/alt3_leave_animals_out.json'),
                                    default=float)), OUT / 'summary.json')


if __name__ == '__main__':
    assert Path('/HOUND_DATA').is_dir()
    main()

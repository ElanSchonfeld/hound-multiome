"""ALT3 over all 164,082 non-sealed peaks, scored on HOUND's 554 held nuclei."""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
import torch
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
import alt3_candidates as A3
import alt3_views as AV
from hound import save_json
from hound_local_attention_audit import FactorSpatialPooling

DATA = Path('/HOUND_DATA/cross_species')
TP = DATA / 'hound_train_peaks/v1'; SP = DATA / 'hound_factor_calibration/v1/spatial'
OUT = ROOT / 'runs/ALT3_ALL_PEAKS'
REG = json.loads((ROOT / 'configs/alt3_all_peaks.json').read_text())
CUT = 1.5


def fold4_pooled():
    """612's pool_only step on the saved fold-4 6-view outputs."""
    cfg = json.loads((SP / 'identity.json').read_text())['config']
    fi = np.load(Path(cfg['spatial_cache']) / 'feature_indices.npz')
    pool = FactorSpatialPooling(fi['widths'], False)
    pool.load_state_dict(torch.load(cfg['pooling_checkpoint'], map_location='cpu', weights_only=False)['model'])
    pool.requires_grad_(False)
    fw = np.load(SP / 'coefficients.npy', mmap_mode='r'); fb = np.load(SP / 'bin_coefficients.npy', mmap_mode='r')
    out = np.empty(fw.shape, np.float32)
    for v in range(6):
        for a in range(0, fw.shape[1], 2048):
            with torch.no_grad():
                out[v, a:a + 2048] = pool(torch.tensor(np.asarray(fw[v, a:a + 2048])),
                                          torch.tensor(np.asarray(fb[v, a:a + 2048]))).numpy()
    return out


def main(rehearse=False):
    p = json.loads((ROOT / 'configs/alt5_candidates.json').read_text())
    global OUT
    if rehearse: OUT = OUT / 'rehearsal'
    OUT.mkdir(parents=True, exist_ok=True)
    D = A3.load(p); sub = D['sub']; n4 = D['A'].shape[1]
    groups = [g for g in np.unique(sub) if (sub == g).sum() >= REG['min_subtype_nuclei']]
    G = len(groups); masks = [sub == g for g in groups]

    # ---- counts for training peaks and held nuclei
    full = D['L376'].V.H.load(); cells = full['cells']; idx = cells.index.astype(str)
    prep = np.load(p['hound_prepared'], allow_pickle=True); pid = prep['cell_ids'].astype(str)
    fit_rows = idx.get_indexer(D['cid']); assert (fit_rows >= 0).all()
    held_ids = pid[prep['val']]; held_rows = idx.get_indexer(held_ids); assert (held_rows >= 0).all()
    assert not np.isin(held_ids, D['cid']).any()
    ytr = full['y']['train'].tocsr(); nt = ytr.shape[1]; R = n4 if rehearse else n4 + nt
    tr_fit = ytr[fit_rows].tocsr()
    half = tr_fit.copy(); half.data = np.random.default_rng(4242).binomial(half.data, .5).astype(half.data.dtype)
    trA = half.tocsc(); trB = (tr_fit - half).tocsc()
    held = sparse.hstack([full['y']['validation'].tocsr()[held_rows], ytr[held_rows]]).tocsc()
    hsub = cells.primary_subtype.to_numpy()[held_rows]; hmasks = [hsub == g for g in groups]
    del full, ytr, tr_fit, half
    print('held nuclei per subtype:', {g: int(m.sum()) for g, m in zip(groups, hmasks)}, flush=True)

    # ---- HOUND coefficients and cell codes (D order; normalisation over HOUND's fit cells)
    coef4 = fold4_pooled()
    if not rehearse:
      coefT = np.load(TP / 'pooled.npy', mmap_mode='r')
      assert all((TP / f'complete_worker{k}.json').exists() for k in range(json.loads((TP / 'complete_worker0.json').read_text())['workers']))
    h = prep['h'].astype(np.float64); hfit = h[prep['fit']]
    assert set(pid[prep['fit']]) == set(D['cid'])
    order = pd.Index(pid[prep['fit']]).get_indexer(D['cid'])
    s = D['lib'] / D['lib'].mean()

    # ---- fixed pieces of ALT3's statistics
    L = D['L376']; W = L.knn_weights(D['Zh'], p['knn_k']); consts = L.moran_constants(W)
    dep = D['A'].astype(np.float64).sum(1)
    xy = pd.read_csv(AV.UMAP, index_col=0).reindex(D['cid'])[['UMAP1', 'UMAP2']].to_numpy()
    hxy = pd.read_csv(AV.UMAP, index_col=0).reindex(held_ids)[['UMAP1', 'UMAP2']].to_numpy()
    assert np.isfinite(xy).all() and np.isfinite(hxy).all()

    def ext_w(wt, pts):
        """weight-weighted mean distance from the weighted centroid, per column of wt."""
        tot = np.maximum(wt.sum(0), 1e-12); c = (wt.T @ pts) / tot[:, None]
        d = np.sqrt((pts[:, :1] - c[:, 0][None]) ** 2 + (pts[:, 1:] - c[:, 1][None]) ** 2)
        return (wt * d).sum(0) / tot

    base = np.array([ext_w(m[:, None].astype(float), xy)[0] for m in masks])
    hbase = np.array([ext_w(m[:, None].astype(float), hxy)[0] for m in hmasks])

    S = {k: np.full((G, R), np.nan, np.float32) for k in ['alt2', 'hp', 'share', 'hrate', 'brate']}
    S['univ'] = np.zeros((G, R), bool)
    for k in ['z', 'pext', 'oext']: S[k] = np.full(R, np.nan, np.float32)
    chunk = 2048
    blocks = [(a, min(a + chunk, n4)) for a in range(0, n4, chunk)] + [(a, min(a + chunk, R)) for a in range(n4, R, chunk)]
    for k_, (a, e) in enumerate(blocks):
        cols = np.arange(a, e)
        if e <= n4:
            A = D['A'][:, a:e].astype(np.float64); B = D['B'][:, a:e] > 0
            w = coef4[:, a:e]
        else:
            lo, hi = max(a, n4) - n4, e - n4; assert a >= n4, 'chunk must not straddle fold 4 and train'
            A = trA[:, lo:hi].toarray().astype(np.float64); B = trB[:, lo:hi].toarray() > 0
            w = np.asarray(coefT[:, lo:hi])
        rate = A.sum(0) / dep.sum()
        Rz = L.residuals(A, dep, rate); Rz -= Rz.mean(0, keepdims=True)
        S['z'][a:e] = L.moran_z(Rz, W, *consts)[1]
        det = A > 0; tot = A.sum(0)
        for i, m in enumerate(masks):
            S['alt2'][i, a:e] = Rz[m].mean(0)
            pt, pr_ = det[m].mean(0), det[~m].mean(0)
            S['univ'][i, a:e] = ((pt >= p['min_pct']) | (pr_ >= p['min_pct'])) & (tot >= p['min_fragments'])
            S['brate'][i, a:e] = B[m].mean(0)
        q = np.zeros((len(hfit), e - a))
        for v in range(6):
            eta = hfit @ w[v].astype(np.float64).T; eta -= eta.max(0, keepdims=True)
            ex = np.exp(eta); q += ex / ex.sum(0, keepdims=True) / 6
        q = q[order]
        lam = q * s[:, None]; lam = lam / np.maximum(lam.sum(0, keepdims=True), 1e-30) * (2 * tot)[None]
        pdet = -np.expm1(-lam)
        PR = np.stack([pdet[m].mean(0) for m in masks])
        S['share'][:, a:e] = PR / np.maximum(PR.sum(0), 1e-12)
        qm = q.mean(0)
        for i, m in enumerate(masks):
            S['hp'][i, a:e] = np.log2(np.maximum(q[m].mean(0), 1e-30) / np.maximum(qm, 1e-30))
        S['pext'][a:e] = ext_w(pdet, xy)
        oe = ext_w(det.astype(float), xy); oe[det.sum(0) < 3] = np.nan; S['oext'][a:e] = oe
        Hd = held[:, a:e].toarray() > 0
        for i, m in enumerate(hmasks): S['hrate'][i, a:e] = Hd[m].mean(0) if m.any() else np.nan
        if k_ % 10 == 0: print(f'  {e}/{R}', flush=True)

    # ---- the fold-4 block must reproduce ALT3
    z_ref, resid_ref = A3.moran_gate(D, p['knn_k'])
    np.testing.assert_allclose(S['z'][:n4], z_ref, rtol=1e-4, atol=1e-4)
    for i, m in enumerate(masks):
        np.testing.assert_allclose(S['alt2'][i, :n4], resid_ref[m].mean(0), rtol=1e-4, atol=1e-5)
    MU = np.exp(D['LH']); hp_ref = np.stack([np.log2(MU[m].mean(0) / MU.mean(0)) for m in masks]); del MU
    r_hp = float(np.corrcoef(hp_ref.ravel(), S['hp'][:, :n4].ravel())[0, 1])
    print('fold-4 checks: Moran z and ALT2 reproduce ALT3; HOUND ratio r vs published rates =', round(r_hp, 6), flush=True)
    assert r_hp > .999

    np.savez_compressed(OUT / 'region_stats.npz', groups=np.array(groups), n_fold4=n4, base=base, hbase=hbase, **S)

    # ---- arms
    rk = lambda v: pd.Series(v).rank().to_numpy()
    gate = S['z'] >= p['gate_z']
    picks = []
    for i, g in enumerate(groups):
        allu = np.flatnonzero(S['univ'][i] & gate)
        f4 = allu[allu < n4]
        alt3 = lambda u: u[np.argsort(-(rk(S['alt2'][i, u]) + rk(S['hp'][i, u])), kind='stable')[:6]]
        arms = {'ALT3 fold4 only': alt3(f4), 'ALT3 all peaks': alt3(allu),
                'ALT2 all peaks': allu[np.argsort(-S['alt2'][i, allu], kind='stable')[:6]]}
        u = allu[S['pext'][allu] / base[i] < CUT]; arms['ALT3 + HOUND spread'] = alt3(u) if len(u) >= 6 else alt3(allu)
        u = allu[S['oext'][allu] / base[i] < CUT]; arms['ALT3 + observed spread'] = alt3(u) if len(u) >= 6 else alt3(allu)
        if g == groups[0]: print('gated pool sizes for', g, {k: len(v) for k, v in [('fold4', f4), ('all', allu)]}, flush=True)
        for arm, rr in arms.items():
            for r in rr: picks.append(dict(arm=arm, target=g, gi=i, region=int(r), train_peak=bool(r >= n4), pool=len(allu)))
    T = pd.DataFrame(picks)

    # published ALT3 candidates on fold 4: the 'ALT3 fold4 only' arm should match them
    pub = pd.read_csv(ROOT / 'runs/ALT3_candidates/candidates.csv') if (ROOT / 'runs/ALT3_candidates/candidates.csv').exists() else None

    # ---- scoring: held nuclei (primary), fit half B (secondary)
    def score(t):
        i, r = int(t.gi), int(t.region)
        tr = S['hrate'][i, r]; mx = np.nanmax(np.delete(S['hrate'][:, r], i))
        pos = np.flatnonzero(held[:, r].toarray().ravel() > 0)
        ex = ext_w(np.ones((len(pos), 1)), hxy[pos])[0] / hbase[i] if len(pos) >= 3 else np.nan
        excl = 1 - mx / max(tr, 1e-9)
        btr = S['brate'][i, r]; bmx = np.nanmax(np.delete(S['brate'][:, r], i))
        return pd.Series(dict(exclusive=excl > 0, constrained=bool(np.isfinite(ex) and ex < CUT), penetrant=tr >= .05,
                              exclusivity=excl, extent=ex, penetrance=tr,
                              b_exclusive=1 - bmx / max(btr, 1e-9) > 0, b_penetrant=btr >= .05))
    T = pd.concat([T, T.apply(score, axis=1)], axis=1)
    T['good'] = T.exclusive & T.constrained & T.penetrant
    T.to_csv(OUT / 'picks.csv', index=False)

    rng = np.random.default_rng(42); NB = 4000
    per = T.pivot_table(index='target', columns='arm', values='good', aggfunc='mean')
    draws = rng.integers(0, len(per), (NB, len(per)))
    rows = []
    for arm in per.columns:
        v = per[arm].to_numpy(); bs = v[draws].mean(1)
        t = T[T.arm == arm]
        rows.append(dict(arm=arm, COMPOSITE=v.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                         good=int(t.good.sum()), exclusive=int(t.exclusive.sum()), constrained=int(t.constrained.sum()),
                         penetrant=int(t.penetrant.sum()), on_train_peaks=int(t.train_peak.sum()), picks=len(t)))
    Ssum = pd.DataFrame(rows).set_index('arm').sort_values('COMPOSITE', ascending=False)
    pairs = [('ALT3 all peaks', 'ALT3 fold4 only'), ('ALT3 all peaks', 'ALT2 all peaks'),
             ('ALT3 + HOUND spread', 'ALT3 all peaks'), ('ALT3 + HOUND spread', 'ALT3 + observed spread'),
             ('ALT3 + observed spread', 'ALT3 all peaks')]
    prs = []
    for a_, b_ in pairs:
        d = (per[a_] - per[b_]).to_numpy(); bs = d[draws].mean(1)
        prs.append(dict(contrast=f'{a_} - {b_}', diff=d.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                        subtypes_better=int((d > 0).sum()), worse=int((d < 0).sum())))
    P = pd.DataFrame(prs)
    # memorization check on fit half B: training-peak picks vs fold-4 picks
    T['b_good'] = T.b_exclusive & T.b_penetrant; T['h_good'] = T.exclusive & T.penetrant
    mem = T.groupby('train_peak')[['b_good', 'h_good']].mean()

    pd.set_option('display.width', 250)
    print('\nPRIMARY: composite on 554 held nuclei; CI over subtypes\n'); print(Ssum.round(3).to_string())
    print('\nPAIRED\n'); print(P.round(3).to_string(index=False))
    print('\nMEMORIZATION CHECK (exclusive and penetrant; fit half B vs held), by peak origin\n'); print(mem.round(3).to_string())
    if pub is not None:
        a3 = T[T.arm == 'ALT3 fold4 only']; key = set(zip(a3.target, a3.region))
        ps = pub[pub.list == 'subtype']; pk = set(zip(ps.target, ps.region))
        print('\nALT3 fold4-only picks shared with published ALT3 candidates:', len(key & pk), 'of', len(key))
    save_json(dict(summary=Ssum.reset_index().to_dict('records'), paired=P.to_dict('records'),
                   memorization=mem.reset_index().to_dict('records'), hp_r=r_hp, registration='configs/alt3_all_peaks.json'),
              OUT / 'summary.json')


if __name__ == '__main__':
    assert Path('/HOUND_DATA').is_dir()
    main('--rehearse' in sys.argv)

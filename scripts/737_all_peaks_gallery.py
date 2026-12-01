"""ALT3-layout gallery for the all-peaks arms (script 736), including picks on training peaks."""
from pathlib import Path
import contextlib, hashlib, json, shutil, sys
import numpy as np
import pandas as pd
from scipy import sparse
import matplotlib
matplotlib.use('Agg')

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
import alt3_candidates as A3
import alt3_views as AV

DATA = Path('/HOUND_DATA/cross_species')
TP = DATA / 'hound_train_peaks/v1'
REH = '--rehearsal' in sys.argv
SRC = ROOT / 'runs/ALT3_ALL_PEAKS' / ('rehearsal' if REH else '')
DEST = SRC / 'gallery'


def peaks_table(n4):
    f4 = pd.read_csv(json.loads((ROOT / 'configs/alt5_candidates.json').read_text())['peaks'])
    tr = pd.read_csv(TP / 'peaks.csv.gz'); tr['region'] = n4 + np.arange(len(tr))
    tr['peak'] = tr.chrom + ':' + tr.start.astype(str) + '-' + tr.end.astype(str)
    return pd.concat([f4[['region', 'peak', 'chrom', 'start', 'end']], tr[['region', 'peak', 'chrom', 'start', 'end']]], ignore_index=True)


def hound_rates_train(prep, cols_t, Afit_tot):
    """pool_only rates for training peaks, 3,114 HOUND nuclei: mean over views of the fit-normalised softmax,
    scaled to the observed half-A total x2 (the same scale 736 used)."""
    coef = np.load(TP / 'pooled.npy', mmap_mode='r')
    h = prep['h'].astype(np.float64); fit = prep['fit']; out = np.zeros((len(h), len(cols_t)))
    for v in range(6):
        eta = h @ np.asarray(coef[v, cols_t], dtype=np.float64).T
        lse = np.log(np.exp(eta[fit] - eta[fit].max(0)).sum(0)) + eta[fit].max(0)
        out += np.exp(eta - lse) / 6
    return (out * (2 * Afit_tot)[None]).astype(np.float32)


def export(p, od, regions, n4, stats, groups):
    vd = od / 'views'
    if (vd / 'complete.json').exists():
        return
    vd.mkdir(parents=True, exist_ok=True)
    L376 = A3._import(ROOT / 'scripts/376_v2_local_autocorrelation.py', ['376', p['arm'], str(p['knn_k'])]); V = L376.V
    full = V.H.load(); d = V.R.restrict(full, 'primary')
    fit, val = np.asarray(d['ids']['fit']), np.asarray(d['ids']['validation'])
    yv = d['y']['validation'].tocsr(); ytr = d['y']['train'].tocsr()
    r4 = regions[regions < n4]; rt = regions[regions >= n4] - n4
    ids = np.concatenate([fit, val]); cells = d['cells'].iloc[ids]
    prep = np.load(p['hound_prepared'], allow_pickle=True)
    j = pd.Index(prep['cell_ids'].astype(str)).get_indexer(cells.index.astype(str)); keep = j >= 0
    split = np.r_[['fit'] * len(fit), ['validation'] * len(val)][keep]
    meta = cells[keep]; cid = meta.index.astype(str); hj = j[keep]
    Ysel = sparse.hstack([yv[:, r4], ytr[:, rt]]).tocsr()          # columns in `regions` order (fold 4 first, sorted)
    obs = Ysel[ids][keep].toarray().astype(np.float32)
    # half B on fit nuclei: fold 4 exactly as AV.export / A3.load (seed 42 on yv[fit]); training peaks exactly as 736
    half4 = yv[fit].copy(); half4.data = np.random.default_rng(p['seed']).binomial(half4.data, .5)
    B4 = (yv[fit] - half4)[:, r4]
    fit_D = cells.index.astype(str)[:len(fit)][keep[:len(fit)]]               # A3.load's 2,560 nuclei, its order
    rows_D = d['cells'].index.astype(str).get_indexer(fit_D)
    trf = ytr[rows_D].tocsr(); halft = trf.copy(); halft.data = np.random.default_rng(4242).binomial(halft.data, .5).astype(halft.data.dtype)
    Bt = (trf - halft)[:, rt]; At_tot = np.asarray(halft[:, rt].sum(0)).ravel().astype(np.float64)
    B = np.full_like(obs, np.nan); fk = keep[:len(fit)]
    B[split == 'fit'] = np.c_[B4[fk].toarray(), Bt.toarray()]
    H = np.load(p['hound_rates'], mmap_mode='r')
    mu4 = np.asarray(H[hj][:, r4], dtype=np.float32)
    mut = hound_rates_train(prep, rt, At_tot)[hj] if len(rt) else np.zeros((len(hj), 0), np.float32)
    mu = np.c_[mu4, mut]; h = np.asarray(prep['h'][hj], dtype=np.float64)
    umap = pd.read_csv(AV.UMAP, index_col=0); atac = pd.read_csv(AV.ATAC, index_col=0).drop(columns=AV.ATAC_DROP)
    xy = umap.loc[cid][['UMAP1', 'UMAP2']].to_numpy(); Aco = atac.loc[cid].to_numpy()
    is_val = split == 'validation'
    sm_all = AV.smooth(Aco, obs); sm_val = np.full_like(obs, np.nan); sm_val[is_val] = AV.smooth(Aco[is_val], obs[is_val])
    dbl = pd.read_csv(p['doublets'], sep='\t', index_col=0)
    nuc = pd.DataFrame(dict(nucleus=cid, split=split, subtype=meta.primary_subtype.to_numpy(), family=meta.primary_family.to_numpy(),
                            UMAP1=xy[:, 0], UMAP2=xy[:, 1], animal=dbl.animal.reindex(cid).to_numpy(), pool=[c.split(':')[0] for c in cid],
                            lib=meta.atac_fragments.to_numpy(float)))
    # pseudobulk CPM: denominators are each subtype's fold-4 totals, observed and HOUND, as AV.export
    subs = [s for s in AV.PALETTE if s in set(nuc.subtype)]; pb = []; rr = {}
    Yall = yv[ids][keep]
    for setname, m in [('fit + validation', np.ones(len(nuc), bool)), ('validation', is_val)]:
        G = np.stack([(nuc.subtype.to_numpy() == s) & m for s in subs]).astype(np.float64)
        tot_o = np.asarray((sparse.csr_matrix(G) @ Yall).sum(1)).ravel()
        Po = G @ obs.astype(np.float64)
        tot_p = np.zeros(len(subs))
        for a in range(0, len(hj), 500):
            tot_p += G[:, a:a + 500] @ np.asarray(H[hj[a:a + 500]], dtype=np.float64).sum(1)
        Pp = G @ mu.astype(np.float64)
        Lo = np.log2(Po / np.maximum(tot_o, 1)[:, None] * 1e6 + 1); Lp = np.log2(Pp / tot_p[:, None] * 1e6 + 1)
        for si, s in enumerate(subs):
            for c, r in enumerate(regions):
                pb.append(dict(nuclei=setname, subtype=s, n_nuclei=int(G[si].sum()), region=int(r), observed_log2cpm=Lo[si, c],
                               predicted_log2cpm=Lp[si, c], observed_fragments=float(Po[si, c]), subtype_total_fragments=float(tot_o[si])))
        rr[setname] = [np.corrcoef(Lo[:, c], Lp[:, c])[0, 1] if Lo[:, c].std() > 0 else np.nan for c in range(len(regions))]
    LH = np.log(np.maximum(mu.astype(np.float64), 1e-30))
    nuc['batch'] = np.where(nuc.animal.notna(), nuc.animal.astype(str), nuc.pool + '_unassigned')
    Pdr = A3.drop_depth(LH, h[:, 27], nuc.subtype.to_numpy() + np.where(is_val, '|val', ''), nuc.batch.to_numpy())
    beta, *_ = np.linalg.lstsq(np.c_[np.ones(len(h)), h], LH, rcond=None)
    nuc['within_UMAP1'] = nuc['within_UMAP2'] = np.nan
    nuc.to_csv(vd / 'nuclei.csv', index=False); pd.DataFrame(pb).to_csv(vd / 'pseudobulk.csv', index=False)
    pd.DataFrame(dict(region=regions, r_all=rr['fit + validation'], r_validation=rr['validation'])).to_csv(vd / 'region_r.csv', index=False)
    np.savez_compressed(vd / 'values.npz', regions=regions, observed=obs, predicted=mu, smoothed_all=sm_all, smoothed_validation=sm_val,
                        half_B=B, hound_depth_removed=Pdr.astype(np.float32), smoothed_within=np.full_like(obs, np.nan), h=h, beta=beta)
    # held-nuclei label numbers: log2 enrichment against each held nucleus's fold-4 depth, target and strongest rival
    hold = is_val; hsub = nuc.subtype.to_numpy()[hold]; X = obs[hold].astype(np.float64)
    dep = np.asarray(Yall[np.flatnonzero(hold)].sum(1)).ravel().astype(np.float64)
    rate = X.sum(0) / dep.sum()
    enr = {g: np.log2((X[hsub == g].sum(0) + .5) / (dep[hsub == g].sum() * rate + .5)) for g in groups}
    det = X > 0
    lab = {}
    for g in groups:
        m = hsub == g
        lab[g] = dict(enr=enr[g], pt=det[m].mean(0) if m.any() else np.full(len(regions), np.nan), pr=det[~m].mean(0),
                      comp=[max(((enr[o][c], o) for o in groups if o != g)) for c in range(len(regions))])
    (vd / 'complete.json').write_text(json.dumps({'nuclei': len(nuc), 'regions': len(regions)}))
    return lab


@contextlib.contextmanager
def footer(text):
    orig = AV.F341._footer
    AV.F341._footer = lambda fig, _ig, **kw: orig(fig, text, **kw)
    try:
        yield
    finally:
        AV.F341._footer = orig


FOOT = {
 'ALT3 all peaks': "ALT3's published rule, unchanged, searching all 164,082 non-sealed peaks (training folds + fold 4) instead of fold 4 alone.",
 'ALT3 fold4 only': "ALT3's published rule on the old 24,146 fold-4 peaks: the baseline. 99 of 102 picks match the published ALT3 list.",
 'ALT2 all peaks': "Same gate and peaks as 'ALT3 all peaks', ranked by ALT2's observed residual alone: no HOUND.",
 'ALT3 + HOUND spread': "ALT3 all peaks, keeping only peaks whose HOUND-PREDICTED open-nucleus cloud on the UMAP is under 1.5x the subtype's own extent.",
 'ALT3 + observed spread': "ALT3 all peaks, keeping only peaks whose half-A open-nucleus cloud on the UMAP is under 1.5x the subtype's own extent (data-only control).",
}


def caption(arm, rows):
    tr = [str(i + 1) for i, v in enumerate(rows.train_peak) if v]
    return (f"ARM: {arm}.  {FOOT.get(arm, '')}  Picks on TRAINING peaks (HOUND's trunk was trained on these sequences with the fit nuclei): "
            f"{', '.join(tr) if tr else 'none'}.\n"
            "SELECTION: Moran z >= 2 on thinning half A of the 2,560 fit nuclei, then rank(ALT2 observed residual) + rank(HOUND predicted enrichment). "
            "HELD OUT: 'held-out log2', 'vs' and 'pen.' are on the 554 HELD nuclei (full counts), which neither HOUND nor selection ever saw; "
            "they are also the 'validation' columns.\nCOMPOSITE (pre-registered, configs/alt3_all_peaks.json): exclusive, constrained (< 1.5x the "
            "subtype's UMAP extent) and penetrant (>= 5%), on held nuclei. Animal replication is not shown: held nuclei are too few per animal.\n"
            "'model' columns: HOUND v3.2 pool_only. Nearest gene is an annotation, not a regulatory link.")


def main():
    assert Path('/HOUND_DATA').is_dir()
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    arms = args[0].split(',') if args else ['ALT3 all peaks', 'ALT3 + HOUND spread', 'ALT3 + observed spread', 'ALT2 all peaks']
    want = args[1].split(',') if len(args) > 1 and args[1] != 'all' else None
    p3 = json.loads((ROOT / 'configs/alt3_candidates.json').read_text())
    p5 = json.loads((ROOT / 'configs/alt5_candidates.json').read_text())
    st = np.load(SRC / 'region_stats.npz'); n4 = int(st['n_fold4']); groups = list(st['groups'])
    T = pd.read_csv(SRC / 'picks.csv'); peaks = peaks_table(n4)
    for arm in arms:
        t = T[T.arm.eq(arm)].copy()
        if want is not None: t = t[t.target.isin(want)]
        if not len(t): print(arm, 'no picks'); continue
        t = A3.annotate(t.drop(columns=['arm']).reset_index(drop=True), peaks, p3['flank_kb'] * 1000)
        t['list'] = 'subtype'
        tag = hashlib.sha256(t[['target', 'region']].to_csv(index=False).encode()).hexdigest()[:10]
        od = DEST / 'cache' / f"{arm.replace(' ', '_').replace('+', 'plus')}_{tag}"; od.mkdir(parents=True, exist_ok=True)
        shutil.copy(A3.out_dir(p3) / 'cells.csv', od / 'cells.csv')
        regions = np.unique(t.region)
        lab = export(p3, od, regions, n4, st, groups)
        if lab is not None:
            col = {int(r): c for c, r in enumerate(regions)}
            for k, row in t.iterrows():
                g, c = row.target, col[int(row.region)]; L = lab[g]
                ce, co = L['comp'][c]
                t.loc[k, ['obs_log2_B', 'competitor_log2_B', 'strongest_competitor', 'penetrance_target', 'penetrance_rest']] = \
                    [L['enr'][c], ce, co, L['pt'][c], L['pr'][c]]
                t.loc[k, 'moran_z_A'] = st['z'][int(row.region)]; t.loc[k, 'hound_pred_log2'] = st['hp'][groups.index(g), int(row.region)]
            t['n_animals'] = 0; t['animals_enriched'] = np.nan; t['null_animals_enriched'] = np.nan
            t.to_csv(od / 'candidates.csv', index=False)
        orig = A3.out_dir; A3.out_dir = lambda _p: od
        try:
            AV.gene_rna(p3)
        finally:
            A3.out_dir = orig
        data = AV.load(od)
        out = ROOT / 'runs/ALT_BENCHMARK/gallery' / {'ALT3 all peaks': 'alt3_all_peaks', 'ALT2 all peaks': 'alt2_all_peaks',
                                                     'ALT3 + HOUND spread': 'alt3_all_peaks_hound_spread',
                                                     'ALT3 + observed spread': 'alt3_all_peaks_observed_spread'}.get(arm, arm.replace(' ', '_'))
        for name in sorted(t.target.unique()):
            rows = t[t.target.eq(name)].reset_index(drop=True)
            with footer(caption(arm, rows)):
                AV.subtype_figure(od, p3, name, data, fig_dir=out, show=False)
            src = out / f"alt3_subtype_{name.replace(':', '_')}.png"
            src.replace(out / f"{name.replace(':', '_')}.png"); print('wrote', out / f"{name.replace(':', '_')}.png", flush=True)


if __name__ == '__main__':
    main()

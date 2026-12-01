"""ALT3 gallery figures in the ALT2 per-subtype layout (user, 2026-10-31: "all figures need to also show the rest."""
from pathlib import Path
import io, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import sparse
from sklearn.neighbors import NearestNeighbors

import alt3_candidates as A3

ROOT = A3.ROOT
F341 = A3._import(ROOT / 'scripts/341_v2_prediction_view_figures.py', ['341'])
STYLE, PALETTE, INK, INK2, BACK = F341.STYLE, F341.PALETTE, F341.INK, F341.INK2, F341.BACK
AUDIT = ROOT / 'reports/step1/atac_v1/specificity_audit'
UMAP, ATAC, ATAC_DROP = AUDIT / 'joint_depth/display_umap.csv', AUDIT / 'atac.harmony_coordinates.csv', ['atacharmony_2']
FACTORS = ROOT / 'data/processed/baseline_v2/borzoi_v1/accessibility_genomic_v2/factor_readout/factors.csv'
NEIGHBOURS, POOL, BROWSER_IN, MIN_ANIMAL_NUCLEI = 20, {'da2': '#d9822b', 'da3': '#2b7bb9'}, 3.0, 12


def smooth(coords, values, k=NEIGHBOURS, metric='cosine'):
    """Mean over each nucleus's k nearest neighbours (itself included), as 340."""
    idx = NearestNeighbors(n_neighbors=min(k, len(coords)), metric=metric).fit(coords).kneighbors(coords, return_distance=False)
    return values[idx].mean(1)


def export(p):
    od = A3.out_dir(p); vd = od / 'views'
    if (vd / 'complete.json').exists():
        return vd
    vd.mkdir(exist_ok=True)
    L376 = A3._import(ROOT / 'scripts/376_v2_local_autocorrelation.py', ['376', p['arm'], str(p['knn_k'])]); V = L376.V
    d = V.R.restrict(V.H.load(), 'primary'); fit, val = np.asarray(d['ids']['fit']), np.asarray(d['ids']['validation'])
    yv = d['y']['validation'].tocsr()
    half = yv[fit].copy(); half.data = np.random.default_rng(p['seed']).binomial(half.data, .5)   # identical to A3.load
    Bfit = yv[fit] - half
    ids = np.concatenate([fit, val]); cells = d['cells'].iloc[ids]
    prep = np.load(p['hound_prepared'], allow_pickle=True)
    j = pd.Index(prep['cell_ids'].astype(str)).get_indexer(cells.index.astype(str)); keep = j >= 0
    cand = pd.read_csv(od / 'candidates.csv'); regions = np.unique(cand.region)
    split = np.r_[['fit'] * len(fit), ['validation'] * len(val)][keep]
    meta = cells[keep]; cid = meta.index.astype(str)
    obs = yv[ids][keep][:, regions].toarray().astype(np.float32)
    B = np.full_like(obs, np.nan); fk = keep[:len(fit)]
    B[split == 'fit'] = Bfit[fk][:, regions].toarray()
    H = np.load(p['hound_rates'], mmap_mode='r')
    hj = j[keep]; mu = np.asarray(H[hj][:, regions], dtype=np.float32); h = np.asarray(prep['h'][hj], dtype=np.float64)
    umap = pd.read_csv(UMAP, index_col=0); atac = pd.read_csv(ATAC, index_col=0).drop(columns=ATAC_DROP)
    names = cid if pd.Index(cid).isin(umap.index).all() else meta['barcode'].astype(str)
    assert pd.Index(names).isin(umap.index).all() and pd.Index(names).isin(atac.index).all(), 'nuclei missing from display coordinates'
    xy = umap.loc[names][['UMAP1', 'UMAP2']].to_numpy(); Aco = atac.loc[names].to_numpy()
    is_val = split == 'validation'
    sm_all = smooth(Aco, obs); sm_val = np.full_like(obs, np.nan); sm_val[is_val] = smooth(Aco[is_val], obs[is_val])
    dbl = pd.read_csv(p['doublets'], sep='\t', index_col=0)
    nuc = pd.DataFrame(dict(nucleus=cid, split=split, subtype=meta.primary_subtype.to_numpy(), family=meta.primary_family.to_numpy(),
                            UMAP1=xy[:, 0], UMAP2=xy[:, 1], animal=dbl.animal.reindex(cid).to_numpy(), pool=[c.split(':')[0] for c in cid],
                            lib=meta.atac_fragments.to_numpy(float)))
    # per-subtype pseudobulks, observed and HOUND, CPM over each subtype's fold-4 total (as 340), and r across subtypes
    subs = [s for s in PALETTE if s in set(nuc.subtype)]; pb = []; rr = {}
    Yall = yv[ids][keep]
    for setname, m in [('fit + validation', np.ones(len(nuc), bool)), ('validation', is_val)]:
        G = np.stack([(nuc.subtype.to_numpy() == s) & m for s in subs]).astype(np.float64)
        Po = (sparse.csr_matrix(G) @ Yall).toarray().astype(np.float64)
        tot_o = Po.sum(1); Pp = np.zeros((len(subs), H.shape[1]))
        for a in range(0, len(hj), 500):
            Pp += G[:, a:a + 500] @ np.asarray(H[hj[a:a + 500]], dtype=np.float64)
        tot_p = Pp.sum(1)
        Lo = np.log2(Po[:, regions] / np.maximum(tot_o, 1)[:, None] * 1e6 + 1); Lp = np.log2(Pp[:, regions] / tot_p[:, None] * 1e6 + 1)
        for si, s in enumerate(subs):
            for c, r in enumerate(regions):
                pb.append(dict(nuclei=setname, subtype=s, n_nuclei=int(G[si].sum()), region=int(r), observed_log2cpm=Lo[si, c],
                               predicted_log2cpm=Lp[si, c], observed_fragments=float(Po[si, r]), subtype_total_fragments=float(tot_o[si])))
        rr[setname] = [np.corrcoef(Lo[:, c], Lp[:, c])[0, 1] if Lo[:, c].std() > 0 else np.nan for c in range(len(regions))]
    # within-subtype: a UMAP of each subtype's own fit nuclei (z-scored scHPF factors), HOUND without its depth term,
    # smoothing over 20 within-subtype factor neighbours, and each region's exact linear HOUND coefficients on h
    LH = np.log(np.maximum(mu.astype(np.float64), 1e-30))
    nuc['batch'] = np.where(nuc.animal.notna(), nuc.animal.astype(str), nuc.pool + '_unassigned')
    Pdr = A3.drop_depth(LH, h[:, 27], nuc.subtype.to_numpy() + np.where(is_val, '|val', ''), nuc.batch.to_numpy())
    beta, *_ = np.linalg.lstsq(np.c_[np.ones(len(h)), h], LH, rcond=None)
    wu = np.full((len(nuc), 2), np.nan); sm_w = np.full_like(obs, np.nan)
    import umap as umap_lib
    for s in sorted(cand.query("list == 'within'").target.unique()):
        m = np.where((nuc.subtype == s).to_numpy() & ~is_val)[0]
        z = (h[m, :27] - h[m, :27].mean(0)) / np.maximum(h[m, :27].std(0), 1e-9)
        wu[m] = umap_lib.UMAP(n_neighbors=15, min_dist=.3, random_state=p['seed']).fit_transform(z)
        sm_w[m] = smooth(z, obs[m], metric='euclidean')
    nuc['within_UMAP1'], nuc['within_UMAP2'] = wu[:, 0], wu[:, 1]
    nuc.to_csv(vd / 'nuclei.csv', index=False); pd.DataFrame(pb).to_csv(vd / 'pseudobulk.csv', index=False)
    pd.DataFrame(dict(region=regions, r_all=rr['fit + validation'], r_validation=rr['validation'])).to_csv(vd / 'region_r.csv', index=False)
    np.savez_compressed(vd / 'values.npz', regions=regions, observed=obs, predicted=mu, smoothed_all=sm_all, smoothed_validation=sm_val,
                        half_B=B, hound_depth_removed=Pdr.astype(np.float32), smoothed_within=sm_w, h=h, beta=beta)
    (vd / 'complete.json').write_text(json.dumps({'identity': A3.identity(p), 'nuclei': len(nuc), 'regions': len(regions)}))
    return vd


REG = Path('/HOUND_DATA/mouse/adult/mcgill_multiome/cleanstart/atac_v1/regulatory')
RNA_COUNTS = ROOT / 'data/processed/baseline_v2/borzoi_v1/rna_genomic_v1/pooled/counts.h5ad'
RNA_FULL = ROOT / 'data/processed/da23_v1/da23_selected_v2/rna_counts.h5ad'          # all genes; ALRA's input
ALRA = Path('/HOUND_DATA/mouse/adult/mcgill_multiome/cleanstart/local_cache/alra_v1')
ARCHETYPES = ROOT / 'runs/CADM/motif_activity/archetypes.csv'
MOTIFS = {'RFX': 'RFX1', 'POU': 'POU2F3', 'MEF2': 'MEF2B'}   # archetype representatives from script 466
CONTEXT = ['Cadm1', 'Cadm2', 'Cadm1_alra', 'Cadm2_alra', 'RFX', 'POU', 'MEF2', 'RNA_PC1', 'chromVAR_PC']


def _pc1(X, depth, batch):
    """First principal component after each feature's linear depth trend and animal offsets are removed (inside a
    subtype the literal PC1 is depth: r 0.87-0.98 for RNA, 0.92-0.95 for ATAC; with depth alone removed, Sox6 PC1s
    still split DA2 from DA3, pool AUC up to 0.88). Sign fixed so the largest loading is positive."""
    lv = np.unique(batch)
    D = np.c_[np.ones(len(depth)), depth, (batch[:, None] == lv[None, 1:]).astype(float)]
    X = X - D @ np.linalg.lstsq(D, X, rcond=None)[0]
    u, s, vt = np.linalg.svd(X, full_matrices=False)
    return u[:, 0] * s[0] * np.sign(vt[0, np.argmax(np.abs(vt[0]))]), s[0] ** 2 / (s ** 2).sum()


def gene_rna(p):
    """Measured and ALRA RNA of every pick's nearest gene plus Cadm1 / Cadm2, for all figure nuclei (nuclei.csv order).
    Measured: log1p CP10k over the full library (all genes, da23_selected_v2), the same normalization ALRA was run on
    (script 216, k 35). ALRA is display only: no statistic here is computed from it. Genes detected in < 3 nuclei have
    no ALRA (NaN). User, 2026-11-01: "whenever its saying that this is the closest gene to a peak can we include a umap
    (one normalized, one alra) of that gene"."""
    import anndata as ad
    od = A3.out_dir(p); vd = od / 'views'; f = vd / 'gene_rna.npz'
    genes = sorted(set(pd.read_csv(od / 'candidates.csv').nearest_gene.dropna()) | {'Cadm1', 'Cadm2'})
    if f.exists() and list(np.load(f)['genes']) == genes:
        return f
    cid = pd.read_csv(vd / 'nuclei.csv').nucleus.to_numpy()
    r = ad.read_h5ad(RNA_FULL, backed='r'); rows = r.obs_names.get_indexer(cid); assert (rows >= 0).all()
    sym = r.var.gene_symbol.astype(str).to_numpy(); X = sparse.csr_matrix(r.X[:][rows]); r.file.close()
    lib = np.asarray(X.sum(1)).ravel(); L = sparse.csr_matrix(X.multiply(1e4 / lib[:, None])); L.data = np.log1p(L.data)
    first = {}
    for i, g in enumerate(sym):
        first.setdefault(g, i)
    meas = np.column_stack([L[:, first[g]].toarray().ravel() if g in first else np.full(len(cid), np.nan) for g in genes])
    ag = (ALRA / 'genes.txt').read_text().split(); bc = (ALRA / 'barcodes.txt').read_text().split()
    M = np.memmap(ALRA / 'alra_imputed.f64', dtype='<f8', mode='r', shape=(len(bc), len(ag)), order='F')
    o = pd.Index(bc).get_indexer(cid); assert (o >= 0).all(); ai = {g: i for i, g in enumerate(ag)}
    alra = np.column_stack([np.asarray(M[:, ai[g]])[o] if g in ai else np.full(len(cid), np.nan) for g in genes])
    np.savez_compressed(f, genes=np.array(genes), measured=meas.astype(np.float32), alra=alra.astype(np.float32))
    return f


def _expr(ax, xy, v, limits, vlim, size):
    """Expression map: grey = 0, nonzero on viridis within vlim (pooled nonzero p02 / p98 of the measured and ALRA
    values of that gene, so the two panels share one scale), high values drawn on top."""
    ax.set(xlim=limits[0], ylim=limits[1], xticks=[], yticks=[]); ax.set_aspect('equal')
    for sp in ax.spines.values():
        sp.set_visible(False)
    if v is None or np.all(np.isnan(v)):
        ax.text(.5, .5, 'not available', ha='center', va='center', fontsize=10, color=INK2, transform=ax.transAxes)
        return
    z = ~(v > 0); o = np.argsort(np.where(z, -1, v))
    ax.scatter(*xy[z].T, s=size * .6, c=BACK, rasterized=True, linewidths=0)
    nz = o[~z[o]]
    ax.scatter(*xy[nz].T, s=size * 1.5, c=np.clip(v[nz], *vlim), cmap='viridis', vmin=vlim[0], vmax=vlim[1], rasterized=True, linewidths=0)


def _gene_pair(fig, cells, xy, limits, G, gene, idx, size, titles=True):
    """Measured and ALRA panels of one gene for the nuclei idx, on one shared colour scale."""
    j = list(G['genes']).index(gene) if gene in list(G['genes']) else None
    m = None if j is None else G['measured'][idx, j]; a = None if j is None else G['alra'][idx, j]
    pool = np.concatenate([x[x > 0] for x in (m, a) if x is not None and np.isfinite(x).any()] or [np.array([0, 1.])])
    vlim = tuple(np.percentile(pool, [2, 98])) if len(pool) > 1 else (0, 1)
    vlim = (vlim[0], vlim[1] if vlim[1] > vlim[0] else vlim[0] + 1e-6)
    for cell, v, t in [(cells[0], m, 'measured'), (cells[1], a, 'ALRA')]:
        ax = fig.add_subplot(cell); _expr(ax, xy, v, limits, vlim, size)
        if t == 'ALRA' and a is not None and np.all(np.isnan(a)):
            ax.texts[-1].set_text('in < 3 nuclei:\nno ALRA')
        if titles:
            ax.set_title(f'{gene}\nmeasured' if t == 'measured' else 'ALRA\n(display only)', fontsize=10.5 if len(gene) < 11 else 9.5)


def _chromvar_component(dev, meta):
    """Script 467's decomposition, refitted exactly: chromVAR deviation z (seed 42) of every motif defined in all its
    nuclei (non-Gad2 subtypes with >= 50 nuclei and a Cadm score), centred within subtype, SVD. Returns the loading of
    the component carrying the most RFX/POU/MEF2 loading (467's PC2, asserted), signed so RFX loads positive, its
    motifs and its share of variance. User, 2026-11-01: the ATAC PC meant is "the chromvar pc that included the
    rfx/pou/mef2 stuff"."""
    g = pd.read_csv(REG / 'cadm_footprint_groups.csv')
    g = g[~g.subtype.str.startswith('Gad2') & np.isfinite(g.cadm)]
    n = g.subtype.value_counts(); g = g[g.subtype.isin(n[n >= 50].index)].reset_index(drop=True)
    S = dev.loc[g.cell]; motifs = S.columns[S.notna().all()]; A = S[motifs].to_numpy(np.float64); sub = g.subtype.to_numpy()
    for s in np.unique(sub):
        A[sub == s] -= A[sub == s].mean(0)
    _, sv, vt = np.linalg.svd(A, full_matrices=False)
    tf = meta.set_index('motif_id').loc[motifs, 'TF'].astype(str)
    panel = tf.str.match(r'(?i)^(rfx|pou|mef2)').to_numpy(); rfx = tf.str.match(r'(?i)^rfx').to_numpy()
    share = [(vt[k, panel] ** 2).sum() for k in range(3)]; k = int(np.argmax(share))
    assert k == 1 and share[k] > .4, f'467 component not reproduced (component {k + 1}, panel share {share[k]:.3f})'
    return vt[k] * np.sign(vt[k, rfx].mean()), motifs, float(sv[k] ** 2 / (sv ** 2).sum())


def context(p):
    """Per-subtype context for the within figures, on each within subtype's fit nuclei (written once):
    Cadm1 / Cadm2 measured RNA (log1p CP10k, full library) and ALRA, RFX / POU / MEF2 motif activity (chromVAR deviation z, seed 42, mean
    over each archetype's member motifs as in 466), within-subtype PC1 of RNA (log1p CP10k of genes detected in
    >= 10% of the subtype's nuclei, z-scored) after removing every gene's linear trend on log RNA depth and each
    animal's offset (as HOUND), and script 467's chromVAR component (RFX against MEF2/POU) scored on each nucleus's
    within-subtype centred deviations, with each animal's offset and the log ATAC depth trend then removed."""
    import h5py
    od = A3.out_dir(p); vd = od / 'views'
    if (vd / 'context.csv').exists() and set(CONTEXT) <= set(pd.read_csv(vd / 'context.csv', nrows=1).columns):
        return vd
    nuc = pd.read_csv(vd / 'nuclei.csv'); cand = pd.read_csv(od / 'candidates.csv')
    m = nuc.subtype.isin(cand.query("list == 'within'").target) & nuc.split.eq('fit')
    cid = nuc.nucleus[m].to_numpy(); sub = nuc.subtype[m].to_numpy(); batch = nuc.batch[m].to_numpy().astype(str)
    atac_depth = np.log(np.maximum(nuc.lib[m].to_numpy(float), 1))
    with h5py.File(RNA_COUNTS, 'r') as f:
        ids = np.array(f[f"obs/{f['obs'].attrs.get('_index', 'cell_id')}"]).astype(str)
        g = f['var/gene_symbol']; sym = np.array(g['categories']).astype(str)[np.array(g['codes'])]
        X = sparse.csr_matrix((np.array(f['X/data']), np.array(f['X/indices']), np.array(f['X/indptr'])), shape=(len(ids), len(sym)))
    X = X[pd.Index(ids).get_indexer(cid)].astype(np.float64)
    lib = np.asarray(X.sum(1)).ravel(); Xn = sparse.diags(1e4 / np.maximum(lib, 1)) @ X; Xn.data = np.log1p(Xn.data)
    out = pd.DataFrame(dict(nucleus=cid, subtype=sub, log_rna_depth=np.log(np.maximum(lib, 1))))
    G = np.load(gene_rna(p)); gi = list(G['genes']); rows = pd.Index(nuc.nucleus).get_indexer(cid)
    for gname in ('Cadm1', 'Cadm2'):                     # full-library log1p CP10k (as ALRA), not the masked PC1 input
        out[gname] = G['measured'][rows, gi.index(gname)]; out[gname + '_alra'] = G['alra'][rows, gi.index(gname)]
    full = pd.read_csv(REG / 'chromvar_scores_seed42.csv.gz', index_col=0); dev = full.reindex(cid)
    meta = pd.read_csv(REG / 'motif_metadata.csv'); arch = pd.read_csv(ARCHETYPES).set_index('representative')
    for k, rep in MOTIFS.items():
        cols = meta.motif_id[meta.TF.isin(arch.loc[rep, 'members'].split(';'))]
        out[k] = dev[cols].mean(1).to_numpy()
    load_, motifs, cv_var = _chromvar_component(full, meta)
    D = dev[motifs].to_numpy(np.float64)
    for k in ('RNA_PC1', 'RNA_PC1_var', 'chromVAR_PC'):
        out[k] = np.nan
    out['chromVAR_PC_var'] = cv_var
    for s in np.unique(sub):
        i = np.where(sub == s)[0]
        R = Xn[i]; keep = np.asarray((R > 0).mean(0)).ravel() >= .10
        Z = R[:, keep].toarray(); Z = (Z - Z.mean(0)) / np.maximum(Z.std(0), 1e-9)
        out.loc[out.index[i], 'RNA_PC1'], out.loc[out.index[i], 'RNA_PC1_var'] = _pc1(np.clip(Z, -10, 10), out.log_rna_depth.to_numpy()[i], batch[i])
        Di = D[i] - np.nanmean(D[i], 0)                       # within-subtype centring, as 467; undefined scores count as the mean
        sc = np.nan_to_num(Di) @ load_
        # 467 kept animal structure; inside Sox6 subtypes the raw score splits DA2 from DA3 (pool AUC 0.26-0.37), so remove
        # the ATAC depth trend and each animal's offset, as for RNA PC1 and HOUND
        lv = np.unique(batch[i]); X = np.c_[np.ones(len(i)), atac_depth[i], (batch[i][:, None] == lv[None, 1:]).astype(float)]
        out.loc[out.index[i], 'chromVAR_PC'] = sc - X @ np.linalg.lstsq(X, sc, rcond=None)[0]
    out.to_csv(vd / 'context.csv', index=False)
    return vd


def load(od):
    vd = od / 'views'
    return (pd.read_csv(od / 'candidates.csv'), pd.read_csv(vd / 'nuclei.csv'), dict(np.load(vd / 'values.npz')),
            pd.read_csv(vd / 'pseudobulk.csv'), pd.read_csv(vd / 'region_r.csv').set_index('region'),
            pd.read_csv(FACTORS).set_index('axis'))


def _emit(fig, fig_dir, name, show=True):
    """PNG export; inline JPEG in the notebook (as 341) so 32 tall figures stay small."""
    fig_dir = Path(fig_dir); fig_dir.mkdir(parents=True, exist_ok=True)
    box = F341._vertical_bbox(fig)
    fig.savefig(fig_dir / f'{name}.png', dpi=150, bbox_inches=box)
    if show:
        from IPython.display import display, Image
        buf = io.BytesIO(); fig.savefig(buf, format='jpeg', dpi=100, bbox_inches=box, pil_kwargs={'quality': 90})
        display(Image(data=buf.getvalue(), format='jpeg'))
    plt.close(fig)




def animal_colours(nuc):
    """16 demultiplexed animals: DA2 in warm colours, DA3 in cool colours; no animal call in light grey."""
    da2 = sorted(a for a in nuc.animal.dropna().unique() if a.startswith('da2'))
    da3 = sorted(a for a in nuc.animal.dropna().unique() if not a.startswith('da2'))
    warm, cool = plt.get_cmap('YlOrRd')(np.linspace(.35, .95, len(da2))), plt.get_cmap('GnBu')(np.linspace(.4, .95, len(da3)))
    return {**dict(zip(da2, warm)), **dict(zip(da3, cool))}


def _browser_cells(fig, cells_gs, od, rows, p, cells):
    """One compact browser per pick, in that pick's row, all at one pixel scale."""
    imgs = [A3.browser_image(od, r, p, compact=True, cells=cells)[0] for _, r in rows.iterrows()]
    hmax, wmax = max(i.shape[0] for i in imgs), max(i.shape[1] for i in imgs)
    for (i, r), img, cell in zip(rows.iterrows(), imgs, cells_gs):
        ax = fig.add_subplot(cell); ax.imshow(img); ax.axis('off')
        ax.set_xlim(0, wmax); ax.set_ylim(hmax, 0)
        ax.set_title(f'{r.chrom}:{int(r.start):,}-{int(r.end):,}  (mm10)', loc='left', fontsize=10)


def _cols(val, cand_regions):
    return {int(r): int(np.searchsorted(val['regions'], r)) for r in cand_regions}


def subtype_figure(od, p, name, data=None, fig_dir=None, show=True):
    cand, nuc, val, pb, rr, _ = data or load(od)
    rows = cand[cand['list'].eq('subtype') & cand.target.eq(name)].reset_index(drop=True)
    col = _cols(val, rows.region)
    xy = nuc[['UMAP1', 'UMAP2']].to_numpy(); limits = [(xy[:, k].min() - .5, xy[:, k].max() + .5) for k in range(2)]
    is_val = nuc.split.eq('validation').to_numpy(); member = nuc.subtype.eq(name).to_numpy()
    subtypes = [s for s in PALETTE if s in set(pb.subtype)]
    cells = pd.read_csv(od / 'cells.csv', index_col=0); G = np.load(od / 'views' / 'gene_rna.npz')
    with plt.rc_context(STYLE):
        nr = len(rows); hr = [1.8] * (nr + 1) + [0.75 * nr + 1.6]
        fig = plt.figure(figsize=(19.5, sum(hr) * 1.1))
        gs = fig.add_gridspec(nr + 2, 10, height_ratios=hr, width_ratios=[1.6] + [1] * 8 + [5.4],
                              hspace=.18, wspace=.04, left=.01, right=.99, top=.97, bottom=.02)
        def colour(ax, m, sz):
            ax.scatter(*xy[m & ~member].T, s=sz * .6, c=BACK, rasterized=True, linewidths=0)
            ax.scatter(*xy[m & member].T, s=sz, c=PALETTE.get(name, '#eb6834'), rasterized=True, linewidths=0)
        F341._header(fig, gs, xy, limits, is_val, colour, lambda m: f'where: {(m & member).sum():,} of {m.sum():,}', name, 'subtype')
        t = fig.add_subplot(gs[0, 7:9]); t.axis('off')
        t.text(.04, .5, 'nearest gene RNA,\nall nuclei\n\nmeasured: log1p CP10k,\n  grey = 0\nALRA: imputed,\n  display only',
               va='center', fontsize=10.5, linespacing=1.3)
        t = fig.add_subplot(gs[0, 9]); t.axis('off')
        t.text(.04, .5, f'genome browser, each pick\n\nmeasured fragments per million library\nfragments, 25 bp bins, +/- 10 kb, mm10\n'
               f'red: {name}   blue: all other nuclei\nyellow: the peak', va='center', fontsize=10.5, linespacing=1.35)
        for i, r in rows.iterrows():
            lab = fig.add_subplot(gs[1 + i, 0]); lab.axis('off')
            an = (f"animals {r.animals_enriched:.0%} of {int(r.n_animals)}\n(matched {r.null_animals_enriched:.0%})"
                  if pd.notna(r.get('animals_enriched')) else 'too few nuclei per animal')
            lab.text(0, .5, '\n'.join([f'pick {i + 1}: {A3.gene_tag(r)}', f'{r.chrom}:{r.start / 1e6:.2f} Mb',
                                       f'held-out log2 {r.obs_log2_B:+.2f}', f'HOUND log2 {r.hound_pred_log2:+.2f}',
                                       f'vs {r.strongest_competitor.split(":")[1]} {r.competitor_log2_B:+.2f}',
                                       f'Moran z {r.moran_z_A:.1f} (half A)', an,
                                       f'pen. {r.penetrance_target:.0%} vs {r.penetrance_rest:.0%}',
                                       f"r = {rr.loc[r.region, 'r_all']:.2f} | {rr.loc[r.region, 'r_validation']:.2f}"]),
                    va='center', fontsize=9.5, linespacing=1.3)
            F341._region_row(fig, gs, i, col[int(r.region)], val, xy, limits, is_val)
            _gene_pair(fig, [gs[1 + i, 7], gs[1 + i, 8]], xy, limits, G, r.nearest_gene, np.arange(len(xy)), 4)
        _browser_cells(fig, [gs[1 + i, 9] for i in range(nr)], od, rows, p, cells)
        sp = pb[pb.nuclei == 'fit + validation']
        strips = gs[nr + 1, 1:7].subgridspec(nr, 1, hspace=.25)
        for i, r in rows.iterrows():
            t = sp[sp.region == int(r.region)].set_index('subtype').reindex(subtypes)
            F341._strip(fig.add_subplot(strips[i]), i, 2 ** t.observed_log2cpm.to_numpy() - 1, 2 ** t.predicted_log2cpm.to_numpy() - 1,
                        [s_ == name for s_ in subtypes], [f"{s_.split(':')[-1]} ({int(t.n_nuclei.get(s_, 0))})" for s_ in subtypes],
                        'Per subtype in family order (Calb1, Gad2, Sox6), fit + validation:\nbars observed with 95% Poisson interval, '
                        'dots HOUND (CPM, fraction of max); orange = target; (n) = nuclei',
                        t.observed_fragments.to_numpy(), t.subtype_total_fragments.to_numpy(), label=f'pick {i + 1}', last=(i == nr - 1))
        F341._footer(fig, "ALT3, held-out regions (fold 4). Model: HOUND v3.2 factor spatial pooling ('model' columns). Each smoothed and model "
                     "panel: its own p02 to p98 colour scale.\nSELECTION. Gate: Moran z >= 2 on thinning half A (kNN on the 27 scHPF factors, no "
                     "labels). Rank: ALT2's observed score (mean half-A residual among target nuclei) plus HOUND's predicted target enrichment, "
                     "rank sum.\nHELD OUT. 'held-out log2' is target enrichment on half B, which selection never saw; 'vs' is the strongest single "
                     "other subtype on half B; animals: the 16 demultiplexed animals, per animal on half B, against 200 regions matched on total "
                     "fragments.\nr: across the 18 subtype pseudobulks, observed vs HOUND (fit + validation | validation). Nearest protein-coding "
                     "gene is an annotation, not a regulatory link; its RNA is shown measured (log1p CP10k over the full library, grey = 0) and ALRA-imputed "
                     "(script 216, k 35, display only), the two on one colour scale (pooled nonzero p02 to p98).", fontsize=10, width=200, y=-1.25 / fig.get_figheight())
        _emit(fig, fig_dir or Path(p['figures']) / 'per_subtype', f"alt3_subtype_{name.replace(':', '_')}", show)


def _diverging(ax, xy, v, limits, size):
    lim = np.nanpercentile(np.abs(v), 98) or 1
    o = np.argsort(np.abs(v))
    ax.scatter(*xy[o].T, s=size, c=v[o], cmap='RdBu_r', vmin=-lim, vmax=lim, rasterized=True, linewidths=.15, edgecolors='#bbbbbb')
    ax.set(xlim=limits[0], ylim=limits[1], xticks=[], yticks=[]); ax.set_aspect('equal')
    for sp in ax.spines.values():
        sp.set_visible(False)


def _context_rows(fig, gs, ctx, wxy, wlim, name, z):
    """Two context rows on the subtype-only UMAP, the same for every pick. RNA: Cadm1 / Cadm2 measured and ALRA (one
    scale per gene), Cadm1 against Cadm2 on a diverging map, and the depth- and animal-cleaned RNA PC1. Chromatin: RFX /
    POU / MEF2 motif activity, RFX against MEF2, and 467's RFX-MEF2 chromVAR PC. Smoothed maps use the 20 program
    neighbours of the pick rows (z: z-scored scHPF usages); every r is computed on unsmoothed values. MEF2 is the RFX
    partner because RFX - MEF2 tracks Cadm1 - Cadm2 RNA better than RFX - POU in 12 of 15 within subtypes (median r
    0.51 vs 0.47) and MEF2 loads more on the chromVAR PC (user, 2026-11-01: "rfx acitivty vs either pou or mef2")."""
    zs = lambda v: (v - np.nanmean(v)) / (np.nanstd(v) or 1)
    sm = lambda v: smooth(z, v, metric='euclidean')
    rna = ctx.RNA_PC1.to_numpy() * np.sign(np.corrcoef(ctx.RNA_PC1, ctx.Cadm1)[0, 1] or 1)
    r = lambda v: np.corrcoef(v, rna)[0, 1]
    cadm = zs(ctx.Cadm1.to_numpy()) - zs(ctx.Cadm2.to_numpy())
    rfx_mef2 = zs(ctx.RFX.to_numpy()) - zs(ctx.MEF2.to_numpy())
    short = name.split(':')[-1]
    labels = [f'{short} context, RNA\n(same for every pick)\n\nmeasured: log1p CP10k,\n  grey = 0\nALRA: imputed,\n  display only\n'
              'r = correlation with\nRNA PC1, unsmoothed',
              f'{short} context,\nchromatin (chromVAR)\n\nsmoothed over 20\nprogram neighbours\n\nr = correlation with\nRNA PC1, unsmoothed']
    for row_i, txt in enumerate(labels):
        lab = fig.add_subplot(gs[1 + row_i, 0]); lab.axis('off'); lab.text(0, .5, txt, va='center', fontsize=11, linespacing=1.25)
    R1 = gs[1, 1:].subgridspec(1, 6, wspace=.06); R2 = gs[2, 1:].subgridspec(1, 6, wspace=.06)
    for k, g in enumerate(['Cadm1', 'Cadm2']):
        m, a = ctx[g].to_numpy(), ctx[g + '_alra'].to_numpy()
        pool = np.concatenate([m[m > 0], a[a > 0]]); vlim = tuple(np.percentile(pool, [2, 98]))
        for c, (v, t) in enumerate([(m, f'{g} measured\nr {r(m):+.2f}'), (a, f'{g} ALRA\n(display only)')]):
            ax = fig.add_subplot(R1[2 * k + c]); _expr(ax, wxy, v, wlim, vlim, 22); ax.set_title(t, fontsize=13)
    ax = fig.add_subplot(R1[4]); _diverging(ax, wxy, zs(sm(ctx.Cadm1.to_numpy())) - zs(sm(ctx.Cadm2.to_numpy())), wlim, 30)
    ax.set_title(f'Cadm1 (red) vs\nCadm2 (blue), r {r(cadm):+.2f}', fontsize=13)
    ax = fig.add_subplot(R1[5]); F341._map(ax, wxy, sm(rna), wlim, size=30)
    ax.set_title(f'RNA PC1\n{ctx.RNA_PC1_var.iloc[0]:.1%} of variance', fontsize=13)
    for c, (t, v) in enumerate([('RFX motif', ctx.RFX.to_numpy()), ('POU motif', ctx.POU.to_numpy()), ('MEF2 motif', ctx.MEF2.to_numpy())]):
        ax = fig.add_subplot(R2[c]); F341._map(ax, wxy, sm(v), wlim, size=30); ax.set_title(f'{t}\nr {r(v):+.2f}', fontsize=13)
    ax = fig.add_subplot(R2[3]); _diverging(ax, wxy, zs(sm(ctx.RFX.to_numpy())) - zs(sm(ctx.MEF2.to_numpy())), wlim, 30)
    ax.set_title(f'RFX (red) vs MEF2 (blue)\nr {np.corrcoef(rfx_mef2, cadm)[0, 1]:+.2f} with Cadm1 vs 2', fontsize=13)
    v = ctx.chromVAR_PC.to_numpy(); ax = fig.add_subplot(R2[4]); F341._map(ax, wxy, sm(v), wlim, size=30)
    ax.set_title(f'RFX-MEF2 chromVAR PC\nr {r(v):+.2f} ({ctx.chromVAR_PC_var.iloc[0]:.0%} var.)', fontsize=13)
    t = fig.add_subplot(R2[5]); t.axis('off')
    t.text(.05, .5, 'red / blue maps: z-score of\nthe first minus the second,\nsmoothed; white = balanced.\n\n'
           '"with Cadm1 vs 2": r of\nRFX minus MEF2 against\nCadm1 minus Cadm2 RNA,\nunsmoothed, across nuclei\n'
           '(separate measurements)', va='center', fontsize=11, linespacing=1.25)


def _top_program(val, c, m, fac):
    """The scHPF program contributing most to HOUND's within-subtype variation for region column c (exact: log rate
    is linear in h). Returns index, signed direction and a short name."""
    b = val['beta'][1:28, c]; contrib = val['h'][m, :27].std(0) * np.abs(b)
    k = int(np.argmax(contrib))
    return k, np.sign(b[k]), f"f{k} {', '.join(fac.loc[k, 'top_genes'].split(', ')[:2])}"


def within_figure(od, p, name, data=None, fig_dir=None, show=True):
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    cand, nuc, val, pb, rr, fac = data or load(od)
    rows = cand[cand['list'].eq('within') & cand.target.eq(name)].reset_index(drop=True)
    col = _cols(val, rows.region)
    xy = nuc[['UMAP1', 'UMAP2']].to_numpy(); limits = [(xy[:, k].min() - .5, xy[:, k].max() + .5) for k in range(2)]
    is_val = nuc.split.eq('validation').to_numpy(); member = nuc.subtype.eq(name).to_numpy()
    ws = np.where(member & ~is_val)[0]; wxy = nuc[['within_UMAP1', 'within_UMAP2']].to_numpy()[ws]
    wlim = [(wxy[:, k].min() - .5, wxy[:, k].max() + .5) for k in range(2)]
    animals = nuc.animal.to_numpy()[ws]; acol = animal_colours(nuc)
    arr = np.array([acol.get(a, (.86, .86, .86, 1)) if isinstance(a, str) else (.86, .86, .86, 1) for a in animals])
    cells = pd.read_csv(od / 'cells.csv', index_col=0); short = name.split(':')[-1]
    ctx = pd.read_csv(od / 'views' / 'context.csv').set_index('nucleus').reindex(nuc.nucleus.to_numpy()[ws])
    G = np.load(od / 'views' / 'gene_rna.npz')
    with plt.rc_context(STYLE):
        nr = len(rows); hr = [1.9, 2.6, 2.6] + [1.7, 1.45] * nr
        fig = plt.figure(figsize=(21.5, sum(hr) * 1.12))
        gs = fig.add_gridspec(3 + 2 * nr, 11, height_ratios=hr, width_ratios=[1.6] + [1] * 9 + [5.4],
                              hspace=.3, wspace=.04, left=.01, right=.99, top=.97, bottom=.02)
        lab = fig.add_subplot(gs[0, 0]); lab.axis('off')
        lab.text(0, .5, f'{name}\nwithin subtype', va='center', fontsize=12, fontweight='bold')
        ax = fig.add_subplot(gs[0, 1]); ax.axis('off')
        ax.scatter(*xy[~member].T, s=2.4, c=BACK, rasterized=True, linewidths=0)
        ax.scatter(*xy[member].T, s=4, c=PALETTE.get(name, '#eb6834'), rasterized=True, linewidths=0)
        ax.set(xlim=limits[0], ylim=limits[1]); ax.set_aspect('equal'); ax.set_title(f'where: {member.sum():,} of {len(nuc):,}', fontsize=10, fontweight='normal')
        t = fig.add_subplot(gs[0, 2:4]); t.axis('off')
        t.text(.03, .5, 'full UMAP, fit + validation\n\nraw: fragments (grey = 0)\nsmoothed: 20 ATAC neighbours\nHOUND: predicted',
               va='center', fontsize=10.5, linespacing=1.35)
        ax = fig.add_subplot(gs[0, 4]); ax.axis('off')
        ax.scatter(*wxy.T, s=9, c=arr, rasterized=True, linewidths=0)
        ax.set(xlim=wlim[0], ylim=wlim[1]); ax.set_aspect('equal'); ax.set_title(f'{name} alone: {len(ws)} fit nuclei', fontsize=10, fontweight='normal')
        t = fig.add_subplot(gs[0, 5:10]); t.axis('off')
        t.text(.03, .5, f'{name} alone: UMAP of its 27 scHPF\nprograms, coloured by animal\n\nHOUND: depth and animal offsets removed\n'
               'raw: grey = 0;  smoothed: 20 program neighbours\nprogram: the RNA program HOUND leans on most\n'
               'nearest gene RNA: measured (log1p CP10k, grey = 0) and ALRA', va='center', fontsize=10.5, linespacing=1.3)
        hd = gs[0, 10].subgridspec(1, 2, width_ratios=[1, 1.15], wspace=.02)
        t = fig.add_subplot(hd[0]); t.axis('off')
        present = [a for a in acol if a in set(animals)]
        t.legend([Patch(color=acol[a]) for a in present] + [Patch(color=(.86, .86, .86))], present + ['no animal call'], ncol=2,
                 fontsize=9, frameon=False, loc='center left', title='animals (DA2 warm, DA3 cool)', title_fontsize=10,
                 handlelength=1, labelspacing=.25, columnspacing=.8)
        t = fig.add_subplot(hd[1]); t.axis('off')
        t.text(0, .5, 'right of each pick: genome browser\n  red = HOUND-high third, blue = low\n  fragments per million, 25 bp bins, +/- 10 kb, mm10\n'
               '  yellow = the peak\n\nheld-out curve (beside the rectangle)\n  black = observed, 95% interval\n'
               '  orange = HOUND, shape only\n  thin = one animal (>= 12 nuclei)', va='center', fontsize=10, linespacing=1.3)
        _context_rows(fig, gs, ctx, wxy, wlim, name, (val['h'][ws, :27] - val['h'][ws, :27].mean(0)) / np.maximum(val['h'][ws, :27].std(0), 1e-9))
        for i, r in rows.iterrows():
            c = col[int(r.region)]; k, sgn, pname = _top_program(val, c, ws, fac)
            rm, rr_ = 3 + 2 * i, 4 + 2 * i
            lab = fig.add_subplot(gs[rm, 0]); lab.axis('off')
            lab.text(0, .5, '\n'.join([f'pick {i + 1}: {A3.gene_tag(r)}', f'{r.chrom}:{r.start / 1e6:.2f} Mb',
                                       f'subtype log2 {r.obs_log2_B:+.2f}, next {r.competitor_log2_B:+.2f}',
                                       f"  ({r.strongest_competitor.split(':')[1]}, held-out)",
                                       f'HOUND hi/lo {r.hound_pred_log2_hi_lo:+.2f}', f'held-out hi/lo {r.obs_log2_hi_lo_B:+.2f}',
                                       f'z {r.score_z_A:+.1f} (A), {r.score_z_B:+.1f} (B)',
                                       f'pen. {r.penetrance_hi:.0%} hi, {r.penetrance_lo:.0%} lo',
                                       f"program {pname.split(',')[0][:13]} ({'+' if sgn > 0 else '-'})"]), va='center', fontsize=9.5, linespacing=1.3)
            for cc, (v, raw) in enumerate([(val['observed'][:, c], True), (val['smoothed_all'][:, c], False), (val['predicted'][:, c], False)]):
                ax = fig.add_subplot(gs[rm, 1 + cc]); F341._map(ax, xy, v, limits, raw=raw, size=4)
                if i == 0:
                    ax.set_title(['all nuclei\nraw', 'all nuclei\nsmoothed', 'all nuclei\nHOUND'][cc], fontsize=10.5)
            for cc, (v, raw) in enumerate([(val['hound_depth_removed'][ws, c], False), (val['observed'][ws, c], True),
                                           (val['smoothed_within'][ws, c], False), (val['h'][ws, k] * sgn, False)]):
                ax = fig.add_subplot(gs[rm, 4 + cc]); F341._map(ax, wxy, v, wlim, raw=raw, size=18)
                if i == 0:
                    ax.set_title([f'{short} only\nHOUND', f'{short} only\nraw', f'{short} only\nsmoothed', f'program\nf{k}'][cc], fontsize=10.5)
                elif cc == 3:
                    ax.set_title(f'program f{k}', fontsize=10.5)
            _gene_pair(fig, [gs[rm, 8], gs[rm, 9]], wxy, wlim, G, r.nearest_gene, ws, 18)
            # rectangle: one column per nucleus, sorted by HOUND; do the fragments pile up on the right?
            pr = val['hound_depth_removed'][ws, c]; o = np.argsort(pr, kind='stable'); n = len(o)
            frag = val['observed'][ws, c][o] > 0; thirds = np.array_split(np.arange(n), 3)
            rect = gs[rr_, 1:6].subgridspec(3, 1, hspace=.1)
            a0 = fig.add_subplot(rect[0]); a0.imshow(pr[o][None, :], aspect='auto', cmap='viridis', interpolation='nearest')
            a1 = fig.add_subplot(rect[1]); a1.imshow(frag[None, :].astype(float), aspect='auto', cmap=ListedColormap(['white', INK]), vmin=0, vmax=1, interpolation='nearest')
            a2 = fig.add_subplot(rect[2]); a2.imshow(arr[o][None, :, :3], aspect='auto', interpolation='nearest')
            for a_, lb in [(a0, 'HOUND'), (a1, 'fragment'), (a2, 'animal')]:
                a_.set_yticks([0]); a_.set_yticklabels([lb], fontsize=10); a_.set_xticks([])
                [s_.set_visible(False) for s_ in a_.spines.values()]
                for th in thirds[1:]:
                    a_.axvline(th[0] - .5, color='white' if a_ is not a1 else INK2, lw=1.2, ls='--' if a_ is a1 else '-')
            a0.set_title(f"pick {i + 1}: nuclei sorted by HOUND, low to high.  With a fragment, by third: "
                         f"{' | '.join(f'{frag[th].mean():.0%}' for th in thirds)}", loc='left', fontsize=10)
            # detection curve on half B (fit nuclei; selection used half A), HOUND fifths, one line per animal
            ax = fig.add_subplot(gs[rr_, 6:8].subgridspec(1, 2, width_ratios=[.28, 1], wspace=0)[1]); Bc = val['half_B'][ws, c]; mu = val['predicted'][ws, c]
            edges = np.quantile(pr, np.linspace(0, 1, 6)); b = np.clip(np.searchsorted(edges, pr, side='right') - 1, 0, 4)
            det = np.array([(Bc[b == q] > 0).mean() for q in range(5)]); nn = np.array([(b == q).sum() for q in range(5)])
            se = np.sqrt(det * (1 - det) / np.maximum(nn, 1))
            pdt = np.array([(1 - np.exp(-mu[b == q] / 2)).mean() for q in range(5)]); pdt = pdt * det.mean() / max(pdt.mean(), 1e-12)
            drawn = 0
            for an_ in [a for a in acol if a in set(animals)]:
                ma = animals == an_
                if ma.sum() < MIN_ANIMAL_NUCLEI:
                    continue
                drawn += 1
                t3 = np.clip(np.searchsorted(np.quantile(pr[ma], [0, 1 / 3, 2 / 3, 1]), pr[ma], side='right') - 1, 0, 2)
                ax.plot([0.5, 2, 3.5], [(Bc[ma][t3 == q] > 0).mean() for q in range(3)], color=acol[an_], lw=.9, alpha=.6, zorder=1)
            ax.errorbar(np.arange(5), det, yerr=1.96 * se, fmt='o', color=INK, ms=5, capsize=2, zorder=3, label='observed, half B')
            ax.plot(np.arange(5), pdt, '-', color='#eb6834', lw=2, zorder=2, label='HOUND (shape, scaled)')
            ax.set_xticks(range(5), ['low', '', '', '', 'high']); ax.set_ylim(bottom=0)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0%}')); ax.tick_params(labelsize=9.5)
            ax.set_title(f'held-out, {drawn} animals' if drawn else 'held-out, no animal >= 12', fontsize=10, loc='left')
        _browser_cells(fig, [gs[3 + 2 * i:5 + 2 * i, 10] for i in range(nr)], od, rows, p, cells)
        F341._footer(fig, "ALT3 within-subtype list, held-out regions (fold 4). Model: HOUND v3.2 factor spatial pooling.\nSUBTYPE CONTEXT "
                     "(rows 2 and 3, same for every pick): Cadm1 and Cadm2 measured RNA (log1p CP10k over the full library, grey = 0) and "
                     "ALRA-imputed (display only, one colour scale per gene); red / blue maps show the z-scored first minus the second, smoothed; RFX, POU and MEF2 motif "
                     "activity, chromVAR deviation z averaged over each motif family's members (script 466 archetypes); RNA PC1 computed "
                     "inside this subtype after removing each gene's depth trend and each animal's offset (the literal PC1 is sequencing "
                     "depth, r 0.87 to 0.98), oriented so it rises with Cadm1; the RFX-MEF2 chromVAR PC is script 467's PC2, the component of all motifs' "
                     "within-subtype deviations (one fit across subtypes), signed so RFX loads positive, then each animal's offset and the ATAC depth trend removed inside the subtype (without this it splits DA2 from DA3 in Sox6 subtypes). Motif, PC and red / blue maps are smoothed over 20 program "
                     "neighbours, the same neighbours the UMAP is built from, so smooth patches partly reflect the smoothing; every r uses "
                     "unsmoothed values. RFX is paired with MEF2 because RFX minus MEF2 tracks Cadm1 minus Cadm2 RNA better than RFX minus POU in 12 of 15 within subtypes. The motif scores and the chromVAR PC share fragments, so their agreement is not independent; RNA "
                     "against motifs is.\nSELECTION. Only regions confined to the subtype "
                     "on half A: at least 2x enriched in it and more open in it than in every other subtype taken one at a time (the label's "
                     "'subtype log2' and 'next' give the same comparison on half B). Among those, HOUND's prediction with its RNA-depth term and each animal's offset removed (16 demultiplexed animals; nuclei "
                     "without an animal call grouped per pool), ranked by its predicted range plus the half-A Poisson score z of that prediction "
                     "beyond the region's own depth curve. Observed data alone cannot find these one region at a time.\nHOW TO READ the "
                     "rectangle: each column is one nucleus of the subtype, sorted by HOUND from low (left) to high (right); a black tick means "
                     "that nucleus has a fragment in the peak. If HOUND is right, ticks pile up on the right; the percentages give the share of "
                     "nuclei with a fragment in each third. The animal row shows the ordering is not one animal or pool.\nDETECTION CURVE: "
                     "half B (never used to select) in fifths of HOUND, black with 95% intervals; HOUND's expected curve rescaled to the observed "
                     f"mean (orange; its per-region total runs low, so only the shape is compared); one line per animal with >= {MIN_ANIMAL_NUCLEI} "
                     "nuclei, in thirds.\nNEAREST GENE (last two maps of each pick): that gene's RNA in this subtype, measured and ALRA, one colour scale; an annotation, not a regulatory link.\nPROGRAM: scHPF splits each nucleus's RNA into 27 gene programs; HOUND reads the region's DNA to get one coefficient per program, and its prediction is the weighted sum "
                     "of a nucleus's program usages. The panel shows the program that moves HOUND's prediction most for this peak inside the "
                     "subtype, named by its top genes; + means the peak opens as the program rises.", fontsize=10, width=220, y=-.008)
        _emit(fig, fig_dir or Path(p['figures']) / 'within_subtype', f"alt3_within_{name.replace(':', '_')}", show)

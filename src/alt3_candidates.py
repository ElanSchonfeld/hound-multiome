"""ALT3 candidate regions (config: configs/alt3_candidates.json; notebook 02, section "ALT3 candidate regions")."""
from pathlib import Path
import atexit, hashlib, json, os, shutil, subprocess, sys, importlib.util
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PGT = ROOT / 'cache/pygenometracks_env/bin/pyGenomeTracks'
TABIX = '/HOUND_BIN/tabix'
FRAG = ROOT / 'data/processed/atac_v1'
PEAKS = ROOT / 'data/processed/atac_v1/common_peaks.bed'
GTF = ROOT / 'data/reference/gencode.vM25.annotation.gtf'
TMP = ROOT / 'cache/alt3_tracks' / f'pid{os.getpid()}'   # per process: two renders sharing files swapped browsers
atexit.register(shutil.rmtree, TMP, ignore_errors=True)
FONT = {'font.size': 13, 'axes.titlesize': 14, 'axes.labelsize': 13, 'xtick.labelsize': 13,
        'ytick.labelsize': 13, 'legend.fontsize': 13}


def _import(path, argv):
    keep = sys.argv; sys.argv = argv
    try:
        sp = importlib.util.spec_from_file_location(path.stem, path)
        m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    finally:
        sys.argv = keep
    return m


def identity(p):
    """Parameters AND the computing code, so an edit to either never reuses a stale result.
    Figure code is excluded: it renders fresh from saved results every time."""
    import inspect
    code = ''.join(inspect.getsource(f) for f in (load, moran_gate, enrichment, drop_depth, score_z, animal_enrichment,
                                                   subtype_list, within_eligible, within_list, gene_table, nearest_gene, annotate, run))
    return hashlib.sha256(json.dumps(p, sort_keys=True).encode() + code.encode()).hexdigest()[:12]


def out_dir(p):
    return Path(p['output']) / identity(p)


# --------------------------------------------------------------------------- data
def load(p):
    """Fit nuclei that HOUND also predicts; thinning halves identical to 376 (thinned before subsetting)."""
    L376 = _import(ROOT / 'scripts/376_v2_local_autocorrelation.py', ['376', p['arm'], str(p['knn_k'])])
    V = L376.V
    d = V.R.restrict(V.H.load(), 'primary'); fit = np.asarray(d['ids']['fit'])
    cells = d['cells'].iloc[fit]; cid = cells.index.astype(str)
    y = d['y']['validation'].tocsr()[fit]
    rng = np.random.default_rng(p['seed']); half = y.copy(); half.data = rng.binomial(half.data, .5)
    prep = np.load(p['hound_prepared'], allow_pickle=True)
    j = pd.Index(prep['cell_ids'].astype(str)).get_indexer(cid); k = j >= 0
    H = np.load(p['hound_rates'], mmap_mode='r')
    Zh = np.asarray(V.R.design('schpf', 'intact', d)['h'], dtype=np.float64)[fit][:, :27]
    usage = np.asarray(prep['h'][j[k]], dtype=np.float64)
    r = [np.corrcoef(usage[:, c], Zh[k][:, c])[0, 1] for c in range(27)]
    assert min(r) > .999, f'HOUND rows do not match v2 scHPF factors (min r {min(r):.3f})'
    dbl = pd.read_csv(p['doublets'], sep='\t', index_col=0)
    peaks = pd.read_csv(p['peaks'])
    assert (peaks.region.to_numpy() == np.arange(y.shape[1])).all(), 'fold-4 peak table out of order'
    D = dict(L376=L376, cid=cid[k].to_numpy(), pool=np.array([c.split(':')[0] for c in cid[k]]), sub=cells.primary_subtype.to_numpy()[k],
             animal=dbl.animal.reindex(cid[k]).to_numpy(), lib=cells.atac_fragments.to_numpy(float)[k],
             Y=np.asarray(y[k].todense(), dtype=np.float32),
             A=np.asarray(half[k].todense(), dtype=np.float32),
             B=np.asarray((y - half)[k].todense(), dtype=np.float32),
             Zh=Zh[k], h=usage, LH=np.log(np.maximum(np.asarray(H[j[k]], dtype=np.float64), 1e-30)),
             peaks=peaks, n_fit=len(fit))
    D['L'] = np.log(np.maximum(D['lib'], 1))
    D['batch'] = np.where(pd.notna(D['animal']), D['animal'].astype(str), np.char.add(D['pool'].astype(str), '_unassigned'))
    return D


# --------------------------------------------------------------------------- statistics
def moran_gate(D, k):
    """376's Moran z on half A, on the kNN graph of the 27 scHPF factors, for these nuclei. Also returns the
    centred half-A Pearson residuals, whose per-subtype mean is ALT2's observed ranking score."""
    L = D['L376']; A = D['A'].astype(np.float64)
    dep = A.sum(1); rate = A.sum(0) / dep.sum()
    R = L.residuals(A, dep, rate); R -= R.mean(0, keepdims=True)
    W = L.knn_weights(D['Zh'], k)
    return L.moran_z(R, W, *L.moran_constants(W))[1], R.astype(np.float32)


def enrichment(X, m):
    """Pooled log2 (O+.5)/(E+.5) of nuclei m; E from each nucleus's depth and the overall region rate."""
    dep = X.sum(1); rate = X.sum(0) / max(dep.sum(), 1e-9)
    return np.log2((X[m].sum(0) + .5) / (dep[m].sum() * rate + .5))


def drop_depth(P, rdep, lab, batch=None):
    """Remove the linear RNA-depth term, and with batch each animal's offset, from a predictor within each group.
    Without the animal offsets HOUND's within-subtype direction separates the DA2 and DA3 pools (median AUC 0.81),
    so a high-vs-low contrast would partly compare pools. batch: the demultiplexed animal, or '<pool>_unassigned'."""
    P = P.copy()
    for g in np.unique(lab):
        m = lab == g; X = np.c_[np.ones(m.sum()), rdep[m]]
        if batch is not None:
            levels = sorted(set(batch[m]))[1:]
            if levels:
                X = np.c_[X, np.stack([batch[m] == v for v in levels], 1)]
        b, *_ = np.linalg.lstsq(X, P[m], rcond=None); P[m] -= X @ b
    return P


def score_z(Y, X, l, it=12, ridge=1.0):
    """Per column: Poisson y ~ exp(a + b l) (own intercept and log-depth slope), then the efficient score z
    for predictor X beyond (1, l). Calibrated: a mismatched region's predictor scores median 0."""
    l = l - l.mean(); Y = Y.astype(np.float64); X = X.astype(np.float64)
    a = np.log(Y.mean(0) + 1e-6); b = np.zeros(Y.shape[1])
    for _ in range(it):
        mu = np.exp(a[None] + l[:, None] * b[None])
        g0 = (Y - mu).sum(0); g1 = (l[:, None] * (Y - mu)).sum(0) - ridge * b
        s0 = mu.sum(0); s1 = (l[:, None] * mu).sum(0); s2 = (l[:, None] ** 2 * mu).sum(0) + ridge
        det = s0 * s2 - s1 ** 2
        a += (s2 * g0 - s1 * g1) / det; b += (s0 * g1 - s1 * g0) / det
    mu = np.exp(a[None] + l[:, None] * b[None])
    s0 = mu.sum(0); s1 = (l[:, None] * mu).sum(0); s2 = (l[:, None] ** 2 * mu).sum(0)
    t0 = (X * mu).sum(0); t1 = (l[:, None] * X * mu).sum(0); det = s0 * s2 - s1 ** 2
    Xt = X - ((s2 * t0 - s1 * t1) / det)[None] - l[:, None] * ((s0 * t1 - s1 * t0) / det)[None]
    z = (Xt * (Y - mu)).sum(0) / np.sqrt(np.maximum((Xt ** 2 * mu).sum(0), 1e-12))
    z[Y.sum(0) < 3] = 0
    return z


def animal_enrichment(D, m_target, cols, p):
    """animals x cols: half-B log2 enrichment of target nuclei within each animal, own-animal expectation."""
    out, names = [], []
    for a in sorted(pd.unique(D['animal'][pd.notna(D['animal'])])):
        ma = D['animal'] == a; mt = ma & m_target
        if mt.sum() < p['min_animal_target']:
            continue
        Ba = D['B'][ma][:, cols]; dep = D['B'][ma].sum(1)
        rate = Ba.sum(0) / dep.sum()
        out.append(np.log2((D['B'][mt][:, cols].sum(0) + .5) / (dep[mt[ma]].sum() * rate + .5))); names.append(a)
    return np.array(out).reshape(len(names), len(cols)), names


# --------------------------------------------------------------------------- the two lists
def subtype_list(D, gate, p):
    sub, B = D['sub'], D['B']
    groups = [g for g in np.unique(sub) if (sub == g).sum() >= p['min_subtype_nuclei']]
    MU = np.exp(D['LH'])
    tot = D['Y'].sum(0); order = np.argsort(tot); rank = np.empty_like(order); rank[order] = np.arange(len(order))
    eB_all = {g: enrichment(B, sub == g) for g in groups}
    G = np.where(gate)[0]; rows, per_animal = [], []
    for g in groups:
        m = sub == g
        eA = enrichment(D['A'], m)
        alt2 = D['_resid_A'][m].mean(0)                     # ALT2's observed score, unchanged
        pred = np.log2(MU[m].mean(0) / MU.mean(0))
        rules = {'subtype': pd.Series(alt2[G]).rank().to_numpy() + pd.Series(pred[G]).rank().to_numpy(),
                 'alt2_only': alt2[G]}                       # comparator: ALT2's ranking on the same nuclei and halves
        for label, score in rules.items():
          top = G[np.argsort(-score)[:p['n_subtype']]]
          nulls = [np.random.default_rng(int(r)).choice(order[max(rank[r] - p['null_window'], 0):rank[r] + p['null_window']],
                                                        p['null_draws'], replace=False) for r in top]
          S, names = animal_enrichment(D, m, np.r_[top, np.concatenate(nulls)], p)
          for i, r in enumerate(top):
            comp = {h: eB_all[h][r] for h in groups if h != g}
            ch = max(comp, key=comp.get)
            row = dict(list=label, target=g, region=int(r), nuclei=int(m.sum()), moran_z_A=float(D['_gate_z'][r]),
                       alt2_score_A=float(alt2[r]), obs_log2_A=eA[r], hound_pred_log2=pred[r], obs_log2_B=eB_all[g][r],
                       strongest_competitor=ch, competitor_log2_B=comp[ch], margin_log2_B=eB_all[g][r] - comp[ch],
                       penetrance_target=float((D['Y'][m, r] > 0).mean()),
                       penetrance_rest=float((D['Y'][~m, r] > 0).mean()), n_animals=len(names))
            if len(names) >= p['min_animals']:
                s = S[:, i]; ns = S[:, len(top) + p['null_draws'] * i: len(top) + p['null_draws'] * (i + 1)]
                row.update(animals_enriched=float((s > 0).mean()), animal_mean_log2=float(s.mean()),
                           null_animals_enriched=float((ns > 0).mean()),
                           animal_pct_vs_null=float((ns.mean(0) < s.mean()).mean()))
                per_animal += [dict(list=label, target=g, region=int(r), animal=a, value=float(v))
                               for a, v in zip(names, s)]
            rows.append(row)
    R = pd.DataFrame(rows); PA = pd.DataFrame(per_animal)
    return R[R['list'].eq('subtype')], PA[PA['list'].eq('subtype')], R[R['list'].eq('alt2_only')]


def within_eligible(D, p):
    """Regions confined to each subtype on half A: enough fragments inside it, enriched in it at least
    2**within_min_enrichment_log2-fold, and above every other subtype individually (never a pooled rest) by
    within_min_margin_log2. User, 2026-11-01: "many of the within subtype ones arent confined within the subtype";
    without this gate 44 of 60 picks were more open in another subtype than in their own (half B)."""
    sub = D['sub']
    comp_groups = [g for g in np.unique(sub) if (sub == g).sum() >= p['min_subtype_nuclei']]
    eA = {g: enrichment(D['A'], sub == g) for g in comp_groups}
    out = {}
    for g in [g for g in np.unique(sub) if (sub == g).sum() >= p['min_within_nuclei']]:
        e = eA[g] if g in eA else enrichment(D['A'], sub == g)
        comp = np.max([eA[h] for h in comp_groups if h != g], 0)
        ok = ((D['Y'][sub == g].sum(0) >= p['min_within_fragments']) & (e >= p['within_min_enrichment_log2'])
              & (e - comp > p['within_min_margin_log2']))
        out[g] = np.where(ok)[0]
    return out


def within_list(D, p):
    sub, rdep = D['sub'], D['h'][:, 27]
    P = drop_depth(D['LH'], rdep, sub, D['batch']).astype(np.float32)
    E = within_eligible(D, p)
    comp_groups = [g for g in np.unique(sub) if (sub == g).sum() >= p['min_subtype_nuclei']]
    eB_all = {g: enrichment(D['B'], sub == g) for g in comp_groups}
    rows, per_animal, members, setlevel = [], [], {}, []
    for g in E:
        m = np.where(sub == g)[0]
        elig = E[g]; eAg = enrichment(D['A'], sub == g)
        eBg_all = eB_all[g] if g in eB_all else enrichment(D['B'], sub == g)
        zA = score_z(D['A'][m][:, elig], P[m][:, elig], D['L'][m])
        rng_ = P[m][:, elig].std(0)
        ok = zA > 0
        score = np.where(ok, pd.Series(zA).rank().to_numpy() + pd.Series(rng_).rank().to_numpy(), -np.inf)
        pick = np.argsort(-score)[:p['n_within']]; pick = pick[np.isfinite(score[pick])]
        top = elig[pick]
        zB_all = score_z(D['B'][m][:, elig], P[m][:, elig], D['L'][m])
        draws = np.random.default_rng(p['seed']).choice(len(elig), (1000, len(pick)), replace=True)
        setlevel.append(dict(target=g, picks_mean_zB=float(zB_all[pick].mean()),
                             random_mean_zB=float(zB_all[draws].mean(1).mean()),
                             pct_vs_random=float((zB_all[draws].mean(1) < zB_all[pick].mean()).mean()),
                             eligible=len(elig), gated_positive_A=int(ok.sum())))
        q = 1 / 3
        for i, r in zip(pick, top):
            pr = P[m, r]; hi = m[pr >= np.quantile(pr, 1 - q)]; lo = m[pr <= np.quantile(pr, q)]
            def fold(X):
                dep = X.sum(1)
                return float(np.log2(((X[hi, r].sum() + .5) / dep[hi].sum()) / ((X[lo, r].sum() + .5) / dep[lo].sum())))
            mu = np.exp(D['LH'][:, r])
            comp = {h: eB_all[h][r] for h in comp_groups if h != g}; ch = max(comp, key=comp.get)
            eBg = eBg_all[r]
            row = dict(list='within', target=g, region=int(r), nuclei=len(m), score_z_A=float(zA[i]),
                       obs_log2_A=float(eAg[r]), obs_log2_B=float(eBg),
                       strongest_competitor=ch, competitor_log2_B=float(comp[ch]), margin_log2_B=float(eBg - comp[ch]),
                       penetrance_target=float((D['Y'][m, r] > 0).mean()),
                       penetrance_rest=float((D['Y'][sub != g, r] > 0).mean()),
                       score_z_B=float(zB_all[i]), hound_pred_range=float(rng_[i]),
                       hound_pred_log2_hi_lo=float(np.log2(mu[hi].mean() / mu[lo].mean())),
                       obs_log2_hi_lo_A=fold(D['A']), obs_log2_hi_lo_B=fold(D['B']),
                       penetrance_hi=float((D['Y'][hi, r] > 0).mean()), penetrance_lo=float((D['Y'][lo, r] > 0).mean()))
            zs = []
            for a in sorted(pd.unique(D['animal'][m][pd.notna(D['animal'][m])])):
                ma = m[D['animal'][m] == a]
                if len(ma) < p['min_animal_target'] or D['B'][ma, r].sum() < 3:   # score_z is exactly 0 below 3
                    continue
                z = float(score_z(D['B'][ma][:, [r]], P[ma][:, [r]], D['L'][ma])[0]); zs.append(z)
                per_animal.append(dict(list='within', target=g, region=int(r), animal=a, value=z))
            row.update(n_animals=len(zs), animals_same_sign=float(np.mean(np.array(zs) > 0)) if zs else np.nan)
            rows.append(row)
            members[f'within_{g}_{r}'] = (hi, lo)
    return pd.DataFrame(rows), pd.DataFrame(per_animal), pd.DataFrame(setlevel), members


# --------------------------------------------------------------------------- annotation
def gene_table():
    rows = []
    with GTF.open() as fh:
        for line in fh:
            if line.startswith('#'):
                continue
            f = line.split('\t')
            if f[2] != 'gene':
                continue
            name = f[8].split('gene_name "')[1].split('"')[0]; kind = f[8].split('gene_type "')[1].split('"')[0]
            rows.append((f[0], int(f[3]) - 1, int(f[4]), f[6], name, kind))
    return pd.DataFrame(rows, columns=['chrom', 'start', 'end', 'strand', 'gene', 'type'])


def nearest_gene(genes, chrom, s, e):
    """Nearest protein-coding gene: overlapping gene body, else nearest TSS. Predicted Gm genes and other
    non-coding records are left to the browser's gene track. An annotation, not a regulatory link."""
    gc = genes[(genes.chrom == chrom) & genes.type.eq('protein_coding')]
    over = gc[(gc.start < e) & (gc.end > s)]
    if len(over):
        return over.gene.iloc[0], 0.0
    tss = np.where(gc.strand == '+', gc.start, gc.end)
    i = np.argmin(np.abs(tss - (s + e) / 2))
    return gc.gene.iloc[i], abs(tss[i] - (s + e) / 2) / 1e3


def annotate(cand, peaks, flank):
    genes = gene_table(); pk = peaks.set_index('region').loc[cand.region]
    cand = cand.assign(chrom=pk.chrom.to_numpy(), start=pk.start.to_numpy(), end=pk.end.to_numpy(), peak=pk.peak.to_numpy())
    assert (cand.peak == cand.chrom + ':' + cand.start.astype(str) + '-' + cand.end.astype(str)).all()
    ng = [nearest_gene(genes, c, s, e) for c, s, e in zip(cand.chrom, cand.start, cand.end)]
    cand['nearest_gene'] = [g for g, _ in ng]; cand['gene_distance_kb'] = [round(x, 1) for _, x in ng]
    cand['ucsc'] = [f'https://genome.ucsc.edu/cgi-bin/hgTracks?db=mm10&position={c}%3A{s - flank + 1}-{e + flank}'
                    f'&highlight=mm10.{c}%3A{s + 1}-{e}' for c, s, e in zip(cand.chrom, cand.start, cand.end)]
    return cand


# --------------------------------------------------------------------------- browser
def coverage(chrom, s0, e0, groups, lib, bin_bp):
    """Measured fragment coverage per group, per million library fragments of that group."""
    nb = (e0 - s0) // bin_bp + 1; acc = {g: np.zeros(nb) for g in lib}
    for smpl in ('da2', 'da3'):
        pr = subprocess.run([TABIX, str(FRAG / f'{smpl}_primary_fragments.tsv.gz'), f'{chrom}:{s0 + 1}-{e0}'],
                            capture_output=True, text=True, check=True)
        for line in pr.stdout.splitlines():
            c = line.split('\t'); g = groups.get(f'{smpl}:{c[3]}')
            if g is None:
                continue
            a_, b_ = max(int(c[1]), s0), min(int(c[2]), e0)
            acc[g][(a_ - s0) // bin_bp:(b_ - s0) // bin_bp + 1] += 1
    return {g: [(s0 + i * bin_bp, s0 + (i + 1) * bin_bp, v) for i, v in enumerate(acc[g] / lib[g] * 1e6) if v > 0]
            for g in lib}


GTF_SPLIT = Path('/HOUND_DATA/_caches/gencode_vM25_by_chrom')


def gene_models(chrom, s0, e0):
    """Every GTF line of every gene overlapping the window. Passing only overlapping lines drops exons
    outside the window and pyGenomeTracks then draws a long intron as one exon."""
    if not (GTF_SPLIT / 'complete').exists():
        GTF_SPLIT.mkdir(parents=True, exist_ok=True); fh = {}
        with GTF.open() as src:
            for line in src:
                if line.startswith('#'):
                    continue
                c = line.split('\t', 1)[0]
                if c not in fh:
                    fh[c] = (GTF_SPLIT / f'{c}.gtf').open('w')
                fh[c].write(line)
        for f in fh.values():
            f.close()
        (GTF_SPLIT / 'complete').touch()
    f = GTF_SPLIT / f'{chrom}.gtf'
    lines = f.read_text().splitlines(True) if f.exists() else []
    gid = lambda l: l.split('gene_id "', 1)[1].split('"', 1)[0]
    keep = {gid(l) for l in lines if l.split('\t')[2] == 'gene' and int(l.split('\t')[3]) - 1 < e0 and int(l.split('\t')[4]) > s0}
    return [l for l in lines if gid(l) in keep]


def track_png(chrom, s0, e0, peak, cov, out, compact=False):
    """pyGenomeTracks in its isolated environment (as 621), fonts at the figure rule. Both coverage tracks share
    a y-axis (0 to a rounded max, drawn at the left) and name its unit in the title; a scale bar replaces the
    crowded x-axis. The max is rounded up to a short number so the left-margin label is not clipped."""
    TMP.mkdir(parents=True, exist_ok=True)
    vals = [t[2] for v in cov.values() for t in v]; want = (max(vals) if vals else 1.0) * 1.05
    mag = 10 ** np.floor(np.log10(want))
    top = mag * next(s for s in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if s * mag >= want)
    blocks = []
    for (gname, col) in zip(cov, ['#c0392b', '#2471a3']):
        safe = gname.replace(' ', '_').replace(':', '_')
        bg = TMP / f'{safe}.bedgraph'
        bg.write_text(''.join(f'{chrom}\t{st}\t{en}\t{v:.4f}\n' for st, en, v in cov[gname]))
        blocks.append(f'[{safe}]\nfile = {bg.name}\nfile_type = bedgraph\nheight = {3.2 if compact else 4.5}\ncolor = {col}\n'
                      f'min_value = 0\nmax_value = {top:g}\ntype = fill\nshow_data_range = true\n'
                      f'title = {gname}\n    fragments per million\n    per 25 bp bin\nfontsize = 17\n\n'
                      '[spacer]\nheight = 0.4\n\n')
    pks = pd.read_csv(PEAKS, sep='\t', header=None, usecols=[0, 1, 2], names=['chrom', 'start', 'end'])
    pks[(pks.chrom == chrom) & (pks.end > s0) & (pks.start < e0)].to_csv(TMP / 'peaks.bed', sep='\t', header=False, index=False)
    blocks.append(f'[peaks]\nfile = peaks.bed\nfile_type = bed\nheight = {1.0 if compact else 0.9}\n'
                  'color = #555555\n'
                  'display = collapsed\ntitle = peaks\nfontsize = 17\n\n')
    (TMP / 'genes.gtf').write_text(''.join(gene_models(chrom, s0, e0)))
    if (TMP / 'genes.gtf').stat().st_size:
        blocks.append(f'[genes]\nfile = genes.gtf\nfile_type = gtf\nheight = {1.8 if compact else 3.2}\n'
                      'prefered_name = gene_name\n'
                      'merge_transcripts = true\nstyle = UCSC\nfontsize = 17\ncolor = #2d6a4f\n'
                      'all_labels_inside = true\nlabels_in_margin = true\ntitle = genes\n\n')
    (TMP / 'hl.bed').write_text(f'{chrom}\t{peak[0]}\t{peak[1]}\t#f1c40f\n')
    blocks.append('[vhighlight]\nfile = hl.bed\ntype = vhighlight\n\n'
                  f'[scale bar]\nfile_type = scalebar\nheight = {1.0 if compact else 1.5}\n'
                  'fontsize = 17\nwhere = right\n')
    (TMP / 'tracks.ini').write_text(''.join(blocks))
    if out.exists():
        out.unlink()
    r = subprocess.run([str(PGT), '--tracks', 'tracks.ini', '--region', f'{chrom}:{s0}-{e0}', '-o', str(out.resolve()),
                        '--width', '30', '--dpi', '200', '--trackLabelFraction', '0.24', '--fontSize', '17'],
                       cwd=TMP, capture_output=True, text=True)
    assert out.exists(), r.stderr[-500:]


def gene_tag(row):
    d = row['gene_distance_kb']
    return f"{row['nearest_gene']} (inside)" if d == 0 else f"{row['nearest_gene']} ({d:.0f} kb)"


def browser_image(od, row, p, compact=False, cells=None):
    """Render the browser for one candidate fresh from fragments; returns (image, group names).
    subtype list: target vs all other nuclei. within list: HOUND-high vs HOUND-low third inside the subtype."""
    import matplotlib.image as mpimg
    cells = pd.read_csv(od / 'cells.csv', index_col=0) if cells is None else cells
    if row['list'] == 'subtype':
        lab = np.where(cells.subtype.eq(row['target']), row['target'], 'all other nuclei')
        groups = dict(zip(cells.index, lab)); names = [row['target'], 'all other nuclei']
    else:
        mem = np.load(od / 'within_members.npz')
        hi, lo = mem[f"within_{row['target']}_{row['region']}_hi"], mem[f"within_{row['target']}_{row['region']}_lo"]
        hn, ln = f"{row['target']} HOUND-high third", f"{row['target']} HOUND-low third"
        groups = {**{c: hn for c in cells.index[hi]}, **{c: ln for c in cells.index[lo]}}; names = [hn, ln]
    lib = {g: cells.lib[[groups.get(c) == g for c in cells.index]].sum() for g in names}
    s0, e0 = int(row['start']) - p['flank_kb'] * 1000, int(row['end']) + p['flank_kb'] * 1000
    png = TMP / 'browser.png'
    track_png(row['chrom'], s0, e0, (int(row['start']), int(row['end'])),
              coverage(row['chrom'], s0, e0, groups, lib, p['bin_bp']), png, compact=compact)
    return mpimg.imread(png), names


def animal_figure(od):
    import matplotlib.pyplot as plt
    c = pd.read_csv(od / 'candidates.csv'); s = c[c['list'].eq('subtype')].dropna(subset=['animals_enriched'])
    w = c[c['list'].eq('within')]; sl = pd.read_csv(od / 'within_setlevel.csv')
    with plt.rc_context(FONT):
        fig, ax = plt.subplots(2, 1, figsize=(10, 10))
        bins = np.linspace(0, 1, 11)
        ax[0].hist(s.null_animals_enriched, bins, color='#bbbbbb', label='matched random regions (mean per pick)')
        ax[0].hist(s.animals_enriched, bins, color='#c0392b', alpha=.75, label='subtype picks')
        ax[0].set_xlabel('fraction of animals where the target is enriched (held-out half B)')
        ax[0].set_ylabel('picks'); ax[0].set_title('Subtype list: does each pick hold up animal by animal?', loc='left')
        ax[0].legend(loc='upper left', frameon=False)
        ax[1].bar(np.arange(len(sl)) - .2, sl.random_mean_zB, .4, color='#bbbbbb', label='random eligible regions')
        ax[1].bar(np.arange(len(sl)) + .2, sl.picks_mean_zB, .4, color='#2471a3', label='within picks')
        ax[1].set_xticks(np.arange(len(sl))); ax[1].set_xticklabels([t.split(':')[1] for t in sl.target], rotation=60, ha='right')
        ax[1].set_ylabel('mean held-out score z'); ax[1].axhline(0, color='k', lw=.8)
        ax[1].set_title('Within list: HOUND direction confirmed on half B, per subtype', loc='left')
        ax[1].legend(loc='upper left', frameon=False)
        fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- run
def run(p):
    od = out_dir(p)
    if (od / 'complete.json').exists():
        return od
    od.mkdir(parents=True, exist_ok=True); (od / 'parameters.json').write_text(json.dumps(p, indent=1))
    D = load(p); print(f"nuclei {len(D['cid'])} of {D['n_fit']} fit (HOUND rows), regions {D['Y'].shape[1]}", flush=True)
    D['_gate_z'], D['_resid_A'] = moran_gate(D, p['knn_k']); gate = D['_gate_z'] >= p['gate_z']
    print(f'gate: {gate.sum()} regions with Moran z >= {p["gate_z"]} on half A', flush=True)
    st, st_an, alt2 = subtype_list(D, gate, p)
    alt2.to_csv(od / 'alt2_only_comparator.csv', index=False)
    wi, wi_an, setlevel, members = within_list(D, p)
    cand = annotate(pd.concat([st, wi], ignore_index=True), D['peaks'], p['flank_kb'] * 1000)
    cand.to_csv(od / 'candidates.csv', index=False)
    pd.concat([st_an, wi_an]).to_csv(od / 'per_animal.csv', index=False); setlevel.to_csv(od / 'within_setlevel.csv', index=False)
    cand.assign(name=cand['list'] + '|' + cand.target + '|' + cand.nearest_gene)[['chrom', 'start', 'end', 'name']].to_csv(
        od / 'candidates.bed', sep='\t', header=False, index=False)
    pd.DataFrame({'subtype': D['sub'], 'lib': D['lib']}, index=D['cid']).to_csv(od / 'cells.csv')
    np.savez_compressed(od / 'within_members.npz', **{f'{k}_hi': v[0] for k, v in members.items()},
                        **{f'{k}_lo': v[1] for k, v in members.items()})
    def sub_summary(t):
        s = t.dropna(subset=['animals_enriched'])
        return dict(picks=len(t), with_animal_check=len(s), animals_enriched=s.animals_enriched.mean(),
                    null_animals_enriched=s.null_animals_enriched.mean(),
                    beat_95pct_of_matched=float((s.animal_pct_vs_null >= .95).mean()),
                    heldout_log2=t.obs_log2_B.mean(), above_strongest_competitor=float((t.margin_log2_B > 0).mean()),
                    penetrance_target=t.penetrance_target.mean(), penetrance_rest=t.penetrance_rest.mean())
    summary = dict(nuclei=len(D['cid']), gated=int(gate.sum()),
                   subtype=sub_summary(st), subtype_alt2_only=sub_summary(alt2),
                   overlap_with_alt2_only=float(np.mean([(g, r) in set(zip(alt2.target, alt2.region))
                                                         for g, r in zip(st.target, st.region)])),
                   within=dict(picks=len(wi), heldout_z_mean=wi.score_z_B.mean(), heldout_z_positive=float((wi.score_z_B > 0).mean()),
                               random_z_mean=setlevel.random_mean_zB.mean(), subtypes_above_95pct=int((setlevel.pct_vs_random >= .95).sum()),
                               subtypes=len(setlevel), animals_same_sign=wi.animals_same_sign.mean(),
                               obs_hi_lo_B=wi.obs_log2_hi_lo_B.mean(), pred_hi_lo=wi.hound_pred_log2_hi_lo.mean(),
                               heldout_log2=wi.obs_log2_B.mean(), above_strongest_competitor=float((wi.margin_log2_B > 0).mean())))
    (od / 'summary.json').write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=float), flush=True)
    (od / 'complete.json').write_text(json.dumps({'identity': identity(p)}))
    return od

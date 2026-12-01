"""Subtype-resolved summits that the family-level peak universe never contained, called per fold on training animals."""
from pathlib import Path
import json, os, runpy, sys
os.environ.setdefault('RAYON_NUM_THREADS', '4')
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = Path('/HOUND_DATA/cross_species')
OUT = DATA / 'subtype_summits/v1'; HOUND_OUT = DATA / 'hound_subtype_summits/v1'
ATAC = ROOT / 'data/processed/atac_v1'
P = json.loads((ROOT / 'configs/alt5_candidates.json').read_text())
FOLDS = json.loads((ROOT / 'runs/ALT3_LEAVE_ANIMALS_OUT/folds.json').read_text())
MIN_DIST = 150


def borzoi_folds(frame, bed):
    """script 570's folds(), copied verbatim (570 imports pysam, absent from the snapATAC2 env): a window gets a Borzoi
    fold only if it lies entirely inside that fold's merged sequences, else 'unassigned'."""
    labels = np.full(len(frame), 'unassigned', object); hits = np.zeros(len(frame), int)
    for (chrom, fold), part in bed.groupby(['chrom', 'fold']):
        merged = []
        for start, end in part.sort_values('start')[['start', 'end']].itertuples(index=False, name=None):
            if merged and start <= merged[-1][1]: merged[-1][1] = max(end, merged[-1][1])
            else: merged.append([start, end])
        regions = np.asarray(merged); ix = np.flatnonzero(frame.chrom.eq(chrom))
        q = frame.iloc[ix]; j = np.searchsorted(regions[:, 0], q.start, side='right') - 1
        good = (j >= 0) & (regions[np.maximum(j, 0), 1] >= q.end.to_numpy())
        labels[ix[good]] = fold; hits[ix[good]] += 1
    assert hits.max() <= 1
    return labels


def cohort():
    """HOUND cohort nuclei (doublets and v2 test nuclei already excluded) with sample, subtype, animal, fold."""
    prep = np.load(P['hound_prepared'], allow_pickle=True); pid = prep['cell_ids'].astype(str)
    dbl = pd.read_csv(P['doublets'], sep='\t', index_col=0)
    c = pd.DataFrame(index=pd.Index(pid, name='nucleus'))
    c['sample'] = [x.split(':')[0] for x in pid]; c['subtype'] = dbl.primary_subtype.reindex(pid).to_numpy()
    c['animal'] = dbl.animal.reindex(pid).to_numpy()
    c['fold'] = [FOLDS.get(a, -1) if isinstance(a, str) else -1 for a in c.animal]
    assert c.subtype.notna().all()
    return c


def call(only_fold=None, only_sample=None):
    """One process per (fold, sample) is safest: snapATAC2's MACS3 worker pool lost its temp folder on the external
    drive on the second call of a loop, so temp files go to local scratch."""
    import snapatac2 as snap, polars as pl
    c = cohort(); (OUT / 'calls').mkdir(parents=True, exist_ok=True)
    tmp = Path('/private/tmp/claude-501/macs'); tmp.mkdir(parents=True, exist_ok=True)
    for s in ['da2', 'da3']:
        if only_sample and s != only_sample: continue
        b = snap.read(ATAC / f'{s}_eligible_fragments.h5ad', backed='r'); ids = s + ':' + pd.Index(b.obs_names)
        nfrag = pd.Series(np.asarray(b.obs['n_fragment']), index=ids)
        for f in range(4):
            if only_fold is not None and f != only_fold: continue
            done = OUT / 'calls' / f'fold{f}_{s}.json'
            if done.exists(): continue
            keep = c.reindex(ids); train = keep.subtype.notna() & keep['fold'].ne(f)
            lab = np.where(train, keep.subtype.fillna('__x__'), '__x__')
            st = pd.DataFrame(dict(lab=lab, frag=nfrag.to_numpy())).query("lab != '__x__'").groupby('lab').agg(n=('frag', 'size'), frag=('frag', 'sum'))
            groups = set(st.index[(st.n >= 30) & (st.frag >= 100000)])
            print('MACS3', s, 'fold', f, len(groups), 'subtypes', flush=True)
            # snapATAC2 2.9.0's `selections` silently returns nothing, so every group is called and unsupported ones dropped
            res = snap.tl.macs3(b, groupby=[str(x) for x in lab], qvalue=.01, shift=-100, extsize=200,
                                blacklist=ROOT / 'data/reference/mm10-blacklist.v2.bed.gz', tempdir=tmp, inplace=False, n_jobs=2)
            mapping = {}
            assert set(res) >= groups, 'MACS3 returned no calls for some supported subtypes'
            for name, frame in res.items():
                if name not in groups: continue
                fn = f"fold{f}_{s}_{name.replace(':', '_')}.parquet"; frame.write_parquet(OUT / 'calls' / fn); mapping[name] = fn
            done.write_text(json.dumps(dict(groups=mapping, support=st.reset_index().to_dict('records')), indent=1))
        b.close()


def windows():
    import snapatac2 as snap, polars as pl
    gen = ROOT / 'data/processed/baseline_v2/borzoi_v1/rna_genomic_v1'
    man = pd.read_csv(gen / 'peak_manifest.csv.gz').query("cache_run == 'da2_42'")
    centres = {ch: np.sort(((g.start + g.end) // 2).to_numpy()) for ch, g in man.groupby('chrom')}
    bed = pd.read_csv(ROOT / 'vendor/borzoi_splits/sequences_mouse.bed.gz', sep='\t', names=['chrom', 'start', 'end', 'fold'])
    canonical = {f'chr{i}' for i in range(1, 20)} | {'chrX', 'chrY'}
    allw = []
    for f in range(4):
        frames = {}
        for s in ['da2', 'da3']:
            m = json.loads((OUT / 'calls' / f'fold{f}_{s}.json').read_text())['groups']
            for name, fn in m.items(): frames[f'{s}|{name}'] = pl.read_parquet(OUT / 'calls' / fn)
        merged = snap.tl.merge_peaks(frames, snap.genome.mm10, half_width=250).to_pandas()
        w = merged.Peaks.str.extract(r'(chr[^:]+):(\d+)-(\d+)'); w.columns = ['chrom', 'start', 'end']
        w[['start', 'end']] = w[['start', 'end']].astype(int); w = w[w.chrom.isin(canonical)].copy()
        src = merged.drop(columns=['Peaks']).loc[w.index]
        w['subtypes'] = [','.join(sorted({k.split('|')[1] for k, v in r.items() if v})) for _, r in src.iterrows()]
        mid = (w.start + w.end) // 2
        dist = np.array([np.abs(centres[ch][np.clip(np.searchsorted(centres[ch], x), 1, len(centres[ch]) - 1) - np.array([1, 0])] - x).min()
                         if ch in centres else 10 ** 9 for ch, x in zip(w.chrom, mid)])
        w['dist_to_universe'] = dist; w['bfold'] = borzoi_folds(w, bed)
        n0 = len(w); w = w[(w.dist_to_universe >= MIN_DIST) & ~w.bfold.isin(['fold3', 'unassigned'])]
        print(f'fold {f}: {n0} merged subtype summits, {len(w)} new (>= {MIN_DIST} bp from universe, not fold 3)', flush=True)
        w['fold_called'] = f; allw.append(w)
    W = pd.concat(allw)
    U = W.groupby(['chrom', 'start', 'end'], as_index=False).agg(bfold=('bfold', 'first'), dist_to_universe=('dist_to_universe', 'first'),
                                                                 subtypes=('subtypes', lambda v: ';'.join(v)),
                                                                 folds=('fold_called', lambda v: ','.join(map(str, sorted(set(v))))))
    for f in range(4): U[f'in_fold{f}'] = U.folds.str.split(',').apply(lambda v: str(f) in v)
    U['window'] = np.arange(len(U)); U.to_csv(OUT / 'windows.csv.gz', index=False)
    U[['chrom', 'start', 'end']].to_csv(OUT / 'windows.bed', sep='\t', header=False, index=False)
    print('union of new windows:', len(U), '| per fold:', {f: int(U[f'in_fold{f}'].sum()) for f in range(4)}, flush=True)


def count():
    import snapatac2 as snap
    from scipy import sparse
    c = cohort(); mats = []
    for s in ['da2', 'da3']:
        b = snap.read(ATAC / f'{s}_eligible_fragments.h5ad', backed='r')
        m = snap.pp.make_peak_matrix(b, peak_file=OUT / 'windows.bed', counting_strategy='fragment', chunk_size=250)
        ids = s + ':' + pd.Index(b.obs_names); X = sparse.csr_matrix(m.X[:]); b.close()
        mats.append((ids, X))
    ids = pd.Index(np.concatenate([i for i, _ in mats])); X = sparse.vstack([x for _, x in mats]).tocsr()
    r = ids.get_indexer(c.index); assert (r >= 0).all()
    sparse.save_npz(OUT / 'counts.npz', X[r]); print('counts', X[r].shape, 'nnz', X[r].nnz, flush=True)


def gate():
    """Moran z on each fold's training nuclei (full counts), as 741: the gate uses no HOUND, so HOUND only needs the
    windows that pass it somewhere."""
    from scipy import sparse
    sys.path.insert(0, str(ROOT / 'src')); import alt3_candidates as A3
    L = A3._import(ROOT / 'scripts/376_v2_local_autocorrelation.py', ['376', P['arm'], str(P['knn_k'])]); V = L.V
    d = V.R.restrict(V.H.load(), 'primary'); idx = d['cells'].index.astype(str)
    c = cohort(); rows = idx.get_indexer(c.index)
    Zh = np.asarray(V.R.design('schpf', 'intact', d)['h'], dtype=np.float64)[rows][:, :27]
    dep = np.asarray(d['y']['validation'].tocsr()[rows].sum(1)).ravel().astype(np.float64)
    X = sparse.load_npz(OUT / 'counts.npz').tocsc().astype(np.float64)
    U = pd.read_csv(OUT / 'windows.csv.gz'); fold = c['fold'].to_numpy(); Z = np.full((4, X.shape[1]), np.nan)
    for f in range(4):
        t = fold != f; W = L.knn_weights(Zh[t], P['knn_k']); K = L.moran_constants(W)
        for a in range(0, X.shape[1], 2048):
            x = X[:, a:a + 2048].toarray()[t]; rate = x.sum(0) / dep[t].sum()
            Rz = L.residuals(x, dep[t], rate); Rz -= Rz.mean(0, keepdims=True)
            Z[f, a:a + 2048] = L.moran_z(Rz, W, *K)[1]
        Z[f, ~U[f'in_fold{f}'].to_numpy()] = np.nan
    np.save(OUT / 'gate_z.npy', Z)
    U['gated_any'] = (np.nan_to_num(Z, nan=-np.inf) >= P['gate_z']).any(0); U.to_csv(OUT / 'windows.csv.gz', index=False)
    print('windows passing the gate in their own fold(s):', int(U.gated_any.sum()), 'of', len(U), flush=True)


def cores():
    import pysam
    sys.path.insert(0, str(ROOT / 'src')); from hound_shape_data import encode
    U = pd.read_csv(OUT / 'windows.csv.gz'); G = U[U.gated_any].reset_index(drop=True)
    fa = pysam.FastaFile(json.loads((ROOT / 'configs/hound_spatial_shape_data.json').read_text())['fasta'])
    co = np.stack([encode(fa.fetch(r.chrom, int(r.start), int(r.end))) for r in G.itertuples()])
    assert co.shape[1] == 501
    HOUND_OUT.mkdir(parents=True, exist_ok=True)
    np.save(HOUND_OUT / 'cores.npy', co); np.save(HOUND_OUT / 'valid.npy', (co < 4).all(1))
    G[['window', 'chrom', 'start', 'end']].to_csv(HOUND_OUT / 'peaks.csv.gz', index=False)
    print('HOUND inputs:', len(G), 'windows,', int((co < 4).all(1).sum()), 'without N', flush=True)


if __name__ == '__main__':
    assert Path('/HOUND_DATA').is_dir()
    if sys.argv[1] == 'call' and len(sys.argv) == 4: call(int(sys.argv[2]), sys.argv[3])
    else: {'call': call, 'windows': windows, 'count': count, 'gate': gate, 'cores': cores}[sys.argv[1]]()

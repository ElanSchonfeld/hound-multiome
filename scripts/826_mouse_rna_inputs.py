"""Mouse rna inputs."""
import argparse, hashlib, json, os
from collections import defaultdict
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

S = h5py.string_dtype()


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def save(value, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.pending'); tmp.write_text(json.dumps(value, indent=2) + '\n'); tmp.replace(path)


def src(cfg, rel): return Path(cfg['data_root']) / rel


def checked(cfg, entry):
    """entry: {'path': relative to data_root, 'sha256': expected}."""
    p = src(cfg, entry['path']); got = sha(p)
    assert got == entry['sha256'], f'{p} sha256 {got} differs from the config {entry["sha256"]}'
    return p


def unique_names(names):
    """anndata.utils.make_index_unique(join='-'), reimplemented so the cluster env needs no anndata."""
    idx = pd.Index(names)
    if idx.is_unique: return idx.to_numpy(dtype=object)
    values = idx.to_numpy(dtype=object).copy(); dup = idx.duplicated(keep='first'); seen = set(values); counter = defaultdict(int)
    out = values[dup]
    for i, v in enumerate(out):
        while True:
            counter[v] += 1; name = f'{v}-{counter[v]}'
            if name not in seen: seen.add(name); out[i] = name; break
    values[dup] = out; assert pd.Index(values).is_unique
    return values


def tenx(p, feature_type, barcodes):
    """Raw counts of the requested barcodes x features of one type, from a cellranger (arc) h5 (features x barcodes CSC)."""
    with h5py.File(p, 'r') as f:
        m = f['matrix']; bc = m['barcodes'][:].astype(str); ft = m['features/feature_type'][:].astype(str)
        feat = pd.DataFrame({'id': m['features/id'][:].astype(str), 'name': m['features/name'][:].astype(str), 'type': ft})
        X = sparse.csc_matrix((m['data'][:], m['indices'][:], m['indptr'][:]), shape=tuple(m['shape'][:]))
    pos = pd.Index(bc).get_indexer(barcodes); assert (pos >= 0).all(), f'{p}: {int((pos < 0).sum())} barcodes not found'
    rows = np.flatnonzero(ft == feature_type)
    Y = X[:, pos][rows].T.tocsr(); Y.sort_indices()
    assert Y.dtype.kind in 'iu' and (Y.data >= 0).all(), 'counts must be raw non-negative integers'
    return Y, feat.iloc[rows].reset_index(drop=True)


def cat(g, name, values):
    cats = np.array(sorted(set(values)), dtype=object); codes = pd.Categorical(values, categories=cats).codes.astype(np.int32)
    h = g.create_group(name); h.attrs.update({'encoding-type': 'categorical', 'encoding-version': '0.2.0', 'ordered': False})
    h.create_dataset('categories', data=cats.astype(str).astype(object), dtype=S); h.create_dataset('codes', data=codes)


def strings(g, name, values):
    d = g.create_dataset(name, data=np.asarray(values, dtype=object), dtype=S); d.attrs.update({'encoding-type': 'string-array', 'encoding-version': '0.2.0'})


def numbers(g, name, values):
    d = g.create_dataset(name, data=np.asarray(values)); d.attrs.update({'encoding-type': 'array', 'encoding-version': '0.2.0'})


def write_h5ad(path, obs, var, C):
    """anndata 0.8+ on-disk encoding with h5py only: obs, var, layers/counts CSR; no X (814 reads layers['counts'])."""
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(f'{path.name}.{os.getpid()}.pending')
    with h5py.File(tmp, 'w') as f:
        f.attrs.update({'encoding-type': 'anndata', 'encoding-version': '0.1.0'})
        o = f.create_group('obs'); cols = [c for c in obs.columns if c != 'cell']
        o.attrs.update({'_index': 'cell', 'column-order': np.array(cols, dtype=object), 'encoding-type': 'dataframe', 'encoding-version': '0.2.0'})
        strings(o, 'cell', obs.cell)
        for c in cols:
            if obs[c].dtype == object: (cat if c in ('sample', 'primary_subtype', 'hound_split') else strings)(o, c, obs[c].astype(str))
            else: numbers(o, c, obs[c].to_numpy())
        v = f.create_group('var'); v.attrs.update({'_index': '_index', 'column-order': np.array(['gene_ids', 'gene_name_10x'], dtype=object), 'encoding-type': 'dataframe', 'encoding-version': '0.2.0'})
        strings(v, '_index', var.gene); strings(v, 'gene_ids', var.gene_ids); strings(v, 'gene_name_10x', var.gene_name_10x)
        L = f.create_group('layers').create_group('counts'); L.attrs.update({'encoding-type': 'csr_matrix', 'encoding-version': '0.1.0', 'shape': np.array(C.shape)})
        L.create_dataset('data', data=C.data.astype(np.int32)); L.create_dataset('indices', data=C.indices.astype(np.int32)); L.create_dataset('indptr', data=C.indptr.astype(np.int64))
    tmp.replace(path)


def build(cfg):
    p = cfg['prepare']; out = src(cfg, cfg['inputs']['gex_h5ad'])
    a = np.load(checked(cfg, p['hound_prepared']))
    ids = a['cell_ids'].astype(str); fit, val = a['fit'], a['val']
    assert len(set(ids)) == len(ids) and len(np.intersect1d(fit, val)) == 0 and np.array_equal(np.sort(np.r_[fit, val]), np.arange(len(ids)))
    assert (len(fit), len(val)) == (p['expected_fit'], p['expected_heldout']), (len(fit), len(val))
    split = np.full(len(ids), 'fit', dtype=object); split[val] = 'heldout'
    pooled = pd.read_csv(checked(cfg, p['pooled_cells']), index_col=0)
    assert pd.Index(ids).isin(pooled.index).all(), 'a HOUND nucleus is missing from pooled/cells.csv'
    pc = pooled.loc[ids]
    assert (pc.split.to_numpy()[fit] == 'fit').all() and (pc.split.to_numpy()[val] == 'validation').all(), 'HOUND split is not pooled fit / validation'
    assert set(pc['sample']) <= set(p['tenx_h5']), f'samples {set(pc["sample"])} vs {list(p["tenx_h5"])}'
    blocks, feats = {}, {}
    for s, entry in p['tenx_h5'].items():
        rows = np.flatnonzero(pc['sample'].eq(s).to_numpy())
        Y, feat = tenx(checked(cfg, entry), p['feature_type'], pc.barcode.to_numpy()[rows]); blocks[s] = (rows, Y); feats[s] = feat
        print(f'826 {s}: {len(rows)} nuclei x {Y.shape[1]} {p["feature_type"]} features, nnz {Y.nnz:,}', flush=True)
    first = next(iter(feats.values()))
    for s, feat in feats.items(): assert feat.equals(first), f'{s} features differ from the first sample'
    assert first.id.is_unique, 'Ensembl gene ids must be unique'
    order = np.argsort(np.concatenate([r for r, _ in blocks.values()]))
    C = sparse.vstack([Y for _, Y in blocks.values()]).tocsr()[order]; C.sort_indices()
    total = np.asarray(C.sum(1)).ravel()
    diff = total - pc.rna_counts_model.to_numpy()
    assert (diff == 0).all(), f'total GEX counts differ from pooled rna_counts_model at {int((diff != 0).sum())} nuclei (max |diff| {np.abs(diff).max()})'
    obs = pd.DataFrame({'cell': ids, 'sample': pc['sample'].to_numpy(), 'barcode': pc.barcode.to_numpy(), 'primary_subtype': pc.primary_subtype.astype(str).to_numpy(),
                        'hound_split': split, 'rna_counts_model': pc.rna_counts_model.to_numpy(float), 'rna_counts_permitted': pc.rna_counts_permitted.to_numpy(float)})
    var = pd.DataFrame({'gene': unique_names(first.name), 'gene_ids': first.id.to_numpy(), 'gene_name_10x': first.name.to_numpy()})
    write_h5ad(out, obs, var, C)
    rep = {'output': str(out), 'output_sha256': sha(out), 'nuclei': len(ids), 'genes': int(C.shape[1]), 'nnz': int(C.nnz),
           'split': {k: int(v) for k, v in pd.Series(split).value_counts().items()},
           'by_sample_and_split': {f'{s}/{h}': int(n) for (s, h), n in obs.groupby(['sample', 'hound_split']).size().items()},
           'gene_names_made_unique': int((var.gene != var.gene_name_10x).sum()),
           'checks': ['config sha256 of every input', 'prepared.npz fit/val == pooled fit/validation', 'every barcode found', 'GEX features identical across samples',
                      'per-nucleus total GEX counts == pooled rna_counts_model, all nuclei, exactly'],
           'sha256': {'hound_prepared': p['hound_prepared']['sha256'], 'pooled_cells': p['pooled_cells']['sha256'], **{s: e['sha256'] for s, e in p['tenx_h5'].items()}}}
    save(rep, src(cfg, p['report'])); print('826 BUILD', json.dumps({k: rep[k] for k in ['nuclei', 'genes', 'split', 'by_sample_and_split', 'gene_names_made_unique']}), flush=True)


def check(cfg):
    """After 814 --mode mask: does the 814 mask reproduce the 205/206 mask that the 27 programs were fitted under?"""
    p = cfg['prepare']; out = Path(cfg['out_root'])
    gm = pd.read_csv(out / 'mask/gene_mask.csv.gz', keep_default_na=False)
    with h5py.File(src(cfg, cfg['inputs']['gex_h5ad']), 'r') as f:
        g = f['layers/counts']; C = sparse.csr_matrix((g['data'][:], g['indices'][:], g['indptr'][:]), shape=tuple(g.attrs['shape']))
        permitted_205 = f['obs/rna_counts_permitted'][:]; gid = f['var/gene_ids'][:].astype(str)
    assert (gm.gene_id.to_numpy() == gid).all(), 'gene_mask rows are not in h5ad var order'
    tot = np.asarray(C[:, np.flatnonzero(gm.eligible.to_numpy())].sum(1)).ravel(); diff = tot - permitted_205
    rec = p['recorded_205_mask']
    rep = {'genes': len(gm), 'eligible': int(gm.eligible.sum()), 'heldout_window_overlap': int(gm.reason.eq('heldout_window_overlap').sum()),
           'missing_coordinate': int(gm.reason.eq('missing_coordinate').sum()), 'recorded_205': rec,
           'counts_match_recorded_205': int(gm.reason.eq('heldout_window_overlap').sum()) == rec['heldout_overlap'] and int(gm.reason.eq('missing_coordinate').sum()) == rec['missing_coordinate'],
           'nuclei': len(tot), 'nuclei_permitted_total_equal_pooled_rna_counts_permitted': int((diff == 0).sum()),
           'max_abs_difference': float(np.abs(diff).max()), 'mask_sha256': sha(out / 'mask/gene_mask.csv.gz')}
    save(rep, src(cfg, p['check_report'])); print('826 CHECK', json.dumps(rep), flush=True)
    assert rep['nuclei_permitted_total_equal_pooled_rna_counts_permitted'] == len(tot), 'the 814 mask does not reproduce the 205/206 permitted library'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--config', required=True); ap.add_argument('--mode', choices=['build', 'check'], required=True)
    a = ap.parse_args(); cfg = json.loads(Path(a.config).read_text())
    build(cfg) if a.mode == 'build' else check(cfg)


if __name__ == '__main__':
    main()

"""Shared inputs of the mouse-only HOUND rebuild (scripts 831-833, configs/hound_rebuild.json, docs/hound_rebuild/plan.md)."""
from pathlib import Path
import hashlib, json, os
import numpy as np
import pandas as pd
from scipy import sparse


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def save(value, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.pending'); tmp.write_text(json.dumps(value, indent=2, default=float) + '\n'); tmp.replace(path)


def load_config(path):
    cfg = json.loads(Path(path).read_text()); cfg['_path'] = str(path); return cfg


def at(cfg, key):
    """An input path: 'data:' entries live under the mirror data root, the others under the user root."""
    v = cfg['inputs'][key]
    if v.startswith('data:'): return Path(cfg['root']) / cfg['data'] / v[5:]
    return Path(cfg['root']) / v


def out_root(cfg, rehearsal):
    o = Path(cfg['root']) / cfg['out']
    return o / 'rehearsal' if rehearsal else o


def maxrss_gb():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def manifest(cfg):
    m = pd.read_csv(at(cfg, 'peak_manifest')); m = m[m.cache_run.eq('da2_42') & m.eligible].copy()
    return m


def panels(cfg):
    m = manifest(cfg)
    return m, {s: m[m.genomic_split.eq(s)].sort_values('cache_row').reset_index(drop=True) for s in ('train', 'validation')}


def windows_table(m):
    """One row per Borzoi window of the train and fold-4 peaks (830 tables() rule): every peak of a window shares its
    input_start and output_start, the input is 524,288 bp, and a window holds one split only."""
    m = m[m.genomic_split.isin(['train', 'validation'])].sort_values('cache_row')
    w = m.groupby('window_id', sort=False).agg(chrom=('chrom', 'first'), input_start=('input_start', 'first'), input_end=('input_end', 'first'),
                                                output_start=('output_start', 'first'), split=('genomic_split', 'first'),
                                                n_input=('input_start', 'nunique'), n_output=('output_start', 'nunique'), n_split=('genomic_split', 'nunique'))
    assert (w.n_input == 1).all() and (w.n_output == 1).all() and (w.n_split == 1).all(), 'window table is not consistent'
    assert (w.input_end - w.input_start == 524288).all()
    return w.drop(columns=['n_input', 'n_output', 'n_split']).reset_index()


def reference(cfg):
    o = np.load(at(cfg, 'reference_prepared'), allow_pickle=True); head = np.load(at(cfg, 'head_inputs'), allow_pickle=True)
    ids = o['reference_cell_ids'].astype(str); fit = o['reference_fit'].astype(np.int64)
    np.testing.assert_allclose(o['reference_h'][fit], head['h'], rtol=0, atol=1e-10)
    assert len(set(ids)) == len(ids) == 3493 and len(np.unique(fit)) == len(fit) == 2878
    return o, head, ids, fit


def design(cells, fit, usage):
    """320 design(rep, 'intact', d): [usage, log permitted RNA counts], z-scored on fit; constant columns asserted absent."""
    x = np.column_stack([usage, np.log(cells.rna_counts_permitted.to_numpy(float))])
    sd = x[fit].std(0); assert (sd > 1e-12).all(), 'a constant design column would be dropped by 320'
    return (x - x[fit].mean(0)) / sd, x[fit].mean(0), sd


def usage(path, index):
    u = pd.read_csv(path, index_col=0); u.index = u.index.astype(str)
    assert set(index) <= set(u.index), 'usage file misses reference nuclei'
    return u.loc[index].to_numpy(float)


def cells_and_h(cfg, which='rebuild'):
    """Reference nuclei, fit rows, and the design h for the rebuild programs ('rebuild') or the original 27 ('original')."""
    o, head, ids, fit = reference(cfg)
    pooled = pd.read_csv(at(cfg, 'pooled_cells'), index_col=0); cells = pooled.loc[ids].copy()
    assert (cells.split.to_numpy()[fit] == 'fit').all()
    val = np.setdiff1d(np.arange(len(ids)), fit); assert (cells.split.to_numpy()[val] == 'validation').all()
    path = at(cfg, 'usage') if which == 'rebuild' else at(cfg, 'original_usage')
    h, mean, sd = design(cells, fit, usage(path, cells.index))
    if which == 'original':
        np.testing.assert_allclose(h[fit], head['h'], rtol=0, atol=1e-10, err_msg='original usages do not reproduce head_inputs h')
    else:
        assert h.shape[1] == cfg['programs_k'] + 1
    return dict(cells=cells, ids=ids, fit=fit, val=val, h=h, rna_mean=mean, rna_std=sd, head=head, ref=o,
                inputs={'usage': str(path), 'usage_sha256': sha(path)})


def counts(cfg, cells, pan):
    """Stored fragment counts, rows = reference nuclei, columns = train and fold-4 peaks in panel (cache_row) order."""
    order = pd.read_csv(at(cfg, 'da2_cells'), index_col=0).index; rows = order.get_indexer(cells.index); assert (rows >= 0).all()
    full = sparse.load_npz(at(cfg, 'da2_counts')).tocsc()
    y = {s: full[:, pan[s].cache_row.to_numpy()].tocsr()[rows] for s in ('train', 'validation')}
    return y


def theta(cfg):
    t = np.load(at(cfg, 'theta')); done = json.loads(at(cfg, 'theta_complete').read_text())
    assert sha(at(cfg, 'theta')) == done['theta_sha256'] and done['converged']
    k = int(done['k']); assert k == cfg['programs_k'] + 1 and len(t) == 1 + k + 256 + 256 * k
    return t, k


def whitening(head):
    return head['whiten_mean'], head['whiten_std'], head['whiten_P']


def check_rung0_rates(cfg, H, t, k, sample_peaks=256, seed=42):
    """KNOWN ANSWER: this design + 829's registered theta + head_inputs z_fold4 reproduce 829's registered rate matrix
    (convex_head.predict, float64 -> float32) on a seeded sample of fold-4 peaks, every panel nucleus."""
    from convex_head import predict
    q = np.load(at(cfg, 'panel_prepared'), allow_pickle=True)
    prow = pd.Index(H['ids']).get_indexer(q['cell_ids'].astype(str)); assert (prow >= 0).all()
    z4 = np.asarray(H['head']['z_fold4'], np.float64)
    saved = np.load(at(cfg, 'rung0_rates'), mmap_mode='r'); assert saved.shape == (len(prow), len(z4))
    cols = np.sort(np.random.default_rng(seed).choice(len(z4), sample_peaks, replace=False))
    mu = predict(t, k, 256, H['h'][prow], np.zeros(len(prow)), z4[cols]).astype(np.float32)
    rel = float(np.abs(mu - np.asarray(saved[:, cols])).max() / np.abs(np.asarray(saved[:, cols])).max())
    assert rel < 1e-5, ('K design does not reproduce the registered 829 rung-0 rates', rel)
    return dict(panel_nuclei=int(len(prow)), peaks=int(len(cols)), max_relative_difference=rel)

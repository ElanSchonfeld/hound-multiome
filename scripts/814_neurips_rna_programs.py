"""Neurips rna programs."""
import argparse, ast, copy, gzip, hashlib, json, os, random, re, time
from pathlib import Path
import h5py, joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn import neighbors
import igraph as ig
import schpf

HERE = Path(__file__).resolve().parent


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def save(value, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.pending'); tmp.write_text(json.dumps(value, indent=2) + '\n'); tmp.replace(path)


def dump(obj, path):
    tmp = path.with_name(f'{path.name}.{os.getpid()}.pending'); joblib.dump(obj, tmp); tmp.replace(path)


def guard(record, path):
    """195 lines 36-37: a cache directory belongs to one set of inputs and parameters."""
    if path.exists():
        assert json.loads(path.read_text()) == json.loads(json.dumps(record)), f'{path} differs: inputs or parameters changed; use a new out_root or delete {path.parent}'
    else: save(record, path)


def merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items(): out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def src(cfg, key): return Path(cfg['data_root']) / cfg['inputs'][key]


def col(f, group, name):
    x = f[group][name]
    if isinstance(x, h5py.Group):                                             # categorical
        codes = x['codes'][:]; assert (codes >= 0).all(), f'{group}/{name} has missing values'
        cats = np.array([c.decode() if isinstance(c, bytes) else str(c) for c in x['categories'][:]], dtype=object)
        return cats[codes]
    return np.array([c.decode() if isinstance(c, bytes) else c for c in x[:]], dtype=object)


def counts(cfg, rows, cols):
    """Raw integer counts of GEX rows x columns (positions) as float64 CSR."""
    with h5py.File(src(cfg, 'gex_h5ad'), 'r') as f:
        g = f['layers'][cfg['inputs']['gex_counts_layer']]; assert g.attrs['encoding-type'] == 'csr_matrix'
        X = sparse.csr_matrix((g['data'][:], g['indices'][:], g['indptr'][:]), shape=tuple(g.attrs['shape']))
    X = X[rows][:, cols].tocsr()
    assert (X.data >= 0).all() and (X.data == np.floor(X.data)).all(), 'counts must be raw non-negative integers'
    X.data = X.data.astype(np.float64); X.eliminate_zeros(); X.sort_indices()
    return X


# ---------------------------------------------------------------- mask

def overlaps(query, regions, start='start', end='end'):
    """205 lines 17-26, unchanged: any half-open overlap, including nested or overlapping reference intervals."""
    result = np.zeros(len(query), dtype=bool)
    for chrom, positions in query.groupby('chrom', sort=False).indices.items():
        ref = regions[regions.chrom.eq(chrom)].sort_values('start')
        if ref.empty: continue
        starts = ref.start.to_numpy(); ends = np.maximum.accumulate(ref.end.to_numpy())
        q = query.iloc[positions]; idx = np.searchsorted(starts, q[end].to_numpy(), side='left') - 1
        result[positions] = (idx >= 0) & (ends[np.maximum(idx, 0)] > q[start].to_numpy())
    return result


def gene_mask(records, var, bed, folds):
    """records: gene_id, chrom, start (0-based), end (half-open), one row per GTF gene record. var: GEX gene, gene_id."""
    rec = records.reset_index(drop=True).copy(); rec['overlap'] = overlaps(rec, bed[bed.fold.isin(folds)])
    per = rec.groupby('gene_id').agg(chrom=('chrom', 'first'), start=('start', 'first'), end=('end', 'first'),
                                     gtf_records=('chrom', 'size'), heldout_overlap=('overlap', 'any'))
    m = var.join(per, on='gene_id')
    m['missing_coordinate'] = m.chrom.isna(); m['heldout_overlap'] = m.heldout_overlap.fillna(False).astype(bool)
    m['gtf_records'] = m.gtf_records.fillna(0).astype(int)
    m['eligible'] = ~(m.heldout_overlap | m.missing_coordinate)
    m['reason'] = np.where(m.missing_coordinate, 'missing_coordinate', np.where(m.heldout_overlap, 'heldout_window_overlap', ''))
    return m


def mask_known_answer(folds):
    """Hand-made case. Windows are 0-based half-open; genes are GTF 1-based inclusive, converted as in 205 line 48."""
    bed = pd.DataFrame({'chrom': ['chr1', 'chr1', 'chr2'], 'start': [1000, 5000, 1000], 'end': [2000, 6000, 2000],
                        'fold': [folds[0], folds[-1], 'fold0']})
    cases = [  # name, gene_id, [(chrom, gtf_start, gtf_end)], expected eligible
        ('inside_fold3_window', 'G1', [('chr1', 1201, 1800)], False),
        ('outside_every_window', 'G2', [('chr1', 3001, 4000)], True),
        ('straddles_fold4_window_start', 'G3', [('chr1', 4901, 5100)], False),
        ('straddles_fold3_window_end', 'G4', [('chr1', 1901, 2500)], False),
        ('ends_on_base_before_window', 'G5', [('chr1', 4001, 5000)], True),
        ('starts_on_last_window_base', 'G6', [('chr1', 2000, 2500)], False),
        ('starts_on_base_after_window', 'G7', [('chr1', 2001, 2500)], True),
        ('contains_whole_window', 'G8', [('chr1', 501, 2500)], False),
        ('only_in_training_fold_window', 'G9', [('chr2', 1201, 1800)], True),
        ('other_chromosome', 'G10', [('chr3', 1201, 1800)], True),
        ('par_copies_one_overlaps', 'G11', [('chrX', 10, 20), ('chr1', 1501, 1600)], False),
        ('par_copies_none_overlaps', 'G12', [('chrX', 10, 20), ('chrY', 10, 20)], True),
        ('no_gtf_record', 'G13', [], False)]
    records = pd.DataFrame([(g, c, s - 1, e) for _, g, r, _ in cases for c, s, e in r], columns=['gene_id', 'chrom', 'start', 'end'])
    var = pd.DataFrame({'gene': [c[0] for c in cases], 'gene_id': [c[1] for c in cases]})
    got = gene_mask(records, var, bed, folds).set_index('gene').eligible
    want = pd.Series({c[0]: c[3] for c in cases})
    assert (got == want).all(), f'gene mask known answer FAILED: {got[got != want].to_dict()}'
    return {c[0]: bool(got[c[0]]) for c in cases}


def gtf_genes(p, feature):
    rows = []
    with gzip.open(p, 'rt') as f:
        for line in f:
            if line.startswith('#'): continue
            q = line.split('\t', 9)
            if q[2] != feature: continue
            gid = re.search(r'gene_id "([^"]+)"', q[8]).group(1)
            rows.append((gid.split('.')[0], gid, q[0], int(q[3]) - 1, int(q[4])))
    return pd.DataFrame(rows, columns=['gene_id', 'gene_id_versioned', 'chrom', 'start', 'end'])


def mask(cfg, out):
    m = cfg['mask']; ka = mask_known_answer(m['heldout_folds']); print('MASK known answer PASS', flush=True)
    bed = pd.read_csv(src(cfg, 'sequences_bed'), sep='\t', header=None, names=['chrom', 'start', 'end', 'fold'])
    assert set(m['heldout_folds']) <= set(bed.fold)
    with h5py.File(src(cfg, 'gex_h5ad'), 'r') as f:
        var = pd.DataFrame({'gene': col(f, 'var', f['var'].attrs['_index']), 'gene_id': col(f, 'var', cfg['inputs']['gex_gene_id_column'])})
    assert var.gene.is_unique and var.gene_id.is_unique
    rec = gtf_genes(src(cfg, 'gtf'), m['gtf_feature']); table = gene_mask(rec, var, bed, m['heldout_folds'])
    (out / 'mask').mkdir(parents=True, exist_ok=True); table.to_csv(out / 'mask/gene_mask.csv.gz', index=False)
    multi = table.gtf_records.gt(1)
    rep = {'rule': m['rule'], 'heldout_folds': m['heldout_folds'], 'known_answer': ka, 'gex_genes': len(table),
           'eligible': int(table.eligible.sum()), 'excluded': int((~table.eligible).sum()),
           'reasons': table.reason[table.reason.ne('')].value_counts().to_dict(),
           'gtf_gene_records': len(rec), 'gtf_gene_ids': int(rec.gene_id.nunique()),
           'gex_genes_with_several_gtf_records': int(multi.sum()), 'of_those_excluded': int((multi & ~table.eligible).sum()),
           'heldout_windows': {f: int(bed.fold.eq(f).sum()) for f in m['heldout_folds']},
           'eligible_by_chrom': table[table.eligible].chrom.value_counts().sort_index().to_dict(),
           'sha256': {k: sha(src(cfg, k)) for k in ['gex_h5ad', 'gtf', 'sequences_bed']}}
    save(rep, out / 'mask/mask.json'); print('MASK', json.dumps({k: rep[k] for k in ['gex_genes', 'eligible', 'excluded', 'reasons']}), flush=True)


# ---------------------------------------------------------------- split

def cells_table(cfg):
    I = cfg['inputs']
    with h5py.File(src(cfg, 'gex_h5ad'), 'r') as f:
        gid = col(f, 'obs', f['obs'].attrs['_index']); gb = col(f, 'obs', I['obs_batch']); gl = col(f, 'obs', I['gex_celltype_column'])
    with h5py.File(src(cfg, 'atac_h5ad'), 'r') as f:
        aid = col(f, 'obs', f['obs'].attrs['_index']); ab = col(f, 'obs', I['obs_batch'])
    assert len(gid) == len(aid) and (gid == aid).all(), 'GEX and ATAC cell ids differ in order or content'
    assert len(set(gid)) == len(gid) and (gb == ab).all()
    ct = pd.read_parquet(src(cfg, 'celltype_pq')); lab = np.full(len(gid), None, object); seen = np.zeros(len(gid), int)
    for t, ix in zip(ct[I['celltype_name_column']], ct[I['celltype_index_column']]):
        ix = np.asarray(ix, dtype=np.int64); lab[ix] = t; np.add.at(seen, ix, 1)
    assert (seen == 1).all(), 'celltype file must list every cell exactly once'
    assert (lab == gl).all(), f'celltype file disagrees with GEX obs {I["gex_celltype_column"]} at {int((lab != gl).sum())} cells'
    return pd.DataFrame({'cell': gid.astype(str), 'position': np.arange(len(gid)), 'celltype': lab.astype(str), 'batch': gb.astype(str)})


def given_split(cfg, out, positions=None):
    """Mouse: the held-out arm is fixed upstream (HOUND's fit / held-out nuclei), read from a GEX obs column."""
    s = cfg['split']; I = cfg['inputs']
    with h5py.File(src(cfg, 'gex_h5ad'), 'r') as f:
        cells = pd.DataFrame({'cell': col(f, 'obs', f['obs'].attrs['_index']).astype(str), 'celltype': col(f, 'obs', I['gex_celltype_column']).astype(str),
                              'batch': col(f, 'obs', I['obs_batch']).astype(str), 'heldout_arm': col(f, 'obs', s['given_column']).astype(str)})
    n_all = len(cells); cells.insert(1, 'position', np.arange(n_all))
    assert cells.cell.is_unique and cells.heldout_arm.isin(['fit', 'heldout']).all(), f'{s["given_column"]} must be fit or heldout'
    if positions is not None: cells = cells.iloc[positions].reset_index(drop=True)
    cells['all_arm'] = 'fit'
    (out / 'split').mkdir(parents=True, exist_ok=True)
    cells.to_csv(out / 'split/cells.csv.gz', index=False)
    audit = cells.groupby(['celltype', 'batch', 'heldout_arm']).size().rename('n').reset_index().rename(columns={'heldout_arm': 'split'})
    audit.to_csv(out / 'split/split_support.csv', index=False)
    rep = {'given_column': s['given_column'], 'source': s['source'], 'cells_in_source': n_all, 'cells': len(cells), 'subsample': positions is not None,
           'heldout_arm': cells.heldout_arm.value_counts().to_dict(), 'all_arm': {'fit': len(cells)},
           'heldout_share_by_celltype': cells.groupby('celltype').heldout_arm.apply(lambda x: round(float(x.eq('heldout').mean()), 4)).to_dict(),
           'heldout_share_by_batch': cells.groupby('batch').heldout_arm.apply(lambda x: round(float(x.eq('heldout').mean()), 4)).to_dict(),
           'sha256': {'gex_h5ad': sha(src(cfg, 'gex_h5ad'))}}
    save(rep, out / 'split/split.json'); print('SPLIT given', json.dumps({k: rep[k] for k in ['cells', 'heldout_arm']}), flush=True)


def split(cfg, out, positions=None):
    if cfg['split'].get('given_column'): return given_split(cfg, out, positions)
    s = cfg['split']; cells = cells_table(cfg); n_all = len(cells)
    if positions is not None: cells = cells.iloc[positions]
    cells = cells.set_index('cell').sort_index(); rng = np.random.default_rng(s['seed']); labels = ['fit', 'heldout']
    frac = np.array([1 - s['heldout_fraction'], s['heldout_fraction']]); cells['heldout_arm'] = ''; audit = []
    for key, group in cells.groupby(s['strata'], sort=True):                  # 201 lines 19-27
        ids = rng.permutation(group.index.to_numpy()); expected = len(ids) * frac; size = np.floor(expected).astype(int)
        for j in np.argsort(-(expected - size), kind='stable')[:len(ids) - size.sum()]: size[j] += 1
        start = 0
        for name, n in zip(labels, size):
            cells.loc[ids[start:start + n], 'heldout_arm'] = name; start += n
            audit.append({**dict(zip(s['strata'], key)), 'split': name, 'n': int(n)})
    assert cells.index.is_unique and cells.heldout_arm.isin(labels).all()
    cells['all_arm'] = 'fit'; cells = cells.sort_values('position').reset_index()
    (out / 'split').mkdir(parents=True, exist_ok=True)
    cells[['cell', 'position', 'celltype', 'batch', 'heldout_arm', 'all_arm']].to_csv(out / 'split/cells.csv.gz', index=False)
    audit = pd.DataFrame(audit); audit.to_csv(out / 'split/split_support.csv', index=False)
    wide = audit.pivot_table(index=s['strata'], columns='split', values='n', fill_value=0)
    empty = wide[wide.heldout.eq(0)]
    rep = {'heldout_fraction': s['heldout_fraction'], 'strata': s['strata'], 'seed': s['seed'], 'allocation': s['allocation'],
           'cells_in_source': n_all, 'cells': len(cells), 'subsample': positions is not None,
           'heldout_arm': cells.heldout_arm.value_counts().to_dict(), 'all_arm': {'fit': len(cells)},
           'strata_observed': len(wide), 'strata_without_heldout_cell': len(empty), 'cells_in_those_strata': int(empty.fit.sum()),
           'heldout_share_by_celltype': cells.groupby('celltype').heldout_arm.apply(lambda x: round(float(x.eq('heldout').mean()), 4)).to_dict(),
           'heldout_share_by_batch': cells.groupby('batch').heldout_arm.apply(lambda x: round(float(x.eq('heldout').mean()), 4)).to_dict(),
           'checks': ['GEX ids == ATAC ids (order and content)', 'GEX batch == ATAC batch', 'celltype file lists every cell once and equals GEX obs ' + cfg['inputs']['gex_celltype_column']],
           'sha256': {k: sha(src(cfg, k)) for k in ['celltype_pq']}}
    save(rep, out / 'split/split.json'); print('SPLIT', json.dumps({k: rep[k] for k in ['cells', 'heldout_arm', 'strata_observed', 'strata_without_heldout_cell']}), flush=True)


# ---------------------------------------------------------------- shared RNA input

def arm_matrix(cfg, out, arm):
    """The arm's cells x permitted genes; detection filter on the arm's fit cells (195 line 49, 206 line 124)."""
    assert sha(src(cfg, 'gex_h5ad')) == json.loads((out / 'mask/mask.json').read_text())['sha256']['gex_h5ad'], 'GEX h5ad changed since mask: rerun mask and split'
    cells = pd.read_csv(out / 'split/cells.csv.gz'); fit = cells[arm + '_arm'].eq('fit').to_numpy()
    gm = pd.read_csv(out / 'mask/gene_mask.csv.gz', keep_default_na=False); permitted = np.flatnonzero(gm.eligible.to_numpy())
    X = counts(cfg, cells.position.to_numpy(), permitted)
    g = cfg['genes']; need = max(g['minimum_fitting_cells'], int(np.ceil(fit.sum() * g['minimum_fitting_detection_fraction'])))
    keep = np.asarray((X[fit] > 0).sum(0)).ravel() >= need
    return cells, fit, gm.gene.to_numpy()[permitted], X, keep, need


def upstream(out):
    return {k: sha(out / p) for k, p in [('mask_json_sha256', 'mask/mask.json'), ('gene_mask_sha256', 'mask/gene_mask.csv.gz'),
                                          ('split_json_sha256', 'split/split.json'), ('cells_sha256', 'split/cells.csv.gz')]}


def seeds(n, cfg):
    """195 line 62, truncated to n (195 returned its 3 fixed seeds even when n < 3)."""
    head = cfg['restart_seeds_head']
    return (head + np.random.default_rng(cfg['seed']).integers(3000, 2**31 - 1, size=max(0, n - len(head))).tolist())[:n]


# ---------------------------------------------------------------- select

def poisson_nll(X2, T, B, chunk):
    """237 lines 35-43: mean over all entries of mu - x log mu, chunked so no dense full matrix is held."""
    n, g = X2.shape; total = 0.0
    for a in range(0, n, chunk):
        b = min(a + chunk, n); mu = np.clip(T[a:b] @ B.T, 1e-8, None)
        x = X2[a:b].toarray(); total += float((mu - x * np.log(mu)).sum())
    return total / (n * g)


def overdispersion(X):
    """237 lines 46-53 as computed there: raw counts (237's library-size line is unused), genes with mean > 0.05."""
    m = np.asarray(X.mean(0)).ravel(); sq = np.asarray(X.multiply(X).mean(0)).ravel(); var = sq - m**2
    keep = m > 0.05
    return float(np.median(var[keep] / m[keep]))


def draw_dir(out, draw): return out / 'select' if draw == 0 else out / 'select' / f'draw{draw}'


def draw_seeds(cfg, draw):
    """Draw 0 is the original single curve; draw d adds d to the thinning seed and to every restart seed."""
    s = cfg['select']; return s['seed'] + draw, [x + draw for x in seeds(s['restarts'], cfg)]


def select(cfg, out, only_k=None, draw=0, fine=False):
    s = cfg['select']; d = draw_dir(out, draw); d.mkdir(parents=True, exist_ok=True)
    cells, fit, genes, X, keep, need = arm_matrix(cfg, out, 'heldout')
    X = X[fit][:, keep].tocsr(); n, g = X.shape
    record = {'select': s, 'genes': cfg['genes'], 'seed_rule': [cfg['restart_seeds_head'], cfg['seed']], **upstream(out)}
    guard(record, out / 'select/provenance.json')
    thin_seed, restart_seeds = draw_seeds(cfg, draw)
    if draw:
        assert draw < cfg['select_range']['draws'], f'--draw {draw} outside select_range.draws'
        guard({**record, 'draw': draw, 'thinning_seed': thin_seed, 'restart_seeds': restart_seeds}, d / 'provenance.json')
    ratio = overdispersion(X)
    print(f'SELECT counts {X.shape} nnz {X.nnz:,} (held-out arm fit cells only, of {len(cells)}); median var/mean {ratio:.3f} (Poisson 1.0)', flush=True)
    if s['overdispersion_max_ratio'] is not None and ratio > s['overdispersion_max_ratio']:
        save({'status': 'overdispersion_gate_failed', 'variance_to_mean_ratio': ratio, 'limit': s['overdispersion_max_ratio']}, d / 'select.json')
        raise SystemExit(f'variance-to-mean ratio {ratio:.3f} above {s["overdispersion_max_ratio"]}: Poisson thinning not valid, use the negative-binomial variant')
    rng = np.random.default_rng(thin_seed); dd = X.data.astype(np.int64); a = rng.binomial(dd, s['epsilon'])   # 237 lines 64-69
    X1 = sparse.csr_matrix((a.astype(np.float64), X.indices.copy(), X.indptr.copy()), shape=X.shape)
    X2 = sparse.csr_matrix(((dd - a).astype(np.float64), X.indices.copy(), X.indptr.copy()), shape=X.shape)
    X1.eliminate_zeros(); X2.eliminate_zeros(); C1 = X1.tocoo(); del X
    if only_k is not None: ks = [only_k]
    elif fine: ks = json.loads((out / 'select/range_coarse.json').read_text())['fine_grid']
    else: ks = s['k_grid']
    for K in ks:
        p = d / f'k{K}.json'
        if p.exists(): continue
        rec = []
        for seed in restart_seeds:
            t = time.monotonic(); np.random.seed(seed)
            m = schpf.scHPF(K, max_iter=s['max_iter'], min_iter=s['min_iter'], check_freq=s['check_freq'], verbose=False); m.fit(C1)
            fit_s = time.monotonic() - t
            # Poisson rate is E[theta] E[beta]^T (237 lines 95-98), not the capacity-scaled cell/gene scores.
            loss = poisson_nll(X2, m.theta.e_x, m.beta.e_x, s['chunk_rows'])
            rec.append(dict(seed=seed, train_loss=float(m.loss[-1]), loss_checks=len(m.loss), heldout_loss=loss,
                            fit_seconds=fit_s, seconds=time.monotonic() - t))
            print(f'SELECT draw {draw} K={K:3d} seed {seed} held-out {loss:.6f} train {m.loss[-1]:.6f} checks {len(m.loss)} {fit_s:.0f}s', flush=True)
        best = min(rec, key=lambda r: r['train_loss'])
        save({'k': K, 'heldout_loss': best['heldout_loss'], 'chosen_seed': best['seed'], 'nnz_train_half': int(C1.nnz),
              'restart_chosen_by': 'lowest final scHPF training loss (195 line 123); held-out loss never picks a restart', 'restarts': rec}, p)
    if only_k is not None or fine or draw: return
    curve = {K: json.loads((d / f'k{K}.json').read_text())['heldout_loss'] for K in s['k_grid']}
    chosen = int(min(curve, key=curve.get))
    rep = {'method': 'Poisson data thinning, Neufeld et al. 2024 JMLR 25(57):1-35; scHPF arm of 237', 'epsilon': s['epsilon'],
           'seed': s['seed'], 'k_grid': s['k_grid'], 'restarts': s['restarts'], 'cells': n, 'genes': g, 'detection_minimum_cells': need,
           'cells_scope': 'fit cells of the held-out-cell arm only; selecting K on all cells would let held-out cells inform it',
           'variance_to_mean_ratio': ratio, 'overdispersion_max_ratio': s['overdispersion_max_ratio'],
           'thinned_counts': {'train': float(X1.sum()), 'test': float(X2.sum())},
           'loss': 'mean over all entries of mu - x log mu on the held-out half, mu = E[theta] E[beta]^T',
           'held_out_loss': curve, 'selected_k': chosen, 'rule': s['rule'],
           'interior_minimum': chosen not in (min(s['k_grid']), max(s['k_grid']))}
    save(rep, d / 'select.json'); print('SELECT curve', json.dumps(curve), 'selected K', chosen, flush=True)


def one_se(losses, ks):
    """losses: draws x K. K_best = argmin of the mean (ties to the smaller K, as 237); K_lo = smallest K whose mean is
    within one SE of the best, SE = sd(ddof 1) / sqrt(draws) at K_best."""
    L = np.asarray(losses, dtype=np.float64); D = L.shape[0]; assert D >= 2, 'the one-SE rule needs at least 2 draws'
    mean = L.mean(0); se = L.std(0, ddof=1) / np.sqrt(D); b = int(np.argmin(mean)); limit = mean[b] + se[b]
    lo = int(np.flatnonzero(mean <= limit)[0])
    paired = (L - L[:, [b]]).std(0, ddof=1) / np.sqrt(D)                         # report only, never selects
    return {'k_grid': [int(k) for k in ks], 'mean': mean.tolist(), 'se': se.tolist(), 'k_best': int(ks[b]), 'k_lo': int(ks[lo]),
            'se_at_best': float(se[b]), 'limit': float(limit), 'paired_se_of_difference_to_best_report_only': paired.tolist()}


def draw_losses(out, ks, draws):
    missing = [(dr, k) for dr in range(draws) for k in ks if not (draw_dir(out, dr) / f'k{k}.json').exists()]
    if missing: return None, missing
    return [[json.loads((draw_dir(out, dr) / f'k{k}.json').read_text())['heldout_loss'] for k in ks] for dr in range(draws)], []


def k_range(cfg, out):
    r = cfg['select_range']; grid = cfg['select']['k_grid']; D = r['draws']; d = out / 'select'
    for dr in range(1, D):
        assert (draw_dir(out, dr) / 'provenance.json').exists(), f'draw {dr} has no provenance; run --mode select --draw {dr}'
    losses, missing = draw_losses(out, grid, D)
    if missing: raise SystemExit(f'coarse grid incomplete, missing (draw, K): {missing}')
    coarse = one_se(losses, grid); i_lo = grid.index(coarse['k_lo']); i_best = grid.index(coarse['k_best'])
    lo, hi = grid[max(i_lo - 1, 0)], grid[min(i_best + 1, len(grid) - 1)]
    stage1 = {'rule': r['rule'], 'draws': D, 'seeds': {dr: dict(zip(['thinning_seed', 'restart_seeds'], draw_seeds(cfg, dr))) for dr in range(D)},
              'coarse': coarse, 'fine_interval': [lo, hi], 'fine_grid': list(range(lo, hi + 1))}
    guard(stage1, d / 'range_coarse.json')                                    # the fine grid must not move under the fine fits
    print('RANGE coarse', json.dumps({k: coarse[k] for k in ['k_lo', 'k_best', 'se_at_best']}), 'fine grid', [lo, hi], flush=True)
    fine_ks = stage1['fine_grid']; losses, missing = draw_losses(out, fine_ks, D)
    if missing:
        print(f'RANGE fine grid pending: {len(missing)} of {len(fine_ks) * D} (draw, K) fits missing; run --mode select --draw d --fine, then range again', flush=True)
        return
    fine = one_se(losses, fine_ks)
    rep = {**stage1, 'fine': fine, 'k_lo': fine['k_lo'], 'k_best': fine['k_best'], 'k_range': list(range(fine['k_lo'], fine['k_best'] + 1)),
           'k_lo_at_fine_lower_edge': fine['k_lo'] == lo and lo != grid[0],
           'k_best_at_fine_upper_edge': fine['k_best'] == hi and hi != grid[-1], 'k_best_at_grid_maximum': fine['k_best'] == grid[-1],
           'cells_scope': 'fit cells of the held-out-cell arm only, as select'}
    save(rep, d / 'range.json'); print('RANGE', json.dumps({k: rep[k] for k in ['k_lo', 'k_best', 'k_lo_at_fine_lower_edge', 'k_best_at_fine_upper_edge', 'k_best_at_grid_maximum']}), flush=True)


# ---------------------------------------------------------------- fit

def wrapper(cfg):
    rel = cfg['consensus_wrapper']['path']; p = next(q for q in [HERE / rel, HERE.parent / rel] if q.exists())
    assert sha(p) == cfg['consensus_wrapper']['sha256'], f'{p} sha256 differs from the config'
    tree = ast.parse(p.read_text()); names = ['get_param_dfs', 'get_spectra', 'get_genescore_spectra', 'refit_local_params']
    namespace = dict(np=np, pd=pd, schpf=schpf)
    exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names], type_ignores=[]), str(p), 'exec'), namespace)
    return namespace, p


def consensus_hpf(models, x, f, seed, dest, cfg):
    """195 lines 65-104. Refinement stops on scHPF's training loss on x (see docstring), not on validation nuclei."""
    namespace, source = wrapper(cfg)
    gs = namespace['get_genescore_spectra'](models); cv = gs.std() / gs.mean()
    gs = gs.loc[:, cv.nlargest(min(f['consensus_cv_genes'], len(cv))).index]
    distance = np.clip(1 - gs.T.corr().to_numpy(), 0, 2); np.fill_diagonal(distance, 0)
    assert np.isfinite(distance).all()
    nn = min(len(gs) - 1, max(f['knn_minimum'], int(f['knn_fraction'] * len(models))))
    binary = neighbors.kneighbors_graph(distance, nn, metric='precomputed').tocsr()
    edges = []; weights = []
    for i, j in zip(*binary.nonzero()):
        left = binary.indices[binary.indptr[i]:binary.indptr[i + 1]]; right = binary.indices[binary.indptr[j]:binary.indptr[j + 1]]
        shared = len(np.intersect1d(left, right)); weight = shared / (len(left) + len(right) - shared)
        if weight > 0: edges.append((int(i), int(j))); weights.append(weight)
    ig.set_random_number_generator(random.Random(seed))
    graph = ig.Graph(n=len(gs), edges=edges, directed=False); walk = graph.community_walktrap(weights=weights, steps=f['walktrap_steps'])
    count = min(len(gs), walk.optimal_count + f['walktrap_extra_clusters']); labels = pd.Series(walk.as_clustering(count).membership, index=gs.index)
    support = labels.value_counts().sort_index(); keep = support[support >= f['minimum_cluster_size']].index.tolist()
    assert keep, 'No factor clusters meet restart support; inspect rather than relax silently'
    eta_shape, eta_rate, beta_shape, beta_rate = namespace['get_spectra'](models)
    global_params = (eta_shape.median().to_numpy(), eta_rate.median().to_numpy(),
                     beta_shape.groupby(labels).median().loc[keep], beta_rate.groupby(labels).median().loc[keep])
    np.random.seed(seed)
    model = namespace['refit_local_params'](x, global_params, len(keep), bp=models[0].bp, dp=models[0].dp,
                                            project_kw={'max_iter': f['refit_local_max_iter'], 'verbose': False})
    model.fit(x, reinit=False, verbose=False, max_iter=f['refinement_iterations'])
    pd.DataFrame({'factor': labels.index, 'cluster': labels.to_numpy(), 'retained': labels.isin(keep).to_numpy()}).to_csv(dest / 'consensus_membership.csv', index=False)
    support.rename('restart_factors').to_csv(dest / 'consensus_support.csv')
    save({'walktrap_optimal_clusters': walk.optimal_count, 'cut_clusters': count, 'retained_clusters': keep, 'factors': len(keep),
          'minimum_support': f['minimum_cluster_size'], 'models_clustered': len(models), 'knn_neighbours': nn,
          'refinement_loss_checks': len(model.loss), 'refinement_stopping': f['refinement_stopping'],
          'source': str(source), 'source_sha256': sha(source)}, dest / 'consensus_decisions.json')
    return model


def fit_dir(cfg, out, arm): return out / ('fit_range' if cfg['fit']['k_grid'] == 'range' else 'fit') / arm


def fit(cfg, out, arm, restart=None):
    f = cfg['fit']; d = fit_dir(cfg, out, arm); d.mkdir(parents=True, exist_ok=True); extra = {}
    if f['k_grid'] == 'range':                                                # every integer K from K_lo to K_best
        rp = out / 'select/range.json'; assert rp.exists(), f'{rp} missing: run --mode range after every fine draw'
        ks = json.loads(rp.read_text())['k_range']; extra = {'range_json_sha256': sha(rp)}
    else: ks = f['k_grid'] or [json.loads((out / 'select/select.json').read_text())['selected_k']]
    cells, fitrows, genes, X, keep, need = arm_matrix(cfg, out, arm)
    totals = np.asarray(X.sum(1)).ravel(); assert (totals > 0).all(), 'a cell has no permitted-gene counts'
    Xp = X[:, keep].tocsr(); del X
    assert (np.asarray(Xp.sum(1)).ravel() > 0).all(), 'a cell has no counts in the program genes (195 line 54)'
    x = Xp[fitrows].tocoo()
    guard({'fit': f, 'genes': cfg['genes'], 'k_grid': ks, 'seed': cfg['seed'], 'seed_rule': cfg['restart_seeds_head'], **upstream(out), **extra}, d / 'provenance.json')
    todo = [(k, s) for k in ks for s in seeds(f['restarts'], cfg)]
    if restart is not None: todo = [todo[restart]]
    records = []; models = []
    for k in ks:
        cand = []
        for seed in [s for kk, s in todo if kk == k]:
            p = d / f'k{k}_seed{seed}.joblib'; t = time.monotonic(); cached = p.exists()
            if cached: m = joblib.load(p)
            else:
                np.random.seed(seed); m = schpf.scHPF(k, max_iter=f['max_iter'], min_iter=f['min_iter'], check_freq=f['check_freq'], verbose=False)
                m.fit(x); dump(m, p)
            m.name = f'k{k}_seed{seed}'; cand.append(m)
            seconds = time.monotonic() - t
            records.append(dict(k=k, seed=seed, loss=float(m.loss[-1]), loss_checks=len(m.loss), cached=cached, seconds=seconds))
            print(f'FIT {arm} K={k} seed {seed} loss {m.loss[-1]:.6f} checks {len(m.loss)} {"cached" if cached else f"{seconds:.0f}s"}', flush=True)
        models.extend(sorted(cand, key=lambda m: m.loss[-1])[:f['top_models_per_k']])
    if restart is not None: return
    pd.DataFrame(records).to_csv(d / 'restarts.csv', index=False)
    model = consensus_hpf(models, x, f, cfg['seed'], d, cfg); dump(model, d / 'consensus.joblib')
    before = [q.copy() for q in [model.beta.vi_shape, model.beta.vi_rate, model.eta.vi_shape, model.eta.vi_rate]]
    np.random.seed(cfg['seed'])
    projected = model.project(Xp.tocoo(), recalc_bp=False, replace=False, max_iter=f['projection_max_iter'], verbose=False)   # 195 line 126
    for b, a in zip(before, [projected.beta.vi_shape, projected.beta.vi_rate, projected.eta.vi_shape, projected.eta.vi_rate]):
        np.testing.assert_array_equal(b, a)
    usage = projected.cell_score(); K = usage.shape[1]
    pd.DataFrame(usage, index=pd.Index(cells.cell, name='cell')).to_csv(d / 'usage.csv.gz')
    pd.DataFrame(model.gene_score(), index=pd.Index(genes[keep], name='gene')).to_csv(d / 'gene_scores.csv.gz')
    depth = np.log(totals)
    pd.DataFrame({'cell': cells.cell, 'position': cells.position, 'split': cells[arm + '_arm'], 'permitted_counts': totals,
                  'log_depth': depth}).to_csv(d / 'cells.csv.gz', index=False)
    raw_h = np.c_[usage, depth]                                               # 368 lines 62-63
    save({'features': [f'usage_{i}' for i in range(K)] + ['log_depth'], 'mean': raw_h[fitrows].mean(0).tolist(),
          'std': raw_h[fitrows].std(0).tolist(), 'ddof': 0, 'computed_on': f'fit cells of the {arm} arm', 'fit_cells': int(fitrows.sum()),
          'rule': 'h = (raw_h - mean) / std, raw_h = [usage (cell_score), log(permitted-gene counts)]'}, d / 'zscore.json')
    save({'method': 'consensus scHPF (195 fit_hpf + consensus_hpf)', 'arm': arm, 'k_grid': ks, 'factors': int(K),
          'cells': len(cells), 'fit_cells': int(fitrows.sum()), 'projected_cells': len(cells),
          'permitted_genes': len(genes), 'program_genes': int(keep.sum()), 'detection_minimum_cells': need,
          'nnz_fit': int(x.nnz), 'restarts': len(records), 'projection_gene_parameters_unchanged': True,
          'log_depth': 'log of counts summed over ALL permitted genes, before the detection filter (206 lines 94-96, 119)',
          'convergence_loss': 'Mean Poisson NLL over nonzero entries, native scHPF'}, d / 'fit.json')
    print(f'FIT {arm} done: {K} factors, {len(cells)} cells ({int(fitrows.sum())} fit), {int(keep.sum())} genes', flush=True)


# ---------------------------------------------------------------- rehearse

def rehearse(cfg):
    r = cfg['rehearsal']; c = merge(cfg, r['overrides']); out = Path(cfg['out_root']) / r['directory']
    with h5py.File(src(cfg, 'gex_h5ad'), 'r') as f: n = len(f['obs'][f['obs'].attrs['_index']])
    pos = np.sort(np.random.default_rng(r['seed']).choice(n, min(r['cells'], n), replace=False))
    D = c['select_range']['draws']; arms = ['heldout', 'all']
    steps = [('mask', lambda: mask(c, out)), ('split', lambda: split(c, out, pos)),
             ('select_one_k', lambda: select(c, out, only_k=c['select']['k_grid'][0])), ('select', lambda: select(c, out)),
             ('select_one_k_draw1', lambda: select(c, out, only_k=c['select']['k_grid'][0], draw=1)),
             ('select_draws', lambda: [select(c, out, draw=dr) for dr in range(1, D)]), ('range_coarse', lambda: k_range(c, out)),
             ('select_fine', lambda: [select(c, out, draw=dr, fine=True) for dr in range(D)]), ('range', lambda: k_range(c, out)),
             ('fit_heldout_restart0', lambda: fit(c, out, 'heldout', restart=0))] + [(f'fit_{a}', lambda a=a: fit(c, out, a)) for a in arms]
    timings = {}
    for name, fn in steps:
        t = time.monotonic(); fn(); timings[name] = round(time.monotonic() - t, 2)
    save({'cells': len(pos), 'of': n, 'seed': r['seed'], 'overrides': r['overrides'], 'seconds': timings,
          'selected_k': json.loads((out / 'select/select.json').read_text())['selected_k'],
          'k_range': json.loads((out / 'select/range.json').read_text())['k_range'],
          'factors': {a: json.loads((fit_dir(c, out, a) / 'fit.json').read_text())['factors'] for a in arms}}, out / 'rehearse.json')
    print('REHEARSE PASS', json.dumps(timings), flush=True)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--config', required=True)
    p.add_argument('--mode', choices=['mask', 'split', 'select', 'range', 'fit', 'rehearse'], required=True)
    p.add_argument('--arm', choices=['heldout', 'all']); p.add_argument('--k', type=int); p.add_argument('--restart', type=int)
    p.add_argument('--draw', type=int, default=0); p.add_argument('--fine', action='store_true')
    a = p.parse_args(); cfg = json.loads(Path(a.config).read_text()); out = Path(cfg['out_root'])
    if a.mode == 'mask': mask(cfg, out)
    elif a.mode == 'split': split(cfg, out)
    elif a.mode == 'select': select(cfg, out, a.k, a.draw, a.fine)
    elif a.mode == 'range': k_range(cfg, out)
    elif a.mode == 'fit': assert a.arm, '--arm is required for fit'; fit(cfg, out, a.arm, a.restart)
    else: rehearse(cfg)


if __name__ == '__main__':
    main()

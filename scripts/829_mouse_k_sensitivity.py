"""Fit scHPF on permitted genes of reference fitting nuclei, project held-out nuclei, and fit the frozen sequence readout. The registered fit takes training-fold DNA features."""
from pathlib import Path
import argparse, copy, hashlib, importlib.util, json, os, sys, time
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def module(name, file, argv=None):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / file)
    m = importlib.util.module_from_spec(spec); old = sys.argv; sys.argv = argv or [file]
    try: spec.loader.exec_module(m)
    finally: sys.argv = old
    return m


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def save(value, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.pending'); tmp.write_text(json.dumps(value, indent=2, default=float) + '\n'); tmp.replace(path)


def merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items(): out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def setup(path, rehearsal):
    cfg = json.loads(Path(path).read_text())
    if rehearsal: cfg = merge(cfg, cfg['rehearsal']['overrides'])
    out = Path(cfg['root']) / cfg['out']
    if rehearsal: out = out / cfg['rehearsal']['directory']
    return cfg, out


def inp(cfg, key): return Path(cfg['root']) / cfg['mirror'] / cfg['inputs'][key]


def reference(cfg):
    """The 3,493 reference nuclei and the 2,878 rung-0 fit rows (757's check against head_inputs h)."""
    o = np.load(inp(cfg, 'reference_prepared'), allow_pickle=True); head = np.load(inp(cfg, 'head_inputs'), allow_pickle=True)
    ids = o['reference_cell_ids'].astype(str); fit = o['reference_fit'].astype(np.int64)
    np.testing.assert_allclose(o['reference_h'][fit], head['h'], rtol=0, atol=1e-10)
    assert len(set(ids)) == len(ids) and len(np.unique(fit)) == len(fit) == len(head['h'])
    return o, head, ids, fit


def rna_cfg(cfg, out):
    c = copy.deepcopy(cfg['rna_814']); c['data_root'] = cfg['root']; c['out_root'] = str(out / 'rna/814')
    c['inputs']['gex_h5ad'] = str((out / 'rna/gex_reference.h5ad').relative_to(cfg['root']))
    return c


# ---------------------------------------------------------------- RNA (schpf env)
def stage_gex(cfg, out):
    A = module('m826', '826_mouse_rna_inputs.py')
    m826 = json.loads((ROOT / 'configs/mouse_rna_programs.json').read_text()); c826 = {'data_root': cfg['root']}
    _, _, ids, fit = reference(cfg)
    pentry = m826['prepare']['pooled_cells']; assert pentry['path'] == f"{cfg['mirror']}/{cfg['inputs']['pooled_cells']}"
    pooled = pd.read_csv(A.checked(c826, pentry), index_col=0); pc = pooled.loc[ids]
    split = np.full(len(ids), 'heldout', dtype=object); split[fit] = 'fit'
    assert (pc.split.to_numpy()[fit] == 'fit').all() and (pc.split.to_numpy()[split == 'heldout'] == 'validation').all()
    blocks, feats = {}, {}
    for s, entry in m826['prepare']['tenx_h5'].items():
        assert entry['path'] == f"{cfg['mirror']}/{cfg['inputs']['tenx_h5'][s]}"
        rows = np.flatnonzero(pc['sample'].eq(s).to_numpy())
        Y, feat = A.tenx(A.checked(c826, entry), 'Gene Expression', pc.barcode.to_numpy()[rows]); blocks[s] = (rows, Y); feats[s] = feat
        print(f'829 GEX {s}: {len(rows)} nuclei x {Y.shape[1]}', flush=True)
    assert sum(len(r) for r, _ in blocks.values()) == len(ids), 'a reference nucleus is in neither library'
    first = next(iter(feats.values()))
    for feat in feats.values(): assert feat.equals(first)
    order = np.argsort(np.concatenate([r for r, _ in blocks.values()]))
    C = sparse.vstack([Y for _, Y in blocks.values()]).tocsr()[order]; C.sort_indices()
    diff = np.asarray(C.sum(1)).ravel() - pc.rna_counts_model.to_numpy()
    assert (diff == 0).all(), f'GEX totals differ from pooled rna_counts_model at {int((diff != 0).sum())} nuclei'
    obs = pd.DataFrame({'cell': ids, 'sample': pc['sample'].to_numpy(), 'barcode': pc.barcode.to_numpy(), 'primary_subtype': pc.primary_subtype.astype(str).to_numpy(),
                        'hound_split': split, 'rna_counts_model': pc.rna_counts_model.to_numpy(float), 'rna_counts_permitted': pc.rna_counts_permitted.to_numpy(float)})
    var = pd.DataFrame({'gene': A.unique_names(first.name), 'gene_ids': first.id.to_numpy(), 'gene_name_10x': first.name.to_numpy()})
    path = out / 'rna/gex_reference.h5ad'; A.write_h5ad(path, obs, var, C)
    save({'nuclei': len(ids), 'fit': int(len(fit)), 'heldout': int((split == 'heldout').sum()), 'genes': int(C.shape[1]), 'nnz': int(C.nnz),
          'checks': ['sha256 of every input (configs/mouse_rna_programs.json)', 'reference_h[reference_fit] == head_inputs h', 'pooled split fit / validation',
                     'per-nucleus GEX total == pooled rna_counts_model, every nucleus, exactly'], 'output_sha256': sha(path)}, out / 'rna/gex.json')
    print('829 GEX done', len(ids), flush=True)


def stage_rna(cfg, out):
    F = module('m814', '814_neurips_rna_programs.py'); c = rna_cfg(cfg, out); o = Path(c['out_root'])
    F.mask(c, o); F.split(c, o)
    cells, fitrows, genes, X, keep, need = F.arm_matrix(c, o, 'heldout')
    pooled = pd.read_csv(inp(cfg, 'pooled_cells'), index_col=0)
    diff = np.asarray(X.sum(1)).ravel() - pooled.loc[cells.cell.astype(str)].rna_counts_permitted.to_numpy()
    _, _, ids, fit = reference(cfg)
    assert (cells.cell.astype(str).to_numpy() == ids).all() and np.array_equal(np.flatnonzero(fitrows), fit)
    assert (diff == 0).all(), f'814 permitted totals differ from pooled rna_counts_permitted at {int((diff != 0).sum())} nuclei'
    save({'permitted_genes': len(genes), 'program_genes': int(keep.sum()), 'detection_minimum_cells': int(need), 'fit_nuclei': int(fitrows.sum()),
          'permitted_total_equals_pooled_rna_counts_permitted': len(diff)}, out / 'rna/check.json')
    print('829 RNA check pass', len(genes), int(keep.sum()), flush=True)


def stage_programs(cfg, out, k):
    import schpf, joblib
    F = module('m814', '814_neurips_rna_programs.py'); c = rna_cfg(cfg, out); o = Path(c['out_root']); p = cfg['programs']
    cells, fitrows, genes, X, keep, need = F.arm_matrix(c, o, 'heldout')
    Xp = X[:, keep].tocsr(); del X
    assert (np.asarray(Xp.sum(1)).ravel() > 0).all()
    x = Xp[fitrows].tocoo(); d = out / 'programs' / f'k{k}'; d.mkdir(parents=True, exist_ok=True)
    records, models = [], []
    for seed in F.seeds(p['restarts'], c):
        t = time.monotonic(); np.random.seed(seed)
        m = schpf.scHPF(k, max_iter=p['max_iter'], min_iter=p['min_iter'], check_freq=p['check_freq'], verbose=False); m.fit(x)
        records.append(dict(k=k, seed=seed, train_loss=float(m.loss[-1]), loss_checks=len(m.loss), seconds=time.monotonic() - t)); models.append(m)
        print('829 PROGRAMS', json.dumps(records[-1]), flush=True)
    best = models[int(np.argmin([r['train_loss'] for r in records]))]
    before = [q.copy() for q in [best.beta.vi_shape, best.beta.vi_rate, best.eta.vi_shape, best.eta.vi_rate]]
    np.random.seed(p['seed'])
    proj = best.project(Xp.tocoo(), recalc_bp=False, replace=False, max_iter=p['projection_max_iter'], verbose=False)
    for b, a in zip(before, [proj.beta.vi_shape, proj.beta.vi_rate, proj.eta.vi_shape, proj.eta.vi_rate]): np.testing.assert_array_equal(b, a)
    usage = proj.cell_score(); assert usage.shape == (len(cells), k) and np.isfinite(usage).all()
    pd.DataFrame(usage, index=pd.Index(cells.cell.astype(str), name='cell')).to_csv(d / 'usage.csv.gz')
    pd.DataFrame(best.gene_score(), index=pd.Index(genes[keep], name='gene')).to_csv(d / 'gene_scores.csv.gz')
    joblib.dump(best, d / 'model.joblib')
    save({'k': k, 'restarts': records, 'chosen_seed': records[int(np.argmin([r['train_loss'] for r in records]))]['seed'],
          'rule': p['rule'], 'fit_nuclei': int(fitrows.sum()), 'projected_nuclei': len(cells), 'program_genes': int(keep.sum()),
          'usage_sha256': sha(d / 'usage.csv.gz')}, d / 'programs.json')


# ---------------------------------------------------------------- readout (hound env)
def halves(dev, seed):
    """Fold-4 windows, per chromosome in sorted order, permuted with one generator, alternately A (0) and B (1)."""
    rng = np.random.default_rng(seed); side = {}
    w = dev[['chrom', 'window_id']].drop_duplicates()
    for chrom in sorted(w.chrom.unique()):
        ws = np.sort(w.window_id[w.chrom.eq(chrom)].to_numpy())
        for i, j in enumerate(rng.permutation(len(ws))): side[ws[j]] = i % 2
    return dev.window_id.map(side).to_numpy()


def load_mouse(cfg):
    """209 load() lines for cells, fold-4 regions and stored counts, on the reference nuclei; z from head_inputs."""
    o, head, ids, fit = reference(cfg)
    pooled = pd.read_csv(inp(cfg, 'pooled_cells'), index_col=0); cells = pooled.loc[ids].copy()
    order = pd.read_csv(inp(cfg, 'da2_cells'), index_col=0).index; rows = order.get_indexer(cells.index); assert (rows >= 0).all()
    m = pd.read_csv(inp(cfg, 'peak_manifest')); m = m[m.cache_run.eq('da2_42') & m.eligible]
    dev = m[m.genomic_split.eq('validation')].sort_values('cache_row').reset_index(drop=True)
    assert len(dev) == head['z_fold4'].shape[0]
    train = m[m.genomic_split.eq('train')].sort_values('cache_row').reset_index(drop=True)
    counts = sparse.load_npz(inp(cfg, 'da2_counts')).tocsc()
    val = np.setdiff1d(np.arange(len(ids)), fit)
    files = [inp(cfg, k) for k in ('reference_prepared', 'head_inputs', 'pooled_cells', 'da2_cells', 'da2_counts', 'peak_manifest')]
    y4 = counts[:, dev.cache_row.to_numpy()].tocsr()[rows]
    return dict(cells=cells, ids={'fit': fit, 'validation': val}, dev=dev, y4=y4, head=head, ref=o, train=train, counts=counts, count_rows=rows,
                inputs={str(Path(p).name): sha(p) for p in files}, projection={'source': 'head_inputs whiten_P (rung-0 training whitening)', 'components': 256})


def registered_fit(cfg, out, arm, rehearsal, d, x, R, prow, z4, tf, predict):
    """320's own fit: training-fold peaks, 830's regenerated frozen features whitened with head_inputs (209 lines 63-69)."""
    T = Path(tf); a = json.loads((T / 'assemble.json').read_text()); assert a['pass'], '830 assemble known answers did not pass'
    tp = pd.read_csv(T / 'train_peaks.csv'); assert (tp.cache_row.to_numpy() == d['train'].cache_row.to_numpy()).all()
    F = np.load(T / 'train_features.npy', mmap_mode='r'); assert F.shape == (len(d['train']), 1536)
    cols = np.arange(len(F))
    if rehearsal: cols = np.sort(np.random.default_rng(cfg['rehearsal']['seed']).choice(len(F), cfg['rehearsal']['registered_fit_peaks'], replace=False))
    h = d['head']; z = np.empty((len(cols), 256), np.float32)
    for i in range(0, len(cols), 8192):
        z[i:i + 8192] = (((np.asarray(F[cols[i:i + 8192]], np.float64) - h['whiten_mean']) / h['whiten_std']) @ h['whiten_P']).astype(np.float32)
    y = d['counts'][:, d['train'].cache_row.to_numpy()[cols]].tocsr()[d['count_rows']]
    sub = dict(d, z={'train': z}, y={'train': y}); xx = dict(x, perm={'train': np.arange(len(cols))})
    R.OUT = out / 'readout'; done = R.fit_arm(arm, sub, xx)
    theta = np.load(R.OUT / arm / 'theta.npy'); assert sha(R.OUT / arm / 'theta.npy') == done['theta_sha256']
    k = done['k']; mu = predict(theta, k, 256, x['h'][prow], np.zeros(len(prow)), z4)
    rec = {kk: done[kk] for kk in ('k', 'iterations', 'converged', 'max_abs_gradient_float64', 'train_loss', 'seconds', 'clamped')} | {'fit_peaks': len(cols)}
    if arm == 'k27_original':
        t0 = h['theta']; rec['theta_r'] = float(np.corrcoef(theta, t0)[0, 1]); rec['theta_rel_l2'] = float(np.linalg.norm(theta - t0) / np.linalg.norm(t0))
        rec['theta_max_abs'] = float(np.abs(theta - t0).max()); g = cfg['registered']
        print('829 KNOWN ANSWER (a) theta', json.dumps(rec), flush=True)
        assert rehearsal or (rec['theta_r'] >= g['theta_r_min'] and rec['theta_rel_l2'] <= g['theta_rel_l2_max']), 'k27_original does not reproduce head_inputs theta'
    return mu, {'registered': rec}


def stage_readout(cfg, out, arm, rehearsal, tf=None, prog=None):
    prog = prog or out
    import torch
    from convex_head import predict
    torch.set_num_threads(cfg['readout']['threads'])
    d = load_mouse(cfg); head = d['head']; z4 = np.asarray(head['z_fold4'], dtype=np.float64)
    q = np.load(Path(cfg['root']) / cfg['panel']['inputs'] / cfg['panel']['source_output'] / 'prepared.npz', allow_pickle=True)
    prow = d['cells'].index.get_indexer(q['cell_ids'].astype(str)); assert (prow >= 0).all()
    dest = out / 'rates'; dest.mkdir(parents=True, exist_ok=True)
    if arm == 'rung0_recorded':                                               # 757, unchanged arithmetic
        o = d['ref']; np.testing.assert_array_equal(o['reference_h'][prow], q['h'])
        k = int(head['k']); mu = predict(head['theta'], k, z4.shape[1], q['h'], np.zeros(len(prow)), z4)
        np.save(dest / f'{arm}.npy', np.asfortranarray(mu.astype(np.float32)))
        save({'arm': arm, 'k': k, 'source': 'head_inputs theta on z_fold4 (757)'}, dest / f'{arm}.json'); print('829 RATES', arm, flush=True); return
    R = module(f'r320_{arm}', '320_v2_rung0.py'); H = R.H; P = cfg['programs']; ref_k = P['reference_k']
    if rehearsal: H.CFG = dict(H.CFG, solver=dict(H.CFG['solver'], max_iter=cfg['rehearsal']['solver_max_iter']))
    if arm == 'depth': rep, path = None, None
    elif arm == 'k27_original': rep, path = 'schpf', inp(cfg, 'original_usage')
    elif arm == f'k{ref_k}_permuted': rep, path = 'schpf', prog / f'programs/k{ref_k}/usage.csv.gz'
    else:
        kk = int(arm[1:]); assert kk in P['k_grid'], arm; rep, path = 'schpf', prog / f'programs/k{kk}/usage.csv.gz'
    if rep:
        u = pd.read_csv(path, index_col=0); u.index = u.index.astype(str); U = u.loc[d['cells'].index].to_numpy(float)
        if arm.endswith('_permuted'): U = U[np.random.default_rng(cfg['permutation_seed']).permutation(len(U))]
        def representation(name, dd, U=U, path=path):                         # 209 representation('schpf') with this arm's usages
            assert name == 'schpf' and dd is d; return U, {str(path): sha(path)}
        H.representation = representation
    R.ARMS = {arm: (rep, 'intact', 'primary')}
    tiers = out / 'readout/doublet_tiers.tsv'; tiers.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame({'tier': 'none'}, index=d['cells'].index)
    if not tiers.exists(): table.to_csv(tiers, sep='\t')
    R.DOUBLETS = tiers
    kept = R.restrict(d, 'primary')
    for s in d['ids']: np.testing.assert_array_equal(kept['ids'][s], d['ids'][s])
    d['z'] = {'train': z4}                                                    # design() only reads its length; perm is reset per half
    x = R.design(rep, 'intact', d)
    if arm == 'k27_original':
        np.testing.assert_allclose(x['h'][d['ids']['fit']], head['h'], rtol=0, atol=1e-10, err_msg='320 design does not reproduce head_inputs h')
    side = halves(d['dev'], cfg['crossfit']['seed'])
    R.config_sha = lambda: hashlib.sha256(json.dumps({'crossfit': cfg['crossfit'], 'solver': H.CFG['solver'], 'arm': R.ARMS[arm],
                                                      'side': hashlib.sha256(side.astype(np.int8).tobytes()).hexdigest()}, sort_keys=True).encode()).hexdigest()
    mu = np.full((len(prow), len(side)), np.nan); fits = {}; ident = {}
    if tf:
        mu, fits = registered_fit(cfg, out, arm, rehearsal, d, x, R, prow, z4, tf, predict)
    for h_, name in ([] if tf else [(0, 'A'), (1, 'B')]):
        cols = np.flatnonzero(side == h_); other = np.flatnonzero(side != h_)
        if rehearsal: cols = np.sort(np.random.default_rng(cfg['rehearsal']['seed']).choice(cols, cfg['rehearsal']['fit_peaks_per_half'], replace=False))
        zf = z4[cols].astype(np.float32)
        ident[name] = float(np.abs(np.cov(zf.astype(np.float64), rowvar=False, bias=True) - np.eye(zf.shape[1])).max())
        sub = dict(d, z={'train': zf}, y={'train': d['y4'][:, cols]})
        xx = dict(x, perm={'train': np.arange(len(cols))})
        R.OUT = out / f'readout/fit_on_{name}'; done = R.fit_arm(arm, sub, xx)
        theta = np.load(R.OUT / arm / 'theta.npy'); assert sha(R.OUT / arm / 'theta.npy') == done['theta_sha256']
        k = done['k']; assert len(theta) == 1 + k + 256 + 256 * k
        mu[:, other] = predict(theta, k, 256, x['h'][prow], np.zeros(len(prow)), z4[other])
        fits[name] = {kk: done[kk] for kk in ('k', 'iterations', 'converged', 'max_abs_gradient_float64', 'train_loss', 'seconds', 'clamped')} | {'fit_peaks': len(cols), 'predicted_peaks': len(other)}
    assert np.isfinite(mu).all() and (mu > 0).all()
    np.save(dest / f'{arm}.npy', np.asfortranarray(mu.astype(np.float32)))
    save({'arm': arm, 'representation': str(path) if rep else None, 'fits': fits, 'windows_per_half': [int(np.unique(d['dev'].window_id[side == s]).size) for s in (0, 1)],
          'peaks_per_half': [int((side == s).sum()) for s in (0, 1)],
          'known_answer_b_not_applicable_max_abs_cov_minus_identity': ident, 'rehearsal': rehearsal, 'train_features': str(tf) if tf else None}, dest / f'{arm}.json')
    print('829 RATES', arm, json.dumps(fits), flush=True)


# ---------------------------------------------------------------- score (hound env)
def arms(cfg):
    r = cfg['programs']['reference_k']; ks = cfg['programs']['k_grid']; ref = f'k{r}'
    a = [dict(name='rung0_recorded', family='rung 0 as recorded', rates='rung0_recorded'),
         dict(name='k27_original', family='original 27 programs, cross-fit', rates='k27_original', reference='rung0_recorded'),
         dict(name=ref, family=f'refit K={r}', rates=ref, reference='k27_original')]
    a += [dict(name=f'k{k}', family=f'refit K={k}', rates=f'k{k}', reference=ref) for k in ks if k != r]
    a += [dict(name='depth', family='depth only', rates='depth', reference=ref),
          dict(name=f'{ref}_permuted', family=f'K={r} usages permuted', rates=f'{ref}_permuted', reference=ref),
          dict(name=f'{ref}_permuted_vs_depth', family=f'K={r} usages permuted', rates=f'{ref}_permuted', reference='depth')]
    return a


def stage_score(cfg, out, registered=False):
    p = cfg['panel']; root = Path(cfg['root']) / p['inputs']; dest = out / 'panel'; dest.mkdir(parents=True, exist_ok=True)
    pc = {k: p[k] for k in ['seed', 'min_heldout_fragments', 'min_ceiling', 'min_subtype_nuclei', 'pseudocount_cpm', 'split_seeds', 'bootstrap_draws', 'shuffle_draws']}
    ref = f"k{cfg['programs']['reference_k']}"
    points = cfg['registered']['known_answer_a_points'] if registered and out.parent.name != cfg['rehearsal']['directory'] else p['known_answer_a_points']
    pc.update(purpose='829: scHPF K sensitivity of the rung-0 readout, ' + ('registered training-fold fit' if registered else 'selection-stage cross-fit on fold 4') + ', merged-event counts.',
              data_root=str(root), source_output=p['source_output'], rates=str(out / 'rates'), runs_root='unused', hyperbolic='unused',
              gate_table=p['gate_table'], output=str(dest), arms=arms(cfg), shuffle_arm=ref,
              known_answer_arm='rung0_recorded', known_answer_fraction=p['recorded_rung0_fraction'], known_answer_tol=p['recorded_rung0_tol'],
              known_answer_delta=['k27_original', 'rung0_recorded', 0.0, points])
    path = dest / 'panel_config.json'; path.write_text(json.dumps(pc, indent=1))
    M = module('m755', '755_hound_metric_panel.py', ['755']); M.run(path, None)
    t = pd.read_csv(dest / 'panel.csv'); dt = pd.read_csv(dest / 'deltas_vs_reference.csv').set_index('arm')
    perm, dep = dt.loc[f'{ref}_permuted'], dt.loc[f'{ref}_permuted_vs_depth']
    kc = dict(permuted_minus_depth=[dep.pooled_r_fraction, dep.pooled_r_fraction_lo, dep.pooled_r_fraction_hi],
              k_minus_permuted=[-perm.pooled_r_fraction, -perm.pooled_r_fraction_hi, -perm.pooled_r_fraction_lo])
    kc['pass'] = bool(dep.pooled_r_fraction_lo <= 0 and -perm.pooled_r_fraction_hi > 0)
    verdict = {}
    for k in cfg['programs']['k_grid']:
        if f'k{k}' == ref: continue
        r = dt.loc[f'k{k}']; lo, hi = r.pooled_r_fraction_lo, r.pooled_r_fraction_hi
        verdict[f'k{k}'] = dict(difference=r.pooled_r_fraction, ci=[lo, hi], reading=('better, REAL' if lo > 0 else 'worse, REAL' if hi < 0 else 'no difference, EMPTY'))
    save(dict(known_answer_c=kc, verdict_vs_refit_reference=verdict,
              label=('registered rung 0: fit on training-fold peaks (830 features), scored on fold 4' if registered else 'selection-stage cross-fit on fold 4') + '; fold 3 untouched'), dest / 'summary_829.json')
    print('829 KNOWN ANSWER (c)', json.dumps(kc, default=float), '\n829 VERDICT', json.dumps(verdict, default=float), flush=True)
    assert kc['pass'] or cfg['rehearsal']['directory'] in out.parts[-2:], 'known answer (c) failed: permuted programs do not score at the depth floor'


def main():
    a = argparse.ArgumentParser(); a.add_argument('--config', required=True); a.add_argument('--stage', required=True, choices=['gex', 'rna', 'programs', 'readout', 'score'])
    a.add_argument('--k', type=int); a.add_argument('--arm'); a.add_argument('--rehearsal', action='store_true'); a.add_argument('--train-features'); a = a.parse_args()
    cfg, out = setup(a.config, a.rehearsal); prog = out
    if a.train_features: out = out / 'registered'
    out.mkdir(parents=True, exist_ok=True)
    if a.stage == 'gex': stage_gex(cfg, out)
    elif a.stage == 'rna': stage_rna(cfg, out)
    elif a.stage == 'programs': stage_programs(cfg, out, a.k)
    elif a.stage == 'readout': stage_readout(cfg, out, a.arm, a.rehearsal, a.train_features, prog)
    else: stage_score(cfg, out, bool(a.train_features))


if __name__ == '__main__':
    main()

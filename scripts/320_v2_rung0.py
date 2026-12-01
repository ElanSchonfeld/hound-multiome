"""accessibility_genomic_v2 rung 0: scHPF K = 27 baseline and its references, refit without doublets."""
from pathlib import Path
import argparse, fcntl, hashlib, importlib.util, json, sys, time
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('heads', ROOT / 'scripts/209_genomic_accessibility_heads.py')
H = importlib.util.module_from_spec(spec); spec.loader.exec_module(H)
sys.path.insert(0, str(ROOT / 'src'))
from convex_head import ConvexHead, predict

CFG = json.loads((ROOT / 'configs/accessibility_genomic_v2.json').read_text())
DOUBLETS = Path(CFG['cells']['doublet_exclusion']['file'])
OUT = H.OUT.parent / 'accessibility_genomic_v2' / 'rung0'

VARIANTS = {'primary': ['genotype_supported'],
            'minus_screening': ['genotype_supported', 'screening_candidate']}
# arm: (209 representation, DNA rows, variant). Every arm carries the RNA depth column, as in v1.
ARMS = {'schpf': ('schpf', 'intact', 'primary'),
        'depth': (None, 'intact', 'primary'),
        'subtype': ('subtype_onehot', 'intact', 'primary'),
        'schpf_permuted': ('schpf', 'permuted', 'primary'),
        'schpf_minus_screening': ('schpf', 'intact', 'minus_screening'),
        'depth_minus_screening': (None, 'intact', 'minus_screening')}
COMPARISONS = [('schpf', 'depth'), ('schpf', 'schpf_permuted'), ('schpf', 'subtype'), ('subtype', 'depth'),
               ('schpf_minus_screening', 'depth_minus_screening')]
EVALUATIONS = ['fit', 'validation']          # cells x fold 4; fit is primary, validation secondary
DRAWS, BLOCK_SEED, CELL_SEED, THIN_SEEDS = 1000, 42, 43, range(42, 52)
METRIC = 'pearson_residual_own_margins_v2'   # v1 2026-10-15 (log1p failure); v2 2026-10-17 (prediction against its own margins)


def config_sha():
    """Fingerprint of what the fits depend on: cell and region definitions, inputs, arms and solver.
    Metric, uncertainty and amendment text are scoring-side and may change without refitting."""
    fit = {k: CFG[k] for k in ('inherits', 'cells', 'rna_inputs', 'regions', 'dna_projection')}
    return hashlib.sha256(json.dumps({**fit, 'arms': ARMS, 'solver': H.CFG['solver']}, sort_keys=True).encode()).hexdigest()


def restrict(d, variant):
    tier = pd.read_csv(DOUBLETS, sep='\t', index_col=0).tier.reindex(d['cells'].index.astype(str))
    assert tier.notna().all(), 'doublets.tsv does not cover every cell'
    keep = ~tier.isin(VARIANTS[variant]).to_numpy()
    return {**d, 'ids': {s: v[keep[v]] for s, v in d['ids'].items()}}


def design(rep, dna, d):
    """209 design() with the arm spec passed in; z-scoring uses the retained fit cells."""
    x, extra = H.representation(rep, d)
    x = np.column_stack([x, np.log(d['cells'].rna_counts_permitted.to_numpy(float))])
    fit = d['ids']['fit']; sd = x[fit].std(0); keep = sd > 1e-12
    x = (x[:, keep] - x[fit][:, keep].mean(0)) / sd[keep]
    perm = {s: np.random.default_rng(42).permutation(len(v)) if dna == 'permuted' else np.arange(len(v)) for s, v in d['z'].items()}
    return dict(h=x, offset=np.zeros(len(x)), perm=perm, extra=extra, dropped_constant_columns=int((~keep).sum()))


def fit_arm(arm, d, x):
    dest = OUT / arm; dest.mkdir(parents=True, exist_ok=True)
    record = {'arm': arm, 'spec': ARMS[arm], 'config_sha256': config_sha(), 'doublets_sha256': H.sha(DOUBLETS),
              'cells_fit': int(len(d['ids']['fit'])), 'inputs': {**d['inputs'], **x['extra']}}
    record = json.loads(json.dumps(record))   # tuples become lists, as when read back from provenance.json
    me = 'scripts/320_v2_rung0.py'   # recorded at fit time but not guarded: later edits touch scoring only
    if (dest / 'provenance.json').exists():
        stored = json.loads((dest / 'provenance.json').read_text())
        stored['inputs'] = {k: v for k, v in stored['inputs'].items() if k != me}
        assert {k: stored.get(k) for k in record} == record, f'{arm}: inputs changed; use a new rung version'
    else:
        H.save({**record, 'inputs': {**record['inputs'], me: H.sha(Path(__file__))}}, dest / 'provenance.json')
    if (dest / 'complete.json').exists():
        return json.loads((dest / 'complete.json').read_text())
    fit = d['ids']['fit']; k = x['h'].shape[1]; S = H.CFG['solver']; started = time.monotonic()
    z = d['z']['train'][x['perm']['train']]
    head = ConvexHead(x['h'][fit], x['offset'][fit], [z[i:i + 8192] for i in range(0, len(z), 8192)], d['y']['train'][fit],
                      device='cpu', dtype=torch.float64, penalty=S['penalty'])
    n = [0]
    def log(_):
        n[0] += 1
        if n[0] % 50 == 0: print(arm, 'iteration', n[0], flush=True)
    final = head.fit(max_iter=S['max_iter'], gtol=S['gtol'], callback=log); loss, grad = head.objective(final.x)
    np.save(dest / 'theta.npy', final.x)
    done = {'arm': arm, 'k': k, 'dropped_constant_columns': x['dropped_constant_columns'], 'train_loss': float(loss),
            'max_abs_gradient_float64': float(np.abs(grad).max()), 'iterations': int(final.nit), 'message': str(final.message),
            'converged': bool(final.success), 'clamped': head.clamped, 'dna_projection': d['projection'],
            'seconds': time.monotonic() - started, 'theta_sha256': H.sha(dest / 'theta.npy')}
    H.save(done, dest / 'complete.json'); print(arm, 'complete', round(done['seconds']), 's', flush=True)
    return done


# ---------------------------------------------------------------- registered metric
def margins(y):
    """Cell totals T (cells x 1) and region shares p (1 x regions) of observed counts: the independence model E = T p."""
    y = np.asarray(y, dtype=np.float64)
    return y.sum(1, keepdims=True), y.sum(0, keepdims=True) / max(y.sum(), 1.)


def residuals(src, T, p, prediction=False):
    """Double-centered Pearson residuals against the independence model (amended metric, see config).
    Observed: (y - T p) / sqrt(T p). A prediction is rescaled to each cell's observed total and taken
    against its OWN independence model, (mu - T p_mu) / sqrt(T p), so only its cell x region interaction
    is scored; errors in its region totals neither leak into nor mask that (amendment 2026-10-17)."""
    src = np.asarray(src, dtype=np.float64)
    E = T * p
    if prediction:
        src = src / np.maximum(src.sum(1, keepdims=True), 1e-300) * T
        centre = T * (src.sum(0, keepdims=True) / max(src.sum(), 1e-300))
    else:
        centre = E
    a = np.where(E > 0, (src - centre) / np.sqrt(np.where(E > 0, E, 1.)), 0.)
    del E, src
    a -= a.mean(0, keepdims=True); a -= a.mean(1, keepdims=True)
    return a.astype(np.float32)


def sums(a, b, block):
    """Per-block and per-cell sums of a, b, a^2, b^2, ab (float64) for bootstrap recomputation of r."""
    terms = [a, b, a * a, b * b, a * b]
    per_cell = np.column_stack([t.sum(1, dtype=np.float64) for t in terms])
    per_block = np.column_stack([np.bincount(block, weights=t.sum(0, dtype=np.float64)) for t in terms])
    return per_block, per_cell


def colwise_r(a, b, axis):
    num = (a * b).sum(axis, dtype=np.float64); den = np.sqrt((a * a).sum(axis, dtype=np.float64) * (b * b).sum(axis, dtype=np.float64))
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def r_from(s, n):
    """Pearson r from summed [a, b, a^2, b^2, ab] over n entries; s may carry leading draw axes."""
    ma, mb = s[..., 0] / n, s[..., 1] / n
    cov = s[..., 4] / n - ma * mb
    return cov / np.sqrt((s[..., 2] / n - ma ** 2) * (s[..., 3] / n - mb ** 2))


def ceiling_of(r_half):
    sb = 2 * r_half / (1 + r_half)
    return np.sqrt(np.clip(sb, 0, None))


def observed_stats(d, cells_split, block):
    """Arm-independent pieces: observed residuals, the independence model, and the thinning ceiling
    (per-draw sums kept so the bootstrap can recompute the 10-draw average in every resample)."""
    y = d['y']['validation'][d['ids'][cells_split]].tocsr().astype(np.int64)
    hb, hc, rr, cr = [], [], [], []
    for seed in THIN_SEEDS:
        half = y.copy(); half.data = np.random.default_rng(seed).binomial(half.data, 0.5)
        A = residuals(half.toarray(), *margins(half.toarray())); other = (y - half).toarray()
        B = residuals(other, *margins(other)); del other
        b, c = sums(A, B, block); hb.append(b); hc.append(c)
        rr.append(colwise_r(A, B, 0)); cr.append(colwise_r(A, B, 1)); del A, B
    dense = y.toarray(); T, p = margins(dense)
    return dict(O=residuals(dense, T, p), T=T, p=p, half_block=np.stack(hb), half_cell=np.stack(hc),
                region_ceiling=ceiling_of(np.nanmean(rr, 0)), cell_ceiling=ceiling_of(np.nanmean(cr, 0)),
                zero_total_cells=int((T == 0).sum()))


def between_only(theta, k, x, d, ids):
    """209 evaluate() lines for the between-subtype metrics (as in script 301), used when no subtype
    keeps the registered 60 cells, where 209's within-subtype summary is undefined."""
    z = d['z']['validation'][x['perm']['validation']].astype(np.float64); y = d['y']['validation'][ids]
    mu = predict(theta, k, z.shape[1], x['h'][ids], x['offset'][ids], z); meta = d['cells'].iloc[ids]
    out = {'n_cells': len(ids), 'per_cell_nll_reported_only': float((mu.sum() - y.multiply(np.log(mu)).sum()) / mu.size),
           'count_ratio': float(mu.sum() / y.sum()), 'within_subtypes': 0, 'within_median_r': np.nan, 'within_median_ceiling': np.nan}
    for level, key in [('primary_family', 'family_r'), ('primary_subtype', 'subtype_r')]:
        groups = [np.flatnonzero(meta[level].eq(g)) for g in sorted(meta[level].unique())]
        out[key] = H.pattern(np.vstack([np.asarray(y[g].mean(0)).ravel() for g in groups]), np.vstack([mu[g].mean(0) for g in groups]))
    return out


def score_arm(arm, d, x, done, obs, cells_split, block):
    f = OUT / arm / f'stats_{cells_split}_x_validation.npz'
    if f.exists() and str(np.load(f)['theta_sha256']) == done['theta_sha256'] and str(np.load(f)['metric']) == METRIC:
        return
    theta = np.load(OUT / arm / 'theta.npy'); assert H.sha(OUT / arm / 'theta.npy') == done['theta_sha256']
    ids = d['ids'][cells_split]; z = d['z']['validation'][x['perm']['validation']].astype(np.float64)
    P = residuals(predict(theta, done['k'], z.shape[1], x['h'][ids], x['offset'][ids], z), obs['T'], obs['p'], prediction=True)
    pb, pc = sums(obs['O'], P, block)
    region_r, cell_r = colwise_r(obs['O'], P, 0), colwise_r(obs['O'], P, 1)
    del P
    if (d['cells'].iloc[ids].primary_subtype.value_counts() >= 60).any():
        v1, within = H.evaluate(theta, done['k'], x, d, cells_split, 'validation')
    else:   # 209's within-subtype summary needs a subtype with 60 cells; report between-subtype metrics only
        v1, within = between_only(theta, done['k'], x, d, ids), pd.DataFrame()
    within.to_csv(OUT / arm / f'within_{cells_split}_x_validation.csv', index=False)
    H.save(v1, OUT / arm / f'metrics_v1_{cells_split}_x_validation.json')
    np.savez(f, per_block=pb, per_cell=pc, region_r=region_r, cell_r=cell_r, theta_sha256=done['theta_sha256'], metric=METRIC)
    print(arm, cells_split, 'scored', flush=True)


# ---------------------------------------------------------------- summary and bootstrap
def summarize(variant_stats, regions_per_block):
    rows, comps = [], []
    rngb, rngc = np.random.default_rng(BLOCK_SEED), np.random.default_rng(CELL_SEED)
    for cs in EVALUATIONS:
        nb = len(regions_per_block)
        n_cells = {v: s[cs]['half_cell'].shape[1] for v, s in variant_stats.items()}
        wb = np.stack([np.bincount(rngb.integers(0, nb, nb), minlength=nb) for _ in range(DRAWS)]).astype(float)
        wc = {v: np.stack([np.bincount(rngc.integers(0, n, n), minlength=n) for _ in range(DRAWS)]).astype(float) for v, n in n_cells.items()}
        draws = {}
        for arm, (_, _, variant) in ARMS.items():
            obs = variant_stats[variant][cs]
            st = np.load(OUT / arm / f'stats_{cs}_x_validation.npz')
            v1 = json.loads((OUT / arm / f'metrics_v1_{cs}_x_validation.json').read_text())
            nc = n_cells[variant]; nentries_block = regions_per_block * nc; nentries_cell = np.full(nc, regions_per_block.sum())
            r = float(r_from(st['per_block'].sum(0), nentries_block.sum()))
            # ceiling: average the half-half r over thinning draws, then Spearman-Brown, in the point and in every resample
            ceil = float(ceiling_of(r_from(obs['half_block'].sum(1), nentries_block.sum()).mean()))
            rb = r_from(wb @ st['per_block'], wb @ nentries_block)
            cb = ceiling_of(np.mean([r_from(wb @ h, wb @ nentries_block) for h in obs['half_block']], 0))
            rc = r_from(wc[variant] @ st['per_cell'], wc[variant] @ nentries_cell)
            cc = ceiling_of(np.mean([r_from(wc[variant] @ h, wc[variant] @ nentries_cell) for h in obs['half_cell']], 0))
            draws[arm] = dict(block=rb / cb, cell=rc / cc)
            rows.append(dict(arm=arm, variant=variant, evaluation=f'{cs}_x_fold4', n_cells=nc, n_regions=int(regions_per_block.sum()),
                             pooled_r=r, ceiling=ceil, pooled_r_fraction=r / ceil,
                             fraction_block_ci_low=float(np.quantile(rb / cb, .025)), fraction_block_ci_high=float(np.quantile(rb / cb, .975)),
                             fraction_cell_ci_low=float(np.quantile(rc / cc, .025)), fraction_cell_ci_high=float(np.quantile(rc / cc, .975)),
                             per_region_median_r=float(np.nanmedian(st['region_r'])), per_region_median_ceiling=float(np.nanmedian(obs['region_ceiling'])),
                             per_cell_median_r=float(np.nanmedian(st['cell_r'])), per_cell_median_ceiling=float(np.nanmedian(obs['cell_ceiling'])),
                             family_r=v1['family_r'], subtype_r=v1['subtype_r'], within_median_r=v1['within_median_r'],
                             within_median_ceiling=v1['within_median_ceiling'], per_cell_nll_reported_only=v1['per_cell_nll_reported_only'],
                             count_ratio=v1['count_ratio']))
        point = {r['arm']: r['pooled_r_fraction'] for r in rows if r['evaluation'] == f'{cs}_x_fold4'}
        for a, b in COMPARISONS:
            db, dc = draws[a]['block'] - draws[b]['block'], draws[a]['cell'] - draws[b]['cell']
            lo, hi = np.quantile(db, [.025, .975])
            comps.append(dict(evaluation=f'{cs}_x_fold4', model=a, reference=b, difference=point[a] - point[b],
                              block_ci_low=float(lo), block_ci_high=float(hi), block_excludes_zero=bool(lo > 0 or hi < 0),
                              cell_ci_low=float(np.quantile(dc, .025)), cell_ci_high=float(np.quantile(dc, .975))))
    return pd.DataFrame(rows), pd.DataFrame(comps)


def main(summary_only=False, fit_only=False):
    assert Path('/HOUND_DATA').is_dir()
    assert H.sha(DOUBLETS) == CFG['cells']['doublet_exclusion']['sha256'], 'doublets.tsv changed since the decision was recorded'
    OUT.mkdir(parents=True, exist_ok=True)
    d = H.load()
    manifest = pd.read_csv(H.GEN / 'peak_manifest.csv.gz').query("cache_run == 'da2_42' and eligible").set_index('cache_row')
    windows = manifest.loc[d['regions']['validation'], 'window_id'].to_numpy()
    _, block = np.unique(windows, return_inverse=True); regions_per_block = np.bincount(block).astype(float)
    variant_stats, done = {}, {}
    for variant in VARIANTS:
        dv = restrict(d, variant)
        arms = [a for a, s in ARMS.items() if s[2] == variant]
        designs = {a: design(ARMS[a][0], ARMS[a][1], dv) for a in arms}
        if not summary_only:
            for a in arms:
                done[a] = fit_arm(a, dv, designs[a])
        if fit_only:
            continue
        variant_stats[variant] = {}
        for cs in EVALUATIONS:
            obs = observed_stats(dv, cs, block)
            if not summary_only:
                for a in arms:
                    score_arm(a, dv, designs[a], done[a], obs, cs, block)
            variant_stats[variant][cs] = {k: v for k, v in obs.items() if k != 'O'}
            del obs
    if fit_only:
        return
    table, comps = summarize(variant_stats, regions_per_block)
    table.to_csv(OUT / 'rung0_metrics.csv', index=False); comps.to_csv(OUT / 'rung0_comparisons.csv', index=False)
    fits = {a: json.loads((OUT / a / 'complete.json').read_text()) for a in ARMS}
    summary = {'config_sha256': config_sha(), 'doublets_sha256': CFG['cells']['doublet_exclusion']['sha256'],
               'blocks': int(len(regions_per_block)), 'draws': DRAWS,
               'zero_total_cells': {v: {cs: s[cs]['zero_total_cells'] for cs in s} for v, s in variant_stats.items()},
               'fits': {a: {k: f[k] for k in ['k', 'iterations', 'converged', 'max_abs_gradient_float64', 'seconds', 'theta_sha256']} for a, f in fits.items()},
               'metrics': table.to_dict(orient='records'), 'comparisons': comps.to_dict(orient='records')}
    H.save(summary, OUT / 'summary.json')
    print(table[['arm', 'evaluation', 'pooled_r', 'ceiling', 'pooled_r_fraction', 'within_median_r', 'subtype_r']].to_string(index=False))
    print(comps.to_string(index=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--summary', action='store_true'); p.add_argument('--fit-only', action='store_true'); a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / 'run.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.set_num_threads(8)
    main(summary_only=a.summary, fit_only=a.fit_only)

"""Evaluate predicted nucleus-by-region rates on the registered development columns. Keep row depth, peak margins, thinning seeds and genomic bootstrap blocks matched across arms."""
from pathlib import Path
import argparse, importlib.util, json, sys
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from hound import save_json, sha


def _mod(rel, argv):
    spec = importlib.util.spec_from_file_location(Path(rel).stem, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    old, sys.argv = sys.argv, argv
    try:
        spec.loader.exec_module(m)
    finally:
        sys.argv = old
    return m


R = _mod('scripts/320_v2_rung0.py', ['320'])
C368 = _mod('scripts/368_hound_campaign.py', ['368'])
C749 = _mod('scripts/749_hound_contrast_calibration.py', ['749'])
R740 = _mod('scripts/740_hound_stage_b_rates.py', ['740'])


def colr(a, b):
    """Pearson r down each column."""
    a = a - a.mean(0); b = b - b.mean(0)
    den = np.sqrt((a * a).sum(0) * (b * b).sum(0))
    return np.where(den > 0, (a * b).sum(0) / np.where(den > 0, den, 1), np.nan)


def average_precision(labels, scores):
    """Average precision down each column (labels boolean, nuclei x peaks); ties broken by a stable sort."""
    order = np.argsort(-scores, axis=0, kind='stable')
    hit = np.take_along_axis(labels, order, 0).astype(float)
    prec = np.cumsum(hit, 0) / np.arange(1, len(hit) + 1)[:, None]
    n = hit.sum(0)
    return np.where(n > 0, (prec * hit).sum(0) / np.where(n > 0, n, 1), np.nan)


def per_peak(dense, mu, gate):
    """All per-peak and per-nucleus readouts of one prediction on the held-out nuclei."""
    T, p = R.margins(dense)
    scaled = mu / mu.sum(1, keepdims=True) * T                      # each nucleus's total matched to observed
    E = T * p
    s = np.sqrt(np.where(E > 0, E, 1.))
    o1 = np.where(E > 0, (dense - E) / s, 0.)[:, gate]              # Pearson residuals, no double-centering
    p1 = np.where(E > 0, (scaled - T * (scaled.sum(0, keepdims=True) / scaled.sum())) / s, 0.)[:, gate]
    O = R.residuals(dense, T, p); P = R.residuals(mu, T, p, prediction=True)
    out = dict(peak_r_wc=colr(o1, p1), peak_r_dc=R.colwise_r(O, P, 0)[gate], cell_r=R.colwise_r(O, P, 1))
    del O, P
    share_o, share_p = (dense / T)[:, gate], (mu / mu.sum(1, keepdims=True))[:, gate]
    out['peak_spearman'] = colr(rankdata(share_o, axis=0), rankdata(share_p, axis=0))
    out['peak_ap'] = average_precision(dense[:, gate] > 0, scaled[:, gate])
    return out


def enrichment(M, totals, member, eps):
    return C749.enrichment(M, totals, member, eps)


def run(config, only):
    cfg = json.loads(config.read_text())
    root = ROOT / cfg['data_root']
    assert root.is_dir(), f'data root {root} missing'
    src = root / cfg['source_output']
    out = ROOT / cfg['output']; cache = out / 'per_arm'; cache.mkdir(parents=True, exist_ok=True)
    scoring = {k: cfg[k] for k in ['seed', 'min_heldout_fragments', 'min_ceiling', 'min_subtype_nuclei', 'pseudocount_cpm',
                                    'split_seeds', 'bootstrap_draws', 'shuffle_draws']}
    q = np.load(src / 'prepared.npz', allow_pickle=True)
    cols, val, fit = q['development_columns'], q['val'], q['fit']
    y = sparse.load_npz(src / 'development_counts.npz').tocsr()[val][:, cols].tocsr().astype(np.int64)
    dense = y.toarray().astype(float)
    T = dense.sum(1)
    pp = pd.read_csv(root / cfg['gate_table'])
    assert (pp.column.to_numpy() == cols).all()
    gate = ((pp.heldout_fragments >= cfg['min_heldout_fragments']) & (pp.ceiling >= cfg['min_ceiling'])).to_numpy()
    meta = pd.read_csv(src / 'development_peaks.csv.gz')
    blocks = np.unique(meta.iloc[cols].window_id, return_inverse=True)[1]
    bg = blocks[gate]
    sub = pd.read_csv(src / 'cells.csv', index_col=0).reindex(q['cell_ids'].astype(str)).primary_subtype.to_numpy(str)[val]
    names = [s for s, n in pd.Series(sub).value_counts().items() if n >= cfg['min_subtype_nuclei']]
    eps = cfg['pseudocount_cpm']
    Xg = dense[:, gate]
    rel, obs_enr = {}, {}
    for name in names:                                              # split-half reliability of each observed contrast
        m = sub == name
        h = []
        for sd in cfg['split_seeds']:
            a = np.random.default_rng(sd).binomial(Xg.astype(np.int64), .5)
            h.append(np.corrcoef(enrichment(a, a.sum(1), m, eps), enrichment(Xg - a, (Xg - a).sum(1), m, eps))[0, 1])
        rh = float(np.mean(h)); rel[name] = 2 * rh / (1 + rh)
        obs_enr[name] = enrichment(Xg, T, m, eps)
    ap_indep = average_precision(Xg > 0, np.repeat(T[:, None], int(gate.sum()), 1))   # depth alone
    totals = np.load(src / 'oracles/frozen_totals.npz')['totals']
    poincare = lambda d: np.load(root / cfg['hyperbolic'] / f'd{d}' / 'poincare.npy')

    def load(arm):
        if 'run' in arm:
            r = arm['run']
            f = root / cfg['runs_root'] / f"arm_{r['arm']}_seed{r['seed']}" / r['arm'] / f"epoch_{r['epoch']}_development.npz"
            dev = np.load(f)
            np.testing.assert_array_equal(dev['cell_ids'], q['cell_ids'])
            tmp = cache / f"{arm['name']}.rates.pending.npy"
            mu = np.asarray(R740.rates(dev, q['h'], totals, fit, poincare, tmp), float)[:, cols]
            tmp.unlink()
        else:
            mu = np.asarray(np.load(root / cfg['rates'] / f"{arm['rates']}.npy", mmap_mode='r'), float)[:, cols]
        if arm.get('gamma', 1.0) != 1.0:
            mu = C749.rescale(mu, arm['gamma'])                     # per-peak mean over ALL nuclei, as 749
        own = mu[fit].sum(0) / mu[fit].sum()                        # the arm's own peak shares on TRAINING nuclei
        return mu[val], np.outer(T, own)

    def score(mu, own, draws):
        met, frac = C368.metric(y, mu, blocks, draws, cfg['seed'])
        v = per_peak(dense, mu, gate)
        v['peak_ap_lift'] = v.pop('peak_ap') - ap_indep
        rs, sl = [], []
        for name in names:
            pe = enrichment(mu[:, gate], T, sub == name, eps)
            rs.append(np.corrcoef(obs_enr[name], pe)[0, 1]); sl.append(np.polyfit(obs_enr[name], pe, 1)[0] / rel[name])
        row = dict(pooled_r_fraction=met['pooled_r_fraction'], peak_r_wc=np.nanmean(v['peak_r_wc']),
                   peak_r_dc=np.nanmean(v['peak_r_dc']), cell_r=np.nanmean(v['cell_r']),
                   peak_spearman=np.nanmean(v['peak_spearman']), nll_gain=C749.poisson_nll(y, own) - C749.poisson_nll(y, mu),
                   ap_lift=np.nanmean(v['peak_ap_lift']), subtype_r=float(np.median(rs)),
                   subtype_slope_corrected=float(np.median(sl)))
        return {k: float(x) for k, x in row.items()}, v, frac

    def identity(arm):
        return json.dumps(dict(arm=arm, scoring=scoring, code=sha(__file__)), sort_keys=True)

    def cached(arm):
        f = cache / f"{arm['name']}.npz"
        if f.exists():
            z = np.load(f, allow_pickle=True)
            if str(z['identity']) == identity(arm):
                return z
        return None

    wanted = [a for a in cfg['arms'] if only is None or a['name'] in only]
    for arm in wanted:
        if cached(arm) is not None:
            continue
        mu, own = load(arm)
        row, v, frac = score(mu, own, cfg['bootstrap_draws'])
        extra = {}
        if arm['name'] == cfg['shuffle_arm']:
            sh = pd.DataFrame([score(mu[np.random.default_rng(cfg['seed'] + i).permutation(len(mu))], own, 1)[0]
                               for i in range(cfg['shuffle_draws'])])
            extra = dict(shuffle_mean=json.dumps(sh.mean().to_dict()), shuffle_sd=json.dumps(sh.std(ddof=1).to_dict()))
        np.savez_compressed(cache / f"{arm['name']}.npz", identity=identity(arm), row=json.dumps(row), frac=frac,
                            **{k: x for k, x in v.items() if k != 'cell_r'}, **extra)
        print('ARM', arm['name'], json.dumps({k: round(x, 5) for k, x in row.items()}), flush=True)
    missing = [a['name'] for a in cfg['arms'] if cached(a) is None]
    if missing:
        print('NOT ASSEMBLED, arms still to score:', missing, flush=True)
        return

    Z = {a['name']: cached(a) for a in cfg['arms']}
    rowof = {n: json.loads(str(z['row'])) for n, z in Z.items()}
    assert abs(rowof[cfg['known_answer_arm']]['pooled_r_fraction'] - cfg['known_answer_fraction']) <= cfg['known_answer_tol']
    a, b, want, tol = cfg['known_answer_delta']
    got = 100 * (rowof[a]['pooled_r_fraction'] - rowof[b]['pooled_r_fraction'])
    assert abs(got - want) <= tol, f'{a} - {b} is {got:+.4f} points, the pre-failure record says {want:+.3f}'
    print('KNOWN ANSWERS passed: %s %.6f; %s - %s %+.4f points (record %+.3f)'
          % (cfg['known_answer_arm'], rowof[cfg['known_answer_arm']]['pooled_r_fraction'], a, b, got, want), flush=True)

    rng = np.random.default_rng(cfg['seed'])
    ub = np.unique(bg); pos = {b_: np.where(bg == b_)[0] for b_ in ub}
    picks = [np.concatenate([pos[b_] for b_ in rng.choice(ub, len(ub))]) for _ in range(cfg['bootstrap_draws'])]
    rows, deltas = [], []
    for arm in cfg['arms']:
        n = arm['name']; rows.append(dict(arm=n, family=arm.get('family', n), reference=arm.get('reference', ''), **rowof[n]))
        if not arm.get('reference'):
            continue
        ref = arm['reference']
        d = dict(arm=n, family=arm.get('family', n), reference=ref)
        f = Z[n]['frac'] - Z[ref]['frac']
        d['pooled_r_fraction'] = rowof[n]['pooled_r_fraction'] - rowof[ref]['pooled_r_fraction']
        d['pooled_r_fraction_lo'], d['pooled_r_fraction_hi'] = [float(x) for x in np.quantile(f, [.025, .975])]
        for k, name in [('peak_r_wc', 'peak_r_wc'), ('peak_r_dc', 'peak_r_dc'), ('peak_spearman', 'peak_spearman'), ('peak_ap_lift', 'ap_lift')]:
            diff = Z[n][k] - Z[ref][k]
            boot = np.array([np.nanmean(diff[i]) for i in picks])
            d[name] = float(np.nanmean(diff)); d[name + '_lo'], d[name + '_hi'] = [float(x) for x in np.quantile(boot, [.025, .975])]
        for k in ['cell_r', 'nll_gain', 'subtype_r', 'subtype_slope_corrected']:
            d[k] = rowof[n][k] - rowof[ref][k]
        deltas.append(d)
    zs = Z[cfg['shuffle_arm']]
    rows.append(dict(arm='shuffled nuclei, mean', family='floor', reference='', **json.loads(str(zs['shuffle_mean']))))
    rows.append(dict(arm='shuffled nuclei, sd', family='floor', reference='', **json.loads(str(zs['shuffle_sd']))))
    t = pd.DataFrame(rows); t.to_csv(out / 'panel.csv', index=False)
    dt = pd.DataFrame(deltas); dt.to_csv(out / 'deltas_vs_reference.csv', index=False)
    save_json(dict(held_out_nuclei=int(len(val)), peaks=int(len(cols)), gated=int(gate.sum()),
                   subtypes={n: int((sub == n).sum()) for n in names}, reliability=rel,
                   ap_depth_alone=float(np.nanmean(ap_indep)), inputs='rebuilt by script 752, approximate frozen totals'),
              out / 'summary.json')
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
    keep = ['arm', 'pooled_r_fraction', 'peak_r_wc', 'peak_spearman', 'nll_gain', 'ap_lift', 'subtype_r', 'subtype_slope_corrected']
    print('\n' + t[keep].round(5).to_string(index=False), '\n\nDELTAS vs matched reference\n' + dt[keep].round(5).to_string(index=False), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--only', nargs='*', default=None)
    run(**vars(p.parse_args()))

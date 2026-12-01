"""Is HOUND's cell-varying prediction systematically too flat, and does fixing it help?."""
from pathlib import Path
import argparse, importlib.util, json, sys
import numpy as np
import pandas as pd
from scipy import sparse
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from hound import save_json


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


def rescale(mu, gamma):
    """Scale the nucleus x peak interaction of the log rate by gamma; renormalise rows to the original totals."""
    log = np.log(np.maximum(mu, 1e-300))
    m = log.mean(0, keepdims=True)                     # per-peak mean over nuclei
    out = np.exp(m + gamma * (log - m))
    return out / out.sum(1, keepdims=True) * mu.sum(1, keepdims=True)


def poisson_nll(y, mu):
    """Per-entry Poisson NLL with each nucleus's predicted total matched to its observed total, so this scores the
    distribution across peaks only and never the depth, which gamma must not be allowed to change."""
    p = mu / mu.sum(1, keepdims=True) * np.asarray(y.sum(1))
    return float((p.sum() - y.multiply(np.log(np.maximum(p, 1e-300))).sum()) / p.size)


def enrichment(M, totals, member, eps):
    a = M[member].sum(0) / max(totals[member].sum(), 1) * 1e6
    b = M[~member].sum(0) / max(totals[~member].sum(), 1) * 1e6
    return np.log2((a + eps) / (b + eps))


def run(config):
    cfg = json.loads(config.read_text())
    assert cfg['compute_units'] == 0 and cfg['sealed_fold'] == 3
    assert Path('/HOUND_DATA').is_dir(), 'external volume not mounted'
    src, cache = Path(cfg['source_output']), Path(cfg['cache'])
    q = np.load(src / 'prepared.npz', allow_pickle=True)
    cols, fit, val = q['development_columns'], q['fit'], q['val']
    cid = pd.Index(q['cell_ids'].astype(str))
    sub = pd.read_csv(cache / 'primary_subtypes.csv', index_col=0).reindex(cid)['primary_subtype'].to_numpy()
    y = sparse.load_npz(src / 'development_counts.npz').tocsr()
    lib = np.asarray(y.sum(1)).ravel()
    pp = pd.read_csv(cache / 'per_peak.csv.gz')
    meta = pd.read_csv(src / 'development_peaks.csv.gz')
    blocks = np.unique(meta.iloc[cols].window_id, return_inverse=True)[1]
    gate = ((pp.heldout_fragments >= cfg['min_heldout_fragments'])
            & (pp.ceiling >= cfg['min_ceiling'])).to_numpy()
    mu0 = np.asarray(np.load(Path(cfg['rates']) / f"{cfg['arm']}.npy", mmap_mode='r'), float)[:, cols]
    yd = y[:, cols].tocsr()
    eps = cfg['pseudocount_cpm']
    names = [s for s in pd.Series(sub).value_counts().index if (sub == s).sum() >= cfg['min_subtype_nuclei']]

    # reliability of each subtype's observed contrast, over the gated peaks (as 747)
    Xg = yd[:, gate].toarray()
    rel = {}
    for name in names:
        m = sub == name
        h = [np.corrcoef(enrichment(a := np.random.default_rng(s).binomial(Xg.astype(np.int64), .5),
                                    a.sum(1), m, eps),
                         enrichment(Xg - a, (Xg - a).sum(1), m, eps))[0, 1] for s in cfg['split_seeds']]
        rh = float(np.mean(h)); rel[name] = 2 * rh / (1 + rh)

    rows = []
    for gamma in cfg['gammas']:
        mu = mu0 if gamma == 1.0 else rescale(mu0, gamma)
        r = dict(gamma=gamma,
                 nll_fit=poisson_nll(yd[fit], mu[fit]),
                 nll_heldout=poisson_nll(yd[val], mu[val]))
        met, _ = C368.metric(yd[val], mu[val], blocks, 1, cfg['seed'])
        r['pooled_r_fraction_heldout'] = met['pooled_r_fraction']
        r['pooled_r_fraction_fit'] = C368.metric(yd[fit], mu[fit], blocks, 1, cfg['seed'])[0]['pooled_r_fraction']
        sl = []
        for name in names:
            m = sub == name
            obs = enrichment(Xg, lib, m, eps)
            p = enrichment(mu[:, gate], lib, m, eps)
            sl.append(float(np.polyfit(obs, p, 1)[0]) / rel[name])
        r['subtype_slope_corrected'] = float(np.median(sl))
        rows.append(r)
        print('GAMMA', json.dumps({k: round(v, 6) for k, v in r.items()}), flush=True)
    t = pd.DataFrame(rows)
    base = t[t.gamma == 1.0].iloc[0]
    by_nll = t.loc[t.nll_fit.idxmin()]                       # selected on FIT nuclei, likelihood
    by_metric = t.loc[t.pooled_r_fraction_fit.idxmax()]      # selected on FIT nuclei, registered metric
    lo_n, hi_n = cfg['known_answer_neighbourhood']
    near = t[(t.gamma >= lo_n) & (t.gamma <= hi_n)]
    spread = float(near.pooled_r_fraction_heldout.max() - near.pooled_r_fraction_heldout.min())
    assert spread <= cfg['known_answer_max_spread'], (
        f'pooled_r_fraction moves {spread:.5f} over gamma in [{lo_n}, {hi_n}], above '
        f"{cfg['known_answer_max_spread']}: the decomposition is not isolating the interaction")
    # bootstrap the metric difference at the metric-selected gamma, paired on the same draws
    muB = mu0 if by_metric.gamma == 1.0 else rescale(mu0, by_metric.gamma)
    _, f1 = C368.metric(yd[val], mu0[val], blocks, cfg['bootstrap_draws'], cfg['seed'])
    _, f2 = C368.metric(yd[val], muB[val], blocks, cfg['bootstrap_draws'], cfg['seed'])
    diff = f2 - f1
    ci = [float(x) for x in np.quantile(diff, [.025, .975])]
    out = ROOT / cfg['output']; out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / 'gamma_sweep.csv', index=False)
    save_json(dict(arm=cfg['arm'], n_peaks=int(len(cols)), n_gated=int(gate.sum()),
                   gamma_by_likelihood_on_fit=float(by_nll.gamma),
                   gamma_by_metric_on_fit=float(by_metric.gamma),
                   nll_heldout_at_1=float(base.nll_heldout),
                   nll_heldout_at_metric_gamma=float(by_metric.nll_heldout),
                   metric_heldout_at_1=float(base.pooled_r_fraction_heldout),
                   metric_heldout_at_metric_gamma=float(by_metric.pooled_r_fraction_heldout),
                   metric_gain_points=float(100 * diff.mean()), metric_gain_ci_points=[100 * c for c in ci],
                   slope_at_1=float(base.subtype_slope_corrected),
                   slope_at_metric_gamma=float(by_metric.subtype_slope_corrected),
                   known_answer_spread_near_1=spread,
                   reliability_median=float(np.median(list(rel.values())))),
              out / 'summary.json')
    print('\n' + t.round(5).to_string(index=False), flush=True)
    print('\nKNOWN ANSWER passed: metric spread over gamma in %s is %.5f' % (cfg['known_answer_neighbourhood'],
                                                                              spread), flush=True)
    print('gamma by LIKELIHOOD on fit nuclei: %.2f' % by_nll.gamma, flush=True)
    print('gamma by METRIC on fit nuclei:     %.2f' % by_metric.gamma, flush=True)
    print('held-out metric  %.5f -> %.5f  %+.4f pts  95%% CI [%+.4f, %+.4f]' % (
        base.pooled_r_fraction_heldout, by_metric.pooled_r_fraction_heldout,
        100 * diff.mean(), 100 * ci[0], 100 * ci[1]), flush=True)
    print('held-out Poisson NLL %.6f -> %.6f (%+.6f, WORSE)' % (
        base.nll_heldout, by_metric.nll_heldout, by_metric.nll_heldout - base.nll_heldout), flush=True)
    print('subtype slope %.3f -> %.3f' % (base.subtype_slope_corrected,
                                          by_metric.subtype_slope_corrected), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    run(**vars(p.parse_args()))

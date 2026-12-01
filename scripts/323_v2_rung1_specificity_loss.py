"""accessibility_genomic_v2 rung 1: specificity loss (config ladder.reordered_2026_10_17.order.1_specificity_loss)."""
from pathlib import Path
import importlib.util, json, sys, time
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('rung0', ROOT / 'scripts/320_v2_rung0.py')
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
H = R.H
sys.path.insert(0, str(ROOT / 'src'))
from profile_head import ProfileHead

RUNG0 = R.OUT
OUT = R.OUT.parent / 'rung1'
LAMBDAS = [3, 10, 30]


def fit(lam, d, x, start):
    dest = OUT / f'schpf_lam{lam}'; dest.mkdir(parents=True, exist_ok=True)
    if (dest / 'complete.json').exists():
        return json.loads((dest / 'complete.json').read_text())
    H.save({'arm': f'schpf_lam{lam}', 'lambda': lam, 'base': 'rung0 schpf design and cells', 'config_sha256': R.config_sha(),
            'doublets_sha256': H.sha(R.DOUBLETS), 'inputs': {**d['inputs'], **x['extra'], 'src/profile_head.py': H.sha(ROOT / 'src/profile_head.py'),
            'scripts/323_v2_rung1_specificity_loss.py': H.sha(Path(__file__))}}, dest / 'provenance.json')
    fitc = d['ids']['fit']; S = H.CFG['solver']; started = time.monotonic()
    z = d['z']['train']
    head = ProfileHead(x['h'][fitc], x['offset'][fitc], [z[i:i + 8192] for i in range(0, len(z), 8192)], d['y']['train'][fitc],
                       lam=lam, device='cpu', dtype=torch.float64, penalty=S['penalty'])
    n = [0]
    def log(_):
        n[0] += 1
        if n[0] % 50 == 0: print(f'lam {lam} iteration {n[0]}', flush=True)
    final = head.fit(theta=start, max_iter=S['max_iter'], gtol=S['gtol'], callback=log); loss, grad = head.objective(final.x)
    np.save(dest / 'theta.npy', final.x)
    done = {'arm': f'schpf_lam{lam}', 'lambda': lam, 'k': x['h'].shape[1], 'train_loss': float(loss), 'max_abs_gradient_float64': float(np.abs(grad).max()),
            'iterations': int(final.nit), 'message': str(final.message), 'converged': bool(final.success), 'clamped': head.clamped,
            'seconds': time.monotonic() - started, 'theta_sha256': H.sha(dest / 'theta.npy'), 'warm_start': True}
    H.save(done, dest / 'complete.json'); print(f'lam {lam} complete', round(done['seconds']), 's', flush=True)
    return done


def compare(arms, obs_by_split, regions_per_block, reference='schpf'):
    """Fractions and paired differences against `reference` (rung 0 scHPF by default), block and cell bootstraps as in 320."""
    rows = []
    for cs, obs in obs_by_split.items():
        nc = obs['half_cell'].shape[1]; nb = len(regions_per_block)
        n_block = regions_per_block * nc; n_cell = np.full(nc, regions_per_block.sum())
        rngb, rngc = np.random.default_rng(R.BLOCK_SEED), np.random.default_rng(R.CELL_SEED)
        wb = np.stack([np.bincount(rngb.integers(0, nb, nb), minlength=nb) for _ in range(R.DRAWS)]).astype(float)
        wc = np.stack([np.bincount(rngc.integers(0, nc, nc), minlength=nc) for _ in range(R.DRAWS)]).astype(float)
        ceil = float(R.ceiling_of(R.r_from(obs['half_block'].sum(1), n_block.sum()).mean()))
        cb = R.ceiling_of(np.mean([R.r_from(wb @ h, wb @ n_block) for h in obs['half_block']], 0))
        cc = R.ceiling_of(np.mean([R.r_from(wc @ h, wc @ n_cell) for h in obs['half_cell']], 0))
        frac = {}
        for arm, path in arms.items():
            st = np.load(path / f'stats_{cs}_x_validation.npz')
            assert str(st['metric']) == R.METRIC, f'{arm}: scored under {st["metric"]}, not {R.METRIC}; rescore before comparing'
            frac[arm] = (float(R.r_from(st['per_block'].sum(0), n_block.sum())) / ceil,
                         R.r_from(wb @ st['per_block'], wb @ n_block) / cb, R.r_from(wc @ st['per_cell'], wc @ n_cell) / cc)
        for arm in arms:
            p, b, c = frac[arm]; p0, b0, c0 = frac[reference]
            rows.append(dict(evaluation=f'{cs}_x_fold4', arm=arm, pooled_r_fraction=p, ci_low=float(np.quantile(b, .025)), ci_high=float(np.quantile(b, .975)),
                             minus_rung0=p - p0, block_ci_low=float(np.quantile(b - b0, .025)), block_ci_high=float(np.quantile(b - b0, .975)),
                             cell_ci_low=float(np.quantile(c - c0, .025)), cell_ci_high=float(np.quantile(c - c0, .975))))
    return pd.DataFrame(rows)


def main():
    assert Path('/HOUND_DATA').is_dir()
    assert H.sha(R.DOUBLETS) == R.CFG['cells']['doublet_exclusion']['sha256']
    OUT.mkdir(parents=True, exist_ok=True)
    d = R.restrict(H.load(), 'primary'); x = R.design('schpf', 'intact', d)
    r0 = json.loads((RUNG0 / 'schpf/complete.json').read_text())
    start = np.load(RUNG0 / 'schpf/theta.npy'); assert H.sha(RUNG0 / 'schpf/theta.npy') == r0['theta_sha256']
    done = {}
    for lam in LAMBDAS:
        done[lam] = fit(lam, d, x, start); start = np.load(OUT / f'schpf_lam{lam}/theta.npy')
    manifest = pd.read_csv(H.GEN / 'peak_manifest.csv.gz').query("cache_run == 'da2_42' and eligible").set_index('cache_row')
    _, block = np.unique(manifest.loc[d['regions']['validation'], 'window_id'].to_numpy(), return_inverse=True)
    rpb = np.bincount(block).astype(float)
    R.OUT = OUT                                   # 320's score_arm writes under R.OUT / arm
    obs_by_split = {}
    for cs in R.EVALUATIONS:
        obs = R.observed_stats(d, cs, block)
        for lam in LAMBDAS:
            R.score_arm(f'schpf_lam{lam}', d, x, done[lam], obs, cs, block)
        obs_by_split[cs] = {k: v for k, v in obs.items() if k != 'O'}; del obs
    arms = {'schpf': RUNG0 / 'schpf', **{f'schpf_lam{l}': OUT / f'schpf_lam{l}' for l in LAMBDAS}}
    table = compare(arms, obs_by_split, rpb)
    v1 = {a: {cs: json.loads((p / f'metrics_v1_{cs}_x_validation.json').read_text()) for cs in R.EVALUATIONS} for a, p in arms.items()}
    for k in ['subtype_r', 'family_r', 'within_median_r']:
        table[k] = [v1[a][e.split('_x_')[0]][k] for a, e in zip(table.arm, table.evaluation)]
    table.to_csv(OUT / 'rung1_comparisons.csv', index=False)
    ledger = pd.DataFrame([{'configuration': f'lambda={l}', 'iterations': done[l]['iterations'], 'converged': done[l]['converged'],
                            'seconds': round(done[l]['seconds'])} for l in LAMBDAS])
    ledger.to_csv(OUT / 'run_ledger.csv', index=False)
    pd.set_option('display.width', 250); print(table.round(4).to_string(index=False)); print(ledger.to_string(index=False))


if __name__ == '__main__':
    torch.set_num_threads(8)
    main()

"""Extra baseline references for accessibility_genomic_v2 (config amendment 2026-10-18), fitted exactly as."""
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
from convex_head import ConvexHead

REFERENCES = ['no_cell', 'technical_depth', 'family']


def design(name, d):
    cells, fit = d['cells'], d['ids']['fit']
    depth = np.log(cells.rna_counts_permitted.to_numpy(float))
    if name == 'no_cell':   # one all-zero column (k = 1): the head scales by sqrt(k), so k = 0 is undefined
        x = np.zeros((len(cells), 1))
        return dict(h=x, offset=np.zeros(len(x)), perm={s: np.arange(len(v)) for s, v in d['z'].items()}, extra={}, dropped_constant_columns=0)
    elif name == 'technical_depth':
        key = cells['sample'].astype(str) + '|' + cells.primary_subtype.astype(str)
        means = pd.Series(depth[fit], index=key.iloc[fit].to_numpy()).groupby(level=0).mean()
        x = (depth - key.map(means).fillna(depth[fit].mean()).to_numpy())[:, None]
    elif name == 'family':
        x = np.column_stack([pd.get_dummies(cells.primary_family).sort_index(axis=1).to_numpy(float), depth])
    sd = x[fit].std(0); keep = sd > 1e-12; x = (x[:, keep] - x[fit][:, keep].mean(0)) / sd[keep]
    perm = {s: np.arange(len(v)) for s, v in d['z'].items()}
    return dict(h=x, offset=np.zeros(len(x)), perm=perm, extra={}, dropped_constant_columns=0)


def fit(name, d, x):
    dest = R.OUT / name; dest.mkdir(parents=True, exist_ok=True)
    if (dest / 'complete.json').exists():
        return json.loads((dest / 'complete.json').read_text())
    H.save({'arm': name, 'config_sha256': R.config_sha(), 'doublets_sha256': H.sha(R.DOUBLETS), 'inputs': d['inputs'],
            'script': H.sha(Path(__file__))}, dest / 'provenance.json')
    f = d['ids']['fit']; S = H.CFG['solver']; t0 = time.monotonic(); z = d['z']['train']
    head = ConvexHead(x['h'][f], x['offset'][f], [z[i:i + 8192] for i in range(0, len(z), 8192)], d['y']['train'][f],
                      device='cpu', dtype=torch.float64, penalty=S['penalty'])
    final = head.fit(max_iter=S['max_iter'], gtol=S['gtol']); loss, grad = head.objective(final.x)
    np.save(dest / 'theta.npy', final.x)
    done = {'arm': name, 'k': x['h'].shape[1], 'train_loss': float(loss), 'max_abs_gradient_float64': float(np.abs(grad).max()),
            'iterations': int(final.nit), 'converged': bool(final.success), 'seconds': time.monotonic() - t0,
            'theta_sha256': H.sha(dest / 'theta.npy')}
    H.save(done, dest / 'complete.json'); print(name, 'complete', round(done['seconds']), 's', flush=True)
    return done


def main():
    assert Path('/HOUND_DATA').is_dir()
    assert H.sha(R.DOUBLETS) == R.CFG['cells']['doublet_exclusion']['sha256']
    d = R.restrict(H.load(), 'primary')
    designs = {n: design(n, d) for n in REFERENCES}
    done = {n: fit(n, d, designs[n]) for n in REFERENCES}
    manifest = pd.read_csv(H.GEN / 'peak_manifest.csv.gz').query("cache_run == 'da2_42' and eligible").set_index('cache_row')
    _, block = np.unique(manifest.loc[d['regions']['validation'], 'window_id'].to_numpy(), return_inverse=True)
    obs_by_split = {}
    for cs in R.EVALUATIONS:
        obs = R.observed_stats(d, cs, block)
        for n in REFERENCES:
            R.score_arm(n, d, designs[n], done[n], obs, cs, block)
        obs_by_split[cs] = {k: v for k, v in obs.items() if k != 'O'}; del obs
    spec = importlib.util.spec_from_file_location('rung1', ROOT / 'scripts/323_v2_rung1_specificity_loss.py')
    M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
    arms = {a: R.OUT / a for a in ['schpf', 'subtype', 'depth', 'schpf_permuted', *REFERENCES]}
    table = M.compare(arms, obs_by_split, np.bincount(block).astype(float))
    table.to_csv(R.OUT / 'references_comparisons.csv', index=False)
    pd.set_option('display.width', 250); print(table.round(4).to_string(index=False))


if __name__ == '__main__':
    torch.set_num_threads(4)
    main()

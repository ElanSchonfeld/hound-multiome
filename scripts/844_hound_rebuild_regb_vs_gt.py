"""Hound rebuild regb vs gt."""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARMS = ROOT / 'docs/hound_metric_panel_events/per_arm'
PER_PEAK = [('peak_r_wc', 'peak_r_wc'), ('peak_r_dc', 'peak_r_dc'), ('peak_spearman', 'peak_spearman'), ('peak_ap_lift', 'ap_lift')]
ROW_ONLY = ['cell_r', 'nll_gain', 'subtype_r', 'subtype_slope_corrected']


def load(name):
    z = np.load(ARMS / f'rebuild_{name}.npz', allow_pickle=True); d = {k: z[k] for k in z.files}; d['row'] = json.loads(str(d['row'])); return d


def picks_from(source, panel):
    """755 lines: gate from the gate table, blocks from development_peaks at the scored columns, rng(seed) resamples."""
    q = np.load(source / panel['source_output'] / 'prepared.npz', allow_pickle=True); cols = q['development_columns']
    pp = pd.read_csv(source / panel['gate_table']); assert (pp.column.to_numpy() == cols).all()
    gate = ((pp.heldout_fragments >= panel['min_heldout_fragments']) & (pp.ceiling >= panel['min_ceiling'])).to_numpy()
    meta = pd.read_csv(source / panel['source_output'] / 'development_peaks.csv.gz')
    blocks = np.unique(meta.iloc[cols].window_id, return_inverse=True)[1]; bg = blocks[gate]
    rng = np.random.default_rng(panel['seed']); ub = np.unique(bg); pos = {b_: np.where(bg == b_)[0] for b_ in ub}
    return [np.concatenate([pos[b_] for b_ in rng.choice(ub, len(ub))]) for _ in range(panel['bootstrap_draws'])]


def delta(A, Bs, picks):
    """A minus the mean of Bs (lists of per-arm dicts; one element each = 755's paired delta)."""
    A, Bs = (A if isinstance(A, list) else [A]), (Bs if isinstance(Bs, list) else [Bs])
    mean = lambda xs, f: np.mean([f(x) for x in xs], 0)
    d = dict(pooled_r_fraction=mean(A, lambda x: x['row']['pooled_r_fraction']) - mean(Bs, lambda x: x['row']['pooled_r_fraction']))
    f = mean(A, lambda x: x['frac']) - mean(Bs, lambda x: x['frac'])
    d['pooled_r_fraction_lo'], d['pooled_r_fraction_hi'] = [float(x) for x in np.quantile(f, [.025, .975])]
    for k, name in PER_PEAK:
        diff = mean(A, lambda x: x[k]) - mean(Bs, lambda x: x[k]); boot = np.array([np.nanmean(diff[i]) for i in picks])
        d[name] = float(np.nanmean(diff)); d[name + '_lo'], d[name + '_hi'] = [float(x) for x in np.quantile(boot, [.025, .975])]
    for k in ROW_ONLY:
        d[k] = float(mean(A, lambda x: x['row'][k]) - mean(Bs, lambda x: x['row'][k]))
    return d


def main():
    a = argparse.ArgumentParser(); a.add_argument('--source', type=Path, required=True); a = a.parse_args()
    panel = json.loads((ROOT / 'configs/hound_rebuild_panel.json').read_text()); picks = picks_from(a.source, panel)
    sel = pd.read_csv(ROOT / 'docs/hound_rebuild/stage3_summary/checkpoints_vs_stage2_pass2_per_seed.csv').query("which == 'dev_best'").set_index(['recipe', 'seed'])
    best = {(v, s): int(sel.loc[(v, s), 'epoch']) for v in ('gt', 'regB') for s in (42, 43, 44)}
    s2 = load('stage2_pass2'); ka = {}
    for s in (42, 43, 44):   # known answer: 755's stored delta vs stage-2 pass 2
        name = f'regB_s{s}_e{best[("regB", s)]}'; ours = delta(load(name), s2, picks)
        st = pd.read_csv(ROOT / f'docs/hound_rebuild/stage3_runs/regB_s{s}/deltas_vs_reference.csv').set_index('arm').loc[name]
        err = max(abs(ours[c] - float(st[c])) for c in ours); ka[name] = err
        assert err < 1e-12, ('does not reproduce 755', name, err)
    out = {'known_answer_max_abs_error_vs_755': ka, 'dev_best_pass': {f'{v}_s{s}': e for (v, s), e in best.items()}, 'per_seed': {}}
    for s in (42, 43, 44):
        out['per_seed'][str(s)] = delta(load(f'regB_s{s}_e{best[("regB", s)]}'), load(f'gt_s{s}_e{best[("gt", s)]}'), picks)
    out['mean_of_3_seeds'] = delta([load(f'regB_s{s}_e{best[("regB", s)]}') for s in (42, 43, 44)], [load(f'gt_s{s}_e{best[("gt", s)]}') for s in (42, 43, 44)], picks)
    out['rule'] = ('regB minus gt, each at its own run\'s dev-best pass (highest pooled_r_fraction on the development peaks, passes 1-42). '
                   'Intervals: 755\'s paired block bootstrap (1,000 draws over Borzoi windows, seed 42); the seed mean is taken inside each draw. '
                   'Selection optimism: each arm is the best of 42 scored passes on the same development peaks, for both recipes alike.')
    p = ROOT / 'docs/hound_rebuild/regB_vs_gt_dev_best.json'; p.write_text(json.dumps(out, indent=1, default=float) + '\n')
    m = out['mean_of_3_seeds']
    print(json.dumps(dict(known_answer=ka, mean={k: round(v, 6) for k, v in m.items()},
                          per_seed={s: [round(d['pooled_r_fraction'], 5), round(d['pooled_r_fraction_lo'], 5), round(d['pooled_r_fraction_hi'], 5)] for s, d in out['per_seed'].items()}), indent=1))


if __name__ == '__main__':
    main()

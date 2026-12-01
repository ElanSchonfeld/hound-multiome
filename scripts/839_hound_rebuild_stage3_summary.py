"""Collect per-pass scores and paired differences. Select the best development pass inside each seed before averaging across seeds."""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RECIPES, SEEDS = ('gt', 'gtev', 'regB'), (42, 43, 44)
METRICS = ['pooled_r_fraction', 'peak_r_wc', 'peak_r_dc', 'cell_r', 'peak_spearman', 'nll_gain', 'ap_lift', 'subtype_r', 'subtype_slope_corrected']
PAIRED = ['pooled_r_fraction', 'peak_r_wc', 'peak_r_dc', 'peak_spearman', 'ap_lift']


def main():
    a = argparse.ArgumentParser(); a.add_argument('--root', required=True); a = a.parse_args(); R = Path(a.root)
    rows, sel, floor = [], [], None
    for v in RECIPES:
        for s in SEEDS:
            d = R / 'panel/stage3' / f'{v}_s{s}'; st = json.loads((d / 'run_status.json').read_text()); assert st['all_scored'], (v, s)
            t = pd.read_csv(d / 'panel.csv').set_index('arm'); dt = pd.read_csv(d / 'deltas_vs_reference.csv').set_index('arm')
            fl = t.loc[['shuffled nuclei, mean', 'shuffled nuclei, sd'], METRICS]; floor = fl if floor is None else floor
            for k in range(43):
                rows.append(dict(recipe=v, seed=s, epoch=k, **t.loc[f'{v}_s{s}_e{k}', METRICS].to_dict()))
            passes = [f'{v}_s{s}_e{k}' for k in range(1, 43)]
            dev_best = int(t.loc[passes, 'pooled_r_fraction'].to_numpy().argmax()) + 1
            for label, k in (('dev_best', dev_best), ('best_epoch', st['best_epoch']), ('pass_42', 42)):
                r = dt.loc[f'{v}_s{s}_e{k}']; sel.append(dict(recipe=v, seed=s, which=label, epoch=k, reference=r.reference,
                                                              **{m: r[m] for m in PAIRED}, **{m + '_lo': r[m + '_lo'] for m in PAIRED}, **{m + '_hi': r[m + '_hi'] for m in PAIRED},
                                                              **{m: r[m] for m in ('cell_r', 'nll_gain', 'subtype_r', 'subtype_slope_corrected')},
                                                              **{'level_' + m: t.loc[f'{v}_s{s}_e{k}', m] for m in METRICS}))
    c = pd.DataFrame(rows); out = R / 'panel/stage3_summary'; out.mkdir(parents=True, exist_ok=True)
    g = c.groupby(['recipe', 'epoch'])[METRICS]; curves = pd.concat({'mean': g.mean(), 'min': g.min(), 'max': g.max()}, axis=1)
    curves.to_csv(out / 'curves_mean_range.csv'); c.to_csv(out / 'curves_per_run.csv', index=False); floor.to_csv(out / 'shuffled_floor.csv')
    sd = pd.DataFrame(sel); sd.to_csv(out / 'checkpoints_vs_stage2_pass2_per_seed.csv', index=False)
    sm = sd.groupby(['recipe', 'which'])[PAIRED + ['epoch'] + ['level_' + m for m in METRICS]].agg(['mean', 'min', 'max'])
    sm.to_csv(out / 'checkpoints_vs_stage2_pass2_mean_range.csv')
    main = sm.xs('dev_best', level='which'); main.to_csv(out / 'MAIN_dev_best_vs_stage2_pass2.csv')
    # compute, 766 units
    F = lambda f: json.loads((ROOT / 'docs/hound_metric_panel/flops' / f).read_text())
    s1, h = F('hound_stage1.json'), F('hound.json')
    cnt = json.loads((R / 'count/count_42/complete.json').read_text()); creh = json.loads((R / 'rehearsal/count/count_42/rehearsal_report.json').read_text())
    prep = np.load(R / 'selection/k40/stage3_prepared.npz', allow_pickle=True); n = len(prep['train'])
    flops = dict(stage1_forward=s1['forward_flops_per_unit'] * 9373, stage2_train=s1['train_flops_per_unit'] * 2 * 9373,
                 count_train=creh['train_flops_per_peak'] * cnt['epochs'] * cnt['train_peaks'],
                 stage3_joint_train=h['train_flops_per_unit'] * 40 * 2 * n, stage3_polish_forward=h['forward_flops_per_unit'] * 2 * n)
    flops['total_per_entrant_curve'] = sum(flops.values()); flops['units'] = '766 / 791: counted training-step FLOPs x units processed; scoring not charged'
    flops['notes'] = dict(stage3_train_peaks=n, regB_pass_length='current_set rule: equal presentations per pass, so equal FLOPs',
                          not_charged=['stage-2 monitor and fold-4 extraction forwards', 'count-model selection objectives and export', '834 3a count cache (2.6e15 forward)', '834 3b start exports', 'rung-0 L-BFGS readout (CPU)'])
    json.dump(flops, open(out / 'flops.json', 'w'), indent=1)
    print('839 CURVES (pooled_r_fraction mean [min, max] at passes 0, 1, 10, 20, 30, 40, 42)')
    for v in RECIPES:
        print(' ', v, ' '.join(f"e{k}:{curves.loc[(v, k), ('mean', 'pooled_r_fraction')]:.4f}[{curves.loc[(v, k), ('min', 'pooled_r_fraction')]:.4f},{curves.loc[(v, k), ('max', 'pooled_r_fraction')]:.4f}]" for k in (0, 1, 10, 20, 30, 40, 42)))
    print('839 MAIN: dev-best pass vs stage2_pass2 (mean [min, max] over seeds)\n', main.round(5).to_string())
    print('839 SECONDARY: best_epoch and pass 42\n', sm.drop('dev_best', level='which').round(5).to_string()); print('839 FLOPS', json.dumps({k: v for k, v in flops.items() if k != 'notes'}, default=str), flush=True)


if __name__ == '__main__':
    main()

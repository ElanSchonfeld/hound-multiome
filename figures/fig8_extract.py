"""Extract the illustrative nucleus map and validate the per-peak correlations against the scorer."""
import os
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse

B = Path(os.environ['HOUND_WORK'])
F = B / 'hound_rebuild/label_arms/frozen'
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
cfg = json.loads((Path(os.environ['HOUND_CODE']) / 'configs/mouse_k_sensitivity.json').read_text())
pc = json.loads((F / 'panel/panel_config.json').read_text())
root = Path(pc['data_root']); src = root / pc['source_output']
q = np.load(src / 'prepared.npz', allow_pickle=True)
cols, val = q['development_columns'], q['val']; ids = q['cell_ids'].astype(str)
pp = pd.read_csv(root / pc['gate_table']); assert (pp.column.to_numpy() == cols).all()
gate = ((pp.heldout_fragments >= pc['min_heldout_fragments']) & (pp.ceiling >= pc['min_ceiling'])).to_numpy()
gcols = np.flatnonzero(gate)

r = {a: np.load(F / f'panel/per_arm/{a}.npz', allow_pickle=True)['peak_r_wc'] for a in ('k40', 'subtype')}
assert len(r['k40']) == len(gcols)
peaks = pd.DataFrame({'gate_index': np.arange(len(gcols)), 'dev_column': gcols, 'r_programs': r['k40'], 'r_subtype': r['subtype'],
                      'heldout_fragments': pp.heldout_fragments.to_numpy()[gcols]})
peaks.to_csv(out / 'fig8_peaks.csv', index=False)

ok = peaks[np.isfinite(peaks.r_programs) & np.isfinite(peaks.r_subtype)]
well = ok[ok.heldout_fragments >= ok.heldout_fragments.quantile(0.75)]   # amended for legibility: a 41-fragment peak
top = well[well.r_programs >= well.r_programs.quantile(0.9)]               # gave an unreadable measured map
pick = top.loc[(top.r_programs - top.r_subtype).idxmax()]; j = int(pick.dev_column)
# j indexes the development columns (755's cols); rates are stored over all fold-4 peaks and 755 reads them as mu[:, cols]
print('EXAMPLE', pick.to_dict(), flush=True)

y = sparse.load_npz(src / 'development_counts.npz').tocsr()[:, cols]
counts = np.asarray(y[:, j].todense()).ravel(); total = np.asarray(y.sum(1)).ravel()
mir = Path(cfg['root']) / cfg['mirror']
cells = pd.read_csv(mir / cfg['inputs']['pooled_cells'], index_col=0).loc[ids]
ldep = np.log(cells.rna_counts_permitted.to_numpy(float))
u = pd.read_csv(Path(cfg['root']) / cfg['out'] / 'programs/k40/usage.csv.gz', index_col=0); u.index = u.index.astype(str)
U = u.loc[ids].to_numpy(float)
S = pd.get_dummies(cells.primary_subtype.astype(str)).to_numpy(float)

res = {}
for arm, X in (('programs', U), ('subtype', S)):
    lm = np.log(np.asarray(np.load(F / f'rates/{"k40" if arm == "programs" else "subtype"}.npy', mmap_mode='r')[:, cols[j]], float))
    D = np.column_stack([np.ones(len(ids)), X, ldep])
    coef, *_ = np.linalg.lstsq(D, lm, rcond=None); fit = D @ coef
    r2 = 1 - ((lm - fit) ** 2).sum() / ((lm - lm.mean()) ** 2).sum()
    if arm == 'programs':                                      # known answer: 755's own per-peak r recomputed at this column
        dense = np.asarray(y[val].todense(), float); mu = np.asarray(np.load(F / 'rates/k40.npy', mmap_mode='r')[:, cols], float)[val]
        sys.path.insert(0, str(Path(os.environ['HOUND_CODE']) / 'scripts')); import importlib.util as iu
        sp = iu.spec_from_file_location('m755', Path(os.environ['HOUND_CODE']) / 'scripts/755_hound_metric_panel.py'); V = iu.module_from_spec(sp); sys.argv = ['755']; sp.loader.exec_module(V)
        g1 = np.zeros(len(cols), bool); g1[gcols] = True; again = V.per_peak(dense, mu, g1)['peak_r_wc'][int(pick.gate_index)]
        print('KNOWN ANSWER per-peak r recomputed', again, 'stored', pick.r_programs, flush=True); assert abs(again - pick.r_programs) < 1e-9
        del dense, mu
    print('DEPTH REMOVAL', arm, 'R2', r2, 'max abs residual', float(np.abs(lm - fit).max()), flush=True)
    assert r2 > 0.9999, (arm, r2)
    res[arm] = lm - coef[-1] * (ldep - ldep.mean()); res[arm + '_coef'] = coef
w = res['programs_coef'][1:-1] * U.std(0)                     # weight per program in usage-sd units
# program shown in panel A: among the 10 programs with most weight at this peak that at least half the nuclei use, the one whose usage varies most WITHIN
# subtypes (share of its variance not explained by subtype); the point of the panel is that programs are graded
sub_ = cells.primary_subtype.astype(str).to_numpy()
within = np.array([1 - pd.Series(U[:, k]).groupby(sub_).transform('mean').var() / U[:, k].var() for k in range(U.shape[1])])
used = np.array([(U[:, k] > 0.1 * np.percentile(U[:, k], 98)).mean() for k in range(U.shape[1])])   # share of nuclei using it
cand = np.argsort(-np.abs(w))[:10]; broad = cand[used[cand] >= 0.5]                  # amended: a program few nuclei use
kbest = int(broad[np.argmax(within[broad])])                                            # reads as speckle, not a gradient
print('PROGRAM', dict(top10=cand.tolist(), within_share=within[cand].round(3).tolist(), used=used[cand].round(2).tolist(), chosen=kbest), flush=True)
ex = pd.DataFrame({'nucleus': ids, 'heldout': np.isin(np.arange(len(ids)), val), 'subtype': cells.primary_subtype.astype(str).to_numpy(),
                   'count': counts, 'total': total, 'log_depth': ldep, 'pred_programs': res['programs'], 'pred_subtype': res['subtype'],
                   'program_usage': U[:, kbest]})
ex.to_csv(out / 'fig8_example.csv', index=False)
meta = dict(example=pick.to_dict(), program=f'program {u.columns[kbest]} (index {kbest})', program_weight_sd_units=float(w[kbest]), program_within_subtype_share=float(within[kbest]),
            peak=dict(pp.iloc[j][[c for c in pp.columns if c in ('column', 'chrom', 'start', 'end', 'heldout_fragments', 'ceiling')]].to_dict()),
            n_gated=int(len(gcols)), share_programs_better=float((ok.r_programs > ok.r_subtype).mean()), share_programs_better_top_coverage=float((well.r_programs > well.r_subtype).mean()),
            median_r=dict(programs=float(ok.r_programs.median()), subtype=float(ok.r_subtype.median())))
(out / 'fig8_meta.json').write_text(json.dumps(meta, indent=1, default=float)); print('META', json.dumps(meta, default=float))

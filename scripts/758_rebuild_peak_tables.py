"""Rebuild peak tables."""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); a = ap.parse_args()
B2 = Path(a.data) / 'mouse/adult/mcgill_multiome/cleanstart/baseline_v2'
CFG = json.loads((ROOT / 'configs/baseline_v2.json').read_text())

m = pd.read_csv(B2 / 'borzoi_v1/rna_genomic_v1/peak_manifest.csv.gz')
d = m[m.cache_run.eq('da2_42')].drop_duplicates('cache_row').sort_values('cache_row')
cells = pd.read_csv(B2 / 'da2_42/cells.csv', index_col=0)
counts = sparse.load_npz(B2 / 'da2_42/counts.npz').tocsr()
assert d.cache_row.tolist() == list(range(counts.shape[1])) and counts.shape[0] == len(cells)
fit = cells.split.eq('fit').to_numpy()
pos = np.asarray((counts[fit] > 0).sum(0)).ravel()
t = d[['chrom', 'start', 'end', 'peak']].reset_index(drop=True)
t['fit_positive'] = pos; t['fit_prevalence'] = pos / fit.sum()
keep_ok = bool(((t.fit_positive >= CFG['minimum_fitting_positive_cells']) & (t.fit_prevalence >= CFG['minimum_fitting_prevalence'])).all())
e = m[m.cache_run.eq('da2_42') & m.eligible]
names_ok = bool((t.peak.to_numpy()[e.cache_row] == e.peak.to_numpy()).all())
assert keep_ok and names_ok
t.to_csv(B2 / 'da2_42/targets.csv', index=False)

f4 = e[e.genomic_split.eq('validation')].sort_values('cache_row')[['cache_row', 'peak', 'chrom', 'start', 'end']].reset_index(drop=True)
f4['region'] = np.arange(len(f4))
cand = pd.read_csv(ROOT / 'runs/ALT3_candidates/candidates.csv')
j = cand[['region', 'chrom', 'start', 'end']].merge(f4, on='region', suffixes=('', '_new'))
picks_ok = bool(len(j) == len(cand) and (j.chrom.eq(j.chrom_new) & j.start.eq(j.start_new) & j.end.eq(j.end_new)).all())
assert len(f4) == 24146 and picks_ok
f4.to_csv(B2 / 'borzoi_v1/accessibility_genomic_v2/fold4_peaks.csv', index=False)
print(json.dumps(dict(targets=len(t), fit_nuclei=int(fit.sum()), keep_rule_holds=keep_ok, names_match=names_ok,
                      fold4=len(f4), alt3_picks_checked=len(cand), picks_match=picks_ok), indent=2))

"""Supporting Scrublet screen on the adopted per-sample cohort; never drops cells."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from step1_common import *
import anndata as ad,scanpy as sc,pandas as pd
R2=REPORT/'selection_v2';V2=ROOT/'data/processed/selection_v2'
for s in CONFIG['samples']:
    target=R2/f'{s}_scrublet.csv'
    if target.exists():continue
    a=ad.read_h5ad(V2/'rna_counts.h5ad',backed='r')
    b=a[a.obs['sample'].eq(s)].to_memory();a.file.close()
    sc.pp.scrublet(b,expected_doublet_rate=.06,random_state=42,n_prin_comps=30,verbose=False)
    b.obs[['doublet_score','predicted_doublet']].to_csv(target)
    write_json(R2/f'{s}_scrublet.json',dict(threshold=float(b.uns['scrublet']['threshold']),
        simulated_scores=b.uns['scrublet']['doublet_scores_sim'].tolist(),expected_doublet_rate=.06,
        role='supporting evidence only; no exclusion'))
    print(s,len(b),int(b.obs.predicted_doublet.sum()),flush=True)
    del b

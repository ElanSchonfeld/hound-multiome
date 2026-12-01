"""Apply user-approved cluster selection; preserve excluded and rescue cells in parent."""
from pathlib import Path
import os
COHORT=globals().get("COHORT",os.environ.get("CLEANSTART_DA_COHORT","da23_selected_v2"))
import json,hashlib
import numpy as np
import pandas as pd
import anndata as ad
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'reports/step1/da23_v1';R=ROOT/'reports/step1'/COHORT;R.mkdir(exist_ok=True)
D=ROOT/'data/processed/da23_v1'/('selected_da' if COHORT=='da23_selected_v1' else COHORT);D.mkdir(exist_ok=True)
settings=json.loads((ROOT/'configs'/f'{COHORT}.json').read_text())
keep=settings['selected_clusters']
m=pd.read_csv(P/'metadata.csv',index_col=0)
m['parent_cca_cluster']=m['cca_1.2_42']
m['selected_da']=m.parent_cca_cluster.isin(keep)
m['selection_status']=np.where(m.selected_da,'Selected DA',np.where(m.parent_cca_cluster.eq(5),'Cluster 5 rescue hold','Outside selected core'))
m.to_csv(R/'selection.csv')
a=ad.read_h5ad(ROOT/'data/processed/da23_v1/rna_counts.h5ad')
assert a.obs_names.equals(m.index) and set(a.obs['sample'])=={'da2','da3'}
a=a[m.selected_da.to_numpy()].copy();a.obs=m.loc[a.obs_names].copy()
assert np.all(a.X.data>=0) and np.all(a.X.data==np.floor(a.X.data))
a.write_h5ad(D/'rna_counts.h5ad',compression='gzip')
a.obs.to_csv(R/'metadata.csv')
manifest=dict(settings);manifest.update(status='user_approved_provisional_DA_core',parent_cohort='da23_v1',selected_clusters=keep,
 selected_cells=a.n_obs,by_sample=a.obs['sample'].value_counts().to_dict(),review_clusters=settings["review_clusters"],
 rescue_hold_clusters=[5],other_cells='Preserved in da23_v1; outside the active DA core, not deleted',
 selected_cell_sha256=hashlib.sha256('\n'.join(sorted(a.obs_names)).encode()).hexdigest(),
 no_marker_based_per_cell_filter=True,atac_eligibility='pending')
selection_manifest={k:v for k,v in manifest.items() if k not in ['working_resolution','resolution_rationale']}
(R/'selection_manifest.json').write_text(json.dumps(selection_manifest,indent=2)+'\n')
(ROOT/'configs'/f'{COHORT}.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(manifest,indent=2))

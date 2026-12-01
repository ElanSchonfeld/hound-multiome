"""Quantify the common descriptive regions in all primary nuclei, including holds."""
from pathlib import Path
import os,json
os.environ['RAYON_NUM_THREADS']='2'
import pandas as pd,numpy as np,snapatac2 as snap
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'reports/step1/atac_v1';OUT=ROOT/'data/processed/atac_v1'
a=pd.read_csv(R/'atac_eligibility_initial.csv.gz',index_col=0);assert (R/'peak_manifest.json').exists()
for s in ['da2','da3']:
    done=R/f'{s}_quantification_complete.json'
    if done.exists():continue
    b=snap.read(OUT/f'{s}_snap_fragments.h5ad',backed='r');ids=s+':'+pd.Index(b.obs_names)
    print('FRiP',s,flush=True)
    frip=snap.metrics.frip(b,{'FRiP_common':OUT/'common_peaks.bed'},count_as_insertion=False,inplace=False,n_jobs=1)
    pd.DataFrame(frip,index=ids).to_csv(R/f'{s}_common_FRiP.csv')
    print('Peak matrix',s,flush=True)
    matrix=snap.pp.make_peak_matrix(b,peak_file=OUT/'common_peaks.bed',file=OUT/f'{s}_peak_counts.h5ad',counting_strategy='fragment',chunk_size=250)
    assert list(matrix.obs_names)==list(b.obs_names)
    matrix.obs_names=ids.tolist()
    for col in ['sample','primary_family','primary_subtype','ATAC_include_initial']:
        matrix.obs[col]=a.loc[ids,col].tolist()
    record={'sample':s,'cells':matrix.n_obs,'peaks':matrix.n_vars,'counting':'Unique fragment overlaps per peak; read multiplicity not independent molecules; same fixed regions and cell order checked.','matrix_includes':'All primary RNA nuclei, including initial ATAC holds for sensitivity. Use explicit eligibility mask.'}
    matrix.close();b.close();done.write_text(json.dumps(record,indent=2)+'\n')
frip=pd.concat([pd.read_csv(R/f'{s}_common_FRiP.csv',index_col=0) for s in ['da2','da3']]);a=a.join(frip)
assert a.FRiP_common.between(0,1).all()
a.to_csv(R/'atac_qc_with_common_FRiP.csv.gz')
print(a.groupby('sample').FRiP_common.describe().to_string())

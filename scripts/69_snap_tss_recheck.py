"""Recompute the earlier SnapATAC2 TSS definition for every primary nucleus."""
from pathlib import Path
import os,json
os.environ['RAYON_NUM_THREADS']='2'
import pandas as pd,numpy as np,snapatac2 as snap
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'reports/step1/atac_v1';OUT=ROOT/'data/processed/atac_v1'
(OUT/'tmp').mkdir(exist_ok=True)
a=pd.read_csv(R/'all_primary_qc.csv.gz',index_col=0)
for sample in ['da2','da3']:
    result=R/f'{sample}_snap_tss.csv'
    if result.exists():continue
    raw=OUT/f'{sample}_primary_fragments.tsv.gz';assert raw.exists() and Path(str(raw)+'.tbi').exists()
    path=OUT/f'{sample}_snap_fragments.h5ad';cells=a.loc[a['sample'].eq(sample),'barcode'].tolist()
    if path.exists():b=snap.read(path,backed='r+')
    else:
        print('Import',sample,flush=True)
        b=snap.pp.import_fragments(raw,chrom_sizes=snap.genome.mm10,file=path,min_num_fragments=0,sorted_by_barcode=False,whitelist=cells,tempdir=OUT/'tmp',n_jobs=1)
    assert set(b.obs_names)==set(cells)
    print('TSS',sample,flush=True);snap.metrics.tsse(b,ROOT/'data/reference/gencode.vM25.annotation.gtf',n_jobs=1)
    q=b.obs[:].to_pandas();q.index=sample+':'+pd.Index(b.obs_names);q.to_csv(result);b.close()
q=pd.concat([pd.read_csv(R/f'{s}_snap_tss.csv',index_col=0) for s in ['da2','da3']]).loc[a.index]
a['snap_TSS_recomputed']=q.tsse;a['snap_unique_fragments']=q.n_fragment
assert a.snap_TSS_recomputed.notna().all()
a.to_csv(R/'all_primary_qc.csv.gz')
report={'SnapATAC2':snap.__version__,'cells':len(a),'previous_missing_recovered':int(a.TSS_previous_missing.sum()),'earlier_Snap_max_abs_difference':float((a.tsse-a.snap_TSS_recomputed).abs().max()),'earlier_Snap_correlation':float(a[['tsse','snap_TSS_recomputed']].corr(method='spearman').iloc[0,1]),'note':'All primary nuclei; min_num_fragments=0; same full GENCODE vM25 reference and SnapATAC2 method as original audit. No automatic eligibility thresholds.'}
(R/'snap_TSS_recheck.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

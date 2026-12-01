"""Conservative exploratory ATAC eligibility with explicit sensitivity accounting."""
from pathlib import Path
import json
import numpy as np,pandas as pd,snapatac2 as snap
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'reports/step1/atac_v1';OUT=ROOT/'data/processed/atac_v1'
a=pd.read_csv(R/'all_primary_qc.csv.gz',index_col=0);assert a.snap_TSS_recomputed.notna().all()
b=pd.concat([pd.read_csv(R/f'{s}_blacklist_counts.csv',index_col=0) for s in ['da2','da3']]);a=a.join(b);a['blacklist_fraction']=a.blacklist_fragments/a.fragtk_total_fragments
# A conservative information floor in a continuous tail, not a claimed natural gap.
a['ATAC_low_information']=a.fragtk_total_fragments.lt(500)
a['ATAC_low_TSS']=a.snap_TSS_recomputed.lt(3)
a['ATAC_include_initial']=~(a.ATAC_low_information|a.ATAC_low_TSS)
a['ATAC_reason']=np.select([a.ATAC_low_information&a.ATAC_low_TSS,a.ATAC_low_information,a.ATAC_low_TSS],['Both','<500 unique fragments','Snap TSS <3'],default='Retained')
a.to_csv(R/'atac_eligibility_initial.csv.gz')
rows=[]
for fragments in [300,500,750,1000,2000]:
 for tss in [2,3,4,5]:
  keep=a.fragtk_total_fragments.ge(fragments)&a.snap_TSS_recomputed.ge(tss)
  for keys,idx in a.groupby(['sample','primary_family','primary_subtype']).groups.items():
   g=a.loc[idx];k=keep.loc[idx];rows.append(dict(sample=keys[0],family=keys[1],subtype=keys[2],min_fragments=fragments,min_TSS=tss,total=len(g),retained=int(k.sum()),fraction=float(k.mean()),fragment_fraction_retained=float(g.loc[k,'fragtk_total_fragments'].sum()/g.fragtk_total_fragments.sum())))
pd.DataFrame(rows).to_csv(R/'ATAC_threshold_sensitivity.csv',index=False)
summary=a.groupby('sample').agg(total=('barcode','size'),retained=('ATAC_include_initial','sum'))
summary['held']=summary.total-summary.retained;summary['fraction_retained']=summary.retained/summary.total;summary.to_csv(R/'ATAC_initial_retention.csv')
for s in ['da2','da3']:
 b=snap.read(OUT/f'{s}_snap_fragments.h5ad',backed='r')
 profile=np.asarray(b.uns['TSS_profile']);pd.DataFrame({'position':np.arange(len(profile))-len(profile)//2,'insertions':profile}).to_csv(R/f'{s}_TSS_profile.csv',index=False)
 sizes=snap.metrics.frag_size_distr(b,inplace=False,n_jobs=1)
 pd.DataFrame({'length':np.arange(len(sizes)),'fragments':sizes}).to_csv(R/f'{s}_fragment_lengths.csv',index=False);b.close()
report={'status':'initial peak-independent eligibility; final FRiP review pending','min_unique_fragments':500,'min_SnapATAC2_TSS':3,'cells_retained':int(a.ATAC_include_initial.sum()),'cells_held':int((~a.ATAC_include_initial).sum()),'by_sample':summary.to_dict(orient='index'),'fragments_retained_fraction':float(a.loc[a.ATAC_include_initial,'fragtk_total_fragments'].sum()/a.fragtk_total_fragments.sum()),'rationale':'Conservative exploratory information floor within a continuous depth tail, not a natural separation or inherited cutoff. Low TSS rule targets the extreme tail; primary uses consistent Snap scores because fragtk floor induces depth coupling. Test nearby thresholds and their group effects.','not_filtered':'No upper fragment gate, no Scrublet-only gate, no automatic blacklist/nucleosome/old FRiP cutoffs. RNA identities preserved.'}
(R/'ATAC_initial_decision.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

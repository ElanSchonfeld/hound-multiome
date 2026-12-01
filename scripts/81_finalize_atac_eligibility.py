"""Freeze assay eligibility after common-peak FRiP review; preserve RNA identities."""
from pathlib import Path
import hashlib,json
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'reports/step1/atac_v1';OUT=ROOT/'data/processed/atac_v1'
a=pd.read_csv(R/'atac_qc_with_common_FRiP.csv.gz',index_col=0)
assert a.index.is_unique and a.FRiP_common.between(0,1).all()
a['ATAC_include']=a.ATAC_include_initial
a['subtype_parent_family']=a.primary_subtype.str.split(':').str[0]
a['hmoe_hierarchy_disagreement']=a.primary_family.ne(a.subtype_parent_family)
assert not a.hmoe_hierarchy_disagreement.any(), 'Reported HMoE family must be the predicted subtype parent.'
a.loc[a.hmoe_hierarchy_disagreement,['sample','primary_family','primary_subtype','subtype_parent_family','ATAC_include']].to_csv(R/'HMoE_hierarchy_disagreements.csv')
assert (a.ATAC_include==(a.fragtk_total_fragments.ge(500)&a.snap_TSS_recomputed.ge(3))).all()
a.to_csv(R/'atac_eligibility_final.csv.gz')
a.loc[a.ATAC_include,['sample','barcode','primary_family','primary_subtype']].to_csv(R/'paired_cell_manifest.csv')
p=pd.read_csv(OUT/'common_peaks.bed',sep='\t',header=None,names=['chrom','start','end'])
assert not p.duplicated().any() and (p.end>p.start).all()
for _,g in p.groupby('chrom'):
 g=g.sort_values('start');assert (g.start.to_numpy()[1:]>=g.end.to_numpy()[:-1]).all()
report={'status':'final descriptive ATAC eligibility','criteria':{'minimum_raw_unique_fragments':500,'minimum_SnapATAC2_TSS':3},'FRiP_decision':'No additional FRiP gate: common-peak FRiP minima exceed 0.22 in both animals; no distinct low-FRiP population in full distributions or fixed RNA CCA maps. Broad union peak set affects absolute FRiP; do not transfer this range to another peak set.','FRiP_by_sample':a.groupby('sample').FRiP_common.agg(['min','median','max']).to_dict('index'),'cells_retained':int(a.ATAC_include.sum()),'cells_held':int((~a.ATAC_include).sum()),'retained_by_sample':a[a.ATAC_include].groupby('sample').size().to_dict(),'peak_count':len(p),'peak_bed_sha256':hashlib.sha256((OUT/'common_peaks.bed').read_bytes()).hexdigest(),'paired_manifest_sha256':hashlib.sha256((R/'paired_cell_manifest.csv').read_bytes()).hexdigest(),'normalization':'Peak and locus CPM use unique fragments on SnapATAC2 mm10 primary contigs; alternate contigs outside that dictionary are separately audited. Eligibility uses all raw unique fragments.','not_applied':'No upper-depth, doublet-call-only, nucleosome-ratio, blacklist-fraction or FRiP cell gate. RNA identity remains unchanged; all primary nuclei quantified for sensitivity.'}
(R/'ATAC_final_decision.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

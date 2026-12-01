"""Freeze primary HMoE annotations, retain transfer comparators and hold D11."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import matplotlib
if not globals().get('DISPLAY_INLINE',False): matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'reports/step1/da23_selected_v2'
OUT=ROOT/'reports/step1/da23_annotated_v1';OUT.mkdir(exist_ok=True)
F=ROOT/'reports/figures/step1/da23_annotated_v1';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':14,'axes.titlesize':15,'xtick.labelsize':12,'ytick.labelsize':12})
m=pd.read_csv(R/'annotation_comparison.csv.gz',index_col=0)
sct=pd.read_csv(R/'transfer_sct_predictions.csv',index_col=0).loc[m.index]
scores=pd.concat([pd.read_csv(ROOT/'reports/step1/da23_v1'/f'{s}_scrublet.csv',index_col=0) for s in ['da2','da3']]).loc[m.index]
xy=pd.read_csv(R/'umap.csv',index_col=0).loc[m.index]
assert m.index.is_unique and len(m)==4791
m['transfer_sct_subtype']=sct['predicted.id']
m['transfer_sct_score']=sct['prediction.score.max']
m['scrublet_score']=scores.doublet_score
m['scrublet_flag']=scores.predicted_doublet
m['primary_subtype']=m.hmoe_subtype
m['primary_family']=m.hmoe_family
assert m.primary_family.eq(m.primary_subtype.str.split(':').str[0]).all()
m['analysis_include']=m.da_cluster.ne('D11')
m['analysis_status']=np.where(m.analysis_include,'Primary DA analysis','D11 suspected-doublet hold')
m['annotation_method']='HMoE frozen pooled predictions from da23_selected_v2'
assert m.primary_subtype.nunique()==18
m.to_csv(OUT/'annotations_all.csv.gz')
a=m.loc[m.analysis_include].copy();assert len(a)==4602
assert a.groupby('sample').size().to_dict()=={'da2':2847,'da3':1755}
a.to_csv(OUT/'annotations_primary.csv.gz')
a.index.to_series().to_csv(OUT/'primary_cell_ids.csv',index=False,header=['cell_id'])
counts=pd.crosstab(a.primary_subtype,a['sample']);counts.to_csv(OUT/'subtype_counts_by_animal.csv')
families=pd.crosstab(a.primary_family,a['sample']);families.to_csv(OUT/'family_counts_by_animal.csv')
qc=m.groupby(['sample','analysis_status']).agg(nuclei=('rna_counts','size'),median_RNA_UMIs=('rna_counts','median'),median_genes=('rna_genes','median'),scrublet_flag_fraction=('scrublet_flag','mean'))
qc.to_csv(OUT/'d11_qc_by_animal.csv')
summary={'source_cohort':'da23_selected_v2','annotation_release':'da23_annotated_v1','primary_method':'HMoE','family_decoding':'Parent of winning subtype, matching deployed annotate.py; marginal family argmax is not the reported family','primary_cells':len(a),'by_sample':a.groupby('sample').size().to_dict(),'held_D11':int((~m.analysis_include).sum()),'held_by_sample':m.loc[~m.analysis_include].groupby('sample').size().to_dict(),'D11_scrublet_flagged':int(m.loc[~m.analysis_include,'scrublet_flag'].sum()),'family_agreement':float(a.family_agree.mean()),'subtype_agreement':float(a.subtype_agree.mean()),'remaining_transfer_noncanonical_calls':int(a.reference_noncanonical.sum()),'ATAC_eligibility':'Separate assay manifest in reports/step1/atac_v1; this RNA annotation release retains all primary nuclei','primary_cell_sha256':hashlib.sha256(('\n'.join(a.index)+'\n').encode()).hexdigest(),'decision':'Whole D11 cluster held as suspected doublets; cells and predictions preserved. Other clusters retained irrespective of per-cell Scrublet or transfer disagreement.','prediction_provenance':'Existing 4791-cell HMoE predictions frozen; no population-dependent residual refit after D11 hold.','embedding':'Existing selected_v2 CCA coordinates, no refit','atac_diagnostics':{'RNA_genes_below_500':int(a.rna_genes.lt(500).sum()),'ATAC_fragments_below_1000':int(a.atac_fragments.lt(1000).sum()),'TSS_missing':int(a.tsse.isna().sum()),'measured_TSS_below_5':int(a.tsse.lt(5).sum())}}
(OUT/'manifest.json').write_text(json.dumps(summary,indent=2)+'\n')
def save(fig,name):
    for ext in ['png','pdf']:fig.savefig(F/f'{name}.{ext}',dpi=160,bbox_inches='tight')
    if globals().get('DISPLAY_INLINE',False):plt.show()
    plt.close(fig)
fig,ax=plt.subplots(figsize=(8,7),layout='constrained')
for label,color in [('Primary DA analysis','#b7cdc4'),('D11 suspected-doublet hold','#c74e43')]:
    ix=m.analysis_status.eq(label);ax.scatter(*xy.loc[ix].to_numpy().T,c=color,s=6,label=f'{label} ({ix.sum():,})',rasterized=True)
ax.set(title='D11 decision on fixed pre-hold CCA',xlabel='CCA UMAP 1',ylabel='CCA UMAP 2',xticks=[],yticks=[]);ax.legend(fontsize=11)
save(fig,'d11_hold_decision')
colors=json.loads((ROOT/'configs/subtype_palette.json').read_text())['colors'];subtypes=[s for s in colors if s in set(a.primary_subtype)]
fig,ax=plt.subplots(figsize=(9.8,7),layout='constrained')
ax.scatter(*xy.loc[~m.analysis_include].to_numpy().T,s=4,c='#dddddd',rasterized=True)
for subtype in subtypes:
    ix=a.index[a.primary_subtype.eq(subtype)];ax.scatter(*xy.loc[ix].to_numpy().T,s=5,c=[colors[subtype]],label=subtype,rasterized=True)
ax.legend(bbox_to_anchor=(1.02,1),loc='upper left',fontsize=12,markerscale=3)
ax.set(title='Primary HMoE subtypes; D11 hold in gray',xlabel='CCA UMAP 1 (unchanged)',ylabel='CCA UMAP 2 (unchanged)',xticks=[],yticks=[])
save(fig,'primary_hmoe_subtypes')
fig,ax=plt.subplots(figsize=(9.8,8),layout='constrained');counts.plot.barh(ax=ax,color=['#df913f','#7b61a8'])
ax.set(title='Primary HMoE subtype representation',xlabel='Nuclei',ylabel='');ax.legend(title='Animal');save(fig,'primary_subtype_counts')
# Locate the reporting correction without changing subtype calls or CCA coordinates.
previous=pd.read_csv(R/'hmoe_predictions_marginal_family_superseded.csv.gz',index_col=0).loc[a.index]
changed=previous.pooled_family.ne(a.primary_family);calb_sox=a.primary_subtype.eq('Calb1:Sox6')
assert a.loc[calb_sox,'primary_family'].eq('Calb1').all()
fig,axes=plt.subplots(2,1,figsize=(8.5,11),layout='constrained')
for ax,mask,color,title in [(axes[0],changed,'#bf4a40',f'Corrected reported family: {changed.sum()} nuclei'),(axes[1],calb_sox,colors['Calb1:Sox6'],f'Calb1:Sox6 belongs to Calb1: {calb_sox.sum()} nuclei')]:
 ax.scatter(*xy.loc[a.index].to_numpy().T,s=5,c='#dddddd',rasterized=True)
 ax.scatter(*xy.loc[a.index[mask]].to_numpy().T,s=16,c=color,rasterized=True)
 ax.set(title=title,xlabel='Fixed RNA CCA UMAP 1',ylabel='UMAP 2',xticks=[],yticks=[])
save(fig,'hmoe_family_decoding_correction')
if globals().get('DISPLAY_INLINE',False):
    from IPython.display import display
    display(families);display(qc.round(3))
print(json.dumps(summary,indent=2))

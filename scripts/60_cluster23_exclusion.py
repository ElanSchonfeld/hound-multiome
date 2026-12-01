"""Document whole-cluster 23 exclusion and barcode-level collaborator comparison."""
from pathlib import Path
import numpy as np,pandas as pd,json
import matplotlib
if not globals().get('DISPLAY_INLINE',False):matplotlib.use('Agg')
import matplotlib.pyplot as plt
from IPython.display import display
ROOT=Path(__file__).resolve().parents[1];OLD=ROOT/'reports/step1/da23_selected_v1';R=ROOT/'reports/step1/da23_selected_v2';F=ROOT/'reports/figures/step1/da23_selected_v2';F.mkdir(exist_ok=True)
old=pd.read_csv(OLD/'metadata.csv',index_col=0);new=pd.read_csv(R/'metadata.csv',index_col=0)
xy=pd.read_csv(OLD/'umap.csv',index_col=0).loc[old.index]
drop=old.parent_cca_cluster.eq(23);assert drop.sum()==96 and set(new.index)==set(old.index[~drop])
rows=[]
for method,file in [('LogNormalize','transfer_predictions.csv'),('SCT','transfer_sct_predictions.csv')]:
 t=pd.read_csv(OLD/file,index_col=0).loc[old.index[drop]]
 rows.append(dict(method=method,Syndig1=int(t['predicted.id'].eq('Gad2:Syndig1').sum()),other=int(t['predicted.id'].ne('Gad2:Syndig1').sum()),median_score=t['prediction.score.max'].median()))
counts=pd.DataFrame(rows).set_index('method');counts.to_csv(R/'cluster23_exclusion_evidence.csv')
plt.rcParams.update({'font.size':14,'axes.titlesize':15,'axes.labelsize':14})
fig,axes=plt.subplots(2,1,figsize=(8.5,9.5),layout='constrained',gridspec_kw={'height_ratios':[3,1.4]})
for mask,color,label in [(~drop,'#a9beb5','Retained: 4,791'),(drop,'#c04840','Parent 23 excluded: 96')]:
 axes[0].scatter(*xy.loc[mask].to_numpy().T,s=5,c=color,label=label,rasterized=True)
axes[0].set(title='Exclusion on fixed pre-exclusion DA-only CCA',xlabel='UMAP 1',ylabel='UMAP 2',xticks=[],yticks=[]);axes[0].legend(fontsize=12)
y=np.arange(2);axes[1].barh(y,counts.Syndig1,color='#c04840',label='Gad2:Syndig1');axes[1].barh(y,counts.other,left=counts.Syndig1,color='#bdbdbd',label='Other subtype')
for i,row in enumerate(counts.itertuples()):axes[1].text(2,i,f'{row.Syndig1}/96 Syndig1',va='center',color='white',fontsize=14)
axes[1].set(yticks=y,yticklabels=counts.index,xlim=(0,100),xlabel='Nuclei in parent cluster 23',title='Transfer evidence before exclusion');axes[1].legend(loc='lower right',fontsize=11)
for ext in ['png','pdf']:fig.savefig(F/f'cluster23_exclusion.{ext}',dpi=160,bbox_inches='tight')
if globals().get('DISPLAY_INLINE',False):plt.show()
plt.close(fig)
collab=pd.read_csv(ROOT/'reports/step1/collaborator_metadata.csv',index_col=0)
samples=collab['orig.ident'].map({'2mo8DA2':'da2','2mo8DA3':'da3'});assert samples.notna().all()
barcodes=collab.index.str.split('_').str[0]
collab['cell_id']=samples.to_numpy()+':'+barcodes;collab['sample']=samples
assert collab.cell_id.is_unique and len(collab)==4926
rows=[]
for sample in ['da2','da3']:
 before=set(collab.loc[collab['sample'].eq(sample),'cell_id']);after=set(new.index[new['sample'].eq(sample)])
 rows.append(dict(sample=sample,original_object=len(before),current_selected=len(after),shared=len(before&after),original_only=len(before-after),current_only=len(after-before)))
table=pd.DataFrame(rows).set_index('sample');table.to_csv(R/'collaborator_cohort_overlap.csv')
allids=sorted(set(collab.cell_id)|set(new.index));comparison=pd.DataFrame(index=allids)
comparison['in_original']=comparison.index.isin(collab.cell_id);comparison['in_current']=comparison.index.isin(new.index)
comparison.to_csv(R/'collaborator_cell_overlap.csv.gz')
if globals().get('DISPLAY_INLINE',False):display(table)
print(table.to_string())

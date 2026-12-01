"""Stored Gaertner coordinates and D11 annotation review; never refit the UMAP."""
from pathlib import Path
import json
import h5py
import numpy as np
import pandas as pd
import anndata as ad
from anndata.io import read_elem
import matplotlib
if not globals().get('DISPLAY_INLINE', False): matplotlib.use('Agg')
import matplotlib.pyplot as plt
from IPython.display import display
ROOT = Path(__file__).resolve().parents[1]
R = ROOT/'reports/step1/da23_selected_v2'
F = ROOT/'reports/figures/step1/da23_selected_v2'
plt.rcParams.update({'font.size':14, 'axes.titlesize':15, 'xtick.labelsize':12, 'ytick.labelsize':12})
source = Path('/HOUND_DATA/mouse/adult/gaertner_elife/snrna/Mouse_LRRK2_Dopamine.h5ad')
# Read coordinates and metadata only. Expression comes exclusively from RAW.
with h5py.File(source) as f:
    obs = read_elem(f['obs'])
    coords = read_elem(f['obsm']['X_umap'])
with h5py.File(ROOT/'data/reference/dopamine_reference_counts.h5ad') as f:
    rawobs = read_elem(f['obs'])
assert obs.index.is_unique and rawobs.index.is_unique
assert set(obs.index) == set(rawobs.index)
assert obs.subtype.astype(str).equals(rawobs.loc[obs.index, 'subtype'].astype(str))
colors = {'Sox6':'#3b75af', 'Calb1':'#db8c2f', 'Gad2':'#7f54a6', 'Lef1':'#a4a4a4'}
def save(fig, name):
    for ext in ['png','pdf']: fig.savefig(F/f'{name}.{ext}', dpi=160, bbox_inches='tight')
    if globals().get('DISPLAY_INLINE', False): plt.show()
    plt.close(fig)
fig, axes = plt.subplots(1,2,figsize=(9.8,4.9),layout='constrained')
for ax, mask, title in zip(axes, [np.ones(len(obs),dtype=bool),obs.group.eq('control').to_numpy()], ['Stored Gaertner UMAP: all nuclei','Control subset: same stored coordinates']):
    family = obs.subtype.astype(str).str.split(':').str[0]
    for name,color in colors.items():
        ix = mask & family.eq(name).to_numpy()
        ax.scatter(*coords[ix].T,s=3,c=color,label=name,rasterized=True)
    ax.set(title=title,xlabel='Stored UMAP 1',ylabel='Stored UMAP 2',xticks=[],yticks=[])
    ax.legend(markerscale=3)
save(fig,'gaertner_stored_umap')
(R/'stored_reference_coordinate_audit.json').write_text(json.dumps({'coordinate_source':str(source),'expression_source':str((ROOT/'data/reference/dopamine_reference_counts.h5ad').resolve()),'aligned_barcodes':len(obs),'subtype_labels_match':True,'query_projection':'Pending original fitted model; no query points fabricated on stored coordinates'},indent=2)+'\n')
m = pd.read_csv(R/'annotation_comparison.csv.gz',index_col=0)
xy = pd.read_csv(R/'umap.csv',index_col=0).loc[m.index]
d = m.da_cluster.eq('D11')
fig,axes = plt.subplots(1,2,figsize=(9.8,4.9),layout='constrained')
axes[0].scatter(*xy.to_numpy().T,s=4,c='#dddddd',rasterized=True)
axes[0].scatter(*xy.loc[d].to_numpy().T,s=9,c='#bf4a40',label=f'D11: {d.sum()} nuclei',rasterized=True)
axes[0].set(title='D11 on the unchanged DA-only CCA',xlabel='CCA UMAP 1',ylabel='CCA UMAP 2',xticks=[],yticks=[]);axes[0].legend()
counts=m.loc[d,'hmoe_subtype'].value_counts().sort_values()
axes[1].barh(counts.index,counts.values,color=[colors[x.split(':')[0]] for x in counts.index])
axes[1].set(title='D11: HMoE assignments',xlabel='Nuclei')
save(fig,'d11_hmoe_review')
counts.rename('nuclei').to_csv(R/'d11_hmoe_subtypes.csv')
# Normalize full gene sums first; inspect measured expression, not SCT residuals.
a = ad.read_h5ad(ROOT/'data/processed/da23_v1/da23_selected_v2/rna_counts.h5ad',backed='r')
assert a.obs_names.equals(m.index)
genes=['Th','Ddc','Slc6a3','Slc18a2','Gad2','Kctd16','Syndig1','Ebf2','Egfr','Lmx1a','Lmx1b','En1']
j=[int(np.flatnonzero(a.var.gene_symbol.eq(g))[0]) for g in genes]
x=a.X[:,sorted(j)].toarray()[:,np.argsort(np.argsort(j))]
a.file.close()
v=np.log1p(x/m.rna_counts.to_numpy()[:,None]*10000)
rows=[]
for group in ['D11','D13']:
    ix=m.da_cluster.eq(group).to_numpy()
    for k,g in enumerate(genes): rows.append({'cluster':group,'gene':g,'mean_log1p_RNA_10k':float(v[ix,k].mean()),'detected_percent':float((x[ix,k]>0).mean()*100)})
t=pd.DataFrame(rows);t.to_csv(R/'d11_marker_review.csv',index=False)
fig,ax=plt.subplots(figsize=(9.8,4.5),layout='constrained')
positive=t.loc[t.mean_log1p_RNA_10k.gt(0),'mean_log1p_RNA_10k'];lo,hi=np.quantile(positive,[.02,.98])
for row,group in enumerate(['D11','D13']):
    z=t[t.cluster.eq(group)]
    im=ax.scatter(np.arange(len(genes)),np.full(len(genes),row),s=z.detected_percent*3,c=z.mean_log1p_RNA_10k,vmin=lo,vmax=hi,cmap='viridis')
ax.set(xticks=range(len(genes)),xticklabels=genes,yticks=[0,1],yticklabels=['D11: disputed','D13: canonical Gad2'],ylim=(-.6,1.8),title='Measured RNA context; dot area = detection (%)')
plt.setp(ax.get_xticklabels(),rotation=45,ha='right')
for label,left,right in [('DA machinery',0,3),('Gad2 / Syndig1 context',4,8),('Midbrain',9,11)]:
    ax.plot([left-.3,right+.3],[1.5,1.5],c='black');ax.text((left+right)/2,1.58,label,ha='center',fontsize=12)
fig.colorbar(im,ax=ax,label='Mean log1p RNA / 10,000; p02/p98',extend='both')
for pct in [25,50,100]: ax.scatter([],[],s=pct*3,c='gray',label=f'{pct}%')
ax.legend(loc='lower right',ncol=3,fontsize=11)
save(fig,'d11_normalized_marker_review')
if globals().get('DISPLAY_INLINE',False): display(m.loc[d,'hmoe_family'].value_counts().rename('D11 nuclei').to_frame())

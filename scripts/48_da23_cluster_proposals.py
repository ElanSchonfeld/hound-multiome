"""Render manual cluster proposals and their evidence; never filter nuclei."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import anndata as ad
import matplotlib
if not globals().get('DISPLAY_INLINE',False):
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from IPython.display import display

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'reports/step1/da23_v1'
F=ROOT/'reports/figures/step1/da23_v1'
F.mkdir(exist_ok=True)
config=json.loads((ROOT/'configs/da23_cluster_proposals.json').read_text())
assert config['status']=='proposed_only_no_biological_filter_applied'
p=pd.DataFrame(config['proposals']).set_index('cluster').sort_index()
summary=pd.read_csv(R/'cluster_summary.csv').set_index('cluster')
assert set(p.index)==set(summary.index)==set(range(30))
p=p.join(summary[['cells','da2','da3','DA_2plus','floorplate_1plus','scrublet_flag_fraction']])
p.to_csv(R/'cluster_proposals.csv')
m=pd.read_csv(R/'metadata.csv',index_col=0)
c=m['cca_1.2_42'].astype(int)
assert c.value_counts().sort_index().equals(p.cells.astype(int).rename('count').rename_axis('cca_1.2_42'))
xy=pd.read_csv(R/'umap.csv',index_col=0).loc[m.index].to_numpy()
assert set(m['sample'])=={'da2','da3'}
# Joint expression is descriptive rescue evidence, never a per-cell filter.
a=ad.read_h5ad(ROOT/'data/processed/da23_v1/rna_counts.h5ad',backed='r')
assert a.obs_names.equals(m.index)
genes=['Th','Ddc','Slc6a3','Slc18a2','Foxa1','Foxa2','Lmx1a','Lmx1b','En1','En2','Mog','Mbp','Plp1']
indices=[int(np.flatnonzero(a.var.gene_symbol.eq(g))[0]) for g in genes]
order=np.argsort(indices)
x=a[:,np.asarray(indices)[order]].X.toarray()[:,np.argsort(order)]>0
a.file.close()
da=x[:,:4].sum(1)>=2
floor=x[:,4:10].any(1)
myelin=x[:,10:].sum(1)>=2
rows=[]
for cluster in p.index:
    for sample in ['da2','da3']:
        hit=(c.to_numpy()==cluster)&m['sample'].eq(sample).to_numpy()
        rows.append(dict(cluster=cluster,sample=sample,cells=int(hit.sum()),
            DA_core_2plus=float(da[hit].mean()),DA_core_and_floorplate=float((da&floor)[hit].mean()),
            myelin_2plus=float(myelin[hit].mean()),DA_floorplate_and_myelin=float((da&floor&myelin)[hit].mean())))
pd.DataFrame(rows).to_csv(R/'cluster_proposal_joint_evidence.csv',index=False)
plt.rcParams.update({'font.size':14,'axes.titlesize':15,'axes.labelsize':14})
colors={'Canonical DA':'#278f75','Noncanonical DA candidate':'#bb7a22','Non-DA':'#727a87','Unresolved':'#a761b2'}
actions=pd.Series('Identity / QC review',index=p.index)
actions.loc[p.proposed_action.eq('Retain')]='Retain canonical DA'
actions.loc[p.proposed_class.eq('Canonical DA') & ~p.proposed_action.eq('Retain')]='Retain DA; review heterogeneity'
actions.loc[p.proposed_action.eq('Propose exclude')]='Propose exclude'
action_colors={'Retain canonical DA':'#278f75','Retain DA; review heterogeneity':'#68b5cc','Identity / QC review':'#ce9635','Propose exclude':'#727a87'}
fig,axes=plt.subplots(2,1,figsize=(8,14),layout='constrained')
order=np.random.default_rng(42).permutation(len(m))
for ax,values,palette,title in [(axes[0],c.map(p.proposed_class),colors,'Proposed biological identity'),
                              (axes[1],c.map(actions),action_colors,'Proposed action (not applied)')]:
    ax.scatter(*xy[order].T,c=values.map(palette).to_numpy()[order],s=4,rasterized=True)
    for cluster in p.index:
        ax.text(*np.median(xy[c.to_numpy()==cluster],axis=0),str(cluster),ha='center',fontsize=11,
                bbox=dict(facecolor='white',alpha=.85,edgecolor='none',pad=1))
    ax.set(title=title,xlabel='CCA UMAP 1',ylabel='CCA UMAP 2',xticks=[],yticks=[])
    ax.legend(handles=[Line2D([],[],marker='o',linestyle='',color=color,label=label) for label,color in palette.items()],
              loc='upper center',bbox_to_anchor=(.5,-.08),fontsize=12,frameon=False)
fig.suptitle('DA2 + DA3: unchanged CCA coordinates; all 11,044 nuclei remain',fontsize=16)
fig.savefig(F/'cluster_proposed_identity_action.png',dpi=160,bbox_inches='tight')
fig.savefig(F/'cluster_proposed_identity_action.pdf',bbox_inches='tight')
if globals().get('DISPLAY_INLINE',False):plt.show()
plt.close(fig)
accounting=p.groupby(actions)[['da2','da3','cells']].sum()
accounting.to_csv(R/'cluster_proposed_action_accounting.csv')
assert accounting.cells.sum()==11044
if globals().get('DISPLAY_INLINE',False):
    table=p[['interpretation','proposed_class','proposed_action','da2','da3','rationale']].rename(columns={
        'interpretation':'Interpretation','proposed_class':'Proposed class','proposed_action':'Proposed action',
        'da2':'DA2','da3':'DA3','rationale':'Evidence / uncertainty'})
    display(table.style.set_properties(**{'white-space':'normal','text-align':'left','font-size':'13px'})
            .set_properties(subset=['Evidence / uncertainty'],**{'min-width':'240px','max-width':'360px'})
            .set_table_styles([{'selector':'th','props':[('text-align','left')]}]))
    display(accounting.rename_axis('Proposed action, not yet applied'))
print('Proposals cover all 30 clusters. No biological exclusions applied.')

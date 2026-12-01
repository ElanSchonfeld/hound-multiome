"""Parent-5 RNA subclusters and noncanonical context on unchanged CCA coordinates."""
from pathlib import Path
import sys,subprocess,textwrap
import numpy as np
import pandas as pd
import anndata as ad
import scanpy as sc
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import adjusted_rand_score
import matplotlib
if not globals().get('DISPLAY_INLINE',False):matplotlib.use('Agg')
import matplotlib.pyplot as plt
from IPython.display import display
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from expression_plotting import expression_limits
R=ROOT/'reports/step1/da23_v1';F=ROOT/'reports/figures/step1/da23_v1'
if not (R/'cluster5_subclusters.csv').exists():
 with (R/'cluster5_subcluster.log').open('w') as log:
  subprocess.run(['/usr/local/bin/Rscript',str(ROOT/'scripts/51_cluster5_subcluster.R')],cwd=ROOT.parent,stdout=log,stderr=subprocess.STDOUT,check=True)
m=pd.read_csv(R/'metadata.csv',index_col=0);sub=pd.read_csv(R/'cluster5_subclusters.csv',index_col=0)
assert set(sub.index)==set(m.index[m['cca_1.2_42'].eq(5)])
xy=pd.read_csv(R/'umap.csv',index_col=0).loc[m.index]
a=ad.read_h5ad(ROOT/'data/processed/da23_v1/rna_counts.h5ad')
assert a.obs_names.equals(m.index)
sc.pp.normalize_total(a,target_sum=10000);sc.pp.log1p(a)
plt.rcParams.update({'font.size':14,'axes.titlesize':15,'axes.labelsize':14})
groups={'DA machinery':['Th','Ddc','Slc6a3','Slc18a2'],'Midbrain program':['Lmx1a','Lmx1b','En1'],
        'Lef1-like':['Lef1','Prkcd','Slc17a6'],'Gad2 context':['Gad2','Kctd16','Syndig1','Ebf2','Egfr']}
allgenes=[g for gs in groups.values() for g in gs]
indices=[int(np.flatnonzero(a.var.gene_symbol.eq(g))[0]) for g in allgenes]
v=a.X[:,indices].toarray();data=pd.DataFrame(v,index=m.index,columns=allgenes)
rows=[]
for label,idx in sub.groupby('rna_sub_42').groups.items():
 d=data.loc[idx];q=m.loc[idx]
 rows.append(dict(subcluster=f'5.{label}',cells=len(idx),da2=int(q['sample'].eq('da2').sum()),da3=int(q['sample'].eq('da3').sum()),
   median_RNA_UMIs=q.rna_counts.median(),median_genes=q.rna_genes.median(),median_ATAC_fragments=q.atac_fragments.median(),
   DA_core_2plus=((d.iloc[:,:4]>0).sum(axis=1)>=2).mean(),midbrain_1plus=(d[['Lmx1a','Lmx1b','En1']]>0).any(axis=1).mean()))
summary=pd.DataFrame(rows).set_index('subcluster');summary.to_csv(R/'cluster5_subcluster_summary.csv')
# High-dimensional neighbors exclude all parent-5 cells; composition is descriptive.
z=pd.read_csv(R/'cca.csv',index_col=0).loc[m.index].iloc[:,:30]
ref=m.loc[~m['cca_1.2_42'].eq(5)]
nn=NearestNeighbors(n_neighbors=15).fit(z.loc[ref.index]).kneighbors(z.loc[sub.index],return_distance=False)
canonical=ref['cca_1.2_42'].isin([1,2,6,7,10,11,12,13,14,19,23]).to_numpy()
sub['canonical_DA_neighbor_fraction']=canonical[nn].mean(axis=1)
sub.to_csv(R/'cluster5_review_cells.csv')
stability=pd.DataFrame([dict(seed=s,ARI_vs_42=adjusted_rand_score(sub.rna_sub_42,sub[f'rna_sub_{s}'])) for s in [123,2026]])
stability.to_csv(R/'cluster5_subcluster_stability.csv',index=False)
def save(fig,name):
 for ext in ['png','pdf']:fig.savefig(F/f'{name}.{ext}',dpi=160,bbox_inches='tight')
 if globals().get('DISPLAY_INLINE',False):plt.show()
 plt.close(fig)
fig,axes=plt.subplots(2,1,figsize=(8.5,11),layout='constrained')
for ax in axes:
 ax.scatter(*xy.to_numpy().T,c='#dedede',s=3,rasterized=True)
 ax.set(xlabel='CCA UMAP 1',ylabel='CCA UMAP 2',xticks=[],yticks=[])
for i,(label,idx) in enumerate(sub.groupby('rna_sub_42').groups.items()):
 axes[0].scatter(*xy.loc[idx].to_numpy().T,s=12,color=sc.pl.palettes.default_20[i],label=f'5.{label} (n={len(idx)})',rasterized=True)
axes[0].set_title('Cluster 5: RNA-only subclusters');axes[0].legend(fontsize=12)
pts=axes[1].scatter(*xy.loc[sub.index].to_numpy().T,c=sub.canonical_DA_neighbor_fraction,s=12,cmap='viridis',vmin=0,vmax=1,rasterized=True)
axes[1].set_title('Cluster 5: neighboring DA populations')
fig.colorbar(pts,ax=axes[1],label='Fraction of 15 non-parent neighbors\nin DA-proposed clusters (30D CCA)')
save(fig,'cluster5_subclusters_fixed_cca')
# Same normalized scale within each dotplot; detection percentages are not gates.
for mode in ['cluster5','noncanonical']:
 if mode=='cluster5':
  b=a[sub.index].copy();b.obs['review_group']=pd.Categorical('5.'+sub.rna_sub_42.astype(str))
  panel={'DA machinery':groups['DA machinery'],'Midbrain program':groups['Midbrain program'],
         'Neurons':['Snap25','Rbfox3'],'Glia':['Mog','Aqp4','Pdgfra']}
 else:
  hit=m['cca_1.2_42'].isin([0,8,19,26,28]);b=a[hit.to_numpy()].copy()
  labels={0:'0: Syndig1-like',8:'8: Lef1-like',19:'19: canonical Gad2',26:'26: related candidate',28:'28: glutamatergic context'}
  b.obs['review_group']=pd.Categorical(m.loc[hit,'cca_1.2_42'].map(labels),categories=list(labels.values()))
  panel=groups
 genes=[g for gs in panel.values() for g in gs]
 means=[];marker_rows=[]
 for group,idx in b.obs.groupby('review_group',observed=True).indices.items():
  for gene in genes:
   j=int(np.flatnonzero(b.var.gene_symbol.eq(gene))[0]);values=b.X[idx,j].toarray().ravel()
   means.append(values.mean());marker_rows.append(dict(group=group,gene=gene,mean=values.mean(),detected=(values>0).mean()))
 pd.DataFrame(marker_rows).to_csv(R/f'{mode}_focused_marker_evidence.csv',index=False)
 lo,hi=expression_limits(means)
 dp=sc.pl.dotplot(b,panel,groupby='review_group',gene_symbols='gene_symbol',use_raw=False,return_fig=True,show=False,
                  vmin=lo,vmax=hi,var_group_rotation=0,figsize=(9.5,5.5))
 dp.legend(colorbar_title='Mean log1p RNA\np02/p98',size_title='Detected RNA (%)');dp.make_figure()
 ax=dp.get_axes()['mainplot_ax'];ax.tick_params(labelsize=12)
 plt.setp(ax.get_xticklabels(),rotation=45,ha='right',rotation_mode='anchor')
 dp.get_axes()['size_legend_ax'].tick_params(axis='x',labelrotation=45)
 for text in dp.get_axes()['gene_group_ax'].texts:
  text.set_text(textwrap.fill(text.get_text(),12));text.set_fontsize(12);text.set_rotation(0)
 save(dp.fig,f'{mode}_focused_markers')
fig,axes=plt.subplots(1,2,figsize=(9.8,4.6),layout='constrained')
for ax,gene in zip(axes,['Lef1','Slc17a6']):
 values=data[gene].to_numpy();lo,hi=expression_limits(values);order=np.argsort(values)
 pts=ax.scatter(*xy.to_numpy()[order].T,c=values[order],s=4,vmin=lo,vmax=hi,cmap='viridis',rasterized=True)
 for cluster in [0,8,19,26,28]:
  ax.text(*xy.loc[m['cca_1.2_42'].eq(cluster)].median().to_numpy(),str(cluster),ha='center',fontsize=12,
          bbox=dict(facecolor='white',alpha=.8,edgecolor='none',pad=1))
 ax.set(title=gene+(' (Vglut2)' if gene=='Slc17a6' else ''),xlabel='CCA UMAP 1',ylabel='CCA UMAP 2',xticks=[],yticks=[])
 fig.colorbar(pts,ax=ax,label='log1p RNA per 10,000; p02/p98',extend='both')
save(fig,'noncanonical_Lef1_Vglut2_fixed_cca')
if globals().get('DISPLAY_INLINE',False):display(summary.round(3));display(stability.round(3))
print(summary.round(3).to_string());print(stability.round(3).to_string(index=False))

"""DA2+DA3 QC accounting and prefilter orientation, without fitting on DA1."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from step1_common import *
import anndata as ad,numpy as np,pandas as pd,scanpy as sc
import matplotlib
if not globals().get('DISPLAY_INLINE',False):matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':14,'axes.titlesize':15,'axes.labelsize':14,'legend.fontsize':11})
R=REPORT/'da23_v1'


def save(fig,name):
    for suffix in ['png','pdf']:fig.savefig(FIG/f'{name}.{suffix}',dpi=160,bbox_inches='tight')
    if globals().get('DISPLAY_INLINE',False):plt.show()
    plt.close(fig)


def main():
    q=pd.read_csv(REPORT/'selection_v2/qc_decisions.csv.gz',index_col=0)
    q=q[q['sample'].isin(['da2','da3'])]
    path=R/'prefilter_umap.csv'
    if not path.exists():
        parts=[]
        for sample in ['da2','da3']:
            a=ad.read_h5ad(OUT/f'{sample}_rna_raw.h5ad');a.obs_names=sample+':'+a.obs_names
            a.obs['sample']=sample;parts.append(a)
        a=ad.concat(parts,join='inner',merge='same');del parts
        assert set(a.obs_names)==set(q.index)
        sc.pp.normalize_total(a,target_sum=10000);sc.pp.log1p(a)
        sc.pp.highly_variable_genes(a,n_top_genes=2000,batch_key='sample',flavor='seurat')
        sc.pp.pca(a,n_comps=30,random_state=42)
        sc.pp.neighbors(a,n_neighbors=20,n_pcs=30,random_state=42)
        sc.tl.umap(a,random_state=42)
        pd.DataFrame(a.obsm['X_umap'],index=a.obs_names,columns=['UMAP1','UMAP2']).to_csv(path)
    xy=pd.read_csv(path,index_col=0).loc[q.index]
    for field,title in [('ratio_outlier','RNA UMIs/gene outside sample bounds'),('mitochondrial_outlier','Mitochondrial RNA above 10%')]:
        fig,axes=plt.subplots(1,2,figsize=(9.8,5),layout='constrained')
        for ax,sample in zip(axes,['da2','da3']):
            d=q[q['sample'].eq(sample)];z=xy.loc[d.index].to_numpy()
            for fail,color,label in [(False,'#b8c9c7','Pass'),(True,'#b44a40','Fail')]:
                hit=d[field].eq(fail).to_numpy();ax.scatter(*z[hit].T,s=4,c=color,label=f'{label}: {hit.sum():,}',rasterized=True)
            ax.set(title=sample,xlabel='Prefilter RNA UMAP 1',ylabel='Prefilter RNA UMAP 2',xticks=[],yticks=[]);ax.legend(markerscale=3)
        fig.suptitle(title);save(fig,'da23_qc_'+field)
    fig,axes=plt.subplots(1,2,figsize=(9.8,5),layout='constrained')
    thresholds=pd.read_csv(REPORT/'selection_v2/qc_summary.csv').set_index('sample')
    for ax,sample in zip(axes,['da2','da3']):
        d=q[q['sample'].eq(sample)];v=d.UMIs_per_gene.to_numpy();lo=thresholds.loc[sample,'lower_ratio'];hi=thresholds.loc[sample,'upper_ratio']
        for keep,color,label in [(True,'#b8c9c7','Retained'),(False,'#b44a40','RNA QC exclusion')]:
            hit=d.sims_keep.eq(keep);ax.scatter(d.loc[hit,'rna_counts'],d.loc[hit,'rna_genes'],s=6,c=color,label=label,rasterized=True)
        grid=np.geomspace(max(1,d.rna_counts.min()),d.rna_counts.max(),100)
        ax.plot(grid,grid/hi,'--',color='#222',label=f'UMIs/gene = {hi:.2f}')
        if lo>0:ax.plot(grid,grid/lo,':',color='#222',label=f'UMIs/gene = {lo:.2f}')
        ax.set(title=sample,xlabel='RNA UMIs',ylabel='Detected RNA genes',xscale='log',yscale='log');ax.legend(fontsize=10)
    save(fig,'da23_qc_count_gene_boundaries')
    print(thresholds.loc[['da2','da3']].to_string())


if __name__=='__main__':main()

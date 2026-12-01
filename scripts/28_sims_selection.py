"""Apply the adopted RNA QC rule and export a fresh, full-gene cohort."""
import sys,runpy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from step1_common import *
import numpy as np,pandas as pd,anndata as ad
import matplotlib
if not globals().get('DISPLAY_INLINE',False):matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':14,'axes.titlesize':15,'axes.labelsize':14,'xtick.labelsize':12,'ytick.labelsize':12})
V2=ROOT/'data/processed/selection_v2'
R2=REPORT/'selection_v2';R2.mkdir(exist_ok=True)


def save(fig,name):
    fig.savefig(FIG/f'{name}.png',dpi=160,bbox_inches='tight')
    fig.savefig(FIG/f'{name}.pdf',bbox_inches='tight')
    if globals().get('DISPLAY_INLINE',False):plt.show()
    plt.close(fig)


def main():
    settings=json.loads((ROOT/'configs/selection_v2.json').read_text())
    tables=[];summary=[]
    for s in settings['samples']:
        q=pd.read_csv(REPORT/f'{s}_qc.csv.gz',index_col=0)
        v=q.rna_counts/q.rna_genes.replace(0,np.nan)
        lo,hi=v.mean()-2.5*v.std(ddof=1),v.mean()+2.5*v.std(ddof=1)
        q['UMIs_per_gene']=v;q['ratio_outlier']=~v.between(lo,hi)
        q['mitochondrial_outlier']=q.pct_mt.gt(10)|q.pct_mt.isna()
        q['sims_keep']=~(q.ratio_outlier|q.mitochondrial_outlier)
        q['qc_reason']=np.select([q.ratio_outlier&q.mitochondrial_outlier,q.ratio_outlier,q.mitochondrial_outlier],
                                 ['Both','UMIs per gene','Mitochondrial RNA'],default='Retained')
        q.index=s+':'+q.index;q.index.name='cell_id';tables.append(q)
        summary.append(dict(sample=s,called=len(q),lower_ratio=lo,upper_ratio=hi,
                            ratio_dropped=int(q.ratio_outlier.sum()),mt_dropped=int(q.mitochondrial_outlier.sum()),
                            either_dropped=int((~q.sims_keep).sum()),retained=int(q.sims_keep.sum())))
    q=pd.concat(tables);q.to_csv(R2/'qc_decisions.csv.gz')
    pd.DataFrame(summary).to_csv(R2/'qc_summary.csv',index=False)
    e=ad.read_h5ad(OUT/'qc_embedding.h5ad');assert set(e.obs_names)==set(q.index)
    xy=e.obsm['X_umap'];q=q.loc[e.obs_names]
    for s in settings['samples']:
        fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained')
        d=q[q['sample'].eq(s)];sample_mask=q['sample'].eq(s).to_numpy()
        for label,color in [('Retained','#b5c4c2'),('UMIs per gene','#b54e3e'),('Mitochondrial RNA','#8759aa'),('Both','#222')]:
            hit=sample_mask&q.qc_reason.eq(label).to_numpy()
            if hit.any():axes[0].scatter(*xy[hit].T,s=4,c=color,label=f'{label}: {hit.sum():,}',rasterized=True)
        axes[0].set(title=f'{s}: adopted QC',xlabel='Pre-filter UMAP 1',ylabel='UMAP 2',xticks=[],yticks=[])
        axes[0].legend(fontsize=11,markerscale=3)
        for keep,color,label in [(True,'#b5c4c2','Retained'),(False,'#b54e3e','Dropped by QC')]:
            hit=d.sims_keep.eq(keep)
            axes[1].scatter(d.loc[hit,'rna_counts'],d.loc[hit,'rna_genes'],s=6,c=color,label=label,rasterized=True)
        bounds=next(row for row in summary if row['sample']==s)
        grid=np.geomspace(max(1,d.rna_counts.min()),d.rna_counts.max(),100)
        axes[1].plot(grid,grid/bounds['upper_ratio'],'--',color='#222',label=f"UMIs/gene = {bounds['upper_ratio']:.3f}")
        if bounds['lower_ratio']>0:
            axes[1].plot(grid,grid/bounds['lower_ratio'],':',color='#222',label=f"UMIs/gene = {bounds['lower_ratio']:.3f}")
        axes[1].legend(fontsize=10)
        axes[1].set(xscale='log',yscale='log',xlabel='RNA UMIs',ylabel='Detected RNA genes',title=f'{s}: count/feature support')
        save(fig,f'sims_qc_{s}')
    for field,title in [('ratio_outlier','UMIs per gene outside sample bounds'),('mitochondrial_outlier','Mitochondrial RNA above 10%')]:
        fig,axes=plt.subplots(1,3,figsize=(12,4.5),layout='constrained')
        for ax,s in zip(axes,settings['samples']):
            sample_mask=q['sample'].eq(s).to_numpy();fail=q[field].to_numpy()
            for hit,color,label in [(sample_mask&~fail,'#c2cecc','Pass this rule'),(sample_mask&fail,'#b54e3e','Fail this rule')]:
                ax.scatter(*xy[hit].T,s=3,c=color,label=f'{label}: {hit.sum():,}',rasterized=True)
            ax.set(title=s,xlabel='Pre-filter UMAP 1',ylabel='UMAP 2',xticks=[],yticks=[]);ax.legend(fontsize=10,markerscale=3)
        fig.suptitle(title);save(fig,'sims_rule_'+field)
    if not globals().get('PLOT_ONLY',False):
        chunks=[]
        for s in settings['samples']:
            a=ad.read_h5ad(OUT/f'{s}_rna_raw.h5ad')
            a.obs_names=s+':'+a.obs_names
            a=a[q.loc[a.obs_names,'sims_keep'].to_numpy()].copy()
            a.obs=q.loc[a.obs_names].copy();chunks.append(a)
        a=ad.concat(chunks,join='inner',merge='same');del chunks
        assert a.n_obs==int(q.sims_keep.sum()) and a.obs_names.is_unique
        a.write_h5ad(V2/'rna_counts.h5ad',compression='gzip')
        symbols=a.var.gene_symbol.astype(str).copy();dup=symbols.duplicated(keep=False)
        symbols.loc[dup]=a.var_names[dup];a.var_names=symbols
        export=runpy.run_path(str(ROOT/'scripts/08_export_annotation.py'))['export']
        export.__globals__['OUT']=V2
        export(a,'query',a.X)
        write_json(R2/'prepared.json',dict(cells=a.n_obs,genes=a.n_vars,config_sha256=sha(ROOT/'configs/selection_v2.json'),
                                         raw_counts_preserved=True,ambiguous_symbols_as_ids=int(dup.sum())))
    print(pd.DataFrame(summary).to_string(index=False))


if __name__=='__main__':main()

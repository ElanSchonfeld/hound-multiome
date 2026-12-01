"""Sample composition, local mixing and seed stability; no inclusion decisions."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from step1_common import *
import numpy as np,pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import adjusted_rand_score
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
    m=pd.read_csv(R/'metadata.csv',index_col=0)
    rpca=pd.read_csv(R/'rpca_metadata.csv',index_col=0).loc[m.index]
    x=pd.read_csv(R/'cca.csv',index_col=0).loc[m.index].iloc[:,:30]
    summary=pd.read_csv(R/'cluster_summary.csv').set_index('cluster')
    rows=[]
    for cluster,idx in m.groupby('cca_1.2_42').groups.items():
        d=m.loc[idx];sample=d['sample'].to_numpy();n=len(d);n2=int((sample=='da2').sum());n3=n-n2
        nn=NearestNeighbors(n_neighbors=min(15,n-1),metric='euclidean').fit(x.loc[idx]).kneighbors(return_distance=False)
        observed=float((sample[nn]!=sample[:,None]).mean());expected=2*n2*n3/(n*(n-1))
        stability=[]
        for seed in [123,2026]:
            overlap=d[f'cca_1.2_{seed}'].value_counts()
            sizes=m[f'cca_1.2_{seed}'].value_counts().loc[overlap.index]
            stability.append(float((overlap/(n+sizes-overlap)).max()))
        rows.append(dict(cluster=cluster,da2_fraction=n2/n,minor_animal_fraction=min(n2,n3)/n,
                         within_cluster_cross_animal_fraction=observed,random_mixing_expectation=expected,
                         mixing_relative_to_cluster_composition=observed/expected if expected else np.nan,
                         minimum_seed_best_jaccard=min(stability)))
    summary=summary.join(pd.DataFrame(rows).set_index('cluster'));summary.to_csv(R/'cluster_mixing_audit.csv')
    seeds=[]
    for method,frame,prefix in [('CCA',m,'cca_1.2_'),('RPCA',rpca,'rpca_1.2_')]:
        for seed in [123,2026]:seeds.append(dict(method=method,seed=seed,ARI_vs_42=adjusted_rand_score(frame[prefix+'42'],frame[prefix+str(seed)])))
    pd.DataFrame(seeds).to_csv(R/'cluster_seed_stability.csv',index=False)
    fig,ax=plt.subplots(figsize=(9.6,11),layout='constrained');y=np.arange(len(summary))
    ax.barh(y,100*summary.da2_fraction,color='#df913f',label='DA2')
    ax.barh(y,100*(1-summary.da2_fraction),left=100*summary.da2_fraction,color='#7b61a8',label='DA3')
    ax.set(yticks=y,yticklabels=[f'{c} (n={int(n):,})' for c,n in zip(summary.index,summary.cells)],
           xlabel='Percent of nuclei within each CCA cluster',ylabel='CCA cluster',xlim=(0,100))
    ax.invert_yaxis();ax.legend(loc='lower right');save(fig,'da23_cluster_animal_composition')
    xy=pd.read_csv(R/'umap.csv',index_col=0).loc[m.index].to_numpy()
    fig,axes=plt.subplots(1,2,figsize=(9.8,4.8),layout='constrained')
    categories=[(summary.index[summary.minor_animal_fraction.ge(.1)],'#aabbb9','Both animals at least 10%'),
                (summary.index[summary.minor_animal_fraction.lt(.1)],'#b44a40','One animal below 10%')]
    for groups,color,label in categories:
        hit=m['cca_1.2_42'].isin(groups).to_numpy();axes[0].scatter(*xy[hit].T,s=3,c=color,label=label,rasterized=True)
    axes[0].set_title('Sample imbalance: descriptive flag')
    low=m.rna_genes.lt(500).to_numpy()
    for hit,color,label in [(~low,'#aabbb9','At least 500 genes'),(low,'#b44a40','Fewer than 500 genes')]:
        axes[1].scatter(*xy[hit].T,s=3,c=color,label=f'{label}: {hit.sum():,}',rasterized=True)
    axes[1].set_title('Remaining low-information nuclei')
    for ax in axes:
        ax.set(xlabel='CCA UMAP 1',ylabel='CCA UMAP 2',xticks=[],yticks=[]);ax.legend(markerscale=3,fontsize=10)
    for cluster in summary.index[summary.minor_animal_fraction.lt(.1)]:
        hit=m['cca_1.2_42'].eq(cluster).to_numpy();axes[0].text(*np.median(xy[hit],axis=0),str(cluster),fontsize=12,
          bbox=dict(facecolor='white',alpha=.8,edgecolor='none',pad=1))
    save(fig,'da23_cluster_remaining_qc')
    print('All clusters contain both animals:',bool((summary[['da2','da3']]>0).all().all()))
    print('Clusters with one animal below 10%:',summary.index[summary.minor_animal_fraction.lt(.1)].tolist())
    print('Median local mixing / composition expectation:',round(summary.mixing_relative_to_cluster_composition.median(),3))
    print(pd.DataFrame(seeds).round(3).to_string(index=False))
    print('Lowest seed stability:\n'+summary.minimum_seed_best_jaccard.nsmallest(4).round(3).to_string())


if __name__=='__main__':main()

"""Inspect Cell Ranger cell calling independently of cleanstart QC and DA identity."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from step1_common import *
import pandas as pd,numpy as np,matplotlib
if not globals().get('DISPLAY_INLINE', False):
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':14, 'axes.titlesize':15, 'axes.labelsize':14, 'xtick.labelsize':12, 'ytick.labelsize':12, 'legend.fontsize':12})
fig,axs=plt.subplots(2,3,figsize=(12,6));rows=[]
for j,s in enumerate(CONFIG['samples']):
    d=pd.read_csv(ROOT/'data/raw'/s/'per_barcode_metrics.csv',usecols=['barcode','is_cell','gex_umis_count','atac_fragments'])
    for i,key in enumerate(['gex_umis_count','atac_fragments']):
        ordered=d.sort_values(key,ascending=False);rank=np.arange(1,len(d)+1);called=ordered.is_cell.to_numpy()==1;values=ordered[key].to_numpy()
        valid=values>0
        # Log-spaced background points show the whole rank range without plotting millions of marks.
        bg=np.unique(np.geomspace(1,max(int(valid.sum()),1),2500).astype(int))-1
        axs[i,j].scatter(rank[bg],values[bg],s=2,c='#aaa',label='All observed barcodes')
        axs[i,j].scatter(rank[called&valid],values[called&valid],s=2,c='#168799',label='Cell Ranger called')
        axs[i,j].set(xscale='log',yscale='log',xlabel='Rank among all observed barcodes',ylabel='RNA UMIs' if i==0 else 'ATAC fragments',title=s)
        rows.append(dict(sample=s,metric=key,observed_barcodes=len(d),called=int(called.sum()),called_median=float(np.median(values[called])),uncalled_median=float(np.median(values[~called]))))
axs[0,0].legend(fontsize=12,markerscale=3);fig.suptitle('Cell calling: raw barcode ranks, before cleanstart QC or DA annotation');fig.tight_layout();fig.savefig(FIG/'barcode_ranks.png',dpi=160,bbox_inches='tight')
fig.savefig(FIG/'barcode_ranks.pdf',dpi=300,bbox_inches='tight')
if globals().get('DISPLAY_INLINE', False):plt.show()
plt.close(fig)
pd.DataFrame(rows).to_csv(REPORT/'barcode_calling.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))

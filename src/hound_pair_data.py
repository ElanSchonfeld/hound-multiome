"""Load the immutable comparison cohort without consulting mutable QC selections."""
import numpy as np
import pandas as pd
from scipy import sparse


def load_frozen(C,prepared):
    a=np.load(prepared);ids=a['cell_ids'];cells=pd.read_csv(C.GEN/'pooled/cells.csv',index_col=0).loc[ids]
    np.testing.assert_array_equal(np.flatnonzero(cells.split.eq('fit')),a['fit'])
    np.testing.assert_array_equal(np.flatnonzero(cells.split.eq('validation')),a['val'])
    if 'cohort' not in a:
        assert len(ids)==3493 and len(a['fit'])==2878 and len(a['val'])==615
    else:
        assert str(a['cohort'])=='new_qc' and a['qc_pass'].all()
    manifest=pd.read_csv(C.GEN/'peak_manifest.csv.gz').query("cache_run == 'da2_42' and eligible")
    panels={s:manifest.loc[manifest.genomic_split.eq(s)].sort_values('cache_row').reset_index(drop=True) for s in ['train','validation']}
    order=pd.read_csv(C.BASE/'da2_42/cells.csv',index_col=0).index
    rows=order.get_indexer(ids);assert np.all(rows>=0)
    columns=np.concatenate([panels[s].cache_row.to_numpy() for s in ['train','validation']])
    raw=sparse.load_npz(C.BASE/'da2_42/counts.npz').tocsc()[:,columns].tocsr()[rows]
    n=len(panels['train']);counts=dict(train=raw[:,:n].tocsr(),validation=raw[:,n:].tocsr())
    usage=pd.read_csv(C.GEN/'pooled/schpf/usage.csv.gz',index_col=0).loc[ids].to_numpy(float)
    rna=np.c_[usage,np.log(cells.rna_counts_permitted.to_numpy(float))]
    mean=a['rna_mean'] if 'rna_mean' in a else rna[a['fit']].mean(0)
    std=a['rna_std'] if 'rna_std' in a else rna[a['fit']].std(0)
    h=(rna-mean)/std
    np.testing.assert_allclose(h,a['h'],atol=1e-12,rtol=0)
    return dict(cells=cells,h=h,fit=a['fit'],val=a['val'],m=panels,y=counts)

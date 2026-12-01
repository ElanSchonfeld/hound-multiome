"""Refit RNA preprocessing/programs on a pooled, stratified cell fitting split."""
from pathlib import Path
import argparse,importlib.util,json,hashlib
import numpy as np
import pandas as pd
import anndata as ad
import scanpy as sc
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import joblib

ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'data/processed/baseline_v2'
OUT=BASE/'borzoi_v1/rna_pooled_v1';CFG=json.loads((ROOT/'configs/rna_pooled_v1.json').read_text())


def split_cells(cells):
    """Largest-remainder allocation per observed sample/subtype, fixed sorted IDs."""
    cells=cells.sort_index().copy();rng=np.random.default_rng(CFG['seed']);labels=['fit','validation','test']
    cells['split']='';audit=[]
    for key,group in cells.groupby(CFG['strata'],sort=True):
        ids=rng.permutation(group.index.to_numpy());expected=len(ids)*np.array(CFG['split_fractions'])
        size=np.floor(expected).astype(int)
        for j in np.argsort(-(expected-size),kind='stable')[:len(ids)-size.sum()]:size[j]+=1
        assert min(size)>0,'Observed stratum too small for a three-way split'
        start=0
        for name,n in zip(labels,size):
            cells.loc[ids[start:start+n],'split']=name;start+=n
            audit.append(dict(sample=key[0],subtype=key[1],split=name,n=int(n)))
    assert cells.index.is_unique and cells.split.isin(labels).all()
    return cells,pd.DataFrame(audit)


def package():
    spec=importlib.util.spec_from_file_location('pooled_native_programs',ROOT/'scripts/195_fit_rna_programs.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.OUT=OUT;m.CFG=CFG
    return m


def prepare():
    m=package();OUT.mkdir(exist_ok=True)
    source=ROOT/'data/processed/da23_v1/da23_selected_v2/rna_counts.h5ad'
    files=[source,BASE/'da2_42/cells.csv',ROOT/'configs/rna_pooled_v1.json',Path(__file__),ROOT/'scripts/195_fit_rna_programs.py']
    record={'files':{str(p.relative_to(ROOT)):m.sha(p) for p in files},'configuration':CFG}
    if (OUT/'provenance.json').exists():assert json.loads((OUT/'provenance.json').read_text())==record
    else:m.save(record,OUT/'provenance.json')
    if (OUT/'prepared.json').exists():return
    cells,audit=split_cells(pd.read_csv(BASE/'da2_42/cells.csv',index_col=0))
    raw=ad.read_h5ad(source,backed='r');a=raw[cells.index].to_memory();raw.file.close();a.obs=cells
    a.X=sparse.csr_matrix(a.X);assert (a.X.data>=0).all() and (a.X.data==np.floor(a.X.data)).all()
    totals=np.asarray(a.X.sum(1)).ravel();np.testing.assert_array_equal(totals,cells.rna_counts_model)
    fit=np.flatnonzero(cells.split.eq('fit'));fitting=a[fit].copy()
    sc.pp.highly_variable_genes(fitting,flavor=CFG['hvg_flavor'],batch_key=CFG['hvg_batch_key'],n_top_genes=CFG['pca_hvgs'])
    hvg=fitting.var_names[fitting.var.highly_variable]
    x=a[:,hvg].X.astype(np.float64);x=sparse.diags(10000/totals)@x;x.data=np.log1p(x.data);x=x.toarray()
    scaler=StandardScaler().fit(x[fit]);x=scaler.transform(x)
    pca=PCA(n_components=CFG['pca_components'],whiten=True,svd_solver='randomized',random_state=42).fit(x[fit])
    np.save(OUT/'pca.npy',pca.transform(x).astype(np.float32));np.save(OUT/'rna_hvg.npy',x.astype(np.float32))
    joblib.dump({'scaler':scaler,'pca':pca,'genes':hvg.to_list()},OUT/'pca_preprocessing.joblib')
    fitting.var.to_csv(OUT/'hvg_selection.csv.gz')
    keep=np.asarray((a.X[fit]>0).sum(0)).ravel()>=max(3,int(np.ceil(len(fit)*CFG['minimum_fitting_detection_fraction'])))
    a=a[:,keep].copy();a.write_h5ad(OUT/'counts.h5ad');cells.to_csv(OUT/'cells.csv');audit.to_csv(OUT/'split_support.csv',index=False)
    m.save({'cells':len(cells),'splits':cells.split.value_counts().to_dict(),'program_genes':a.n_vars,'pca_hvgs':len(hvg),
        'labels_enter_program_fitting':False,'normalization':CFG['normalization'],'split_strata':CFG['strata']},OUT/'prepared.json')


def main(stage):
    assert Path('/HOUND_DATA').is_dir()
    if stage=='prepare':prepare();return
    assert (OUT/'prepared.json').exists();m=package();dest=OUT/stage
    if (dest/'complete.json').exists():return
    a=ad.read_h5ad(OUT/'counts.h5ad');m.status(stage='fitting_'+stage,experiment='rna_pooled_v1')
    (m.fit_cnmf if stage=='cnmf' else m.fit_hpf)(a,dest)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['prepare','cnmf','schpf'],required=True);main(p.parse_args().stage)

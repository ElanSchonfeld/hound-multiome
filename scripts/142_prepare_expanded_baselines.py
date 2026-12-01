"""Recount every fitting-supported peak and select Seurat v3 genes without test leakage."""
from pathlib import Path
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','RAYON_NUM_THREADS']:
    os.environ[key]='2'
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('NUMBA_CACHE_DIR',str(ROOT/'cache/numba'))
import argparse, hashlib, json, shutil
import hdf5plugin
import numpy as np
import pandas as pd
import anndata as ad
import scanpy as sc
import snapatac2 as snap
from scipy import sparse

BASE=ROOT/'data/processed/baseline_v2'
CFG=json.loads((ROOT/'configs/baseline_v2.json').read_text())

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def prepare(run_name):
    if shutil.disk_usage(ROOT).free < CFG['minimum_local_free_GB']*1e9:
        raise RuntimeError('Local storage below the recorded floor')
    run=BASE/run_name;run.mkdir(parents=True,exist_ok=True)
    pilot=ROOT/'data/processed/baseline_v1'/run_name
    config=run/'configuration.json'
    if config.exists(): assert all(json.loads(config.read_text())[k]==CFG[k] for k in ['splits','peak_discovery','minimum_fitting_positive_cells','minimum_fitting_prevalence','maximum_fitting_prevalence','target_limit','hvg_flavor','hvg_counts','rna_model_input','tuning_targets']), 'Preparation settings changed; use a new version'
    else: config.write_text(json.dumps(CFG,indent=2)+'\n')
    if (run/'prepared.json').exists(): return
    cells=pd.read_csv(pilot/'cells.csv',index_col=0)
    assert len(cells)==4371 and cells.index.is_unique
    cells.to_csv(run/'cells.csv')
    fit=(cells.split=='fit').to_numpy()
    if not (run/'counts.npz').exists():
        arrays=[];names=None
        for animal in CFG['animals']:
            temporary=run/f'{animal}_discovery_counts.h5ad'
            if not temporary.exists():
                print('Recount',run_name,animal,flush=True)
                fragments=snap.read(ROOT/f'data/processed/atac_v1/{animal}_snap_fragments.h5ad',backed='r')
                pending=run/f'{animal}_pending.h5ad'
                if pending.exists(): pending.unlink()
                counted=snap.pp.make_peak_matrix(fragments,peak_file=pilot/'discovery.bed',file=pending,counting_strategy='fragment',chunk_size=250)
                counted.obs_names=(animal+':'+pd.Index(fragments.obs_names)).tolist()
                counted.close();fragments.close();pending.replace(temporary)
            counted=ad.read_h5ad(temporary)
            ids=cells.index[cells['sample']==animal]
            if names is None: names=counted.var_names
            else: assert names.equals(counted.var_names)
            arrays.append((ids,counted[ids].X.tocsr()))
            del counted
        combined=sparse.vstack([v for _,v in arrays],format='csr')
        order=arrays[0][0].append(arrays[1][0]);combined=combined[order.get_indexer(cells.index)]
        assert combined.data.min()>=0 and np.array_equal(combined.data,np.round(combined.data))
        positives=np.asarray((combined[fit]>0).sum(0)).ravel()
        prevalence=positives/fit.sum()
        keep=(positives>=CFG['minimum_fitting_positive_cells'])&(prevalence>=CFG['minimum_fitting_prevalence'])
        bed=pd.read_csv(pilot/'discovery.bed',sep='\t',names=['chrom','start','end'])
        bed['peak']=bed.chrom+':'+bed.start.astype(str)+'-'+bed.end.astype(str)
        assert bed.peak.tolist()==names.tolist()
        bed['fit_positive']=positives;bed['fit_prevalence']=prevalence;bed['included']=keep
        bed.to_csv(run/'discovery_support.csv.gz',index=False)
        targets=bed.loc[keep].copy();targets.drop(columns='included').to_csv(run/'targets.csv',index=False)
        targets[['chrom','start','end']].to_csv(run/'targets.bed',sep='\t',header=False,index=False)
        counts=combined[:,keep].astype(np.int32)
        sparse.save_npz(run/'counts.npz',counts)
        # Keep all support decisions and final counts; remove only these new recount intermediates.
        for animal in CFG['animals']: (run/f'{animal}_discovery_counts.h5ad').unlink()
        del combined,arrays
    counts=sparse.load_npz(run/'counts.npz');targets=pd.read_csv(run/'targets.csv')
    if not (run/'rna.npy').exists():
        raw=ad.read_h5ad(ROOT/'data/processed/da23_v1/da23_selected_v2/rna_counts.h5ad',backed='r')
        rna=raw[cells.index].to_memory();raw.file.close()
        fitting=rna[fit].copy()
        sc.pp.highly_variable_genes(fitting,flavor=CFG['hvg_flavor'],n_top_genes=max(CFG['hvg_counts']),batch_key=None)
        # Variance ranking is equivalent to the one-batch v3 selection; IDs break exact ties reproducibly.
        ranking=pd.DataFrame({'feature':fitting.var_names,'normalized_variance':fitting.var.variances_norm.to_numpy()})
        ranking=ranking.sort_values(['normalized_variance','feature'],ascending=[False,True],kind='stable').head(max(CFG['hvg_counts']))
        ranking['symbol']=rna.var.loc[ranking.feature,'gene_symbol'].values
        ranking.to_csv(run/'features.csv',index=False)
        sc.pp.normalize_total(rna,target_sum=10000);sc.pp.log1p(rna)
        x=rna[:,ranking.feature].X.toarray().astype(np.float32)
        mean=x[fit].mean(0,dtype=np.float64);std=x[fit].std(0,dtype=np.float64);std[std==0]=1
        np.savez(run/'rna_scaling.npz',mean=mean,std=std)
        np.save(run/'rna.npy',((x-mean)/std).astype(np.float32))
    rng=np.random.default_rng(int(run_name.split('_')[1]))
    # Equal representation of fitting-prevalence ranks for tuning; no group-enrichment selection.
    ordered=np.argsort(targets.fit_prevalence.to_numpy(),kind='stable')
    tuning=np.array([rng.choice(chunk) for chunk in np.array_split(ordered,min(CFG['tuning_targets'],len(ordered)))])
    np.save(run/'tuning_indices.npy',tuning)
    pilot_targets=pd.read_csv(pilot/'targets.csv')
    indices=pd.Index(targets.peak).get_indexer(pilot_targets.peak)
    assert (indices>=0).all()
    pilot_counts=pd.read_csv(pilot/'counts.csv.gz',index_col=0).loc[cells.index]
    assert np.array_equal(counts[:,indices].toarray(),pilot_counts.to_numpy()),'Fragment recount disagrees with audited pilot'
    info=dict(run=run_name,fit=int(fit.sum()),validation=int((cells.split=='validation').sum()),test=int((cells.split=='test').sum()),candidate_regions=len(pd.read_csv(run/'discovery_support.csv.gz')),targets=len(targets),rna_features=3000,tuning_targets=len(tuning),hvg_flavor=CFG['hvg_flavor'],pilot_recount='All 96 peaks exactly match prior raw fragment counts',sources={str(p.relative_to(ROOT)):sha(p) for p in [pilot/'cells.csv',pilot/'discovery.bed']},files={p.name:sha(p) for p in [config,run/'cells.csv',run/'counts.npz',run/'targets.csv',run/'features.csv',run/'rna.npy',run/'rna_scaling.npz',run/'tuning_indices.npy']},versions={'scanpy':sc.__version__,'snapatac2':snap.__version__})
    (run/'prepared.json').write_text(json.dumps(info,indent=2)+'\n')
    print('Prepared',run_name,'targets',len(targets),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run');args=p.parse_args()
    for name in ([args.run] if args.run else [f'{a}_{s}' for s in CFG['seeds'] for a in CFG['animals']]):prepare(name)

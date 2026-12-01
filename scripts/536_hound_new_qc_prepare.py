"""Apply approved QC exclusions to the locked Stage 2 cohort and refresh training statistics."""
from pathlib import Path
import argparse,json,runpy
import numpy as np
import pandas as pd
from scipy import sparse

ROOT=Path(__file__).resolve().parents[1]


def run(previous,qc,out,minimum_counts,minimum_cells):
    A=runpy.run_path(str(ROOT/'scripts/370_hound_accelerator.py'))
    from hound_pair_data import load_frozen
    from hound_rank import dynamic_statistics
    a=np.load(previous);d=load_frozen(A['C'],previous)
    tier=pd.read_csv(qc,sep='\t',index_col=0).tier.reindex(d['cells'].index);assert tier.notna().all()
    keep=tier.ne('genotype_supported').to_numpy();ids=np.flatnonzero(keep)
    fit=np.flatnonzero(d['cells'].iloc[ids].split.eq('fit'));val=np.flatnonzero(d['cells'].iloc[ids].split.eq('validation'))
    assert len(fit)==2560 and len(val)==554
    groups=a['groups'][keep[a['fit']]];assert set(groups)==set(range(32))
    G=sparse.csr_matrix((np.ones(len(groups)),(groups,np.arange(len(groups)))),shape=(32,len(groups)))
    Y=d['y']['train'][ids[fit]].tocsc();panel=d['m']['train']
    inner_windows=panel.iloc[a['inner']].window_id.unique();normalization_columns=np.flatnonzero(~panel.window_id.isin(inner_windows))
    exposure=np.asarray(Y[:,normalization_columns].sum(1)).ravel();group_exposure=np.asarray(G@exposure)
    counts=(G@Y[:,a['columns']]).toarray();dispersion=dynamic_statistics(counts,group_exposure)
    lookup={int(c):i for i,c in enumerate(a['columns'])};tr=np.array([lookup[int(c)] for c in a['train']])
    positive=np.asarray((Y[:,a['train']]>0).sum(0)).ravel()
    supported=(counts[:,tr].sum(0)>=minimum_counts)&(positive>=minimum_cells)&(dispersion[tr]>0)
    train=a['train'][supported];assert len(train)>20000
    correlations=[]
    for seed in [42,43,44]:
        rng=np.random.default_rng(seed);half=np.empty(len(groups),int)
        for g in range(32):
            members=rng.permutation(np.flatnonzero(groups==g));half[members]=np.arange(len(members))%2
        rates=[]
        for split in [0,1]:
            gh=G.multiply((half==split)[None]);r=(gh@Y[:,a['columns']]).toarray()/np.asarray(gh@exposure)[:,None]
            r=r/np.maximum(r.mean(0),1e-15)-1;rates.append(r)
        correlations.append((rates[0]*rates[1]).mean(0)/np.sqrt(np.maximum((rates[0]**2).mean(0)*(rates[1]**2).mean(0),1e-30)))
    reliability=np.maximum(np.min(correlations,axis=0),0).astype(np.float32)
    usage=pd.read_csv(A['C'].GEN/'pooled/schpf/usage.csv.gz',index_col=0).loc[d['cells'].index].to_numpy(float)
    raw=np.c_[usage,np.log(d['cells'].rna_counts_permitted.to_numpy(float))]
    mean=raw[a['fit']].mean(0);std=raw[a['fit']].std(0)
    result={k:a[k] for k in ['columns','inner','audit','sentinel']}
    result.update(train=train,h=a['h'][ids],cell_ids=a['cell_ids'][ids],fit=fit,val=val,groups=groups,
        group_exposure=group_exposure,counts=counts.astype(np.float32),reliability=reliability,
        rna_mean=mean,rna_std=std,cohort=np.asarray('new_qc'),qc_pass=np.ones(len(ids),bool),
        qc_sha=np.asarray(A['sha'](qc)),reference_cell_ids=a['cell_ids'],reference_h=a['h'],reference_fit=a['fit'])
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    identity=dict(previous=A['sha'](previous),qc=A['sha'](qc),code=A['sha'](__file__),minimum_counts=minimum_counts,minimum_cells=minimum_cells)
    if (out/'manifest.json').exists():assert json.loads((out/'manifest.json').read_text())==identity
    A['save_json'](identity,out/'manifest.json');np.savez_compressed(out/'prepared.npz',**result)
    report=dict(status='complete',cohort='new_qc',output=str(out),prepared_sha=A['sha'](out/'prepared.npz'),fit_cells=len(fit),validation_cells=len(val),
        removed_fit=int((~keep[a['fit']]).sum()),removed_validation=int((~keep[a['val']]).sum()),train_peaks=len(train),dropped_training_peaks=int((~supported).sum()),
        microstate_sizes=np.bincount(groups).tolist(),fold3_used=False,fold4_outcomes_used=False,identity=identity,
        transformations='Raw ATAC; fixed Stage 2 scHPF/depth transform is an immutable checkpoint input, not a newly fitted scaler. Remove all newly confirmed doublets from fitting/evaluation. Retain historical cohort intersection; no readmission of formerly excluded cells. Microstate membership stays disjoint and RNA-only; recompute exposures, counts, dispersion and split-cell reliability on retained fitting cells. Recheck original distal training peaks for count/cell support and positive dispersion; no Fold 4 selection.')
    A['save_json'](report,out/'complete.json');A['save_json'](report,ROOT/'docs/hound_v3_stage3/new_qc_preparation.json');print(json.dumps(report),flush=True)
    return out/'prepared.npz'


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['previous','qc','out']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--minimum-counts',type=int,required=True);p.add_argument('--minimum-cells',type=int,required=True)
    run(**vars(p.parse_args()))

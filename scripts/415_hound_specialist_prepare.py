"""Lock original scHPF inputs and construct fitting-only distal specialist populations."""
from pathlib import Path
import argparse,importlib.util,json,hashlib
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('prep',ROOT/'scripts/412_hound_selectivity_prepare.py');P=importlib.util.module_from_spec(spec);spec.loader.exec_module(P)
C=P.C
from hound import save_json,sha


def run(cfg,source,tss=None,outdir=None):
    assert cfg['sealed_fold']==3
    d=C.load(json.loads((ROOT/'configs/hound_v1.json').read_text()));a=np.load(source/'prepared.npz');fit=d['fit'];h=d['h']
    np.testing.assert_allclose(h,a['h_raw'],atol=2e-12,rtol=0);np.testing.assert_array_equal(fit,a['fit'])
    h=a['h_raw'];d['h']=h
    identity=dict(config=cfg,source_sha=sha(source/'prepared.npz'),code=sha(__file__),tss_sha=sha(tss) if tss else None,cell_inputs='exact v2.1 27 scHPF + RNA depth',clustering_inputs='27 scHPF, within library, no depth or ATAC inputs')
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:12];out=outdir or source.parent/('specialist_preparation_'+key);out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists():assert json.loads((out/'manifest.json').read_text())==identity
    else:save_json(identity,out/'manifest.json')
    if (out/'complete.json').exists():return out
    groups,centers=P.disjoint_states(h[fit,:27],d['cells'].iloc[fit]['sample'].to_numpy(),cfg['microstates'],cfg['seed'])
    rng=np.random.default_rng(cfg['seed']);halves=np.empty(len(fit),int)
    for g in np.unique(groups):
        ids=rng.permutation(np.flatnonzero(groups==g));halves[ids]=np.arange(len(ids))%2
    yf=d['y']['train'][fit].astype(float);exposure=np.asarray(yf.sum(1)).ravel();count=np.asarray(yf.sum(0)).ravel();positive=np.asarray((yf>0).sum(0)).ravel()
    if tss is None:distal=P.TF.tss_distal(d['m']['train'],ROOT/'data/reference/gencode.vM25.annotation.gtf',cfg['tss_flank'])
    else:
        public=np.load(tss);distal=np.ones(len(d['m']['train']),bool)
        for chrom,frame in d['m']['train'].groupby('chrom'):
            positions=public[chrom];assert len(positions)
            distal[frame.index]=np.searchsorted(positions,frame.start.to_numpy()-cfg['tss_flank'],side='left')==np.searchsorted(positions,frame.end.to_numpy()+cfg['tss_flank'],side='left')
    supported=distal&(count>=cfg['min_fit_counts'])&(positive>=cfg['min_positive_fit_cells'])
    G=[np.array([(groups==g)&(halves==half) for g in range(cfg['microstates'])],float) for half in (0,1)]
    E=[g@exposure for g in G];assert all((e>0).all() for e in E)
    reliability=np.zeros(yf.shape[1]);signal=np.zeros_like(reliability)
    for j in range(0,yf.shape[1],2048):
        rates=[g@yf[:,j:j+2048]/e[:,None] for g,e in zip(G,E)]
        u,v=[r-r.mean(0) for r in rates];cov=(u*v).mean(0)
        reliability[j:j+u.shape[1]]=cov/np.sqrt(np.maximum((u*u).mean(0)*(v*v).mean(0),1e-30));signal[j:j+u.shape[1]]=cov
    eligible=np.flatnonzero(supported&(reliability>.1)&(signal>0));selected=eligible[np.argsort(-a['dispersion'][eligible],kind='stable')[:cfg['specialist_peaks']]]
    # Monitor split is genomic-window disjoint from specialist optimization.
    windows=d['m']['train'].iloc[selected].window_id.unique().copy();rng.shuffle(windows)
    held=windows[:max(1,int(.1*len(windows)))];inner=selected[np.isin(d['m']['train'].iloc[selected].window_id,held)]
    train=selected[~np.isin(d['m']['train'].iloc[selected].window_id,held)]
    audit=train[np.argsort(-reliability[train],kind='stable')[:1024]]
    np.savez_compressed(out/'prepared.npz',h=h,fit=fit,val=d['val'],cell_ids=d['cells'].index.to_numpy(str),groups=groups,centers=centers,halves=halves,exposure=exposure,
        selected=selected,train=train,inner=inner,audit=audit,reliability=reliability,dispersion=a['dispersion'])
    d['m']['train'].iloc[selected].assign(reliability=reliability[selected],dispersion=a['dispersion'][selected],inner_validation=np.isin(selected,inner)).to_csv(out/'selected_peaks.csv',index=False)
    result=dict(identity=identity,selected=len(selected),training=len(train),inner=len(inner),supported=int(supported.sum()),minimum_group_cells=int(np.bincount(groups).min()),output=str(out),compute_units=0,fold3_used=False,fold4_used_for_selection=False,gate='supervised RNA encoder rejected; exact v2.1 representation retained by user instruction',selection='TSS +/-2kb exclusion, fitting counts >=100, positive fitting nuclei >=20, split-cell microstate r >0.1, positive covariance, highest Pearson dispersion up to 30000',normalization='unchanged standardized v2.1 RNA inputs; disjoint KMeans within libraries on 27 scHPF features; training ATAC exposure used only for reliability/loss, no batch correction')
    save_json(result,out/'complete.json');save_json(result,ROOT/'docs/hound_v1/selectivity_specialist_preparation.json');print(json.dumps(result),flush=True);return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--tss',type=Path);p.add_argument('--outdir',type=Path);a=p.parse_args();torch.set_num_threads(2);run(json.loads(a.config.read_text()),a.source,a.tss,a.outdir)

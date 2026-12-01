"""Training-fold-only RNA bottleneck and distal specialist preparation."""
from pathlib import Path
import argparse, hashlib, importlib.util, json, time
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

ROOT=Path(__file__).resolve().parents[1]
def module(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/name)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
C=module('368_hound_campaign.py');TF=module('348_tf_conditioning_probe.py')
from hound import sha,save_json
from hound_corrective import fit_oracle


def disjoint_states(h,libraries,n,seed):
    labels=np.empty(len(h),int);centers=[];offset=0
    for i,lib in enumerate(np.unique(libraries)):
        ids=np.flatnonzero(libraries==lib);k=n//len(np.unique(libraries))+int(i<n%len(np.unique(libraries)))
        km=KMeans(k,n_init=10,random_state=seed).fit(h[ids]);labels[ids]=km.labels_+offset
        centers.extend(km.cluster_centers_);offset+=k
    return labels,np.asarray(centers)


def rna_map(d,tf,columns,train,held,cfg):
    # One baseline coordinate block stays unchanged, including correlated RNA depth.
    xmean=tf[train].mean(0);xsd=tf[train].std(0);xsd[xsd<1e-8]=1
    X=(tf-xmean)/xsd;H=d['h'];Y=d['y']['train'];n=len(train)
    exposure=np.asarray(Y.sum(1)).ravel().astype(float)
    exposure=np.maximum(exposure,1);peak=np.asarray(Y[train][:,columns].sum(0)).ravel()/exposure[train].sum()
    xy=np.zeros((X.shape[1],len(columns)));hy=np.zeros((H.shape[1],len(columns)))
    for j in range(0,len(columns),512):
        ix=columns[j:j+512];E=exposure[train,None]*peak[None,j:j+512]
        R=(Y[train][:,ix].toarray()-E)/np.sqrt(np.maximum(E,1e-6))
        R=np.clip(R,-np.sqrt(n),np.sqrt(n));R-=R.mean(0)
        xy[:,j:j+len(ix)]=X[train].T@R/n;hy[:,j:j+len(ix)]=H[train].T@R/n
    gram=X[train].T@X[train]/n;hg=H[train].T@H[train]/n
    # Target the part not already explained by the retained scHPF/depth block.
    baseline=np.linalg.solve(hg+.1*np.eye(H.shape[1]),hy)
    cross=xy-X[train].T@H[train]/n@baseline
    options=[]
    for ridge in cfg['encoder_ridge']:
        coef=np.linalg.solve(gram+ridge*np.eye(X.shape[1]),cross)
        U,s,V=np.linalg.svd(coef,full_matrices=False);k=cfg['encoder_dimensions']-H.shape[1]
        basis=U[:,:k];decoder=s[:k,None]*V[:k]
        if len(held):
            pp=rr=pr=0.
            for j in range(0,len(columns),512):
                ix=columns[j:j+512];E=exposure[held,None]*peak[None,j:j+512]
                R=(Y[held][:,ix].toarray()-E)/np.sqrt(np.maximum(E,1e-6));R=np.clip(R,-np.sqrt(n),np.sqrt(n))
                P=H[held]@baseline[:,j:j+len(ix)]+X[held]@basis@decoder[:,j:j+len(ix)]
                R-=R.mean(0);P-=P.mean(0)
                pp+=np.sum(P*P);rr+=np.sum(R*R);pr+=np.sum(P*R)
            score=float(pr/np.sqrt(pp*rr))
        else:score=0.
        options.append((score,ridge,basis))
    best=max(options,key=lambda q:q[0]);extra=X@best[2]
    mean=extra[d['fit']].mean(0);sd=extra[d['fit']].std(0);sd[sd<1e-8]=1
    h=np.c_[H,(extra-mean)/sd]
    return h,dict(tf_mean=xmean,tf_sd=xsd,basis=best[2],extra_mean=mean,extra_sd=sd),[
        dict(inner_cell_r=a,ridge=b) for a,b,_ in options],best[1]


def prepare(cfg):
    assert cfg['sealed_fold']==3 and cfg['encoder_dimensions']==40
    torch.set_num_threads(2);torch.manual_seed(cfg['seed']);started=time.monotonic()
    base=json.loads((ROOT/'configs/hound_v1.json').read_text());d=C.load(base);fit,val=d['fit'],d['val']
    key=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()+Path(__file__).read_bytes()).hexdigest()[:12]
    out=C.DEFAULT_OUT/'selectivity_campaign'/('preparation_'+key);out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():return out
    rng=np.random.default_rng(cfg['seed']);m=d['m']['train'];assert not m.genomic_split.ne('train').any()
    print('Training-fold distal audit',len(m),'peaks',flush=True)
    distal=TF.tss_distal(m,ROOT/'data/reference/gencode.vM25.annotation.gtf',cfg['tss_flank'])
    yf=d['y']['train'][fit].astype(float);depth=np.asarray(yf.sum(1)).ravel();count=np.asarray(yf.sum(0)).ravel()
    p=count/depth.sum();positive=np.asarray((yf>0).sum(0)).ravel()
    dispersion=(np.asarray(yf.power(2).T@(1/np.maximum(depth,1))).ravel()/np.maximum(p,1e-12)-count)/len(fit)
    supported=distal&(count>=cfg['min_fit_counts'])&(positive>=cfg['min_positive_fit_cells'])
    windows=m.window_id.unique().copy();rng.shuffle(windows);learning=np.isin(m.window_id,windows[:int(len(windows)*cfg['encoder_window_fraction'])])
    def top(mask,n):
        ids=np.flatnonzero(mask);return ids[np.argsort(-dispersion[ids],kind='stable')[:n]]
    selected=top(supported,cfg['specialist_peaks'])
    learn=top(supported&learning,cfg['specialist_peaks']);audit=top(supported&~learning,cfg['oracle_audit_peaks'])
    assert len(audit)==cfg['oracle_audit_peaks'] and not set(m.iloc[learn].window_id)&set(m.iloc[audit].window_id)
    print('Distal',int(distal.sum()),'supported',int(supported.sum()),'specialist',len(selected),'encoder',len(learn),'audit',len(audit),flush=True)
    ordered=np.r_[fit,val];tmp=dict(cells=d['cells'].iloc[ordered],nfit=len(fit))
    tf,genes,missing=TF.rna_tfs(tmp,C.GEN/'pooled/counts.h5ad',cfg['tf_candidates'].split(),cfg['tf_min_fraction'],cfg['tf_dimensions'])
    tf=tf[np.argsort(ordered)];genes.to_csv(out/'tf_genes.csv',index=False)
    tr=[];he=[]
    for lib in d['cells'].iloc[fit]['sample'].unique():
        ids=rng.permutation(fit[d['cells'].iloc[fit]['sample'].eq(lib)]);cut=int(len(ids)*cfg['encoder_cell_fraction']);tr.extend(ids[:cut]);he.extend(ids[cut:])
    h,weights,choices,ridge=rna_map(d,tf,learn,np.array(tr),np.array(he),cfg)
    final_cfg={**cfg,'encoder_ridge':[ridge]};h,weights,_,_=rna_map(d,tf,learn,fit,np.array([],int),final_cfg)
    standardized=(tf-tf[fit].mean(0))/np.maximum(tf[fit].std(0),1e-8)
    pca=PCA(cfg['encoder_dimensions']-28,svd_solver='full').fit(standardized[fit]);extra=pca.transform(standardized)
    h_pca=np.c_[d['h'],(extra-extra[fit].mean(0))/extra[fit].std(0)]
    groups,centers=disjoint_states(h[fit],d['cells'].iloc[fit]['sample'].to_numpy(),cfg['microstates'],cfg['seed'])
    halves=np.empty(len(fit),int)
    for group in np.unique(groups):
        ids=rng.permutation(np.flatnonzero(groups==group));halves[ids]=np.arange(len(ids))%2
    # Independent split-cell microstate rates assess reproducible variance.
    cov=np.zeros(len(m));va=np.zeros(len(m));vb=np.zeros(len(m))
    ea=np.array([depth[(groups==g)&(halves==0)].sum() for g in np.unique(groups)])
    eb=np.array([depth[(groups==g)&(halves==1)].sum() for g in np.unique(groups)])
    Ga=np.array([(groups==g)&(halves==0) for g in np.unique(groups)],float)
    Gb=np.array([(groups==g)&(halves==1) for g in np.unique(groups)],float)
    for j in range(0,len(m),2048):
        a=(Ga@yf[:,j:j+2048])/ea[:,None];b=(Gb@yf[:,j:j+2048])/eb[:,None]
        a-=a.mean(0);b-=b.mean(0);cov[j:j+a.shape[1]]=(a*b).mean(0);va[j:j+a.shape[1]]=(a*a).mean(0);vb[j:j+a.shape[1]]=(b*b).mean(0)
    reliability=cov/np.sqrt(np.maximum(va*vb,1e-30))
    stable=supported&(cov>0)&(reliability>.1)
    selected=top(stable,cfg['specialist_peaks'])
    print('Reproducible specialist candidates:',len(selected),flush=True)
    np.savez_compressed(out/'prepared.npz',h_raw=d['h'],h_supervised=h,h_rna_pca=h_pca,fit=fit,val=val,
        cell_ids=d['cells'].index.to_numpy(str),train_columns=learn,audit_columns=audit,specialist_columns=selected,
        groups=groups,centers=centers,halves=halves,dispersion=dispersion,reliability=reliability,**weights)
    m.iloc[selected].assign(dispersion=dispersion[selected],reliability=reliability[selected]).to_csv(out/'specialist_peaks.csv',index=False)
    reports={};boots={};blocks=np.unique(m.iloc[audit].window_id,return_inverse=True)[1]
    for name,representation in [('raw',d['h']),('rna_pca',h_pca),('supervised',h)]:
        print('Free-coefficient diagnostic',name,flush=True)
        H=torch.tensor(representation[fit],dtype=torch.float32);weights=[];bias=[]
        for start in range(0,len(audit),cfg['oracle_batch']):
            file=out/f'oracle_{name}_{start}.npz'
            if file.exists():a=np.load(file);w,b=a['w'],a['b']
            else:
                Y=torch.tensor(yf[:,audit[start:start+cfg['oracle_batch']]].toarray(),dtype=torch.float32)
                ww,bb,_=fit_oracle(H,Y,cfg['oracle_steps'],cfg['oracle_learning_rate'],cfg['oracle_l2']);w,b=ww.numpy(),bb.numpy()
                np.savez_compressed(file,w=w,b=b)
            weights.append(w);bias.append(b)
        w=np.concatenate(weights);b=np.concatenate(bias);mu=np.exp(np.clip(representation[val]@w.T+b,-18,12))
        reports[name],boots[name]=C.metric(d['y']['train'][val][:,audit],mu,blocks,cfg['bootstrap_draws'],cfg['seed'])
        np.savez_compressed(out/f'free_{name}.npz',w=w,b=b,predictions=mu,columns=audit,bootstrap=boots[name])
        print(name,reports[name]['pooled_r_fraction'],flush=True)
    delta=reports['supervised']['pooled_r_fraction']-reports['raw']['pooled_r_fraction'];ci=np.quantile(boots['supervised']-boots['raw'],[.025,.975])
    result=dict(parameters=cfg,encoder_inner_choices=choices,selected_ridge=ridge,free_coefficients=reports,
        free_delta=delta,free_paired_ci=ci.tolist(),free_gate_pass=bool(ci[0]>0),cached_v21_diagnostic='pending exact checkpoint feature extraction',
        training_peaks=len(m),distal_peaks=int(distal.sum()),supported_distal_peaks=int(supported.sum()),reproducible_distal_peaks=int(stable.sum()),
        specialist_peaks=len(selected),encoder_peaks=len(learn),audit_peaks=len(audit),tf_genes=genes.loc[genes.selected,'gene'].tolist(),missing_tfs=missing,
        fold4_used_for_encoder=False,fold3_used=False,validation_atac_used_for_encoder=False,device='cpu',compute_units=0,seconds=time.monotonic()-started,
        normalization='TF log1p CP10k with original permitted RNA library totals; fitting-RNA standardization; original scHPF/depth block retained; training-ATAC exposure-adjusted Pearson residuals; no batch correction',
        sources={'code':sha(__file__),'config':cfg,'prepared':sha(out/'prepared.npz')},output=str(out))
    save_json(result,out/'complete.json');save_json(result,ROOT/'docs/hound_v1/selectivity_stage1_cpu.json')
    print('STAGE1_CPU_COMPLETE',json.dumps(result),flush=True);return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);a=p.parse_args();prepare(json.loads(a.config.read_text()))

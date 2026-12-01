"""Matched frozen-Borzoi accessibility heads per masked RNA representation, held-out genomic regions."""
from pathlib import Path
import argparse,fcntl,hashlib,json,sys,time
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
import torch

ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'data/processed/baseline_v2'
GEN=BASE/'borzoi_v1/rna_genomic_v1';OUT=BASE/'borzoi_v1/accessibility_genomic_v1'
CFG=json.loads((ROOT/'configs/accessibility_genomic_v1.json').read_text())
sys.path.insert(0,str(ROOT/'src'))
from convex_head import ConvexHead,predict

USAGE={'cnmf16':'cnmf/usage_k16.csv.gz','cnmf32':'cnmf/usage_k32.csv.gz','cnmf64':'cnmf/usage_k64.csv.gz','schpf':'schpf/usage.csv.gz'}


def design_sha():
    """Fingerprint the fit-relevant design only.

    The amendment log is documentation and must be able to grow without invalidating completed
    fits; hashing the whole file crashed this queue on 2026-10-10 after 11 of 12 arms. Amendments
    live in configs/accessibility_genomic_v1_amendments.json.
    """
    return hashlib.sha256(json.dumps({k:v for k,v in CFG.items() if k!='amendments'},sort_keys=True).encode()).hexdigest()


def sha(path):
    d=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):d.update(b)
    return d.hexdigest()


def save(value,path):
    p=path.with_suffix('.pending.json');p.write_text(json.dumps(value,indent=2)+'\n');p.replace(path)


def pattern(observed,predicted):
    """Same double-centered log1p-CPM pattern correlation as scripts/180 pattern()."""
    def transform(a):
        a=np.log1p(a*1e6/np.maximum(a.sum(1,keepdims=True),1e-12))
        return a-a.mean(0,keepdims=True)-a.mean(1,keepdims=True)+a.mean()
    a,b=transform(observed).ravel(),transform(predicted).ravel()
    return float(np.corrcoef(a,b)[0,1]) if a.std()>1e-10 and b.std()>1e-10 else float('nan')


def load():
    assert Path('/HOUND_DATA').is_dir()
    cells=pd.read_csv(GEN/'pooled/cells.csv',index_col=0);order=pd.read_csv(BASE/'da2_42/cells.csv',index_col=0).index
    rows=order.get_indexer(cells.index);assert (rows>=0).all()
    m=pd.read_csv(GEN/'peak_manifest.csv.gz');m=m[m.cache_run.eq('da2_42')&m.eligible]
    targets=pd.read_csv(BASE/'da2_42/targets.csv');assert (targets.peak.to_numpy()[m.cache_row]==m.peak.to_numpy()).all()
    regions={s:np.sort(m.loc[m.genomic_split.eq(s),'cache_row'].to_numpy()) for s in ['train','validation','test']}
    counts=sparse.load_npz(BASE/'da2_42/counts.npz').tocsr()[rows]
    features=np.load(BASE/'borzoi_v1/features/da2_42.npy',mmap_mode='r')
    z={s:np.asarray(features[r],dtype=np.float32) for s,r in regions.items()}
    mean,std=z['train'].mean(0,dtype=np.float64),z['train'].std(0,dtype=np.float64);std[std<1e-8]=np.inf
    z={s:((v-mean)/std) for s,v in z.items()}
    # Whitened principal subspace of training-region features (amendment 2): raw channels are collinear (condition ~6e15).
    w,V=np.linalg.eigh(np.cov(z['train'].astype(np.float64),rowvar=False,bias=True));w,V=w[::-1],V[:,::-1]
    keep=w>=CFG['dna_projection']['min_eigenvalue_fraction']*w[0];P=V[:,keep]/np.sqrt(w[keep])
    z={s:(v.astype(np.float64)@P).astype(np.float32) for s,v in z.items()}
    projection={'components':int(keep.sum()),'retained_variance':float(w[keep].sum()/w.sum())}
    y={s:counts[:,r].tocsc().tocsr() for s,r in regions.items()}
    ids={s:np.flatnonzero(cells.split.eq(s)) for s in ['fit','validation','test']}
    atac=np.asarray(y['train'].sum(1)).ravel().astype(float);assert (atac>0).all()
    inputs={p:sha(p) for p in [GEN/'pooled/cells.csv',GEN/'pooled/pca.npy',GEN/'pooled/rna_hvg.npy',GEN/'peak_manifest.csv.gz',
        BASE/'da2_42/counts.npz',BASE/'borzoi_v1/features/da2_42.npy',ROOT/'src/convex_head.py',Path(__file__)]}
    return dict(cells=cells,regions=regions,z=z,y=y,ids=ids,atac=atac,projection=projection,inputs={str(p.relative_to(ROOT)):v for p,v in inputs.items()})


def representation(name,d):
    cells,fit=d['cells'],d['ids']['fit']
    if name is None:return np.zeros((len(cells),0)),{}
    if name=='subtype_onehot':return pd.get_dummies(cells.primary_subtype).sort_index(axis=1).to_numpy(float),{}
    if name=='pca32':return np.load(GEN/'pooled/pca.npy').astype(float),{}
    if name in ['pca16','pca64']:
        x=np.load(GEN/'pooled/rna_hvg.npy');p=PCA(n_components=int(name[3:]),whiten=True,svd_solver='randomized',random_state=42).fit(x[fit])
        return p.transform(x),{}
    path=GEN/'pooled'/USAGE[name]
    if not path.exists():return None,{}
    u=pd.read_csv(path,index_col=0);assert u.index.astype(str).equals(cells.index.astype(str)) or set(u.index)==set(cells.index)
    return u.loc[cells.index].to_numpy(float),{str(path.relative_to(ROOT)):sha(path)}


def design(arm,d):
    spec=CFG['arms'][arm];x,extra=representation(spec['representation'],d)
    if x is None:return None
    if spec['rna_depth']:x=np.column_stack([x,np.log(d['cells'].rna_counts_permitted.to_numpy(float))])
    fit=d['ids']['fit'];sd=x[fit].std(0);keep=sd>1e-12;x=(x[:,keep]-x[fit][:,keep].mean(0))/sd[keep]
    offset=np.log(d['atac']/d['atac'][fit].mean()) if spec.get('atac_offset') else np.zeros(len(x))
    perm={s:np.random.default_rng(42).permutation(len(v)) if spec['dna']=='permuted' else np.arange(len(v)) for s,v in d['z'].items()}
    return dict(h=x,offset=offset,perm=perm,extra=extra,dropped_constant_columns=int((~keep).sum()))


def evaluate(theta,k,x,d,cells_split,region_split):
    ids=d['ids'][cells_split];F=d['z']['train'].shape[1]
    z=d['z'][region_split][x['perm'][region_split]].astype(np.float64);y=d['y'][region_split][ids]
    mu=predict(theta,k,F,x['h'][ids],x['offset'][ids],z);meta=d['cells'].iloc[ids]
    nll=(mu.sum()-y.multiply(np.log(mu)).sum())/mu.size
    out={'cells':cells_split,'regions':region_split,'n_cells':len(ids),'n_regions':int(mu.shape[1]),
        'per_cell_nll_reported_only':float(nll),'count_ratio':float(mu.sum()/y.sum())}
    for level,key in [('primary_family','family_r'),('primary_subtype','subtype_r')]:
        groups=[np.flatnonzero(meta[level].eq(g)) for g in sorted(meta[level].unique())]
        out[key]=pattern(np.vstack([np.asarray(y[g].mean(0)).ravel() for g in groups]),np.vstack([mu[g].mean(0) for g in groups]))
    depth=np.log(d['atac'][ids]);tsse=meta.tsse.to_numpy(float);rows=[]
    cpm=lambda a:np.log((a+0.5)/a.sum()*1e6)
    def corr(a,b):
        ok=np.isfinite(a)&np.isfinite(b);return float(np.corrcoef(a[ok],b[ok])[0,1]) if ok.sum()>2 and a[ok].std()>1e-12 and b[ok].std()>1e-12 else float('nan')
    for s in sorted(meta.primary_subtype.unique()):
        idx=np.flatnonzero(meta.primary_subtype.eq(s))
        if len(idx)<60:continue
        rng=np.random.default_rng(42)
        q=np.log(mu[idx]);q-=np.log(mu[idx].sum(1,keepdims=True));q-=q.mean(0)
        w,V=np.linalg.eigh(q@q.T);t=V[:,-1]*np.sqrt(max(w[-1],0))
        # Pair adjacent cells in measured ATAC depth; the higher-t cell of each pair is "high".
        o=np.argsort(depth[idx],kind='stable');o=o[:len(o)//2*2].reshape(-1,2)
        hi=np.where(t[o[:,0]]>t[o[:,1]],o[:,0],o[:,1]);lo=np.where(t[o[:,0]]>t[o[:,1]],o[:,1],o[:,0])
        # Thin the deeper cell of each pair to the shallower cell's evaluated-region total.
        ys=y[idx].tocsr().astype(np.float64);m=mu[idx].copy();tot=np.asarray(ys.sum(1)).ravel()
        for a,b in zip(hi,lo):
            deep,shallow=(a,b) if tot[a]>tot[b] else (b,a)
            if tot[deep]>0:
                p=tot[shallow]/tot[deep];sl=slice(ys.indptr[deep],ys.indptr[deep+1])
                ys.data[sl]=rng.binomial(ys.data[sl].astype(np.int64),p);m[deep]*=p
        pair_sum=lambda x,r:np.asarray(x[r].sum(0)).ravel()
        oh,ol=pair_sum(ys,hi),pair_sum(ys,lo);keep=oh+ol>=10
        obs=cpm(oh)-cpm(ol);pred=cpm(m[hi].sum(0))-cpm(m[lo].sum(0))
        perm=rng.permutation(len(hi));A,B=perm[:len(perm)//2],perm[len(perm)//2:]
        con=lambda P:cpm(pair_sum(ys,hi[P]))-cpm(pair_sum(ys,lo[P]))
        rh=corr(con(A)[keep],con(B)[keep]);sb=2*rh/(1+rh) if np.isfinite(rh) else float('nan')
        rows.append({'subtype':s,'cells':len(idx),'pairs':len(hi),'regions':int(keep.sum()),
            'within_r':corr(obs[keep],pred[keep]),'ceiling':float(np.sqrt(max(sb,0))) if np.isfinite(sb) else float('nan'),
            'r_t_depth':corr(t,depth[idx]),'r_t_tsse':corr(t,tsse[idx]),
            'depth_gap_after_matching':float(depth[idx][hi].mean()-depth[idx][lo].mean())})
    w=pd.DataFrame(rows);out.update({'within_subtypes':len(w),'within_median_r':float(w.within_r.median()),'within_median_ceiling':float(w.ceiling.median()),
        'within_median_abs_r_t_depth':float(w.r_t_depth.abs().median()),'within_median_abs_depth_gap':float(w.depth_gap_after_matching.abs().median())})
    return out,w


def fit_arm(arm,d):
    dest=OUT/arm;dest.mkdir(parents=True,exist_ok=True);x=design(arm,d)
    if x is None:print(arm,'representation not yet available',flush=True);return False
    record={'arm':arm,'spec':CFG['arms'][arm],'design_sha256':design_sha(),'inputs':{**d['inputs'],**x['extra']}}
    if (dest/'provenance.json').exists():
        # Compare the fields this script records. Audit annotations written alongside, such as a
        # recorded migration, must not invalidate a completed fit; a real change to the design,
        # the arm spec, the data or this script still does.
        stored=json.loads((dest/'provenance.json').read_text())
        assert {k:stored.get(k) for k in record}==record,f'{arm}: inputs changed; use a new experiment version'
    else:save(record,dest/'provenance.json')
    if (dest/'complete.json').exists():return True
    fit=d['ids']['fit'];k=x['h'].shape[1];started=time.monotonic();S=CFG['solver']
    z=d['z']['train'][x['perm']['train']];blocks=[z[i:i+8192] for i in range(0,len(z),8192)];y=d['y']['train'][fit]
    head=ConvexHead(x['h'][fit],x['offset'][fit],blocks,y,device='cpu',dtype=torch.float64,penalty=S['penalty'])
    trace=[];log=lambda th:trace.append(len(trace)) or (len(trace)%50==0 and print(arm,'iteration',len(trace),flush=True))
    final=head.fit(max_iter=S['max_iter'],gtol=S['gtol'],callback=log);loss,grad=head.objective(final.x)
    np.save(dest/'theta.npy',final.x)
    for cells_split in ['fit','validation']:
        metrics,within=evaluate(final.x,k,x,d,cells_split,'validation')
        save(metrics,dest/f'metrics_{cells_split}_x_validation.json');within.to_csv(dest/f'within_{cells_split}_x_validation.csv',index=False)
    save({'arm':arm,'k':k,'dropped_constant_columns':x['dropped_constant_columns'],'train_loss':float(loss),
        'max_abs_gradient_float64':float(np.abs(grad).max()),'iterations':int(final.nit),'message':str(final.message),
        'converged':bool(final.success),'clamped':head.clamped,'dna_projection':d['projection'],
        'seconds':time.monotonic()-started,'theta_sha256':sha(dest/'theta.npy'),'test_scored':False},dest/'complete.json')
    print(arm,'complete',round(time.monotonic()-started),'s',flush=True);return True


def score_test(d):
    assert all((OUT/a/'complete.json').exists() for a in CFG['arms']),'Every configured arm must complete before test scoring'
    for arm in CFG['arms']:
        x=design(arm,d);done=json.loads((OUT/arm/'complete.json').read_text());assert sha(OUT/arm/'theta.npy')==done['theta_sha256']
        theta=np.load(OUT/arm/'theta.npy')
        for cells_split in ['test','fit']:
            m,w=evaluate(theta,done['k'],x,d,cells_split,'test');save(m,OUT/arm/f'metrics_{cells_split}_x_test.json');w.to_csv(OUT/arm/f'within_{cells_split}_x_test.csv',index=False)
        save({**done,'test_scored':True},OUT/arm/'complete.json')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=list(CFG['arms']));p.add_argument('--wait',action='store_true');p.add_argument('--score-test',action='store_true')
    a=p.parse_args();OUT.mkdir(exist_ok=True);lock=(OUT/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(4);d=load()
    if a.score_test:score_test(d)
    else:
        arms=[a.arm] if a.arm else list(CFG['arms'])
        while True:
            done=[fit_arm(arm,d) for arm in arms]
            save({'stage':'complete' if all(done) else 'waiting_for_representations','complete':[k for k,v in zip(arms,done) if v],'updated_unix':time.time()},OUT/'status.json')
            if all(done) or not a.wait:break
            time.sleep(600)

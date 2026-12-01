"""Controlled full-peak MLP capacity/dropout and conditional sample-size experiments."""
from pathlib import Path
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import argparse,gc,hashlib,json,runpy,shutil,time
import numpy as np
import pandas as pd
from scipy import sparse
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'data/processed/baseline_v2'
CONFIG=ROOT/'configs/capacity_v1.json';CFG=json.loads(CONFIG.read_text());OUT=BASE/'capacity_v1'
LEARNING=ROOT/'configs/capacity_learning_v2.json';LEARNING_CFG=json.loads(LEARNING.read_text())
core=runpy.run_path(str(ROOT/'scripts/143_fit_expanded_baselines.py'));DEVICE=core['DEVICE'];tensor=core['tensor'];save=core['save_torch']
review=runpy.run_path(str(ROOT/'scripts/150_review_baseline_metrics.py'))

class Model(nn.Module):
    def __init__(self,genes,peaks,hidden,dropout):
        super().__init__();a,b=hidden
        self.encoder=nn.Sequential(nn.Linear(genes,a),nn.ReLU(),nn.Dropout(dropout),nn.Linear(a,b),nn.ReLU())
        self.output=nn.Linear(b,peaks)
    def forward(self,x,cols):
        return F.linear(self.encoder(x),self.output.weight[cols],self.output.bias[cols])

def subset(cells,seed,fraction):
    rng=np.random.default_rng(seed);rows=[]
    for _,group in cells[cells.split.eq('fit')].groupby('primary_subtype',sort=True):
        ids=cells.index.get_indexer(group.index);ids=rng.permutation(ids)
        rows.extend(ids[:max(1,int(np.ceil(fraction*len(ids))))])
    return np.sort(rows)

def standardize(x,rows):
    mean=np.asarray(x[rows],dtype=np.float64).mean(0)
    std=np.asarray(x[rows],dtype=np.float64).std(0)
    std[std<1e-8]=np.inf  # Fitting-only zero-variance mask, applied identically to every split.
    return ((x-mean)/std).astype(np.float32),mean,std

def batch(model,x,y,optimizer,block):
    """Exact all-peak loss gradient; chunking changes memory use, not the objective."""
    optimizer.zero_grad(set_to_none=True);z=model.encoder(x);shared=z.detach().requires_grad_(True)
    total=0.
    for start in range(0,y.shape[1],block):
        stop=min(y.shape[1],start+block)
        eta=F.linear(shared,model.output.weight[start:stop],model.output.bias[start:stop])
        value=core['loss_vector'](eta,tensor(y[:,start:stop].toarray()),False).mean()*(stop-start)/y.shape[1]
        value.backward();total+=float(value.detach().cpu())
    z.backward(shared.grad);nn.utils.clip_grad_norm_(model.parameters(),10);optimizer.step()
    return total

def specificity(y,mu,labels):
    groups=sorted(set(labels));a=np.stack([y[labels==g].mean(0) for g in groups]);b=np.stack([mu[labels==g].mean(0) for g in groups])
    a=np.log1p(a*1e6/np.maximum(a.sum(1,keepdims=True),1e-12));b=np.log1p(b*1e6/np.maximum(b.sum(1,keepdims=True),1e-12))
    return review['correlation'](review['center'](a),review['center'](b))

def file_hash(path):
    h=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def archive_fit(dest,archive):
    archive.mkdir(parents=True,exist_ok=True)
    # Publish completion last; retain local checkpoints until every external copy verifies.
    for name in ['best.pt','resume.pt','history.csv','fitting_indices.npy','complete.json']:
        source=dest/name;pending=archive/(name+'.copying')
        shutil.copy2(source,pending)
        assert file_hash(source)==file_hash(pending),f'External copy failed verification: {name}'
        pending.replace(archive/name)
    shutil.rmtree(dest)


def fit(run,cells,x,counts,variant,seed,fraction):
    branch=Path('learning_v2') if fraction<1 else Path('.')
    archive=OUT/branch/run.name/variant/f'seed{seed}_n{int(fraction*100)}'
    dest=ROOT/'cache/capacity_active'/branch/run.name/variant/f'seed{seed}_n{int(fraction*100)}'
    digest=hashlib.sha256(CONFIG.read_bytes()+(LEARNING.read_bytes() if fraction<1 else b'')).hexdigest()
    max_epochs=LEARNING_CFG['max_epochs'] if fraction<1 else CFG['max_epochs']
    if (archive/'complete.json').exists():
        assert json.loads((archive/'complete.json').read_text())['configuration_sha256']==digest
        return
    if (dest/'complete.json').exists():
        assert json.loads((dest/'complete.json').read_text())['configuration_sha256']==digest
        archive_fit(dest,archive);return
    assert shutil.disk_usage('/').free>=20.3e9,'Local free-space floor plus active-checkpoint reserve reached'
    dest.mkdir(parents=True,exist_ok=True)
    if not (dest/'resume.pt').exists() and (archive/'resume.pt').exists():
        for name in ['best.pt','resume.pt','history.csv','fitting_indices.npy']:
            shutil.copy2(archive/name,dest/name)
            assert file_hash(archive/name)==file_hash(dest/name)
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    rows=subset(cells,seed,fraction);validation=np.flatnonzero(cells.split.eq('validation'));monitor=np.load(run/'tuning_indices.npy')
    transformed,mean,std=standardize(x,rows);xf=tensor(transformed[rows]);xv=tensor(transformed[validation]);del transformed
    yf=counts[rows].tocsr();yfm=tensor(yf[:,monitor].toarray());yvm=tensor(counts[validation][:,monitor].toarray())
    cols=torch.tensor(monitor,device=DEVICE);options=CFG['variants'][variant];model=Model(x.shape[1],counts.shape[1],**options).to(DEVICE)
    with torch.no_grad():model.output.weight.zero_();model.output.bias.copy_(tensor(np.log(np.maximum(np.asarray(yf.mean(0)).ravel(),1e-6))))
    optimizer=torch.optim.AdamW(model.parameters(),lr=CFG['learning_rate'],weight_decay=CFG['weight_decay'])
    observed=yvm.cpu().numpy();labels=cells.iloc[validation]
    def measure():
        model.eval()
        with torch.no_grad():
            fitting=core['loss_vector'](model(xf,cols),yfm,False).mean()
            eta=model(xv,cols);validation_loss=core['loss_vector'](eta,yvm,False).mean();mu=eta.clamp(-18,12).exp().cpu().numpy()
        return {'fit_loss':float(fitting.cpu()),'validation_loss':float(validation_loss.cpu()),'validation_family_r':specificity(observed,mu,labels.primary_family.to_numpy()),'validation_subtype_r':specificity(observed,mu,labels.primary_subtype.to_numpy())}
    first=measure();history=[{'epoch':0,'seconds':0.,**first}];best=first['validation_loss'];best_epoch=0;begin=1;start_time=time.monotonic()
    payload=lambda:{'state_dict':model.state_dict(),'mean':mean,'std':std,'genes':x.shape[1],'peaks':counts.shape[1],'variant':variant,'configuration_sha256':digest}
    resume=dest/'resume.pt'
    if resume.exists():
        state=torch.load(resume,map_location=DEVICE,weights_only=False);assert state['configuration_sha256']==digest
        model.load_state_dict(state['state_dict']);optimizer.load_state_dict(state['optimizer']);history=state['history'];best=state['best'];best_epoch=state['best_epoch'];begin=history[-1]['epoch']+1
        rng.bit_generator.state=state['rng'];torch.set_rng_state(state['torch_rng'].cpu())
        if DEVICE.type=='mps':torch.mps.set_rng_state(state['mps_rng'].cpu())
    else:
        np.save(dest/'fitting_indices.npy',rows);save(payload(),dest/'best.pt')
    for epoch in range(begin,max_epochs+1):
        model.train()
        for block in np.array_split(rng.permutation(len(rows)),int(np.ceil(len(rows)/CFG['batch_cells']))):
            batch(model,xf[block],yf[block],optimizer,CFG['target_block'])
        metrics=measure();history.append({'epoch':epoch,'seconds':time.monotonic()-start_time,**metrics})
        pending=dest/'history.pending.csv';pd.DataFrame(history).to_csv(pending,index=False);pending.replace(dest/'history.csv')
        if metrics['validation_loss']<best-CFG['minimum_improvement']:
            best=metrics['validation_loss'];best_epoch=epoch;save(payload(),dest/'best.pt')
        save({**payload(),'optimizer':optimizer.state_dict(),'history':history,'best':best,'best_epoch':best_epoch,'rng':rng.bit_generator.state,'torch_rng':torch.get_rng_state(),'mps_rng':torch.mps.get_rng_state() if DEVICE.type=='mps' else None},resume)
        print(run.name,variant,seed,fraction,epoch,round(metrics['fit_loss'],6),round(metrics['validation_loss'],6),'seconds',round(time.monotonic()-start_time),flush=True)
        if epoch-best_epoch>=CFG['patience']:break
    selected=next(h for h in history if h['epoch']==best_epoch)
    info={'run':run.name,'variant':variant,'seed':seed,'fraction':fraction,'fit_cells':len(rows),'validation_cells':len(validation),'targets':counts.shape[1],'genes':x.shape[1],'parameters':sum(p.numel() for p in model.parameters()),'selected_epoch':best_epoch,**selected,'last_epoch':history[-1]['epoch'],'epoch_limit_reached':history[-1]['epoch']==max_epochs,'constant_genes':int(np.isinf(std).sum()),'fitting_zero_count_targets':int((np.asarray(yf.sum(0)).ravel()==0).sum()),'configuration_sha256':digest,'device':str(DEVICE)}
    pending=dest/'complete.pending.json';pending.write_text(json.dumps(info,indent=2)+'\n');pending.replace(dest/'complete.json')
    archive_fit(dest,archive)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',choices=CFG['runs']);p.add_argument('--variant',choices=CFG['variants']);p.add_argument('--seed',type=int);p.add_argument('--stage',choices=['factorial','learning'],default='factorial');a=p.parse_args()
    for run_name in [a.run] if a.run else CFG['runs']:
        run=BASE/run_name;cells=pd.read_csv(run/'cells.csv',index_col=0);genes=json.loads((run/'models/count_linear_L2/selected.json').read_text())['genes'];x=np.load(run/'rna.npy')[:,:genes]
        counts=sparse.load_npz(run/'counts.npz').tocsr()
        for seed in [a.seed] if a.seed is not None else CFG['seeds']:
            for variant in [a.variant] if a.variant else CFG['variants'] if a.stage=='factorial' else CFG['learning_variants']:
                for fraction in [1.] if a.stage=='factorial' else CFG['learning_fractions']:
                    fit(run,cells,x,counts,variant,seed,fraction)
                    gc.collect()
                    if DEVICE.type=="mps":torch.mps.empty_cache()

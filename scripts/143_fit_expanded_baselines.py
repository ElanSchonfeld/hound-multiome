"""Memory-bounded binary/count ridge and shared count MLP fits, validation-only tuning."""
from pathlib import Path
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import argparse,copy,json,time
import numpy as np
import pandas as pd
from scipy import sparse
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'data/processed/baseline_v2'
CFG=json.loads((ROOT/'configs/baseline_v2.json').read_text())
torch.set_num_threads(2)
DEVICE=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
SETTINGS={'optimizer':'Binary: LBFGS with float64 refinement. Count: exact profiled intercept with Adam and convergence checks; compatible earlier LBFGS blocks retained.','tuning_max_epochs':1000,'gradient_tolerance':0.0003,'target_block':1024,'count_link':'exp','log_rate_bounds':[-18,12],'linear_penalty':'0.5 * lambda * sum(squared weights) per target; intercept unpenalized','device':str(DEVICE),'torch':torch.__version__}

def tensor(x):return torch.as_tensor(np.asarray(x),dtype=torch.float32,device=DEVICE)
def loss_vector(eta,y,binary):
    if binary:return F.binary_cross_entropy_with_logits(eta,y,reduction='none').mean(0)
    eta=eta.clamp(*SETTINGS['log_rate_bounds'])
    return (eta.exp()-y*eta).mean(0) # log(y!) is constant across models, restored in evaluation.

def count_ridge(xf,yf,xv,yv,penalty,path=None):
    """Profile the unpenalized Poisson intercept exactly; keep the same ridge objective."""
    w=nn.Parameter(torch.zeros((xf.shape[1],yf.shape[1]),device=DEVICE))
    log_total=yf.sum(0).log();optimizer=torch.optim.Adam([w],lr=.001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=2000,eta_min=1e-5)
    history=[];start=time.monotonic()
    for epoch in range(2001):
        optimizer.zero_grad(set_to_none=True)
        z=xf@w;intercept=log_total-torch.logsumexp(z,dim=0)
        eta=z+intercept
        lv=(eta.exp()-yf*eta).mean(0)
        objective=lv.sum()+.5*penalty*w.square().sum();objective.backward()
        gradient=float(w.grad.abs().max().cpu()) if epoch%20==0 else float('inf')
        if epoch%20==0 or gradient<SETTINGS['gradient_tolerance']:
            with torch.no_grad():vl=float(loss_vector(xv@w+intercept,yv,False).mean().cpu()) if xv is not None else None
            history.append({'epoch':epoch,'fit_loss':float(lv.mean().detach().cpu()),'validation_loss':vl,'gradient_max':gradient,'seconds':time.monotonic()-start})
            if path:
                pending=path.with_suffix('.pending.csv');pd.DataFrame(history).to_csv(pending,index=False);pending.replace(path)
        if gradient<SETTINGS['gradient_tolerance']:break
        if epoch==2000:
            # A numerical fallback, never acceptance of a nonconverged model.
            return ridge(xf,yf,xv,yv,penalty,False,1000,path,initial={'weight':w.detach().cpu().numpy(),'intercept':intercept.detach().cpu().numpy()})
        optimizer.step();schedule.step()
    state={'weight':w.detach().cpu().numpy().copy(),'intercept':intercept.detach().cpu().numpy().copy()}
    return state,{'validation_loss':vl,'epochs':epoch,'maximum_gradient':gradient,'float64_refined_targets':0,'solver':'profiled Poisson intercept + Adam','history':history}

def ridge(xf,yf,xv,yv,penalty,binary,epochs,path=None,initial=None):
    p=yf.shape[1];w=nn.Parameter(torch.zeros((xf.shape[1],p),device=DEVICE))
    mean=yf.mean(0).clamp_min(1e-6)
    intercept=nn.Parameter(torch.logit(mean.clamp_max(1-1e-6)) if binary else mean.log())
    if initial is not None:
        with torch.no_grad():w.copy_(tensor(initial['weight']));intercept.copy_(tensor(initial['intercept']))
    optimizer=torch.optim.LBFGS([w,intercept],lr=1,max_iter=20,history_size=10,line_search_fn='strong_wolfe',tolerance_grad=1e-6,tolerance_change=1e-9)
    history=[];start=time.monotonic()
    def closure():
        optimizer.zero_grad(set_to_none=True)
        lv=loss_vector(xf@w+intercept,yf,binary)
        objective=lv.sum()+.5*penalty*w.square().sum()
        if not torch.isfinite(objective):raise RuntimeError('Nonfinite training objective')
        objective.backward()
        return objective
    fallback_targets=0
    for epoch in range(0,201,20):
        closure()
        gradient=max(float(w.grad.abs().max().cpu()),float(intercept.grad.abs().max().cpu()))
        with torch.no_grad():
            fl=float(loss_vector(xf@w+intercept,yf,binary).mean().cpu())
            vl=float(loss_vector(xv@w+intercept,yv,binary).mean().cpu()) if xv is not None else None
        history.append({'epoch':epoch,'fit_loss':fl,'validation_loss':vl,'gradient_max':gradient,'seconds':time.monotonic()-start})
        if path:
            pending=path.with_suffix('.pending.csv');pd.DataFrame(history).to_csv(pending,index=False);pending.replace(path)
        if gradient<SETTINGS['gradient_tolerance']:break
        if epoch==200:
            bad=torch.nonzero((w.grad.abs().amax(0)>=SETTINGS['gradient_tolerance'])|(intercept.grad.abs()>=SETTINGS['gradient_tolerance'])).flatten()
            fallback_targets=len(bad)
            xd=xf.detach().cpu().double();yd=yf[:,bad].detach().cpu().double()
            wd=nn.Parameter(w[:,bad].detach().cpu().double());bd=nn.Parameter(intercept[bad].detach().cpu().double())
            precise=torch.optim.LBFGS([wd,bd],max_iter=1000,history_size=10,line_search_fn='strong_wolfe',tolerance_grad=1e-8,tolerance_change=1e-13)
            def double_closure():
                precise.zero_grad(set_to_none=True)
                z=xd@wd+bd
                objective=loss_vector(z,yd,binary).sum()+.5*penalty*wd.square().sum()
                objective.backward();return objective
            precise.step(double_closure);double_closure()
            gd=max(float(wd.grad.abs().max()),float(bd.grad.abs().max()))
            if gd>=SETTINGS['gradient_tolerance']:raise RuntimeError(f'Float64 target refinement not converged: {gd}')
            with torch.no_grad():w[:,bad]=wd.to(DEVICE,dtype=torch.float32);intercept[bad]=bd.to(DEVICE,dtype=torch.float32)
            closure();gradient=max(float(w.grad.abs().max().cpu()),float(intercept.grad.abs().max().cpu()))
            if gradient>=SETTINGS['gradient_tolerance']:raise RuntimeError(f'Float32 checkpoint gradient exceeds tolerance after refinement: {gradient}')
            with torch.no_grad():
                fl=float(loss_vector(xf@w+intercept,yf,binary).mean().cpu())
                vl=float(loss_vector(xv@w+intercept,yv,binary).mean().cpu()) if xv is not None else None
            history.append({'epoch':201,'fit_loss':fl,'validation_loss':vl,'gradient_max':gradient,'float64_refined_targets':fallback_targets,'seconds':time.monotonic()-start})
            if path:pd.DataFrame(history).to_csv(path,index=False)
            break
        optimizer.step(closure)
    state={'weight':w.detach().cpu().numpy().copy(),'intercept':intercept.detach().cpu().numpy().copy()}
    return state,{'validation_loss':vl,'epochs':epoch,'maximum_gradient':gradient,'float64_refined_targets':fallback_targets,'history':history}

def fit_linear(run,binary,source="rna"):
    name=('binary_linear_L2' if binary else 'count_linear_L2') if source=='rna' else 'count_rna_depth';out=run/'models'/name;out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():return
    (out/'training_configuration.json').write_text(json.dumps(CFG,indent=2)+'\n')
    seed=int(run.name.split('_')[1]);torch.manual_seed(seed);np.random.seed(seed)
    cells=pd.read_csv(run/'cells.csv',index_col=0);x=np.load(run/'rna.npy',mmap_mode='r');counts=sparse.load_npz(run/'counts.npz').tocsc()
    fit=np.flatnonzero(cells.split=='fit');val=np.flatnonzero(cells.split=='validation');tuning=np.load(run/'tuning_indices.npy')
    yf=counts[fit][:,tuning].toarray().astype(np.float32);yv=counts[val][:,tuning].toarray().astype(np.float32)
    if binary:yf=(yf>0).astype(np.float32);yv=(yv>0).astype(np.float32)
    yf=tensor(yf);yv=tensor(yv)
    feature_counts=CFG['hvg_counts']
    penalties=CFG['penalties']
    if source=='depth':
        x=np.log1p(cells[['rna_counts_model','rna_genes_model']].to_numpy(dtype=np.float64))
        xm=x[fit].mean(0);xs=x[fit].std(0);x=((x-xm)/xs).astype(np.float32)
        np.save(out/'input.npy',x);np.savez(out/'input_scaling.npz',mean=xm,std=xs)
        feature_counts=[2];penalties=[0.0,.001,.01,.1]
    selected_path=out/'selected.json'
    if not selected_path.exists():
        trials=[]
        for genes in feature_counts:
            xf=tensor(x[fit,:genes]);xv=tensor(x[val,:genes])
            for penalty in penalties:
                trial=out/f'tune_{genes}_{penalty}';trial.mkdir(exist_ok=True)
                if (trial/'complete.json').exists() and json.loads((trial/'complete.json').read_text()).get('maximum_gradient',1)<SETTINGS['gradient_tolerance']:info=json.loads((trial/'complete.json').read_text())
                else:
                    print('Tune',run.name,name,genes,penalty,flush=True)
                    state,info=(ridge(xf,yf,xv,yv,penalty,True,SETTINGS['tuning_max_epochs'],trial/'history.csv') if binary else ridge(xf,yf,xv,yv,penalty,False,1000,trial/'history.csv') if source=='depth' else count_ridge(xf,yf,xv,yv,penalty,trial/'history.csv'))
                    info.pop('history');info.update(genes=genes,penalty=penalty)
                    np.savez_compressed(trial/'coefficients.npz',**state)
                    (trial/'complete.json').write_text(json.dumps(info,indent=2)+'\n')
                trials.append(info)
        pd.DataFrame(trials).to_csv(out/'tuning.csv',index=False)
        selected=min(trials,key=lambda d:(d['validation_loss'],d['genes'], -d['penalty']))
        selected_path.write_text(json.dumps(selected,indent=2)+'\n')
    selected=json.loads(selected_path.read_text());genes=selected['genes'];epochs=SETTINGS['tuning_max_epochs']
    (out/'training_settings.json').write_text(json.dumps(SETTINGS,indent=2)+'\n')
    xf=tensor(x[fit,:genes]);del yf,yv
    n=counts.shape[1];block=SETTINGS['target_block']
    print('Full fit',run.name,name,'targets',n,'selection',selected,flush=True)
    for start in range(0,n,block):
        stop=min(n,start+block);checkpoint=out/f'block_{start:06d}.npz'
        if checkpoint.exists():continue
        y=counts[fit,start:stop].toarray().astype(np.float32)
        if binary:y=(y>0).astype(np.float32)
        state,info=(ridge(xf,tensor(y),None,None,selected['penalty'],True,epochs,out/'history.csv') if binary else ridge(xf,tensor(y),None,None,selected['penalty'],False,1000,out/'history.csv') if source=='depth' else count_ridge(xf,tensor(y),None,None,selected['penalty'],out/'history.csv'))
        pending=out/f'block_{start:06d}.pending.npz';np.savez(pending,**state,start=start,stop=stop,maximum_gradient=info['maximum_gradient']);pending.replace(checkpoint)
        (out/'progress.json').write_text(json.dumps({'completed_targets':stop,'total_targets':n,'epochs_per_block':epochs,'selected':selected})+'\n')
        print('Block',run.name,name,stop,'/',n,flush=True)
    (out/'complete.json').write_text(json.dumps({'model':name,'targets':n,'genes':genes,'selected':selected,'input':'RNA depth only' if source=='depth' else 'RNA only','outcome':'binary detection' if binary else 'unique fragment count','settings':SETTINGS},indent=2)+'\n')

def save_torch(payload,path):
    pending=path.with_suffix('.pending.pt');torch.save(payload,pending);pending.replace(path)

class CountMLP(nn.Module):
    def __init__(self,genes,peaks):
        super().__init__();h1,h2=CFG['mlp_hidden']
        self.encoder=nn.Sequential(nn.Linear(genes,h1),nn.ReLU(),nn.Dropout(.1),nn.Linear(h1,h2),nn.ReLU())
        self.output=nn.Linear(h2,peaks)
    def forward(self,x,indices=None):
        z=self.encoder(x)
        return self.output(z) if indices is None else F.linear(z,self.output.weight[indices],self.output.bias[indices])

def mlp_batch(model,x,y,optimizer,block=4096):
    """One update per cell minibatch; chunking preserves the full-output gradient."""
    optimizer.zero_grad(set_to_none=True)
    z=model.encoder(x);shared=z.detach().requires_grad_(True);total=0.
    for start in range(0,y.shape[1],block):
        stop=min(y.shape[1],start+block)
        eta=F.linear(shared,model.output.weight[start:stop],model.output.bias[start:stop])
        target=tensor(y[:,start:stop].toarray()) if sparse.issparse(y) else y[:,start:stop]
        value=loss_vector(eta,target,False).mean()*(stop-start)/y.shape[1]
        value.backward();total+=float(value.detach().cpu())
    z.backward(shared.grad)
    nn.utils.clip_grad_norm_(model.parameters(),10);optimizer.step()
    return total

def fit_mlp(run):
    out=run/'models/count_mlp';out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():return
    # Feature count chosen by the count-linear validation comparison, not by test performance.
    selected=json.loads((run/'models/count_linear_L2/selected.json').read_text());genes=selected['genes']
    seed=int(run.name.split('_')[1]);torch.manual_seed(seed);rng=np.random.default_rng(seed)
    cells=pd.read_csv(run/'cells.csv',index_col=0);x=np.load(run/'rna.npy',mmap_mode='r');counts=sparse.load_npz(run/'counts.npz').tocsr()
    fit=np.flatnonzero(cells.split=='fit');val=np.flatnonzero(cells.split=='validation');tuning=np.load(run/'tuning_indices.npy')
    xf=tensor(x[fit,:genes]);xv=tensor(x[val,:genes]);yv=tensor(counts[val][:,tuning].toarray());peaks=counts.shape[1]
    model=CountMLP(genes,peaks).to(DEVICE)
    means=np.asarray(counts[fit].mean(0)).ravel()
    with torch.no_grad():model.output.bias.copy_(tensor(np.log(np.maximum(means,1e-6))));model.output.weight.zero_()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01)
    model.eval()
    with torch.no_grad():best=float(loss_vector(model(xv,torch.as_tensor(tuning,device=DEVICE)),yv,False).mean().cpu())
    best_epoch=-1;history=[dict(epoch=-1,fit_loss=float('nan'),validation_loss=best)];begin=0
    resume=out/'resume.pt'
    if not resume.exists():save_torch({'state_dict':model.state_dict(),'genes':genes,'peaks':peaks},out/'best.pt')
    if resume.exists():
        d=torch.load(resume,map_location=DEVICE,weights_only=False);model.load_state_dict(d['model']);optimizer.load_state_dict(d['optimizer']);begin=d['epoch']+1;best=d['best'];best_epoch=d['best_epoch'];history=d['history'];rng.bit_generator.state=d['rng'];torch.set_rng_state(d['torch_rng'].cpu())
        if DEVICE.type=='mps' and d.get('mps_rng') is not None:torch.mps.set_rng_state(d['mps_rng'].cpu())
    for epoch in range(begin,100):
        model.train();total=0;observations=0
        # One deterministic full pass covers every cell/peak, including zeros; never train on positives alone.
        for rows in np.array_split(rng.permutation(len(fit)),max(1,int(np.ceil(len(fit)/256)))):
            value=mlp_batch(model,xf[rows],counts[fit[rows]],optimizer)
            total+=value*len(rows);observations+=len(rows)
        model.eval()
        with torch.no_grad():vl=float(loss_vector(model(xv,torch.as_tensor(tuning,device=DEVICE)),yv,False).mean().cpu())
        history.append(dict(epoch=epoch,fit_loss=total/observations,validation_loss=vl));pd.DataFrame(history).to_csv(out/'history.csv',index=False)
        if vl<best-1e-6:
            best=vl;best_epoch=epoch;save_torch({'state_dict':model.state_dict(),'genes':genes,'peaks':peaks},out/'best.pt')
        save_torch({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch,'best':best,'best_epoch':best_epoch,'history':history,'rng':rng.bit_generator.state,'torch_rng':torch.get_rng_state(),'mps_rng':torch.mps.get_rng_state() if DEVICE.type=='mps' else None},resume)
        print('MLP',run.name,epoch,vl,flush=True)
        if epoch-best_epoch>=10:break
    (out/'complete.json').write_text(json.dumps({'model':'count_mlp','genes':genes,'targets':peaks,'best_epoch':best_epoch,'validation_loss':best,'input':'RNA only','outcome':'unique fragment count','hidden':CFG['mlp_hidden'],'optimizer':'AdamW lr=0.0003 weight_decay=0.01; one update per cell minibatch after all output-block gradients accumulate','dropout':0.1,'maximum_epochs':100,'early_stopping_patience':10,'feature_selection':'Count-linear validation-selected feature count','settings':SETTINGS},indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--model',choices=['binary','count','mlp','linear','controls'],default='linear');args=p.parse_args()
    run=BASE/args.run;assert (run/'prepared.json').exists()
    if args.model in ['binary','linear']:fit_linear(run,True)
    if args.model in ['count','linear']:fit_linear(run,False)
    if args.model=='mlp':fit_mlp(run)
    if args.model=='controls':fit_linear(run,False,source='depth')

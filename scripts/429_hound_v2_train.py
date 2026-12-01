"""Resumable augmented 501-bp count or distal-profile training, with fixed seed roles."""
from pathlib import Path
import argparse,importlib.util,json,time
import numpy as np
import pandas as pd
import torch
from scipy.special import logsumexp
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('insert',ROOT/'scripts/425_hound_insert_specialist.py');I=importlib.util.module_from_spec(spec);spec.loader.exec_module(I)
C,A,R,S=I.C,I.A,I.R,I.S
from hound_specialist import Specialist,specialist_loss
from hound_v2 import padded_insert,enable_adapter_dropout


class Meter(A.Meter):
    def remaining(self):
        used=(time.monotonic()-self.start)*self.rate/3600
        return min(70-self.base['total'],self.cap-self.base['stages'].get(self.stage,0))-used


def run(cfg,prepared,source,initial,out,rate,mode,seed):
    assert torch.cuda.is_available() and cfg['sealed_fold']==3
    assert mode in ('count','profile') and seed in cfg['optimization_seeds']+[cfg['audit_seed']]
    assert A.sha(initial/'best.pt')==cfg['source_checkpoint_sha']
    torch.set_num_threads(2);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    out.mkdir(parents=True,exist_ok=True)
    identity=dict(config=cfg,seed=seed,mode=mode,prepared=A.sha(prepared),source=A.sha(source/'state.pt'),initial=A.sha(initial/'best.pt'),code={n:A.sha(ROOT/n) for n in ('scripts/429_hound_v2_train.py','src/hound_v2.py','src/hound_specialist.py','src/hound_shortened.py')})
    manifest=out/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())==identity
    else:A.save_json(identity,manifest)
    if (out/'complete.json').exists():print('ALREADY COMPLETE',out,flush=True);return
    meter=Meter(out.parent.parent/'hound_v2_compute_ledger.json',rate,'predictor',cfg['phase_cu_caps']['predictor'])
    base=json.loads((source/'manifest.json').read_text())['base_config'];d=C.load(base);a=np.load(prepared)
    np.testing.assert_allclose(d['h'],a['h'],atol=2e-12,rtol=0);np.testing.assert_array_equal(d['cells'].index.to_numpy(str),a['cell_ids'])
    fit,val=d['fit'],d['val'];nt=len(d['m']['train']);nv=len(d['m']['validation']);m=d['m']['train']
    inner_windows=set(m.iloc[a['inner']].window_id)
    if mode=='count':
        isinner=m.window_id.isin(inner_windows).to_numpy();train=np.flatnonzero(~isinner);inner=np.flatnonzero(isinner)
    else:train,inner=a['train'],a['inner']
    assert not set(m.iloc[train].window_id)&set(m.iloc[inner].window_id)
    yf=d['y']['train'][fit].tocsc();totals=np.asarray(yf.sum(0)).ravel().astype(np.float32);normalization=float(totals[train].mean())
    panel=pd.concat([m,d['m']['validation']],ignore_index=True);origins=S.window_origins(panel,2048)
    tokens=np.load(source/'tokens4096.npy',mmap_mode='r');offset=panel.start.to_numpy()-origins+1024
    assert np.all(panel.end.to_numpy()-panel.start.to_numpy()==501)
    # The entire subsequent model path receives ONLY these 501 bases plus independent padding.
    cores=np.empty((nt+nv,501),np.uint8)
    for j in range(0,len(cores),4096):
        ids=np.arange(j,min(j+4096,len(cores)));cores[ids]=tokens[ids[:,None],offset[ids,None]+np.arange(501)[None]]
    assert np.all(cores<4)
    model,T=A.initialize(base,'cuda');S.set_context(model,2048,model.crop)
    init=torch.load(initial/'best.pt',map_location='cpu',weights_only=False)['state'];model.load_state_dict(init['adapters'],strict=False);model.eval()
    for name,p in model.named_parameters():p.requires_grad_(name.endswith(('.A','.B')))
    adapters=[p for p in model.parameters() if p.requires_grad];enable_adapter_dropout(model,cfg['adapter_dropout'])
    modules=[v for v in model.modules() if hasattr(v,'adapter_training')]
    reference=torch.load(source/'state.pt',map_location='cpu',weights_only=False)
    if mode=='profile':
        head=Specialist(reference['best_state']['head'],28).cuda();head.load_state_dict(init['head'])
    else:
        head=torch.nn.Linear(256,1).cuda();torch.nn.init.zeros_(head.weight);torch.nn.init.constant_(head.bias,np.log(normalization))
    whit=np.load(C.V2/'head_inputs/head_inputs.npz');mean,std,P=[torch.tensor(whit[k],device='cuda',dtype=torch.float32) for k in ('whiten_mean','whiten_std','whiten_P')]
    h=torch.tensor(d['h'],device='cuda',dtype=torch.float32);groups=torch.tensor(a['groups'],device='cuda');halves=torch.tensor(a['halves'],device='cuda');exposure=torch.tensor(a['exposure'],device='cuda',dtype=torch.float32)
    views=[(rc,shift,bg) for bg in cfg['tta_background_seeds'] for rc in cfg['tta_rc'] for shift in cfg['tta_shifts']]
    backgrounds={s:torch.tensor(np.random.default_rng(s).integers(0,4,2048),device='cuda') for s in cfg['tta_background_seeds']+cfg['sensitivity_background_seeds']}
    def embedding(ids,training=False,view=None):
        for v in modules:v.adapter_training=training
        core=torch.tensor(cores[ids],device='cuda');n=len(ids)
        if training:
            shifts=torch.randint(-cfg['shift_max'],cfg['shift_max']+1,(n,),device='cuda');rc=torch.rand(n,device='cuda')<cfg['training_rc_probability'];bg=torch.randint(4,(n,2048),device='cuda')
        else:
            r,s,b=views[0] if view is None else view
            shifts=torch.full((n,),s,device='cuda');rc=torch.full((n,),r,device='cuda',dtype=torch.bool);bg=backgrounds[b][None].expand(n,-1)
        x,starts=padded_insert(core,shifts,rc,bg)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=training and torch.cuda.is_bf16_supported()):emb=T.features_tower(model,x,False)
        raw=S.pool_targets(emb,starts,starts+501,torch.zeros_like(starts));return (raw.float()-mean)/std@P
    def one(ids,training=False,view=None):
        z=embedding(ids,training,view)
        if mode=='count':return head(z).squeeze(1)
        w=head.u+z@head.W.T;scale=head.log_temperature.clamp(np.log(.5),np.log(4.)).exp()
        return torch.cat([w[:,:27]*scale,w[:,27:]],1)
    def loss_for(ids,training=False):
        if mode=='count':
            if training:logm=one(ids,True)
            else:logm=torch.logsumexp(torch.stack([one(ids,view=v) for v in views]),0)-np.log(len(views))
            y=torch.tensor(totals[ids],device='cuda');loss=(logm.exp()-y*logm).mean()/normalization
            return loss,dict(count_loss=float(loss.detach()))
        if training:eta=h[fit]@one(ids,True).T
        else:
            lp=[]
            for v in views:
                e=h[fit]@one(ids,view=v).T;lp.append(e-torch.logsumexp(e,0))
            eta=torch.logsumexp(torch.stack(lp),0)-np.log(len(views))
        y=torch.tensor(yf[:,ids].toarray(),device='cuda',dtype=torch.float32)
        return specialist_loss(eta,y,groups,halves,exposure,cfg['residual_correlation_weight'],cfg['residual_amplitude_weight'])
    def objective(ids):
        result={};n=0
        with torch.no_grad():
            for j in range(0,len(ids),cfg['microbatch']):
                ix=ids[j:j+cfg['microbatch']];loss,parts=loss_for(ix)
                for k,v in dict(total=float(loss),**parts).items():result[k]=result.get(k,0.)+len(ix)*v
                n+=len(ix)
        return {k:v/n for k,v in result.items()}
    def state():return dict(adapters={k:v.detach().cpu().clone() for k,v in model.state_dict().items() if k.endswith(('.A','.B'))},head={k:v.detach().cpu().clone() for k,v in head.state_dict().items()})
    def restore(s):model.load_state_dict(s['adapters'],strict=False);head.load_state_dict(s['head']);model.eval()
    opt=torch.optim.AdamW([dict(params=adapters,lr=cfg[mode+'_adapter_lr']),dict(params=head.parameters(),lr=cfg[mode+'_head_lr'])],weight_decay=cfg['weight_decay'])
    checkpoint=out/'state.pt';history=[];best=float('inf');best_state=state();best_epoch=0;ep0=offset=updates=0
    if checkpoint.exists():
        ck=torch.load(checkpoint,map_location='cpu',weights_only=False);assert ck['identity']==identity
        restore(ck['state']);opt.load_state_dict(ck['optimizer']);history,best,best_state,best_epoch,ep0,offset,updates=[ck[k] for k in ('history','best','best_state','best_epoch','epoch','offset','updates')]
        torch.set_rng_state(ck['rng']);torch.cuda.set_rng_state_all(ck['cuda_rng'])
    def save(ep,off):
        meter.save();R.atomic_torch(dict(identity=identity,state=state(),optimizer=opt.state_dict(),history=history,best=best,best_state=best_state,best_epoch=best_epoch,epoch=ep,offset=off,updates=updates,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),checkpoint)
        A.save_json(history,out/'learning_curve.json');A.save_json(meter.record,out/'compute_ledger.json')
    epochs=cfg[mode+'_epochs']
    if not history:
        times=[];ids=train[:cfg['microbatch']]
        for repeat in range(4):
            opt.zero_grad(set_to_none=True);torch.cuda.synchronize();start=time.monotonic();loss,_=loss_for(ids,True);loss.backward();torch.cuda.synchronize()
            if repeat:times.append(time.monotonic()-start)
        opt.zero_grad(set_to_none=True);speed=len(ids)/float(np.median(times))
        projected=(epochs*len(train)+(epochs+1)*(len(inner)+len(a['audit']))*len(views)/2+nv*len(views)/2)/speed+600
        A.save_json(dict(training_peaks_per_second=speed,projected_cu=projected*rate/3600,train=len(train),inner=len(inner),views=views,gpu=torch.cuda.get_device_name(),rate=rate),out/'throughput.json')
        print('HOUND_V2_PREFLIGHT',mode,seed,speed,'projected CU',projected*rate/3600,flush=True)
        if not meter.can_step(projected):meter.save();return
        row=dict(epoch=0,updates=0,inner=objective(inner),training=objective(a['audit']));history.append(row);best=row['inner']['total'];save(0,0)
        print('HOUND_V2_ZERO',mode,seed,json.dumps(row),flush=True)
    for ep in range(ep0,epochs):
        order=np.random.default_rng(seed+ep).permutation(train);started=time.monotonic()
        for j in range(offset if ep==ep0 else 0,len(order),cfg['batch']):
            if not meter.can_step(600):save(ep,j);return
            ids=order[j:j+cfg['batch']];opt.zero_grad(set_to_none=True)
            for k in range(0,len(ids),cfg['microbatch']):
                ix=ids[k:k+cfg['microbatch']];loss,_=loss_for(ix,True);assert torch.isfinite(loss)
                (loss*len(ix)/len(ids)).backward()
            torch.nn.utils.clip_grad_norm_(adapters+list(head.parameters()),1.);opt.step();updates+=1
            if updates%cfg['checkpoint_updates']==0:
                save(ep,j+len(ids));print('HOUND_V2_PROGRESS',mode,seed,ep+1,j+len(ids),'/',len(order),'updates',updates,'CU',meter.record,flush=True)
        row=dict(epoch=ep+1,updates=updates,inner=objective(inner),training=objective(a['audit']),seconds=time.monotonic()-started);history.append(row)
        if row['inner']['total']<best-1e-5:best=row['inner']['total'];best_state=state();best_epoch=ep+1
        R.atomic_torch(dict(state=state(),epoch=ep+1),out/f'epoch_{ep+1}.pt');save(ep+1,0);offset=0
        print('HOUND_V2_EPOCH',mode,seed,json.dumps(row),flush=True)
    restore(best_state);R.atomic_torch(dict(state=best_state,epoch=best_epoch),out/'best.pt')
    # Export all view predictions, never replace a mixture with its mean coefficients.
    ids=nt+np.arange(nv);saved=out/'development.npz'
    if not saved.exists():
        values=[]
        with torch.no_grad():
            for v in views:
                parts=[]
                for j in range(0,nv,cfg['microbatch']):parts.append(one(ids[j:j+cfg['microbatch']],view=v).cpu().numpy())
                values.append(np.concatenate(parts))
        result=np.stack(values)
        R.atomic_npz(saved,columns=np.arange(nv),values=result,cell_ids=d['cells'].index.to_numpy(str),views=np.array(views,dtype=int))
    meter.save();A.save_json(dict(status='complete',mode=mode,seed=seed,role='audit' if seed==cfg['audit_seed'] else 'optimization',best_epoch=best_epoch,epochs=epochs,updates=updates,train_peaks=len(train),inner_peaks=len(inner),compute=meter.record,fold3_used=False,checkpoint_sha=A.sha(out/'best.pt'),predictions_sha=A.sha(saved)),out/'complete.json')
    print('HOUND_V2_COMPLETE',mode,seed,best_epoch,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('config','prepared','source','initial','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--mode',choices=['count','profile'],required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--rate',type=float,required=True)
    a=p.parse_args();run(json.loads(a.config.read_text()),a.prepared,a.source,a.initial,a.out,a.rate,a.mode,a.seed)

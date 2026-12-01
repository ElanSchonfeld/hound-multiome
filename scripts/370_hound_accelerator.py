"""Resumable adopted-trunk 2x2 and valid shortened-Borzoi feature pilots."""
from pathlib import Path
import argparse
import copy
import importlib.util
import json
import sys
import time
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from hound import Bilinear,ResidualHead,profile_loss,poisson_parts,save_json,sha
spec=importlib.util.spec_from_file_location('campaign',ROOT/'scripts/368_hound_campaign.py')
C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C)


class Meter:
    """Persistent per-stage AND campaign CU estimates, including restarts.
    Reserve the next step plus save margin before entering it.
    """
    def __init__(self,path,rate,stage,cap,previous_units=0.):
        if rate is None or not np.isfinite(rate) or rate<=0:raise ValueError('Read the current CU/hour rate from Colab UI')
        self.path=Path(path);self.rate=rate;self.stage=stage;self.cap=cap
        self.record=json.loads(self.path.read_text()) if self.path.exists() else {'total':previous_units,'stages':{}}
        self.start=time.monotonic();self.base=copy.deepcopy(self.record)
    def remaining(self):
        used=(time.monotonic()-self.start)*self.rate/3600
        return min(90-self.base['total'],self.cap-self.base['stages'].get(self.stage,0))-used
    def can_step(self,seconds):return self.remaining()>(seconds+180)*self.rate/3600
    def save(self):
        used=(time.monotonic()-self.start)*self.rate/3600
        self.record['total']=self.base['total']+used
        self.record['stages'][self.stage]=self.base['stages'].get(self.stage,0)+used
        self.record['displayed_rate']=self.rate
        save_json(self.record,self.path)
    def exhausted(self):return not self.can_step(60)


def initialize(cfg,device):
    T=C.module('324_v2_trunk_probe.py');probe=T.probe
    model=probe['Borzoi'](probe['BorzoiConfig'](**json.loads((C.BORZOI/'checkpoint/config.json').read_text())))
    model.load_state_dict(probe['load_file'](str(C.BORZOI/'checkpoint/model.safetensors')),strict=True)
    model.requires_grad_(False);T.add_adapters(model);T.add_tower_adapters(model)
    ck=torch.load(C.V2/cfg['reference']/'state.pt',map_location='cpu',weights_only=False)
    assert ck['step']==18746
    keys={k for k in model.state_dict() if k.endswith(('.A','.B'))};assert keys==set(ck['model'])
    result=model.load_state_dict(ck['model'],strict=False);assert not result.unexpected_keys
    return model.eval().to(device),T


def train_current(cfg,source,out,rate,windows=40,passes=1,previous_units=0.):
    if not torch.cuda.is_available():raise RuntimeError('No CUDA accelerator accessible; no Colab run occurred')
    device='cuda';out=Path(out);out.mkdir(parents=True,exist_ok=True)
    meter=Meter(out.parent/'compute_ledger.json',rate,'pilot',cfg['compute_units']['pilot'],previous_units)
    print('Loading HOUND fit/development data; fold 3 sealed',flush=True)
    d=C.load(cfg);fit,val=d['fit'],d['val']
    print('Loaded cells:',len(fit),'fit,',len(val),'validation; GPU:',torch.cuda.get_device_name(),flush=True)
    identity=dict(config=cfg,windows=windows,passes=passes,code=sha(__file__),
                  helpers={p.name:sha(p) for p in [ROOT/'src/hound.py',ROOT/'scripts/368_hound_campaign.py',ROOT/'scripts/324_v2_trunk_probe.py']},
                  base_checkpoint_sha=sha(C.BORZOI/'checkpoint/model.safetensors'),
                  reference_sha=sha(d['reference']/'state.pt'),source_sha=sha(Path(source)/'manifest.json'))
    if (out/'manifest.json').exists():assert json.loads((out/'manifest.json').read_text())==identity
    else:save_json(identity,out/'manifest.json')
    panel=pd.read_csv(Path(source)/'training_panel.csv')
    rng=np.random.default_rng(cfg['seed']);pool=panel.window_id.unique();rng.shuffle(pool)
    selected=pool[:windows];monitor=pool[windows:windows+max(4,windows//5)]
    assert len(monitor)>0
    order=np.tile(selected,passes);pd.DataFrame({'window_id':order}).to_csv(out/'window_order.csv',index=False)
    m=d['m']['train'];lookup={v:i for i,v in enumerate(m.cache_row)}
    h=torch.tensor(d['h'],dtype=torch.float32,device=device)
    whit=np.load(C.V2/'head_inputs/head_inputs.npz')
    mean,std,P=[torch.tensor(whit[k],dtype=torch.float32,device=device) for k in ('whiten_mean','whiten_std','whiten_P')]
    fasta=C.module('160_probe_borzoi.py').pysam.FastaFile(str(ROOT/'cache/genome/genome.bgzf.fa.gz'))
    def batch(wid):
        rows=m.loc[m.window_id.eq(wid)];cols=np.array([lookup[r] for r in rows.cache_row])
        r=rows.iloc[0]
        text=fasta.fetch(r.chrom,int(r.input_start),int(r.input_end)).upper()
        assert len(text)==524288
        chars=np.frombuffer(text.encode(),dtype=np.uint8)
        seq=torch.tensor(np.stack([chars==ord(b) for b in 'ACGT']).astype(np.float32)[None],device=device)
        yy=torch.tensor(d['y']['train'][fit][:,cols].toarray(),dtype=torch.float32,device=device)
        return rows,cols,seq,yy
    summaries={}
    for nonlinear in (False,True):
        for lam in (1.,cfg['profile_weight']):
            name=('residual' if nonlinear else 'bilinear')+'_lambda'+str(int(lam));dest=out/name;dest.mkdir(exist_ok=True)
            if (dest/'complete.json').exists():continue
            if not meter.can_step(120):meter.save();return out
            print('Starting arm:',name,flush=True)
            torch.manual_seed(cfg['seed']);model,T=initialize(cfg,device)
            for n,p in model.named_parameters():p.requires_grad_(n.endswith(('.A','.B')))
            head=Bilinear(d['theta'],28,256).to(device)
            if nonlinear:head=ResidualHead(head,256,cfg['head_width']).to(device)
            adapter=[p for p in model.parameters() if p.requires_grad]
            opt=torch.optim.Adam([{'params':adapter,'lr':3e-4},{'params':head.parameters(),'lr':1e-5}])
            checkpoint=dest/'state.pt';start=0;log=[];best=float('inf');best_state=None
            if checkpoint.exists():
                ck=torch.load(checkpoint,map_location=device,weights_only=False);assert ck['identity']==identity
                model.load_state_dict(ck['adapters'],strict=False);head.load_state_dict(ck['head']);opt.load_state_dict(ck['optimizer'])
                start=ck['step'];log=ck['log'];best=ck['best'];best_state=ck['best_state']
                torch.set_rng_state(ck['torch_rng'].cpu());torch.cuda.set_rng_state_all(ck['cuda_rng'])
            def save(step):
                tmp=checkpoint.with_suffix('.pending.pt')
                torch.save(dict(adapters={k:v for k,v in model.state_dict().items() if k.endswith(('.A','.B'))},
                    head=head.state_dict(),optimizer=opt.state_dict(),step=step,log=log,identity=identity,best=best,
                    best_state=best_state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),tmp)
                tmp.replace(checkpoint);meter.save()
            def forward(rows,seq,grad):
                emb=T.features_tower(model,seq,checkpoint=grad)
                origin=int(rows.iloc[0].output_start)
                raw=torch.stack([T.probe['pool_interval'](emb[0],int(r.start),int(r.end),origin) for r in rows.itertuples()])
                return (raw-mean)/std@P
            if start==0:
                # Fresh forward from immutable adopted checkpoint before any update.
                q=d['m']['validation'].iloc[[0]];r=q.iloc[0]
                arr,_=T.probe['encoded'](fasta,r.chrom,int(r.input_start),int(r.input_end))
                torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
                with torch.no_grad():
                    fresh=head(h[val[:32]],forward(q,torch.tensor(arr[None],device=device),False)).cpu().numpy()
                expected=np.log(C.predict_panel(d,val[:32],np.array([0])))
                error=float(np.max(abs(fresh-expected)))
                save_json(dict(max_lograte_error=error,tolerance=.02,scope='fresh adopted-trunk forward versus saved checkpoint-specific feature prediction; at most about 2 percent rate difference'),dest/'reference_parity.json')
                assert error<.02,'Fresh trunk does not match saved reference features; stop before training'
                print('Reference parity:',error,flush=True)
            estimate=120.
            for step in range(start,len(order)):
                if not meter.can_step(estimate):save(step);return out
                rows,cols,seq,y=batch(order[step]);t0=time.monotonic();opt.zero_grad()
                # fp32 reference parity; mixed precision is deferred until tested against this run.
                torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
                z=forward(rows,seq,True);eta=head(h[fit],z)
                rel=y.sum(0)/(y.sum(0)+cfg['reliability_half_count'])
                if step==0:
                    total,profile=poisson_parts(eta,y)
                    params=[head.base.W if nonlinear else head.W,adapter[-1]]
                    ga=torch.autograd.grad(total.sum(),params,retain_graph=True,allow_unused=True)
                    gb=torch.autograd.grad(profile.sum(),params,retain_graph=True,allow_unused=True)
                    grad=[]
                    for a,b in zip(ga,gb):
                        grad.append(None if a is None or b is None else dict(total_norm=float(a.norm()),profile_norm=float(b.norm()),
                                    cosine=float((a.flatten()@b.flatten())/(a.norm()*b.norm()).clamp_min(1e-20))))
                    save_json({'head_and_last_adapter':grad},dest/'gradient_components.json')
                loss=profile_loss(eta,y,lam,rel);loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter+list(head.parameters()),1.);opt.step();torch.cuda.synchronize()
                estimate=max(estimate,time.monotonic()-t0)
                log.append(dict(step=step+1,window=str(order[step]),peaks=len(cols),cells=len(fit),loss=float(loss),seconds=time.monotonic()-t0))
                save(step+1)
                print(name,'saved step',step+1,'of',len(order),'seconds',round(log[-1]['seconds'],2),
                      'peak GPU GB',round(torch.cuda.max_memory_allocated()/1e9,3),flush=True)
            # Held-out training windows and validation cells, never fold3.
            losses=[]
            with torch.no_grad():
                for wid in monitor:
                    if not meter.can_step(estimate):save(len(order));return out
                    rows,cols,seq,y=batch(wid)
                    yv=torch.tensor(d['y']['train'][val][:,cols].toarray(),dtype=torch.float32,device=device)
                    losses.append(float(profile_loss(head(h[val],forward(rows,seq,False)),yv,lam,
                        y.sum(0)/(y.sum(0)+cfg['reliability_half_count']))))
            best=float(np.mean(losses));save(len(order))
            # Fixed genomic-block panel selected before fitting; resumable inference.
            dev_panel=pd.read_csv(Path(source)/'free_panel.csv')
            vm=d['m']['validation'];vlookup={v:i for i,v in enumerate(vm.cache_row)}
            devcols=np.array([vlookup[r] for r in dev_panel.cache_row])
            predpath=dest/'development_predictions.npy';maskpath=dest/'development_done.npy'
            pred=np.load(predpath) if predpath.exists() else np.zeros((len(val),len(devcols)),np.float32)
            done=np.load(maskpath) if maskpath.exists() else np.zeros(len(devcols),bool)
            for wid in dev_panel.window_id.unique():
                positions=np.flatnonzero(dev_panel.window_id.eq(wid))
                if done[positions].all():continue
                if not meter.can_step(estimate):save(len(order));return out
                rows=dev_panel.iloc[positions];row=rows.iloc[0]
                arr,_=T.probe['encoded'](fasta,row.chrom,int(row.input_start),int(row.input_end))
                seq=torch.tensor(arr[None],device=device)
                with torch.no_grad():pred[:,positions]=head(h[val],forward(rows,seq,False)).clamp(-18,12).exp().cpu().numpy()
                done[positions]=True;np.save(predpath,pred);np.save(maskpath,done);meter.save()
                if done.sum()%16==0 or done.all():print(name,'development predictions',int(done.sum()),'of',len(done),flush=True)
            _,devblocks=np.unique(dev_panel.window_id,return_inverse=True)
            metrics,_=C.metric(d['y']['validation'][val][:,devcols],pred.astype(float),devblocks,cfg['bootstrap_draws'],cfg['seed'])
            save_json(metrics,dest/'development_metrics.json')
            print(name,'development metrics saved',flush=True)
            save_json(dict(arm=name,monitor_objective=best,windows_seen=len(order),updates=len(order),
                seconds=sum(x['seconds'] for x in log),device=torch.cuda.get_device_name(),
                feature_cache='no cross-weight feature reuse',fold3_used=False),dest/'complete.json')
            summaries[name]=best
            del model,head,opt;torch.cuda.empty_cache()
    save_json(summaries,out/'monitor_scores.json');meter.save();return out


def shortened_features(cfg,source,out,mode,rate):
    """2048 natural bp -> 64 output bins at stride32; overlap pool central 501 bp.
    Preserve original relative-position basis (4096 training tokens), reset
    cached position tensors. CNN-only ends at res_tower, also stride32.
    These are distinct local models, never claimed equivalent to long context.
    """
    if not torch.cuda.is_available():raise RuntimeError('No CUDA accelerator accessible')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    meter=Meter(out.parent/'compute_ledger.json',rate,'pilot',cfg['compute_units']['pilot'])
    model,T=initialize(cfg,'cuda');model.requires_grad_(False)
    model.crop=torch.nn.Identity()
    for block in model.transformer:block[0].fn[1].positions=None
    manifest=pd.concat([pd.read_csv(Path(source)/'training_panel.csv'),pd.read_csv(Path(source)/'free_panel.csv')],ignore_index=True);fasta=T.probe['pysam'].FastaFile(str(ROOT/'cache/genome/genome.bgzf.fa.gz'))
    key=dict(mode=mode,config=cfg,input_bp=2048,insert_bp=501,checkpoint=sha(C.V2/cfg['reference']/'state.pt'),panel=sha(Path(source)/'training_panel.csv'),development_panel=sha(Path(source)/'free_panel.csv'),code=sha(__file__))
    if (out/'manifest.json').exists():assert json.loads((out/'manifest.json').read_text())==key
    else:save_json(key,out/'manifest.json')
    width=1280 if mode=='cnn_only' else 1536
    path=out/'features.npy';donepath=out/'done.npy'
    features=np.load(path) if path.exists() else np.zeros((len(manifest),width),np.float32)
    done=np.load(donepath) if donepath.exists() else np.zeros(len(manifest),bool)
    times=[]
    for i,row in enumerate(manifest.itertuples()):
        if done[i]:continue
        if not meter.can_step(max(times,default=30)):break
        start=(int(row.start)+int(row.end))//2-1024
        arr,_=T.probe['encoded'](fasta,row.chrom,start,start+2048)
        x=torch.tensor(arr[None],device='cuda');t0=time.monotonic()
        with torch.no_grad():
            emb=model.res_tower(model.conv_dna(x)) if mode=='cnn_only' else model.get_embs_after_crop(x)
            assert emb.shape[-1]==64,(mode,emb.shape)
            pooled=T.probe['pool_interval'](emb[0],int(row.start),int(row.end),start)
        torch.cuda.synchronize();features[i]=pooled.cpu().numpy();done[i]=True;times.append(time.monotonic()-t0)
        if done.sum()%16==0 or done.all():
            np.save(path,features);np.save(donepath,done);meter.save()
            print(mode,'features',int(done.sum()),'of',len(done),'seconds/sequence',round(float(np.median(times)),4),flush=True)
    np.save(path,features);np.save(donepath,done);meter.save()
    save_json(dict(completed=int(done.sum()),requested=len(done),mode=mode,
        seconds_per_sequence=float(np.median(times)) if times else None,
        maximum_allocated_bytes=torch.cuda.max_memory_allocated(),
        status='features_ready_for_local_head' if done.all() else 'resume_required',
        limitation='requires matched local-head fitting and development extraction before a performance claim'),out/'benchmark.json')
    if done.all():
        # Train-derived feature scaling and matched current bilinear local head.
        d=C.load(cfg);tr=np.flatnonzero(manifest.genomic_split.eq('train'));va=np.flatnonzero(manifest.genomic_split.eq('validation'))
        mean=features[tr].mean(0);sd=features[tr].std(0);sd[sd<1e-6]=1
        z=torch.tensor((features-mean)/sd,device='cuda')
        lookup={split:{v:i for i,v in enumerate(d['m'][split].cache_row)} for split in ('train','validation')}
        tc=np.array([lookup['train'][v] for v in manifest.iloc[tr].cache_row]);vc=np.array([lookup['validation'][v] for v in manifest.iloc[va].cache_row])
        fit,val=d['fit'],d['val'];h=torch.tensor(d['h'],dtype=torch.float32,device='cuda')
        y=torch.tensor(d['y']['train'][fit][:,tc].toarray(),dtype=torch.float32,device='cuda')
        theta=np.zeros(1+28+width+28*width);theta[0]=np.log(float(y.mean()))
        head=Bilinear(theta,28,width).to('cuda');opt=torch.optim.Adam(head.parameters(),lr=cfg['learning_rate'])
        ckpath=out/'head.pt';start=0
        if ckpath.exists():
            ck=torch.load(ckpath,map_location='cuda',weights_only=False);head.load_state_dict(ck['head']);opt.load_state_dict(ck['optimizer']);start=ck['step']
        for step in range(start,cfg['updates']):
            if not meter.can_step(5):break
            ids=np.random.default_rng(cfg['seed']+step).choice(len(tr),cfg['peak_batch'],False)
            opt.zero_grad();rel=y[:,ids].sum(0)/(y[:,ids].sum(0)+cfg['reliability_half_count'])
            loss=profile_loss(head(h[fit],z[tr[ids]]),y[:,ids],cfg['profile_weight'],rel);loss.backward();opt.step()
            torch.save(dict(head=head.state_dict(),optimizer=opt.state_dict(),step=step+1,mean=mean,std=sd),ckpath);meter.save()
        if ckpath.exists() and torch.load(ckpath,map_location='cpu',weights_only=False)['step']==cfg['updates']:
            with torch.no_grad():mu=head(h[val],z[va]).clamp(-18,12).exp().cpu().numpy().astype(float)
            _,block=np.unique(manifest.iloc[va].window_id,return_inverse=True)
            metrics,_=C.metric(d['y']['validation'][val][:,vc],mu,block,cfg['bootstrap_draws'],cfg['seed'])
            save_json(metrics,out/'development_metrics.json')
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=ROOT/'configs/hound_v1.json')
    p.add_argument('--source',type=Path,default=C.DEFAULT_OUT/'run_01');p.add_argument('--out',type=Path,required=True)
    p.add_argument('--rate',type=float,required=True);p.add_argument('--mode',choices=['current','shortened','cnn_only'],default='current')
    p.add_argument('--windows',type=int,default=40);p.add_argument('--passes',type=int,default=1)
    a=p.parse_args();cfg=json.loads(a.config.read_text())
    if a.mode=='current':train_current(cfg,a.source,a.out,a.rate,a.windows,a.passes)
    else:shortened_features(cfg,a.source,a.out,a.mode,a.rate)

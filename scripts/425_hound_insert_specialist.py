"""Resumable 501-bp specialist with a frozen mean computed on the same centered insert."""
from pathlib import Path
import argparse,importlib.util,json,time
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('short',ROOT/'scripts/396_hound_shortened.py');S=importlib.util.module_from_spec(spec);spec.loader.exec_module(S)
C,A,R=S.C,S.A,S.R
from hound_specialist import Specialist,specialist_loss
from hound_corrective import fit_oracle,selectivity
from hound_insert import insert_context,check_preparation


def run(cfg,prepared,features,source,benchmark,out,rate):
    assert torch.cuda.is_available() and cfg['sealed_fold']==3
    assert A.sha(source/'state.pt')==cfg['base_checkpoint_sha']
    check_preparation(cfg,json.loads((prepared.parent/'manifest.json').read_text())['config'])
    torch.set_num_threads(2);torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    out.mkdir(parents=True,exist_ok=True)
    identity=dict(config=cfg,prepared=A.sha(prepared),preparation_manifest=A.sha(prepared.parent/'manifest.json'),features=A.sha(features/'feature_cache.npz'),source=A.sha(source/'state.pt'),
        code={p:A.sha(ROOT/p) for p in ('scripts/425_hound_insert_specialist.py','src/hound_insert.py','src/hound_specialist.py','src/hound_shortened.py')},
        selection='minimum fixed training-fold inner-window objective; Section 5.9 reporting only')
    if (out/'manifest.json').exists():assert json.loads((out/'manifest.json').read_text())==identity
    else:A.save_json(identity,out/'manifest.json')
    meter=A.Meter(out.parent/'compute_ledger.json',rate,'selectivity_insert',cfg['stage_cu_caps']['insert_editing'])
    base=json.loads((source/'manifest.json').read_text())['base_config'];d=C.load(base);a=np.load(prepared);q=np.load(features/'feature_cache.npz')
    assert q['done'].all();np.testing.assert_allclose(d['h'],a['h'],atol=2e-12,rtol=0);np.testing.assert_array_equal(d['cells'].index.to_numpy(str),a['cell_ids'])
    d['h']=a['h']
    fit,val=d['fit'],d['val'];nt=len(d['m']['train']);nv=len(d['m']['validation']);train=a['train'];inner=a['inner'];audit=a['audit']
    assert not set(d['m']['train'].iloc[train].window_id)&set(d['m']['train'].iloc[inner].window_id)
    panel=pd.concat([d['m']['train'],d['m']['validation']],ignore_index=True);origins=S.window_origins(panel,2048)
    sequence=np.load(source/'tokens4096.npy',mmap_mode='r');assert sequence.shape==(nt+nv,4096)
    model,T=A.initialize(base,'cuda');ck=torch.load(source/'state.pt',map_location='cpu',weights_only=False);assert ck['best_epoch']==3
    model.load_state_dict(ck['best_state']['adapters'],strict=False);S.set_context(model,2048,model.crop);model.eval()
    for name,p in model.named_parameters():p.requires_grad_(name.endswith(('.A','.B')))
    adapters=[p for p in model.parameters() if p.requires_grad];head=Specialist(ck['best_state']['head'],28).cuda()
    h=torch.tensor(d['h'],device='cuda',dtype=torch.float32);groups=torch.tensor(a['groups'],device='cuda');halves=torch.tensor(a['halves'],device='cuda');exposure=torch.tensor(a['exposure'],device='cuda',dtype=torch.float32)
    yf=d['y']['train'][fit].tocsc();whit=np.load(C.V2/'head_inputs/head_inputs.npz')
    mean,std,P=[torch.tensor(whit[k],device='cuda',dtype=torch.float32) for k in ('whiten_mean','whiten_std','whiten_P')]
    starts=torch.tensor(panel.start.to_numpy(),device='cuda');ends=torch.tensor(panel.end.to_numpy(),device='cuda');origins=torch.tensor(origins,device='cuda')
    def cache_index(ids):
        ix=np.searchsorted(q['rows'],ids);np.testing.assert_array_equal(q['rows'][ix],ids);return ix
    insert=cfg['insert'];assert insert['length']==501 and insert['context']==2048
    assert insert['background']=='unknown' and insert['epochs']<=8
    assert np.all(panel.end.to_numpy()-panel.start.to_numpy()==insert['length'])
    insert_start=(insert['context']-insert['length'])//2
    def inputs(ids,background=None):
        tokens=torch.tensor(np.asarray(sequence[ids,1024:3072]),device='cuda')
        bg=torch.full_like(tokens,4) if background is None else background[None].expand_as(tokens)
        x=insert_context(tokens,starts[ids]-origins[ids],insert['length'],bg)
        return torch.nn.functional.one_hot(x.long(),5)[...,:4].permute(0,2,1).float()
    def embedding(ids,training=False,background=None):
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=training and torch.cuda.is_bf16_supported()):emb=T.features_tower(model,inputs(ids,background),False)
        raw=S.pool_targets(emb,torch.full_like(starts[ids],insert_start),torch.full_like(ends[ids],insert_start+insert['length']),torch.zeros_like(origins[ids]))
        return (raw-mean)/std@P
    # The immutable mean sees exactly the same insert and background. No genomic-flank cache enters this branch.
    needed=np.unique(np.r_[train,inner,audit,nt+np.arange(nv)]);cache_index(needed)
    reference_head=S.Bilinear(d['theta'],28,256).cuda();reference_head.load_state_dict(ck['best_state']['head']);reference_head.requires_grad_(False)
    mean_path=out/'insert_reference.npz'
    frozen=dict(np.load(mean_path)) if mean_path.exists() else dict(rows=needed,b=np.zeros(len(needed),np.float32),w=np.zeros((len(needed),28),np.float32),done=np.zeros(len(needed),bool))
    np.testing.assert_array_equal(frozen['rows'],needed)
    for j in range(0,len(needed),cfg['specialist_microbatch']):
        ix=np.arange(j,min(j+cfg['specialist_microbatch'],len(needed)));ix=ix[~frozen['done'][ix]]
        if not len(ix):continue
        if not meter.can_step(180):R.atomic_npz(mean_path,**frozen);meter.save();return
        with torch.no_grad():
            b,w=S.coefficients(reference_head,embedding(needed[ix]));frozen['b'][ix]=b.cpu();frozen['w'][ix]=w.cpu();frozen['done'][ix]=True
        if (j+cfg['specialist_microbatch'])%4096==0 or j+cfg['specialist_microbatch']>=len(needed):
            R.atomic_npz(mean_path,**frozen);meter.save();print('INSERT MEAN',int(frozen['done'].sum()),'/',len(needed),'CU',meter.record,flush=True)
    logM=np.zeros(nt+nv,np.float64)
    for j in range(0,len(needed),256):
        ids=needed[j:j+256];w=torch.tensor(frozen['w'][j:j+256],device='cuda');b=torch.tensor(frozen['b'][j:j+256],device='cuda')
        logM[ids]=(b+torch.logsumexp(h[fit]@w.T,dim=0)).cpu().numpy()
    def forward(ids,training=False,background=None,totals=None):
        z=embedding(ids,training,background)
        w=head.u+z@head.W.T;scale=head.log_temperature.clamp(np.log(.5),np.log(4.)).exp()
        w=torch.cat([w[:,:27]*scale,w[:,27:]],1)
        b=torch.tensor((logM if totals is None else totals)[ids],device='cuda',dtype=torch.float32)-torch.logsumexp(h[fit]@w.T,dim=0)
        return b,w
    def coeff(ids,background=None,totals=None):
        bs=[];ws=[]
        with torch.no_grad():
            for j in range(0,len(ids),cfg['specialist_microbatch']):
                b,w=forward(ids[j:j+cfg['specialist_microbatch']],background=background,totals=totals);bs.append(b.cpu().numpy());ws.append(w.cpu().numpy())
        return np.concatenate(bs),np.concatenate(ws)
    def objective(ids):
        sums=np.zeros(4);n=0
        with torch.no_grad():
            for j in range(0,len(ids),cfg['specialist_microbatch']):
                ix=ids[j:j+cfg['specialist_microbatch']];b,w=forward(ix);y=torch.tensor(yf[:,ix].toarray(),device='cuda',dtype=torch.float32)
                loss,parts=specialist_loss(h[fit]@w.T,y,groups,halves,exposure,cfg['residual_correlation_weight'],cfg['residual_amplitude_weight'])
                sums+=len(ix)*np.array([float(loss),parts['profile'],parts['correlation'],parts['amplitude']]);n+=len(ix)
        return dict(zip(('total','profile','correlation','amplitude'),(sums/n).tolist()))
    oraclepath=out/'training_oracle.npz'
    if not oraclepath.exists():
        ww=[];bb=[]
        for j in range(0,len(audit),cfg['oracle_batch']):
            ids=audit[j:j+cfg['oracle_batch']];y=torch.tensor(yf[:,ids].toarray(),device='cuda',dtype=torch.float32)
            w,b,_=fit_oracle(h[fit],y,cfg['oracle_steps'],cfg['oracle_learning_rate'],cfg['oracle_l2']);ww.append(w.cpu().numpy());bb.append(b.cpu().numpy())
        R.atomic_npz(oraclepath,w=np.concatenate(ww),b=np.concatenate(bb),columns=audit)
    oracle=np.load(oraclepath);np.testing.assert_array_equal(oracle['columns'],audit);center=oracle['w'].mean(0)
    def training_readout():
        _,w=coeff(audit);return selectivity(w,oracle['w'],center,a['reliability'][audit])
    part=np.load(source.parent/'corrective_bc75368a00b2/partition.npz');monitor=part['monitor'];confirmation=part['confirmation']
    bench=dict(np.load(benchmark/'benchmark.npz'));bm=json.loads((benchmark/'benchmark.json').read_text());cellids=d['cells'].index.get_indexer(bench['cell_ids']);nf=int(bench['nfit'])
    assert set(cellids[:nf])==set(fit) and set(cellids[nf:])==set(val)
    def development(epoch):
        file=out/f'epoch_{epoch}_development.npz'
        if file.exists():v=np.load(file);b,w=v['b'],v['w']
        else:b,w=coeff(nt+np.arange(nv));R.atomic_npz(file,b=b,w=w,columns=np.arange(nv))
        if epoch==0:
            ix=np.searchsorted(needed,nt+np.arange(nv))
            np.testing.assert_allclose(w,frozen['w'][ix],atol=2e-6,rtol=2e-5)
            np.testing.assert_allclose(b,frozen['b'][ix],atol=2e-5,rtol=2e-5)
        mu=np.exp(np.clip(d['h'][val]@w[monitor].T+b[monitor],-18,12));blocks=np.unique(d['m']['validation'].iloc[monitor].window_id,return_inverse=True)[1]
        score,boot=C.metric(d['y']['validation'][val][:,monitor],mu,blocks,200,cfg['seed'])
        counts={};reports=[]
        for split,ids,depth,group in [('fit',cellids[:nf],bench['fit_depth'],bench['groups'][:nf]),('validation',cellids[nf:],bench['val_depth'],bench['groups'][nf:])]:
            G=np.eye(len(bench['names']))[group].T;cd=bench['cell_depth'][:nf] if split=='fit' else bench['cell_depth'][nf:]
            counts[split]=S.benchmark_counts(b,w,d['h'][ids],cd,G,bench['columns'])
            if split=='fit':reports=S.recovery(counts[split],depth,bench['names'],bench['powered'],bench['winners'],bench['selection_winners'],bm['definitions'],bm['parameters']['top'])
        R.atomic_npz(out/f'epoch_{epoch}_benchmark.npz',fit=counts['fit'],validation=counts['validation'],columns=bench['columns'])
        table=pd.DataFrame(reports);table.to_csv(out/f'epoch_{epoch}_top20.csv',index=False)
        summary=table.groupby(['kind','metric'])[['hits','winners']].sum().reset_index().to_dict('records')
        return dict(monitor=score,top20=summary)
    def state():return dict(adapters={k:v.detach().cpu().clone() for k,v in model.state_dict().items() if k.endswith(('.A','.B'))},head={k:v.detach().cpu().clone() for k,v in head.state_dict().items()})
    def restore(s):model.load_state_dict(s['adapters'],strict=False);head.load_state_dict(s['head']);model.eval()
    opt=torch.optim.Adam([dict(params=adapters,lr=cfg['specialist_adapter_lr']),dict(params=[head.W,head.u],lr=cfg['specialist_head_lr']),dict(params=[head.log_temperature],lr=cfg['temperature_learning_rate'])])
    history=[];best_state=state();best=float('inf');best_epoch=0;ep0=offset=updates=0;reason=None;checkpoint=out/'state.pt'
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False);assert saved['identity']==identity
        restore(saved['state']);opt.load_state_dict(saved['optimizer'])
        history,best_state,best,best_epoch,ep0,offset,updates,reason=[saved[k] for k in ('history','best_state','best','best_epoch','epoch','offset','updates','reason')]
        torch.set_rng_state(saved['rng']);torch.cuda.set_rng_state_all(saved['cuda_rng'])
    def save(ep,off):
        meter.save();R.atomic_torch(dict(identity=identity,state=state(),optimizer=opt.state_dict(),history=history,best_state=best_state,best=best,best_epoch=best_epoch,epoch=ep,offset=off,updates=updates,reason=reason,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),checkpoint)
        A.save_json(history,out/'learning_curve.json');A.save_json(meter.record,out/'compute_ledger.json')
    if not history:
        times=[];eval_times=[];ids=train[:cfg['specialist_microbatch']];y=torch.tensor(yf[:,ids].toarray(),device='cuda',dtype=torch.float32)
        torch.cuda.reset_peak_memory_stats()
        for repeat in range(4):
            opt.zero_grad(set_to_none=True);torch.cuda.synchronize();t=time.monotonic();b,w=forward(ids,True)
            loss,_=specialist_loss(h[fit]@w.T,y,groups,halves,exposure,cfg['residual_correlation_weight'],cfg['residual_amplitude_weight']);loss.backward();torch.cuda.synchronize()
            if repeat:times.append(time.monotonic()-t)
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                torch.cuda.synchronize();t=time.monotonic();forward(ids);torch.cuda.synchronize()
                if repeat:eval_times.append(time.monotonic()-t)
        train_rate=len(ids)/float(np.median(times));eval_rate=len(ids)/float(np.median(eval_times))
        projected=insert['epochs']*len(train)/train_rate+((insert['epochs']+1)*(len(inner)+len(audit)+nv)+2*len(insert['sensitivity_seeds'])*nv)/eval_rate+600
        transfer=dict(training_peaks_per_second=train_rate,evaluation_peaks_per_second=eval_rate,projected_remaining_cu=projected*rate/3600,max_allocated_gb=torch.cuda.max_memory_allocated()/1e9,input_scope='centered 501 bp only')
        A.save_json(transfer,out/'transfer.json');print('INSERT BENCHMARK',json.dumps(transfer),flush=True)
        if not meter.can_step(projected):meter.save();return
        ids=nt+monitor[:16];b,w=coeff(ids);ix=np.searchsorted(needed,ids)
        err=float(np.max(abs(d['h'][val[:32]]@w.T+b-(d['h'][val[:32]]@frozen['w'][ix].T+frozen['b'][ix]))));assert err<2e-5,err
        row=dict(epoch=0,updates=0,inner=objective(inner),training=training_readout(),temperature=1.,**development(0))
        history.append(row);best=row['inner']['total'];save(0,0);print('INSERT ZERO',json.dumps(row),flush=True)
    for ep in range(ep0,insert['epochs']):
        if reason is not None:break
        order=np.random.default_rng(cfg['seed']+ep).permutation(train);started=time.monotonic()
        for j in range(offset if ep==ep0 else 0,len(order),cfg['specialist_batch']):
            if not meter.can_step(600):save(ep,j);return
            ids=order[j:j+cfg['specialist_batch']];opt.zero_grad(set_to_none=True)
            for k in range(0,len(ids),cfg['specialist_microbatch']):
                ix=ids[k:k+cfg['specialist_microbatch']];b,w=forward(ix,True);y=torch.tensor(yf[:,ix].toarray(),device='cuda',dtype=torch.float32)
                loss,_=specialist_loss(h[fit]@w.T,y,groups,halves,exposure,cfg['residual_correlation_weight'],cfg['residual_amplitude_weight'])
                assert torch.isfinite(loss);(loss*len(ix)/len(ids)).backward()
            torch.nn.utils.clip_grad_norm_(adapters+list(head.parameters()),1.);opt.step();updates+=1
            if updates%cfg['checkpoint_updates']==0:
                save(ep,j+len(ids));print('INSERT PROGRESS',ep+1,j+len(ids),'/',len(train),'updates',updates,'CU',meter.record,flush=True)
        row=dict(epoch=ep+1,updates=updates,inner=objective(inner),training=training_readout(),temperature=float(head.log_temperature.clamp(np.log(.5),np.log(4.)).exp().detach()),seconds=time.monotonic()-started,**development(ep+1))
        history.append(row)
        if row['inner']['total']<best-1e-5:best=row['inner']['total'];best_state=state();best_epoch=ep+1
        if ep==0 and row['training']['mean_factor_r']<history[0]['training']['mean_factor_r']-1e-6:reason='epoch1_training_coefficient_correlation_decreased'
        if ep+1==insert['epochs']:reason='epoch_cap'
        R.atomic_torch(dict(state=state(),epoch=ep+1),out/f'epoch_{ep+1}.pt');offset=0;save(ep+1,0)
        print('INSERT EPOCH',json.dumps(row),'reason',reason,flush=True)
    restore(best_state);R.atomic_torch(dict(state=best_state,epoch=best_epoch),out/'best.pt')
    if not meter.can_step(300):save(len(history)-1,0);return
    v=np.load(out/f'epoch_{best_epoch}_development.npz');ix=cache_index(nt+confirmation);b,w=v['b'][confirmation],v['w'][confirmation]
    blocks=np.unique(d['m']['validation'].iloc[confirmation].window_id,return_inverse=True)[1];y=d['y']['validation'][val][:,confirmation]
    mu=np.exp(np.clip(d['h'][val]@w.T+b,-18,12));refmu=np.exp(np.clip(d['h'][val]@q['w'][ix].T+q['b'][ix],-18,12))
    score,boot=C.metric(y,mu,blocks,cfg['bootstrap_draws'],cfg['seed']);ref,rb=C.metric(y,refmu,blocks,cfg['bootstrap_draws'],cfg['seed'])
    assert abs(ref['pooled_r_fraction']-.14745851261897344)<2e-6
    R.atomic_npz(out/'confirmation.npz',columns=confirmation,predictions=mu.astype(np.float32),b=b,w=w,bootstrap=boot,reference_bootstrap=rb)
    # Backgrounds are fixed independently of every peak, target and genomic coordinate.
    sensitivity=[]
    for seed in insert['sensitivity_seeds']:
        destination=out/f'background_{seed}.npz';report_path=out/f'background_{seed}.json'
        if destination.exists() and report_path.exists():sensitivity.append(json.loads(report_path.read_text()));continue
        if not meter.can_step(600):save(len(history)-1,0);return
        bg=torch.tensor(np.random.default_rng(seed).integers(0,4,insert['context']),device='cuda')
        model.load_state_dict(ck['best_state']['adapters'],strict=False);totals=np.zeros(nt+nv,np.float64)
        with torch.no_grad():
            for j in range(0,nv,cfg['specialist_microbatch']):
                ids=nt+np.arange(j,min(j+cfg['specialist_microbatch'],nv));b0,w0=S.coefficients(reference_head,embedding(ids,background=bg))
                totals[ids]=(b0+torch.logsumexp(h[fit]@w0.T,dim=0)).cpu().numpy()
        restore(best_state);b,w=coeff(nt+np.arange(nv),background=bg,totals=totals)
        R.atomic_npz(destination,b=b,w=w,columns=np.arange(nv),background=bg.cpu().numpy(),epoch=np.array(best_epoch))
        mu=np.exp(np.clip(d['h'][val]@w[confirmation].T+b[confirmation],-18,12));sc,_=C.metric(y,mu,blocks,cfg['bootstrap_draws'],cfg['seed'])
        G=np.eye(len(bench['names']))[bench['groups'][:nf]].T
        counts=S.benchmark_counts(b,w,d['h'][cellids[:nf]],bench['cell_depth'][:nf],G,bench['columns'])
        rows=S.recovery(counts,bench['fit_depth'],bench['names'],bench['powered'],bench['winners'],bench['selection_winners'],bm['definitions'],bm['parameters']['top'])
        entry=dict(seed=seed,epoch=best_epoch,metrics=sc,top20=pd.DataFrame(rows).groupby(['kind','metric'])[['hits','winners']].sum().reset_index().to_dict('records'),scope='Independent uniform background sensitivity, not neutral-flank validation')
        A.save_json(entry,report_path);sensitivity.append(entry);meter.save();print('INSERT BACKGROUND',json.dumps(entry),flush=True)
    meter.save();result=dict(status='complete',stage=4,best_epoch=best_epoch,epochs=history[-1]['epoch'],reason=reason,metrics=score,v21=ref,delta=score['pooled_r_fraction']-ref['pooled_r_fraction'],paired_ci=np.quantile(boot-rb,[.025,.975]).tolist(),compute_ledger=meter.record,fold3_used=False,generator_qualified=False,input_scope='centered 501 bp with unknown flanks, frozen mean uses the same input',background_sensitivity=sensitivity,biological_readouts='pending CPU resolution/minimax comparison from saved development coefficients')
    A.save_json(result,out/'complete.json');print('INSERT COMPLETE',json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('config','prepared','features','source','benchmark','out'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--rate',type=float,required=True);a=p.parse_args();run(json.loads(a.config.read_text()),a.prepared,a.features,a.source,a.benchmark,a.out,a.rate)

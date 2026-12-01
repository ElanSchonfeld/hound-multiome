"""Reference-weight transfer and full-epoch LoRA training of shortened Borzoi."""
from pathlib import Path
import argparse
import importlib.util
import json
import sys
import time
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('priority2',ROOT/'scripts/390_hound_priority2.py')
P=importlib.util.module_from_spec(spec);spec.loader.exec_module(P)
R,A,C=P.R,P.A,P.C
from hound import Bilinear
from hound_local import epoch_gate
from hound_shortened import window_origins,set_context,pool_targets,coefficients,recovery,benchmark_counts


def run(cfg,basecfg,source,benchmark,out,rate):
    assert torch.cuda.is_available(),'No accessible CUDA; no run occurred'
    assert cfg['sealed_fold']==3 and cfg['objective']=='full_poisson_plus_gated_microstate'
    torch.set_num_threads(2);torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    out.mkdir(parents=True,exist_ok=True)
    manifest=dict(config=cfg,base_config=basecfg,source={f:A.sha(source/f) for f in
        ('manifest.json','partition.npz','train_oracle.npz','validation_oracle.npz')},
        benchmark={f:A.sha(benchmark/f) for f in ('benchmark.npz','benchmark.json')},
        pretrained_sha=A.sha(C.BORZOI/'checkpoint/model.safetensors'),whitening_sha=A.sha(C.V2/'head_inputs/head_inputs.npz'),
        code={f:A.sha(ROOT/f) for f in ('scripts/396_hound_shortened.py','scripts/390_hound_priority2.py',
            'scripts/324_v2_trunk_probe.py','src/hound_shortened.py','src/hound_corrective.py','src/hound.py')})
    if (out/'manifest.json').exists():assert json.loads((out/'manifest.json').read_text())==manifest
    else:A.save_json(manifest,out/'manifest.json')
    identity=A.sha(out/'manifest.json');ledger=out.parent/'compute_ledger.json';budget=out/'budget_start.json'
    if not budget.exists():A.save_json(dict(stage_used=json.loads(ledger.read_text())['stages'].get('priority2',0.)),budget)
    cap=min(cfg['stage_cap_cu'],json.loads(budget.read_text())['stage_used']+cfg['run_cap_cu'])
    meter=A.Meter(ledger,rate,'priority2',cap)
    d=C.load(basecfg);assert A.sha(d['reference']/'state.pt')==basecfg['corrective']['reference_checkpoint_sha']
    part,oracle,gate=P.prepare(d,cfg,source,out);nt=len(part['train']);fit,val=d['fit'],d['val']
    panel=pd.concat([d['m']['train'],d['m']['validation']],ignore_index=True)
    assert (panel.end-panel.start).eq(501).all()
    origins4096=window_origins(panel,4096)
    np.testing.assert_array_equal(window_origins(panel,2048),origins4096+1024)
    fasta=C.module('324_v2_trunk_probe.py').probe['pysam'].FastaFile(str(ROOT/'cache/genome/genome.bgzf.fa.gz'))
    # Sequence bytes are immutable; no learned features are reused across weights.
    tokenpath=out/'tokens4096.npy';progress=out/'tokens_progress.json';pending=out/'tokens4096.pending.npy'
    if not tokenpath.exists():
        start=json.loads(progress.read_text())['position'] if progress.exists() else 0
        arr=np.lib.format.open_memmap(pending,mode='r+' if start else 'w+',dtype=np.uint8,shape=(len(panel),4096))
        for i in range(start,len(panel)):
            row=panel.iloc[i]
            size=fasta.get_reference_length(row.chrom);left=int(origins4096[i]);right=left+4096
            text='N'*max(0,-left)+fasta.fetch(row.chrom,max(0,left),min(size,right)).upper()+'N'*max(0,right-size)
            chars=np.frombuffer(text.encode(),dtype=np.uint8);assert len(chars)==4096
            arr[i]=np.select([chars==ord(b) for b in 'ACGT'],[0,1,2,3],default=4)
            if (i+1)%8192==0 or i+1==len(panel):
                arr.flush();A.save_json(dict(position=i+1),progress);meter.save()
                print('SHORT TOKENS',i+1,'/',len(panel),flush=True)
                if not meter.can_step(120):return
        del arr;pending.replace(tokenpath)
    sequence=np.load(tokenpath,mmap_mode='r')
    model,T=A.initialize(basecfg,'cuda');original_crop=model.crop
    model.requires_grad_(False)
    for name,p in model.named_parameters():p.requires_grad_(name.endswith(('.A','.B')))
    adapters=[p for p in model.parameters() if p.requires_grad]
    head=Bilinear(d['theta'],28,256).cuda().eval()
    whiten=np.load(C.V2/'head_inputs/head_inputs.npz')
    mean,std,projection=[torch.tensor(whiten[k],dtype=torch.float32,device='cuda') for k in ('whiten_mean','whiten_std','whiten_P')]
    h=torch.tensor(d['h'],dtype=torch.float32,device='cuda');yfit=d['y']['train'][fit].tocsc()
    groups=torch.tensor(part['groups'],device='cuda');gates=torch.tensor(gate,device='cuda')
    starts=torch.tensor(panel.start.to_numpy(),device='cuda');ends=torch.tensor(panel.end.to_numpy(),device='cuda')
    va=dict(np.load(source/'validation_oracle.npz'));length=2048
    amp=cfg['train_bf16'] and torch.cuda.is_bf16_supported()
    def context(value):
        nonlocal length
        length=value;set_context(model,value,original_crop);model.eval();head.eval()
    def state():return dict(adapters={k:v.detach().cpu().clone() for k,v in model.state_dict().items() if k.endswith(('.A','.B'))},
                            head={k:v.detach().cpu().clone() for k,v in head.state_dict().items()})
    def restore(s):
        result=model.load_state_dict(s['adapters'],strict=False);assert not result.unexpected_keys
        head.load_state_dict(s['head']);model.eval();head.eval()
    initial=state()
    def forward(ids,training=False):
        x=torch.tensor(np.asarray(sequence[ids]),device='cuda')
        if length==2048:x=x[:,1024:3072]
        x=torch.nn.functional.one_hot(x.long(),5)[...,:4].permute(0,2,1).float()
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp and training):
            emb=T.features_tower(model,x,checkpoint=training and cfg['activation_checkpointing'])
        assert emb.shape==(len(ids),1536,length//32)
        origins=torch.tensor(origins4096[ids]+(4096-length)//2,device='cuda')
        raw=pool_targets(emb,starts[ids],ends[ids],origins)
        return coefficients(head,(raw-mean)/std@projection)
    def coeff(ids):
        bs=[];ws=[]
        with torch.no_grad():
            for i in range(0,len(ids),cfg['microbatch']):
                b,w=forward(ids[i:i+cfg['microbatch']]);bs.append(b.cpu().numpy());ws.append(w.cpu().numpy())
        return np.concatenate(bs),np.concatenate(ws)
    def evaluate(cols,draws):
        b,w=coeff(nt+cols);mu=np.exp(np.clip(d['h'][val]@w.T+b,-18,12))
        _,blocks=np.unique(d['m']['validation'].iloc[cols].window_id,return_inverse=True)
        score,boot=C.metric(d['y']['validation'][val][:,cols],mu,blocks,draws,cfg['seed'])
        score['selectivity']=R.selectivity(w,va['w'][cols],oracle['center'],va['gate'][cols])
        return score,mu,w,boot
    def train_selectivity():
        _,w=coeff(oracle['columns']);return R.selectivity(w,oracle['w'],oracle['center'],oracle['gate'])
    bench=dict(np.load(benchmark/'benchmark.npz'));bm=json.loads((benchmark/'benchmark.json').read_text())
    bc=bench['columns'];np.testing.assert_array_equal(d['m']['validation'].peak.iloc[bc].to_numpy(str),bench['peaks'])
    cellids=d['cells'].index.get_indexer(bench['cell_ids']);assert (cellids>=0).all()
    nf=int(bench['nfit']);assert set(cellids[:nf])==set(fit) and set(cellids[nf:])==set(val)
    G=np.eye(len(bench['names']))[bench['groups'][:nf]].T
    np.testing.assert_array_equal(np.asarray(d['y']['validation'][cellids].sum(1)).ravel(),bench['cell_depth'])
    def benchmark_recovery(tag):
        b,w=coeff(nt+np.arange(len(d['m']['validation'])))
        counts=benchmark_counts(b,w,d['h'][cellids[:nf]],bench['cell_depth'][:nf],G,bc)
        rows=recovery(counts,bench['fit_depth'],bench['names'],bench['powered'],bench['winners'],bench['selection_winners'],bm['definitions'],bm['parameters']['top'])
        pd.DataFrame(rows).to_csv(out/(tag+'_top20.csv'),index=False)
        R.atomic_npz(out/(tag+'_benchmark_predictions.npz'),counts=counts,columns=bc)
        # Totals are associations, with A and C kept separate because their endpoints overlap.
        return {metric:dict(hits=sum(r['hits'] for r in rows if r['metric']==metric),
            winners=sum(r['winners'] for r in rows if r['metric']==metric)) for metric in ('A','B2','B3','C','max')}
    refrows=recovery(bench['reference_counts'],bench['fit_depth'],bench['names'],bench['powered'],bench['winners'],bench['selection_winners'],bm['definitions'],bm['parameters']['top'])
    np.testing.assert_array_equal([r['hits'] for r in refrows],bench['reference_hits'])
    pd.DataFrame(refrows).to_csv(out/'reference_top20.csv',index=False)
    # Check that the frozen benchmark predictions correspond to this exact reference head/cell order.
    theta=d['theta'];z=d['zval']
    rb=theta[0]+z@theta[29:285];rw=theta[1:29]+z@theta[285:].reshape(28,256).T/np.sqrt(28)
    expected=benchmark_counts(rb,rw,d['h'][cellids[:nf]],bench['cell_depth'][:nf],G,bc)
    np.testing.assert_allclose(expected,bench['reference_counts'],atol=1e-5,rtol=1e-5)
    def full_forward(rows,training=False):
        row=rows.iloc[0];x,_=T.probe['encoded'](fasta,row.chrom,int(row.input_start),int(row.input_end))
        x=torch.tensor(x[None],device='cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp and training):
            emb=T.features_tower(model,x,checkpoint=training)
        raw=torch.stack([T.probe['pool_interval'](emb[0].float(),int(r.start),int(r.end),int(r.output_start)) for r in rows.itertuples()])
        return coefficients(head,(raw-mean)/std@projection)
    auditpath=out/'transfer.json'
    if not auditpath.exists():
        if not meter.can_step(900):meter.save();return
        context(524288);cols=np.flatnonzero(d['m']['validation'].window_id.eq(d['m']['validation'].window_id.iloc[part['monitor'][0]]))
        with torch.no_grad():
            b,w=full_forward(d['m']['validation'].iloc[cols]);fresh=(h[val[:32]]@w.T+b).cpu().numpy()
        expected=np.log(C.predict_panel(d,val[:32],cols));error=float(np.max(abs(fresh-expected)))
        assert error<cfg['reference_lograte_tolerance'],('Reference transfer mismatch',error)
        refmonitor,_=C.metric(d['y']['validation'][val][:,part['monitor']],C.predict_panel(d,val,part['monitor']),
            np.unique(d['m']['validation'].iloc[part['monitor']].window_id,return_inverse=True)[1],200,cfg['seed'])
        assert abs(refmonitor['pooled_r_fraction']-.1747764782308425)<1e-7
        report=dict(full_reference_monitor=refmonitor,full_reference_lograte_error=error,local={})
        # Same loss/cells, with full context amortized across every eligible training peak in one window.
        fullids=np.flatnonzero(d['m']['train'].window_id.eq(d['m']['train'].window_id.iloc[0]));fulltimes=[]
        try:
            for repeat in range(cfg['full_benchmark_repeats']):
                model.zero_grad(set_to_none=True);head.zero_grad(set_to_none=True);torch.cuda.synchronize();t=time.monotonic()
                b,w=full_forward(d['m']['train'].iloc[fullids],True)
                y=torch.tensor(yfit[:,fullids].toarray(),device='cuda',dtype=torch.float32)
                loss=R.microstate_loss(h[fit]@w.T+b,y,groups,gates[fullids],cfg['profile_weight']);loss.backward();torch.cuda.synchronize()
                fulltimes.append(time.monotonic()-t);meter.save()
            report['full_throughput']=dict(peaks_per_second=len(fullids)/np.median(fulltimes),peaks_per_window=len(fullids),seconds=fulltimes)
        except torch.cuda.OutOfMemoryError:
            report['full_throughput']=dict(status='CUDA out of memory at full-context backward; no throughput claimed')
        model.zero_grad(set_to_none=True);head.zero_grad(set_to_none=True);torch.cuda.empty_cache()
        partial=out/'transfer_progress.json'
        if partial.exists():report['local']=json.loads(partial.read_text())['local']
        for size in cfg['lengths']:
            if str(size) in report['local']:continue
            if not meter.can_step(900):A.save_json(report,partial);meter.save();return
            context(size);restore(initial);ids=np.arange(cfg['microbatch']);times=[]
            for repeat in range(cfg['local_benchmark_repeats']+1):
                model.zero_grad(set_to_none=True);head.zero_grad(set_to_none=True);torch.cuda.synchronize();t=time.monotonic()
                b,w=forward(ids,True);y=torch.tensor(yfit[:,ids].toarray(),device='cuda',dtype=torch.float32)
                loss=R.microstate_loss(h[fit]@w.T+b,y,groups,gates[ids],cfg['profile_weight']);loss.backward();torch.cuda.synchronize()
                if repeat:times.append(time.monotonic()-t)
            assert any(p.grad is not None and p.grad.abs().sum()>0 for n,p in model.named_parameters() if n.startswith('transformer') and n.endswith(('.A','.B')))
            assert any(p.grad is not None and p.grad.abs().sum()>0 for n,p in model.named_parameters() if not n.startswith('transformer') and n.endswith(('.A','.B')))
            assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
            model.zero_grad(set_to_none=True);head.zero_grad(set_to_none=True)
            score,mu,w,boot=evaluate(part['monitor'],200);tr=train_selectivity();top=benchmark_recovery('zero_'+str(size))
            report['local'][str(size)]=dict(monitor=score,training=tr,top20=top,peaks_per_second=len(ids)/np.median(times),
                seconds=times,tokens=size//128,output_bins=size//32,output_channels=1536,zero_optimizer_updates=True)
            R.atomic_npz(out/('zero_'+str(size)+'_monitor.npz'),predictions=mu,coefficients=w,bootstrap=boot,columns=part['monitor'])
            A.save_json(report,partial)
            print('SHORT ZERO',size,'monitor',score['pooled_r_fraction'],'reliable_train_r',tr['reliable']['mean_factor_r'],
                  'peaks_per_second',report['local'][str(size)]['peaks_per_second'],'top20',json.dumps(top),flush=True);meter.save()
        bestscore=max(r['monitor']['pooled_r_fraction'] for r in report['local'].values())
        candidates=[int(k) for k,v in report['local'].items() if v['monitor']['pooled_r_fraction']>=bestscore-cfg['selection_score_tolerance']]
        report['selected_length']=max(candidates,key=lambda k:report['local'][str(k)]['peaks_per_second'])
        A.save_json(report,auditpath);print('SHORT TRANSFER',json.dumps(report),flush=True)
    report=json.loads(auditpath.read_text());context(report['selected_length']);restore(initial)
    selected=report['local'][str(length)];opt=torch.optim.Adam([dict(params=adapters,lr=cfg['adapter_lr']),dict(params=head.parameters(),lr=cfg['head_lr'])])
    history=[dict(epoch=0,updates=0,monitor=selected['monitor'],training=selected['training'],top20=selected['top20'])]
    best=selected['monitor']['pooled_r_fraction'];best_state=initial;best_epoch=bad=ep0=offset=updates=0;reason=None
    checkpoint=out/'state.pt'
    if checkpoint.exists():
        ck=torch.load(checkpoint,map_location='cpu',weights_only=False);assert ck['identity']==identity
        restore(ck['state']);opt.load_state_dict(ck['optimizer'])
        history,best,best_state,best_epoch,bad,ep0,offset,updates,reason=[ck[k] for k in
            ('history','best','best_state','best_epoch','bad','epoch','offset','updates','reason')]
        torch.set_rng_state(ck['rng']);torch.cuda.set_rng_state_all(ck['cuda_rng'])
    def save(ep,off):
        R.atomic_torch(dict(identity=identity,state=state(),optimizer=opt.state_dict(),history=history,best=best,
            best_state=best_state,best_epoch=best_epoch,bad=bad,epoch=ep,offset=off,updates=updates,reason=reason,
            rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),checkpoint)
        A.save_json(history,out/'learning_curve.json');meter.save()
    if ep0==0 and updates==0:
        score,_,_,_=evaluate(part['monitor'],200)
        assert abs(score['pooled_r_fraction']-best)<1e-8,'Optimizer creation changed epoch-zero predictions'
        R.atomic_torch(dict(state=initial,length=length,epoch=0),out/'epoch0.pt');save(0,0)
    for ep in range(ep0,cfg['epochs']):
        if reason is not None:break
        order=np.random.default_rng(cfg['seed']+ep).permutation(nt);started=time.monotonic()
        for begin in range(offset if ep==ep0 else 0,nt,cfg['batch']):
            if not meter.can_step(cfg['save_margin_seconds']):save(ep,begin);return
            ids=order[begin:begin+cfg['batch']];opt.zero_grad(set_to_none=True)
            for j in range(0,len(ids),cfg['microbatch']):
                sub=ids[j:j+cfg['microbatch']];b,w=forward(sub,True)
                y=torch.tensor(yfit[:,sub].toarray(),device='cuda',dtype=torch.float32)
                loss=R.microstate_loss(h[fit]@w.T+b,y,groups,gates[sub],cfg['profile_weight'])
                assert torch.isfinite(loss);(loss*len(sub)/len(ids)).backward()
            torch.nn.utils.clip_grad_norm_(adapters+list(head.parameters()),1.);opt.step();updates+=1
            if updates%cfg['checkpoint_updates']==0:
                save(ep,begin+len(ids));print('SHORT PROGRESS',ep+1,begin+len(ids),'/',nt,'updates',updates,flush=True)
        score,_,_,_=evaluate(part['monitor'],200);tr=train_selectivity();top=benchmark_recovery('epoch_'+str(ep+1))
        passed=epoch_gate(history[0]['training'],tr,cfg['epoch1_correlation_tolerance'])
        row=dict(epoch=ep+1,updates=updates,examples_seen=(ep+1)*nt,monitor=score,training=tr,top20=top,
                 training_above_initial=passed,seconds=time.monotonic()-started)
        history.append(row)
        if score['pooled_r_fraction']>best+cfg['minimum_monitor_improvement']:
            best=score['pooled_r_fraction'];best_state=state();best_epoch=ep+1;bad=0
        else:bad+=1
        if ep==0:
            R.atomic_torch(dict(state=state(),length=length,epoch=1),out/'epoch1.pt')
            if not passed:reason='epoch1_training_correlation_gate_failed'
        if reason is None and ep+1>=cfg['minimum_epochs'] and bad>=cfg['patience']:reason='development_early_stop'
        if reason is None and ep+1==cfg['epochs']:reason='epoch_cap'
        save(ep+1,0);offset=0
        print('SHORT EPOCH',ep+1,'monitor',score['pooled_r_fraction'],'train_r',tr['mean_factor_r'],
              'reliable_train_r',tr['reliable']['mean_factor_r'],'top20',json.dumps(top),'gate',passed,flush=True)
    restore(best_state);R.atomic_torch(dict(state=best_state,length=length,epoch=best_epoch),out/'best.pt')
    if not meter.can_step(600):save(len(history)-1,0);return
    cols=part['confirmation'];score,mu,w,boot=evaluate(cols,basecfg['bootstrap_draws'])
    _,block=np.unique(d['m']['validation'].iloc[cols].window_id,return_inverse=True)
    ref,rb=C.metric(d['y']['validation'][val][:,cols],C.predict_panel(d,val,cols),block,basecfg['bootstrap_draws'],cfg['seed'])
    R.atomic_npz(out/'confirmation.npz',columns=cols,predictions=mu.astype(np.float32),coefficients=w,bootstrap=boot)
    result=dict(status='complete',length=length,best_epoch=best_epoch,epochs=history[-1]['epoch'],updates=updates,
        metrics=score,reference=ref,delta=score['pooled_r_fraction']-ref['pooled_r_fraction'],paired_ci=np.quantile(boot-rb,[.025,.975]).tolist(),
        reason=reason,fold3_used=False,generator_qualified=False)
    A.save_json(result,out/'complete.json');meter.save();print('SHORT COMPLETE',json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('config','base-config','source','benchmark','out'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--rate',type=float,required=True);a=p.parse_args()
    run(json.loads(a.config.read_text()),json.loads(a.base_config.read_text()),a.source,a.benchmark,a.out,a.rate)

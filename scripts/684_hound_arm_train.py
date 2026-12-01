"""Hound arm train."""
from pathlib import Path
import argparse,contextlib,copy,hashlib,importlib.util,json,time
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from scipy.special import logsumexp
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('v2',ROOT/'scripts/429_hound_v2_train.py')
V=importlib.util.module_from_spec(spec);spec.loader.exec_module(V)
C,A,R,S=V.C,V.A,V.R,V.S
from hound_motif import MotifCorrection
from hound_specialist import Specialist
from hound_v2 import padded_insert,enable_adapter_dropout
from hound_rank import expand_attention,trainable_parameters
from hound_cross_species import profile_loss,consistency_loss,contrastive_consistency_loss,epoch_order
from hound_tpu import backend,cpu_tree,stable_norms
from hound_additive import schedule,add_auxiliary,merge_auxiliary,norm as gradient_norm


class Meter(A.Meter):
    def remaining(self):
        return self.cap-self.base['total']-(time.monotonic()-self.start)*self.rate/3600


def run(cfg,prepared,primate,source,parent,out,rate,arm,preflight_only=False,initial=None,count_cache=None,stage_a=None,rehearsal=False,stop_after_epoch=None,deadline=None):
    change=cfg.get('arm_change');assert change in (None,'N1','N3','N4')
    assert cfg['device'] in ('cuda','tpu') and cfg['sealed_fold']==3
    if rehearsal:
        # rehearsal: the production code path end to end on CPU with every loop shrunk (one update per epoch,
        # small evaluation and export slices), run on the cluster before any GPU job is queued
        assert not preflight_only
        cfg=dict(cfg,batch=4,microbatch=4,inference_microbatch=4,initial_parity_peaks=8,additive=dict(cfg['additive'],primate_batch=4))   # batch == microbatch, as in production
    small=preflight_only or rehearsal
    device=torch.device('cpu' if small else cfg['device'])
    if small:
        class CPU:
            is_available=staticmethod(lambda:True)
            manual_seed_all=staticmethod(lambda seed:None)
            synchronize=staticmethod(lambda:None)
            get_rng_state_all=staticmethod(lambda:[])
            set_rng_state_all=staticmethod(lambda states:None)
        accelerator=CPU()
    else:accelerator=backend() if device.type=='tpu' else torch.cuda
    assert accelerator.is_available()
    assert arm in ('joint','mouse_control') and not cfg['include_screen_candidates']
    continuation=cfg.get('continuation_run')
    initial_source=(initial or parent.parent/continuation) if continuation else None
    frozen_count=count_cache or (initial_source.parent/'Mouse_count_baseline.npz' if continuation else None)
    if continuation:
        assert cfg['cohort']=='new_qc' and cfg['mouse_peaks_per_joint_epoch']==49518
    assert cfg['epochs_joint']==5 and cfg['epochs_polish']==2 and cfg['polish_trainable']=='head_only'
    assert cfg['head_weight_decay']==0 and cfg['batch']%2==0
    contrastive=cfg.get('consistency_objective','positive_cosine')=='symmetric_infonce'
    assert cfg.get('consistency_objective','positive_cosine') in ('positive_cosine','symmetric_infonce')
    def ortholog_loss(x,z,reliability):
        return contrastive_consistency_loss(x,z,reliability,cfg['consistency_temperature']) if contrastive else consistency_loss(x,z,reliability)
    seed=cfg['seed'];torch.set_num_threads(2);torch.manual_seed(seed);accelerator.manual_seed_all(seed)
    if device.type=='cuda':
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    out.mkdir(parents=True,exist_ok=True)
    profile=parent/f"profile_{cfg['source_member']}";count=parent/'count_42'
    for path in (profile,count):
        done=json.loads((path/'complete.json').read_text());assert done['status']=='complete'
        assert A.sha(path/'best.pt')==done['checkpoint_sha'] and A.sha(path/'development.npz')==done['predictions_sha']
    reports={sp:json.loads((primate/sp/'complete.json').read_text()) for sp in cfg['source_species']}
    for sp,q in reports.items():
        assert q['cells']==cfg['expected_cells'][sp] and q['guard']['heldout_ortholog_overlaps']==0
        assert not q['guard']['fold3_outcomes_used'] and q['train_peaks']>0
        assert A.sha(primate/sp/'prepared.npz')==q['prepared_sha'] and A.sha(primate/sp/'counts.npz')==q['counts_sha']
        if continuation:
            q['current_qc_ortholog_sha']=A.sha(primate/sp/'current_qc_orthologs.npz')
    assert sum(q['ortholog_pairs'] for q in reports.values())>0,'No supported ortholog consistency pairs'
    identity=dict(stage_a=(A.sha(stage_a/'selected.pt'),A.sha(stage_a/'development.npz')) if stage_a else None,config=cfg,arm=arm,preflight_only=preflight_only,rehearsal=rehearsal,motif_features=cfg['motif']['feature_report_sha'],continuation=A.sha(initial_source/'best.pt') if continuation else None,prepared=A.sha(prepared),primate=reports,profile=A.sha(profile/'best.pt'),
        count=A.sha(count/'best.pt'),source=A.sha(ROOT/'configs/hound_v1.json') if continuation else A.sha(source/'state.pt'),code={n:A.sha(ROOT/n) for n in
        ['scripts/684_hound_arm_train.py','src/hound_motif.py','src/hound_additive.py','src/hound_cross_species.py','src/hound_rank.py','src/hound_specialist.py','src/hound_v2.py','src/hound_shortened.py','src/hound_tpu.py','src/hound_pair_data.py']})
    if change=='N3':identity['graded']=A.sha(Path(cfg['graded'])/'targets.npz')
    identity=json.loads(json.dumps(identity))   # as stored: tuples become lists, so a resumed run compares equal
    if (out/'manifest.json').exists():assert json.loads((out/'manifest.json').read_text())==identity
    else:A.save_json(identity,out/'manifest.json')
    A.save_json(cfg,out/'config.json')
    if (out/'complete.json').exists():print('STAGE2_ALREADY_COMPLETE',arm,flush=True);return
    meter=None if preflight_only else Meter(out.parent/'compute_ledger.json',rate,'stage2',cfg['phase_cu_cap'])
    base=json.loads((ROOT/'configs/hound_v1.json').read_text()) if continuation else json.loads((source/'manifest.json').read_text())['base_config'];a=np.load(prepared)
    if continuation:
        from hound_pair_data import load_frozen
        d=load_frozen(C,prepared)
    else:d=C.load(base)
    np.testing.assert_array_equal(d['cells'].index.to_numpy(str),a['cell_ids'])
    np.testing.assert_allclose(d['h'],a['h'],atol=2e-12,rtol=0)
    train,inner,audit,sentinel=[a[k] for k in ['train','inner','audit','sentinel']]
    if rehearsal:inner,audit,sentinel=inner[:4],audit[:4],sentinel[:4]
    fit=d['fit'];nt=len(d['m']['train']);nv=len(d['m']['validation']);columns=a['columns']
    assert len(train)*2==cfg['mouse_peaks_per_joint_epoch']
    lookup=np.full(nt,-1,int);lookup[columns]=np.arange(len(columns))
    panel=pd.concat([d['m']['train'],d['m']['validation']],ignore_index=True)
    cores=np.empty((nt+nv,501),np.uint8)
    if preflight_only:
        import pysam
        fasta=pysam.FastaFile(str(ROOT/'cache/genome/genome.bgzf.fa.gz'))
        code=np.full(256,255,np.uint8);code[np.frombuffer(b'ACGT',np.uint8)]=np.arange(4)
        for j,r in enumerate(panel.itertuples()):cores[j]=code[np.frombuffer(fasta.fetch(r.chrom,int(r.start),int(r.end)).upper().encode(),np.uint8)]
        fasta.close()
    else:
        origins=S.window_origins(panel,cfg['context']);tokens=np.load(source/'tokens4096.npy',mmap_mode='r')
        offset=panel.start.to_numpy()-origins+1024
        for j in range(0,len(cores),4096):
            ix=np.arange(j,min(j+4096,len(cores)));cores[ix]=tokens[ix[:,None],offset[ix,None]+np.arange(501)[None]]
    assert np.all(cores<4)
    data={'Mouse':dict(cores=cores,columns=columns,lookup=lookup,train=train,inner=inner,
        h=d['h'][fit],mask=np.ones(28),weights=np.ones(len(fit)),groups=a['groups'],group_exposure=a['group_exposure'],
        reliability=a['reliability'],normalization=float(a['counts'][:,lookup[train]].sum(0).mean()) if continuation else float(a['counts'][:,lookup[a['normalization_train']]].sum(0).mean()),y=d['y']['train'][fit][:,columns].tocsc())}
    for sp in cfg['source_species']:
        q=np.load(primate/sp/'prepared.npz');item={k:q[k] for k in q.files}
        if continuation:
            refreshed=np.load(primate/sp/'current_qc_orthologs.npz')
            assert str(refreshed['mouse_prepared_sha'])==A.sha(prepared)
            assert str(refreshed['native_prepared_sha'])==reports[sp]['prepared_sha']
            item['ortholog_pairs']=refreshed['pairs']
            assert np.isin(item['ortholog_pairs'][:,0],train).all()
        item.update(y=sparse.load_npz(primate/sp/'counts.npz').tocsc(),columns=np.arange(len(q['cores'])),lookup=np.arange(len(q['cores'])))
        if contrastive and len(item['ortholog_pairs']):
            pairs=item['ortholog_pairs']
            assert len(np.unique(pairs[:,0]))==len(pairs)==len(np.unique(pairs[:,1])),'Contrastive negatives require distinct one-to-one pairs'
            assert len(pairs)>=cfg['consistency_pairs_per_update']>=2
        item['train']=item['train'][item['reliability'][item['train']]>cfg['additive']['minimum_reliability']]
        assert len(item['train'])>0
        assert np.isin(item['ortholog_pairs'][:,1].astype(int),item['train']).all()
        data[sp]=item
    for item in data.values():
        for key in ['h','mask','weights','group_exposure','reliability']:
            item[key]=torch.tensor(item[key],device=device,dtype=torch.float32)
        item['groups']=torch.tensor(item['groups'],device=device,dtype=torch.long)
        if 'aux_groups' in item:item['aux_groups']=torch.tensor(np.flatnonzero(item['aux_groups']),device=device,dtype=torch.long)
    graded=None
    if change=='N3':
        t=np.load(Path(cfg['graded'])/'targets.npz')
        np.testing.assert_array_equal(d['fit'],a['fit']);assert t['anchors'].max()<len(fit)
        gcol=np.full(nt,-1,int);gcol[t['peak_sources']]=np.arange(len(t['peak_sources']))
        # the targets' neighbourhood totals must equal this run's own counts (same nuclei, same peaks)
        check=np.random.default_rng(0).choice(len(t['peak_sources']),64,False);ym=data['Mouse']['y'][:,lookup[t['peak_sources'][check]]].toarray()
        np.testing.assert_array_equal(ym[t['members']].sum(1),t['Y'][:,check])
        graded=dict(gcol=gcol,anchors=torch.tensor(t['anchors'],device=device),u=torch.tensor(t['u'],device=device,dtype=torch.float32),
            U=torch.tensor(t['U'],device=device),I=torch.tensor(t['Y'],device=device)*torch.tensor(t['v'],device=device,dtype=torch.float32)[:,None],
            size=t['members'].shape[1],weight=float(cfg['graded_weight']))
    def epoch_schedule(epoch,polish=False):
        if arm=='joint':return schedule(train,{sp:data[sp]['train'] for sp in cfg['source_species']},epoch,seed,cfg['batch'],cfg['additive']['primate_batch'],polish)
        rng=np.random.default_rng(seed+epoch)
        return np.concatenate([rng.permutation(train) for _ in range(1 if polish else 2)]),{}
    model,T=A.initialize(base,device);S.set_context(model,cfg['context'],model.crop);model.eval()
    if device.type=='tpu':stable_norms(model)
    whit=np.load(C.V2/'head_inputs/head_inputs.npz')
    mean,std,P=[torch.tensor(whit[k],device=device,dtype=torch.float32) for k in ('whiten_mean','whiten_std','whiten_P')]
    views=[(rc,shift,bg) for bg in cfg['tta_background_seeds'] for rc in cfg['tta_rc'] for shift in cfg['tta_shifts']]
    backgrounds={s:torch.tensor(np.random.default_rng(s).integers(0,4,cfg['context']),device=device) for s in cfg['tta_background_seeds']}
    modules=[];micro=2 if preflight_only else cfg['microbatch'];infer=2 if preflight_only else cfg['inference_microbatch']
    def embedding_cores(cores,training=False,view=None,width=None):
        for module in modules:module.adapter_training=training
        n=len(cores)
        # The frozen batch norms make padded examples independent of real rows.
        width=(micro if training else infer) if width is None else width
        assert n<=width
        if n<width:cores=np.concatenate([cores,np.repeat(cores[:1],width-n,axis=0)])
        core=torch.tensor(cores,device=device);padded=len(core)
        if training:
            shifts=torch.randint(-cfg['shift_max'],cfg['shift_max']+1,(padded,),device=device)
            rc=torch.rand(padded,device=device)<cfg['training_rc_probability'];bg=torch.randint(4,(padded,cfg['context']),device=device)
        else:
            r,s,b=views[0] if view is None else view
            shifts=torch.full((padded,),s,device=device);rc=torch.full((padded,),r,device=device,dtype=torch.bool);bg=backgrounds[b][None].expand(padded,-1)
        x,starts=padded_insert(core,shifts,rc,bg)
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=training and (rehearsal or (device.type!='cpu' and (device.type=='tpu' or torch.cuda.is_bf16_supported())))):
            emb=T.features_tower(model,x,False)
        raw=S.pool_targets(emb,starts,starts+501,torch.zeros_like(starts))
        return ((raw.float()-mean)/std@P)[:n]
    def embedding(sp,ids,training=False,view=None):
        return embedding_cores(data[sp]['cores'][ids],training,view)
    count_ck=torch.load(count/'best.pt',map_location='cpu',weights_only=False)['state']
    model.load_state_dict(count_ck['adapters'],strict=False)
    count_head=torch.nn.Linear(256,1).to(device);count_head.load_state_dict(count_ck['head']);count_head.requires_grad_(False)
    if continuation:
        assert A.sha(frozen_count)==cfg['continuation_count_sha']
        assert A.sha(initial_source/'best.pt')==cfg['continuation_checkpoint_sha']
        assert A.sha(initial_source/'epoch_7_development.npz')==cfg['continuation_predictions_sha']
    # Each species count cache is immutable, shared across arms, and resumable.
    for sp,item in data.items():
        if preflight_only:
            # This term has no trainable parameters; synthetic fixed totals avoid
            # a full CPU count-model export in the numerical one-batch control.
            item['logM']=torch.tensor(np.log(np.maximum(np.asarray(item['y'].sum(0)).ravel(),1)),device=device,dtype=torch.float32)
            continue
        cache=out.parent/f'{sp}_count_baseline.npz';cols=item['columns'];shape=(len(views),len(cols))
        key=dict(count=identity['count'],cores=A.sha(prepared) if sp=='Mouse' else reports[sp]['prepared_sha'],views=views,
            context=cfg['context'],length=cfg['length'],preprocessing={n:identity['code'][n] for n in ['src/hound_v2.py','src/hound_shortened.py']})
        if continuation and sp=='Mouse' and not cache.exists():
            import shutil
            shutil.copyfile(frozen_count,cache)
        if cache.exists():
            c=np.load(cache);np.testing.assert_array_equal(c['columns'],cols)
            assert (continuation and sp=='Mouse') or json.loads(str(c['identity']))==json.loads(json.dumps(key));baseline=c['values'].copy();done=c['done'].copy()
        else:baseline=np.zeros(shape,np.float32);done=np.zeros(shape,bool)
        def save_count():R.atomic_npz(cache,columns=cols,values=baseline,done=done,identity=np.asarray(json.dumps(key)))
        for iv,view in enumerate(views):
            for j in range(0,len(cols),infer):
                ix=np.arange(j,min(j+infer,len(cols)));ix=ix[~done[iv,ix]]
                if not len(ix):continue
                if not meter.can_step(300):save_count();meter.save();raise RuntimeError('Budget stop during resumable count cache')
                with torch.no_grad():baseline[iv,ix]=count_head(embedding(sp,cols[ix],view=view)).squeeze(1).cpu()
                done[iv,ix]=True
                if j%4096==0:save_count();meter.save();print('STAGE2_COUNT',sp,int(done.sum()),done.size,flush=True)
        save_count();logM=logsumexp(baseline,0)-np.log(len(views));alpha=0.
        if sp!='Mouse':
            ix=item['train'];totals=np.asarray(item['y'][:,ix].T@item['weights'].cpu().numpy()).ravel()
            alpha=float(np.log(totals.sum())-logsumexp(logM[ix]));logM+=alpha
        item['logM']=torch.tensor(logM,device=device);item['count_values']=baseline
        A.save_json(dict(species=sp,training_fitted_log_exposure=alpha,profile_effect=0),out/f'{sp}_exposure.json')
    del count_head,count_ck
    init=torch.load(profile/'best.pt',map_location='cpu',weights_only=False)['state'];model.load_state_dict(init['adapters'],strict=False)
    ref=init['head'] if continuation else torch.load(source/'state.pt',map_location='cpu',weights_only=False)['best_state']['head']
    head=Specialist(ref,28).to(device);head.load_state_dict(init['head']);head.log_temperature.requires_grad_(False)
    with torch.no_grad():before=embedding('Mouse',train[:micro]).clone()
    changed=expand_attention(model,cfg['attention_rank'])
    with torch.no_grad():after=embedding('Mouse',train[:micro])
    torch.testing.assert_close(before,after,atol=2e-5,rtol=2e-5)
    if continuation:
        initial=torch.load(initial_source/'best.pt',map_location='cpu',weights_only=False)['state']
        loaded=model.load_state_dict(initial['model'],strict=False);assert not loaded.unexpected_keys
        head.load_state_dict(initial['head'])
    rotation=None
    if change=='N1':
        rotation=torch.nn.Linear(27,27,bias=False).to(device)
        with torch.no_grad():rotation.weight.copy_(torch.eye(27,device=device))
        rotation=torch.nn.utils.parametrizations.orthogonal(rotation)
    hyper=None
    if change=='N4':
        assert stage_a is not None and not cfg['motif']['enabled']
        spec681=importlib.util.spec_from_file_location('arms681',ROOT/'scripts/681_hound_readout_arms.py')
        arms681=importlib.util.module_from_spec(spec681);spec681.loader.exec_module(arms681)
        sa=torch.load(stage_a/'selected.pt',map_location='cpu',weights_only=True)
        hyper=arms681.Hyperbolic(sa['cells'],sa['depth'],int(cfg['hyperbolic_dim']),0)
        hyper.load_state_dict(sa);hyper=hyper.to(device)
        torch.testing.assert_close(hyper.depth.float(),data['Mouse']['h'][:,27],atol=1e-6,rtol=0)
    if stage_a is not None and change!='N4':
        sa=torch.load(stage_a/'selected.pt',map_location='cpu',weights_only=True)
        prefix_a='readout.' if change=='N1' else ''
        with torch.no_grad():
            torch.testing.assert_close(sa[prefix_a+'scale'],head.log_temperature.cpu().clamp(np.log(.5),np.log(4.)).exp(),atol=0,rtol=1e-6)   # exp rounds differently by device (1 ulp on H100)
            head.W.copy_(sa[prefix_a+'W']);head.u.copy_(sa[prefix_a+'u'])
        if change=='N1':rotation.load_state_dict({k[4:]:v for k,v in sa.items() if k.startswith('rot.')})
    adapters,stem,prefix=trainable_parameters(model);base_adapters=list(adapters);enable_adapter_dropout(model,cfg['adapter_dropout'])
    modules=[m for m in model.modules() if hasattr(m,'adapter_training')]
    A.save_json(dict(attention=changed,parity=float((before-after).abs().max()),stem=prefix),out/'transfer.json')
    primate_heads={sp:copy.deepcopy(head) for sp in cfg['source_species']}
    assert continuation and 'primate_head' in initial
    for sp,h in primate_heads.items():
        h.load_state_dict({k:initial['primate_head'][sp+'.'+k] for k in h.state_dict()})
        for k,v in h.state_dict().items():torch.testing.assert_close(v.cpu(),initial['primate_head'][sp+'.'+k],atol=0,rtol=0)
    motif=None
    if cfg['motif']['enabled']:
        folder=prepared.parent/'motif_features'
        feature_report=json.loads((folder/'complete.json').read_text())
        assert feature_report['status']=='complete' and not feature_report['fold3_used']
        assert A.sha(folder/'complete.json')==cfg['motif']['feature_report_sha']
        for sp,item in data.items():
            path=folder/f'{sp}.npy';ids_path=folder/f'{sp}_ids.npy'
            assert A.sha(path)==feature_report['species'][sp]['features_sha']
            assert A.sha(ids_path)==feature_report['species'][sp]['ids_sha']
            ids=np.load(ids_path);item['motif_features']=np.load(path,mmap_mode='r')
            sequence_digest=hashlib.sha256();alphabet=np.frombuffer(b'ACGT',np.uint8)
            for j in range(0,len(ids),4096):sequence_digest.update(alphabet[item['cores'][ids[j:j+4096]]].tobytes())
            assert sequence_digest.hexdigest()==feature_report['species'][sp]['sequence_sha'],'Motif and Borzoi inserts differ'
            item['motif_lookup']=np.full(len(item['cores']),-1,int);item['motif_lookup'][ids]=np.arange(len(ids))
            assert np.all(item['motif_lookup'][item['columns']]>=0)
        # Creating the new branch must not shift the control's augmentation RNG.
        rng=torch.get_rng_state();acc=accelerator.get_rng_state_all()
        torch.manual_seed(seed+31337)
        motif=MotifCorrection(feature_report['families'],cfg['motif']['bins'],cfg['motif']['width']).to(device)
        torch.set_rng_state(rng);accelerator.set_rng_state_all(acc)
        adapters=adapters+list(motif.encoder.parameters())
    def motif_delta(sp,ids):
        q=data[sp];indices=q['motif_lookup'][ids];assert np.all(indices>=0)
        x=torch.tensor(np.asarray(q['motif_features'][indices]),device=device,dtype=torch.float32)
        return motif(x,sp)
    def readout(z,sp='Mouse',keep=None):
        if hyper is not None and sp=='Mouse':return hyper.params(z)
        selected=head if sp=='Mouse' else primate_heads[sp]
        w=selected.u+z@selected.W.T
        scale=selected.log_temperature.clamp(np.log(.5),np.log(4.)).exp()
        if rotation is not None and sp=='Mouse':
            wf=w[:,:27]*scale if keep is None else w[:,:27]*scale*keep
            return torch.cat([wf@rotation.weight,w[:,27:]],-1)
        return torch.cat([w[:,:27]*scale,w[:,27:]],-1)
    def coefficients(sp,ids,training=False,view=None):
        return readout(embedding(sp,ids,training,view),sp)+(motif_delta(sp,ids) if motif is not None else 0.)
    nested_p=None
    if change=='N1':
        rho=cfg['nested_rho'];nested_p=[rho**(b-1)*(1-rho) for b in range(1,27)]+[rho**26];assert abs(sum(nested_p)-1)<1e-12
    def nested_terms(z,H,q,idx,y):
        total=0.;profile=0.
        for b,pb in enumerate(nested_p,start=1):
            keep=(torch.arange(27,device=device)<b).float()[None]
            loss,parts=profile_loss(H@readout(z,'Mouse',keep).T,q['logM'][idx],y,q['groups'],q['group_exposure'],q['weights'],q['reliability'][idx],float(q['normalization']),cfg['profile_auxiliary_weight'],q.get('aux_groups'))
            total=total+pb*loss;profile=profile+pb*parts['profile']
        return total,profile
    def eta_of(H,coef,sp):
        # N4: float64 gyroplane MLR on the fixed Poincare cells (exactly script 681's eta), outside autocast
        if hyper is not None and sp=='Mouse':
            with torch.autocast(device.type,enabled=False):return hyper.eta_from(coef,hyper.cells,hyper.depth).float()
        return H@coef.T
    def graded_term(W,lp,ids):
        cols=graded['gcol'][ids]
        if (cols<0).any():return None
        G=graded;cols=torch.tensor(cols,device=device)
        if lp is None:pred=G['u']@W[0][:,:27].float().T
        else:
            s=torch.softmax(torch.stack([l[G['anchors']].float() for l in lp]),0)
            pred=(s*torch.stack([G['u']@w[:,:27].float().T for w in W])).sum(0)
        term=0.5*G['I'][:,cols]*pred**2-G['U'][:,cols]*pred
        return term.sum(0).mean()/(G['size']*float(data['Mouse']['normalization']))
    def loss_for(sp,ids,training=False,predicted=None):
        q=data[sp];idx=q['lookup'][ids];assert np.all(idx>=0)
        H=q['h']*q['mask'];gw=glp=None
        if predicted is not None:eta=eta_of(H,predicted,sp)
        elif training:
            if change=='N1' and sp=='Mouse':
                nested_z=embedding(sp,ids,True);eta=H@(readout(nested_z,sp)+(motif_delta(sp,ids) if motif is not None else 0.)).T
            elif change=='N3' and sp=='Mouse':gw=[coefficients(sp,ids,True)];eta=H@gw[0].T
            else:eta=eta_of(H,coefficients(sp,ids,True),sp)
        else:
            logw=q['weights'][:,None].log()
            if change=='N3' and sp=='Mouse':
                gw=[coefficients(sp,ids,view=v) for v in views];glp=lp=[torch.log_softmax(H@w.T+logw,0) for w in gw]
            else:lp=[torch.log_softmax(eta_of(H,coefficients(sp,ids,view=v),sp)+logw,0) for v in views]
            eta=torch.logsumexp(torch.stack(lp),0)-np.log(len(views))-logw
            if change=='N1' and sp=='Mouse':nested_z=embedding(sp,ids,view=views[1])
        y=torch.tensor(q['y'][:,idx].toarray(),device=device,dtype=torch.float32)
        if change=='N1' and sp=='Mouse' and predicted is None:
            z=nested_z
            loss,parts=profile_loss(eta,q['logM'][idx],y,q['groups'],q['group_exposure'],q['weights'],q['reliability'][idx],float(q['normalization']),cfg['profile_auxiliary_weight'],q.get('aux_groups'))
            nested,nested_profile=nested_terms(z,H,q,idx,y)
            parts=dict(parts,nested_profile=nested_profile.detach())
            return loss+nested,parts
        if change=='N3' and sp=='Mouse' and predicted is None:
            loss,parts=profile_loss(eta,q['logM'][idx],y,q['groups'],q['group_exposure'],q['weights'],q['reliability'][idx],float(q['normalization']),cfg['profile_auxiliary_weight'],q.get('aux_groups'))
            g=graded_term(gw,glp,ids)
            if g is None:return loss,parts
            return loss+graded['weight']*g,dict(parts,graded=g.detach())
        return profile_loss(eta,q['logM'][idx],y,q['groups'],q['group_exposure'],q['weights'],q['reliability'][idx],float(q['normalization']),cfg['profile_auxiliary_weight'],q.get('aux_groups'))
    def auxiliary_objective(ids,names,pair_spec=None):
        # All populations use one shared DNA forward; labels never enter the trunk.
        cores_batch=np.stack([data[name]['cores'][i] for name,i in zip(names,ids)])
        width=max(2 if small else cfg['additive']['primate_batch'],len(ids))
        if pair_spec is not None:
            sp,pairs=pair_spec
            cores_batch=np.concatenate([cores_batch,data['Mouse']['cores'][pairs[:,0].astype(int)],data[sp]['cores'][pairs[:,1].astype(int)]])
            width+=2*cfg['consistency_pairs_per_update']
        z=embedding_cores(cores_batch,True,width=width);combined=0.
        for name in np.unique(names):
            take=np.flatnonzero(names==name);indices=torch.tensor(take,device=device)
            loss,_=loss_for(name,ids[take],predicted=readout(z.index_select(0,indices),name)+(motif_delta(name,ids[take]) if motif is not None else 0.))
            combined=combined+loss*len(take)/len(ids)
        if pair_spec is not None:
            n=len(pairs);penalty=ortholog_loss(z[len(ids):len(ids)+n],z[len(ids)+n:len(ids)+2*n],torch.tensor(pairs[:,2],device=device,dtype=torch.float32))
            combined=combined+cfg['consistency_weight']*penalty
        return combined
    def objective(sp,ids):
        result={}
        with torch.no_grad():
            for j in range(0,len(ids),infer):
                ix=ids[j:j+infer];loss,parts=loss_for(sp,ix)
                for key,value in dict(total=loss,**parts).items():result[key]=result.get(key,0)+float(value)*len(ix)/len(ids)
        return result
    def ortholog_diagnostic():
        result={}
        with torch.no_grad():
            for sp in cfg['source_species']:
                pairs=data[sp]['ortholog_pairs'];n=min(32,len(pairs))
                if n<2:result[sp]=dict(pairs=n);continue
                ix=np.random.default_rng(seed).choice(len(pairs),n,False);pairs=pairs[ix]
                x=torch.cat([embedding('Mouse',pairs[j:j+infer,0].astype(int)) for j in range(0,n,infer)])
                z=torch.cat([embedding(sp,pairs[j:j+infer,1].astype(int)) for j in range(0,n,infer)])
                correct=torch.nn.functional.cosine_similarity(x,z).mean()
                shuffled=torch.nn.functional.cosine_similarity(x,z.roll(1,0)).mean()
                result[sp]=dict(pairs=n,matched_cosine=float(correct),shuffled_cosine=float(shuffled),
                    matched_minus_shuffled=float(correct-shuffled),mouse_embedding_variance=float(x.var(0).mean()),primate_embedding_variance=float(z.var(0).mean()))
        return result
    def motif_diagnostic():
        if motif is None:return None
        with torch.no_grad():
            delta=motif_delta('Mouse',audit[:256])
            assert torch.isfinite(delta).all() and torch.count_nonzero(delta[:,-1])==0
            return dict(training_peaks=len(delta),biological_delta_rms=float(delta[:,:27].square().mean().sqrt()),
                biological_delta_max=float(delta[:,:27].abs().max()),
                output_weight_norms={sp:float(layer.weight.norm()) for sp,layer in motif.outputs.items()})
    def state():
        result=dict(model={k:v.detach().cpu().clone() for k,v in model.state_dict().items() if k.endswith(('.A','.B')) or k.startswith(prefix)},head={k:v.detach().cpu().clone() for k,v in head.state_dict().items()},primate_head={sp+'.'+k:v.detach().cpu().clone() for sp,h in primate_heads.items() for k,v in h.state_dict().items()})
        if motif is not None:result['motif']={k:v.detach().cpu().clone() for k,v in motif.state_dict().items()}
        if rotation is not None:result['rotation']={k:v.detach().cpu().clone() for k,v in rotation.state_dict().items()}
        if hyper is not None:result['hyperbolic']={k:v.detach().cpu().clone() for k,v in hyper.state_dict().items()}
        return result
    def restore(s):
        if motif is not None:motif.load_state_dict(s['motif'])
        if rotation is not None:rotation.load_state_dict(s['rotation'])
        if hyper is not None:hyper.load_state_dict(s['hyperbolic'])
        model.load_state_dict(s['model'],strict=False);head.load_state_dict(s['head']);model.eval()
        for sp,h in primate_heads.items():h.load_state_dict({k:s['primate_head'][sp+'.'+k] for k in h.state_dict()})
    head_params=[p for p in head.parameters() if p.requires_grad and hyper is None]+(list(rotation.parameters()) if rotation is not None else [])+(list(hyper.parameters()) if hyper is not None else []);base_head_params=list(head_params)
    if motif is not None:head_params+=list(motif.outputs['Mouse'].parameters())
    primary_params=adapters+stem+head_params
    auxiliary_params=[p for h in primate_heads.values() for p in h.parameters() if p.requires_grad];base_auxiliary_params=list(auxiliary_params)
    if motif is not None:auxiliary_params+=[p for sp in cfg['source_species'] for p in motif.outputs[sp].parameters()]
    allparams=primary_params+auxiliary_params
    assert not set(map(id,head_params))&set(map(id,auxiliary_params))
    separate_motif_lr=motif is not None and 'encoder_lr' in cfg['motif']
    groups=[dict(params=base_adapters if separate_motif_lr else adapters,lr=0.),dict(params=stem,lr=0.),
        dict(params=base_head_params if separate_motif_lr else head_params,lr=cfg['head_lr'],weight_decay=0.),
        dict(params=base_auxiliary_params if separate_motif_lr else auxiliary_params,lr=cfg['head_lr'],weight_decay=0.)]
    if separate_motif_lr:
        groups.extend([dict(params=list(motif.encoder.parameters()),lr=0.),
            dict(params=list(motif.outputs['Mouse'].parameters()),lr=0.,weight_decay=0.),
            dict(params=[p for sp in cfg['source_species'] for p in motif.outputs[sp].parameters()],lr=0.,weight_decay=0.)])
    grouped=[id(p) for g in groups for p in g['params']]
    assert len(grouped)==len(set(grouped)) and set(grouped)==set(map(id,allparams))
    opt=torch.optim.AdamW(groups,weight_decay=cfg['weight_decay'],foreach=False)
    def learning_rates(polish=False,ramp=1.):
        rates=[0.,0.,cfg['head_lr']*cfg['polish_lr_multiplier'],0.] if polish else [cfg['adapter_lr']*ramp,cfg['stem_lr']*ramp,cfg['head_lr'],cfg['head_lr']]
        if separate_motif_lr:
            rates+=([0.,cfg['motif']['output_lr']*cfg['polish_lr_multiplier'],0.] if polish else
                [cfg['motif']['encoder_lr']*ramp,cfg['motif']['output_lr']*ramp,cfg['motif']['output_lr']*ramp])
        assert len(rates)==len(opt.param_groups)
        return rates
    A.save_json(dict(separate_new_module_learning_rates=separate_motif_lr,joint=learning_rates(),polish=learning_rates(True),
        parameter_counts=[sum(p.numel() for p in g['params']) for g in opt.param_groups],every_parameter_present_exactly_once=True),out/'optimizer_groups.json')
    primate_train={sp:data[sp]['train'] for sp in cfg['source_species']}
    schedule_audit=[]
    for epoch in range(7):
        mouse_order,extra=epoch_schedule(epoch,epoch>=5)
        expected_rng=np.random.default_rng(seed+epoch)
        expected=np.concatenate([expected_rng.permutation(train) for _ in range(1 if epoch>=5 else 2)])
        np.testing.assert_array_equal(mouse_order,expected)
        counts={}
        for sp,pool in primate_train.items():
            seen=np.concatenate([ids[names==sp] for ids,names in extra.values()]) if extra else np.array([],int)
            np.testing.assert_array_equal(np.sort(seen),np.sort(pool) if epoch<5 and arm=='joint' else np.array([],int));counts[sp]=len(seen)
        schedule_audit.append(dict(epoch=epoch+1,mouse_presentations=len(mouse_order),mouse_order_sha=hashlib.sha256(mouse_order.tobytes()).hexdigest(),primate_presentations=counts,mouse_optimizer_updates=int(np.ceil(len(mouse_order)/cfg['batch']))))
    A.save_json(dict(status='passed',epochs=schedule_audit,human_profile_presentations=0),out/'schedule_gate.json')
    def pair_for(epoch,index):
        sp=cfg['source_species'][index%len(cfg['source_species'])];pairs=data[sp]['ortholog_pairs']
        rng=np.random.default_rng(seed+1000003*epoch+index)
        return sp,pairs[rng.choice(len(pairs),cfg['consistency_pairs_per_update'],False)]
    def backward_step(ids,extra,epoch,index):
        primary,_=loss_for('Mouse',ids,True);primary.backward()
        primary_norm=torch.nn.utils.clip_grad_norm_(primary_params,cfg['gradient_clip'],error_if_nonfinite=True)
        details={}
        if extra is not None:
            # Keep the primary augmentation/dropout RNG stream identical to control.
            cpu=torch.get_rng_state();acc=accelerator.get_rng_state_all()
            try:
                auxiliary_seed=seed+2000003+1000003*epoch+index
                torch.manual_seed(auxiliary_seed);accelerator.manual_seed_all(auxiliary_seed)
                aux_ids,names=extra;loss=auxiliary_objective(aux_ids,names,pair_for(epoch,index))
                details=add_auxiliary(loss,adapters+stem,head_params,auxiliary_params,cfg['additive']['trunk_gradient_ratio'],cfg['gradient_clip'])
            finally:torch.set_rng_state(cpu);accelerator.set_rng_state_all(acc)
        return primary,primary_norm,details
    if preflight_only:
        ids=train[:2];sp=cfg['source_species'][0]
        aux=(data[sp]['train'][:2],np.full(2,sp)) if arm=='joint' else None
        expected=np.load((stage_a/'development.npz') if stage_a is not None else (initial_source/'epoch_7_development.npz'))['values'][0,:2]
        with torch.no_grad():
            observed=coefficients('Mouse',nt+np.arange(2)).cpu().numpy()
        parity=float(np.max(abs(observed-expected)));assert parity<2e-4,parity
        native={}   # the starting checkpoint's primate predictions: the reference for the GPU runs' native gate (cfg['native_reference'])
        with torch.no_grad():
            for nsp in cfg['source_species']:   # own names: ids and sp still feed the step check below
                nids=np.load(prepared.parent/f'{nsp}_initializer_coefficients.npz')['indices'][:32];native[nsp+'_indices']=nids
                native[nsp+'_values']=np.concatenate([coefficients(nsp,nids[j:j+infer],view=(False,0,cfg['tta_background_seeds'][0])).cpu().numpy() for j in range(0,len(nids),infer)])
        np.savez(out/'native_reference.npz',**native)
        before=state();initial_opt=cpu_tree(opt.state_dict());rng=torch.get_rng_state()
        for group,lr in zip(opt.param_groups,learning_rates()):group['lr']=lr
        initial_opt=copy.deepcopy(cpu_tree(opt.state_dict()))
        def check_step():
            opt.zero_grad(set_to_none=True);loss,_,details=backward_step(ids,aux,0,0)
            assert torch.isfinite(loss)
            for params in [adapters,stem,head_params]:assert any(p.grad is not None and float(p.grad.abs().sum())>0 for p in params)
            opt.step();return float(loss),details,state()
        loss,details,after=check_step()
        restore(before);opt.load_state_dict(initial_opt);torch.set_rng_state(rng)
        replay,_,again=check_step()
        error=max(float((after[g][k]-again[g][k]).abs().max()) for g in after for k in after[g])
        assert abs(loss-replay)<1e-5 and error<1e-6,(loss,replay,error)
        report=dict(status='passed',arm=arm,parity=parity,loss=loss,replay_error=error,gradient=details,identity=identity)
        A.save_json(report,out/'preflight.json');print('REOPEN_CPU_PREFLIGHT',json.dumps(report),flush=True);return
    def selection(inner):
        return inner['profile']+inner.get('nested_profile',0.)+(graded['weight']*inner['graded'] if graded is not None else 0.)
    history=[];best=float('inf');best_state=state();best_epoch=0;ep0=offset=updates=0;epoch_norms=[]
    ckpath=out/'state.pt'
    if ckpath.exists():
        ck=torch.load(ckpath,map_location='cpu',weights_only=False);assert ck['identity']==identity
        restore(ck['state']);opt.load_state_dict(ck['optimizer'])
        history,best,best_state,best_epoch,ep0,offset,updates=[ck[k] for k in ('history','best','best_state','best_epoch','epoch','offset','updates')]
        epoch_norms=ck['epoch_norms']
        torch.set_rng_state(ck['rng']);accelerator.set_rng_state_all(ck['device_rng'])
    def save(ep,off):
        meter.save();R.atomic_torch(dict(identity=identity,state=state(),optimizer=cpu_tree(opt.state_dict()),history=history,best=best,best_state=best_state,best_epoch=best_epoch,epoch=ep,offset=off,updates=updates,epoch_norms=epoch_norms,rng=torch.get_rng_state(),device_rng=accelerator.get_rng_state_all()),ckpath)
        A.save_json(history,out/'learning_curve.json');A.save_json(meter.record,out/'compute_ledger.json')
    parent_values=np.load(stage_a/'development.npz') if stage_a is not None else (np.load(initial_source/'epoch_7_development.npz') if continuation else np.load(profile/'development.npz'));parent_count=np.load(count/'development.npz')
    np.testing.assert_array_equal(parent_values['views'],views);np.testing.assert_array_equal(parent_count['views'],views)
    if not (out/'initial_development.npz').exists():
        R.atomic_npz(out/'initial_development.npz',columns=parent_values['columns'],values=parent_values['values'],count_values=parent_count['values'],cell_ids=parent_values['cell_ids'],views=parent_values['views'])
    def export(epoch):
        path=out/f'epoch_{epoch}_development.npz'
        if path.exists():return
        shape=(len(views),nv);values=np.zeros((*shape,28),np.float32) if hyper is None else np.zeros((*shape,2*hyper.d+1),np.float64);done=np.zeros(shape,bool)
        pending=out/f'epoch_{epoch}_export.npz'
        if pending.exists():q=np.load(pending);values=q['values'].copy();done=q['done'].copy()
        if rehearsal:done[:,8:]=True
        for iv,v in enumerate(views):
            for j in range(0,nv,infer):
                ix=np.arange(j,min(j+infer,nv));ix=ix[~done[iv,ix]]
                if not len(ix):continue
                if not meter.can_step(180):R.atomic_npz(pending,values=values,done=done);meter.save();raise RuntimeError('Budget stop during resumable export')
                with torch.no_grad():values[iv,ix]=coefficients('Mouse',nt+ix,view=v).cpu()
                done[iv,ix]=True
                if j%4096==0:R.atomic_npz(pending,values=values,done=done);meter.save()
        assert done.all()
        kind=dict(kind='N4',hyperbolic_dim=hyper.d) if hyper is not None else {}
        R.atomic_npz(path,columns=np.arange(nv),values=values,count_values=parent_count['values'],cell_ids=d['cells'].index.to_numpy(str),views=np.asarray(views,int),**kind)
        pending.unlink(missing_ok=True)
    if not history:
        err=0.;parity_ids=np.random.default_rng(seed).choice(nv,cfg['initial_parity_peaks'],False)
        with torch.no_grad():
            for iv,v in enumerate(views):
                for j in range(0,len(parity_ids),infer):
                    ids=parity_ids[j:j+infer];w=coefficients('Mouse',nt+ids,view=v).cpu().numpy()
                    err=max(err,float(np.max(abs(w-parent_values['values'][iv,ids]))))
        assert err<2e-4,('Initializer prediction jump',err)
        native_parity={}
        # the prepared cache holds the predictions of 563's starting checkpoint; a run continuing from a later
        # checkpoint checks against that checkpoint's own primate predictions (written by its CPU preflight)
        reference=np.load(cfg['native_reference']) if cfg.get('native_reference') else None
        with torch.no_grad():
            for sp in cfg['source_species']:
                if reference is not None:ids,target=reference[sp+'_indices'],reference[sp+'_values']
                else:
                    cached=np.load(prepared.parent/f'{sp}_initializer_coefficients.npz')
                    assert cached['done'].all()
                    ids,target=cached['indices'][:32],cached['values'][:32]
                predicted=np.concatenate([coefficients(sp,ids[j:j+infer],view=(False,0,cfg['tta_background_seeds'][0])).cpu().numpy() for j in range(0,len(ids),infer)])   # in inference-width chunks, as the reference was written
                error=float(np.max(abs(predicted-target)))
                assert error<2e-4,('Native initializer jump',sp,error)
                native_parity[sp]=error
        A.save_json(dict(status='passed',mouse_error=err,native_errors=native_parity,optimizer_updates=0,
                         native_reference=A.sha(cfg['native_reference']) if reference is not None else 'prepared cache'),out/'initializer_gate.json')
        probe_ids=train[:cfg['batch']]
        first_order,first_extra=epoch_schedule(0)
        probe_extra=first_extra.get(0)
        cpu_rng=torch.get_rng_state();device_rng=accelerator.get_rng_state_all();times=[]
        for repeat in range(4):
            opt.zero_grad(set_to_none=True);accelerator.synchronize();start=time.monotonic()
            loss,_,_=backward_step(probe_ids,probe_extra,0,0);accelerator.synchronize()
            assert all(torch.isfinite(p.grad).all() for p in allparams if p.grad is not None)
            for parameters in [adapters,stem,head_params]:
                assert any(p.grad is not None and bool(p.grad.abs().sum()>0) for p in parameters),'Missing gradient in a trainable component'
            if repeat:times.append(time.monotonic()-start)
        opt.zero_grad(set_to_none=True);torch.set_rng_state(cpu_rng);accelerator.set_rng_state_all(device_rng)
        speed=len(probe_ids)/float(np.median(times));epochs=cfg['epochs_joint']+cfg['epochs_polish']
        forward_times=[]
        with torch.no_grad():
            for repeat in range(4):
                accelerator.synchronize();start=time.monotonic();coefficients('Mouse',train[:infer]);accelerator.synchronize()
                if repeat:forward_times.append(time.monotonic()-start)
        forward_speed=infer/float(np.median(forward_times))
        work=cfg['epochs_joint']*cfg['mouse_peaks_per_joint_epoch']+cfg['epochs_polish']*len(train)
        forward_work=(epochs+1)*(len(inner)+len(audit)+len(sentinel))*len(views)+3*nv*len(views)
        projected=work/speed+forward_work/forward_speed+600
        arms_left=1 if cfg.get('reuse_control_run') else sum(not (out.parent/x/'complete.json').exists() for x in ['control','motif'])
        A.save_json(dict(peaks_per_second=speed,inference_peaks_per_second=forward_speed,projected_arm_cu=projected*rate/3600,remaining_arms=arms_left),out/'preflight.json')
        assert meter.can_step(projected*arms_left),'Budget preflight failed; checkpoint and stop without shortening the registered experiment'
        if deadline is not None:   # stop within minutes, not at the time limit, when the run cannot finish inside this job
            left=deadline-time.time();print('STAGE2_WALLTIME projected',round(projected),'left',round(left),flush=True)
            assert rehearsal or projected*1.25<left,('projected run time exceeds the job time limit',projected,left)
        if arm=='joint':
            opt.zero_grad(set_to_none=True)
            check=cfg['additive']['gradient_check_peaks'];assert check==256;check=4 if rehearsal else check
            ids=np.random.default_rng(seed).choice(train,check,False)
            for j in range(0,check,micro):
                loss,_=loss_for('Mouse',ids[j:j+micro],True);(loss*len(ids[j:j+micro])/check).backward()
            torch.nn.utils.clip_grad_norm_(primary_params,cfg['gradient_clip'],error_if_nonfinite=True)
            untouched=[p.grad.clone() for p in head_params]
            original_trunk=[p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in adapters+stem]
            summed=[None]*(len(adapters+stem)+len(head_params)+len(auxiliary_params))
            for sp in cfg['source_species']:
                ids=np.random.default_rng(seed).choice(data[sp]['train'],check,False)
                for j in range(0,check,micro):
                    take=ids[j:j+micro];pairs=(sp,data[sp]['ortholog_pairs'][:cfg['consistency_pairs_per_update']])
                    loss=auxiliary_objective(take,np.full(len(take),sp),pairs)*len(take)/(check*len(cfg['source_species']))
                    grads=torch.autograd.grad(loss,adapters+stem+head_params+auxiliary_params,allow_unused=True)
                    for k,g in enumerate(grads):
                        if g is not None:summed[k]=g.detach().clone() if summed[k] is None else summed[k]+g.detach()
            gate=merge_auxiliary(summed,adapters+stem,head_params,auxiliary_params,cfg['additive']['trunk_gradient_ratio'],cfg['gradient_clip'])
            final_clip=min(1.,cfg['gradient_clip']/(gate['merged_trunk_norm_before_final_clip']+1e-6))
            observed_auxiliary=[p.grad/final_clip-g for p,g in zip(adapters+stem,original_trunk)]
            actual_ratio=float(gradient_norm(observed_auxiliary)/gradient_norm(original_trunk))
            assert abs(actual_ratio-cfg['additive']['trunk_gradient_ratio'])<1e-5
            gate['independently_measured_trunk_ratio']=actual_ratio
            for p,before in zip(head_params,untouched):torch.testing.assert_close(p.grad,before,atol=0,rtol=0)
            gate.update(status='passed',mouse_peaks=check,primate_peaks_per_species=check,mouse_head_auxiliary_gradients='all None',optimizer_steps=0,contrastive_included=True)
            A.save_json(gate,out/'additive_gradient_gate.json');print('ADDITIVE_GRADIENT_GATE',json.dumps(gate),flush=True)
            opt.zero_grad(set_to_none=True);torch.set_rng_state(cpu_rng);accelerator.set_rng_state_all(device_rng)
        initial_state=state();initial_opt=cpu_tree(opt.state_dict())
        for group,lr in zip(opt.param_groups,learning_rates()):group['lr']=lr
        def probe_step():
            opt.zero_grad(set_to_none=True);loss,_,_=backward_step(probe_ids,probe_extra,0,0)
            opt.step();accelerator.synchronize()
            return float(loss.detach().cpu())
        probe_step()
        resume_path=out/'preflight_resume.pt'
        R.atomic_torch(dict(state=state(),optimizer=cpu_tree(opt.state_dict()),rng=torch.get_rng_state(),device_rng=accelerator.get_rng_state_all()),resume_path)
        expected_loss=probe_step();expected_state=state()
        resume=torch.load(resume_path,map_location='cpu',weights_only=False)
        restore(resume['state']);opt.load_state_dict(resume['optimizer']);torch.set_rng_state(resume['rng']);accelerator.set_rng_state_all(resume['device_rng'])
        resumed_loss=probe_step();actual_state=state()
        resume_error=max(float((actual_state[group][key]-value).abs().max()) for group in expected_state for key,value in expected_state[group].items())
        assert abs(expected_loss-resumed_loss)<1e-5 and resume_error<1e-6,(expected_loss,resumed_loss,resume_error)
        restore(initial_state);opt.load_state_dict(initial_opt);opt.zero_grad(set_to_none=True)
        torch.set_rng_state(cpu_rng);accelerator.set_rng_state_all(device_rng)
        A.save_json(dict(status='passed',device=device.type,parameter_error=resume_error,loss_error=abs(expected_loss-resumed_loss),initial_state_restored=True),out/'resume_gate.json')
        print('STAGE2_RESUME_GATE',device.type,resume_error,flush=True)
        row=dict(epoch=0,stage='initialized',inner=objective('Mouse',inner),training=objective('Mouse',audit),sentinel=objective('Mouse',sentinel),prediction_parity=err,ortholog_diagnostic=ortholog_diagnostic())
        row['motif_diagnostic']=motif_diagnostic()
        history.append(row);best=selection(row['inner']);best_state=state();save(0,0)
        print('STAGE2_ZERO',arm,json.dumps(row),flush=True)
    # Epoch-specific permutations and pair RNG make interrupted epochs deterministic.
    for ep in range(ep0,cfg['epochs_joint']+cfg['epochs_polish']):
        polish=ep>=cfg['epochs_joint'];stage='polish' if polish else 'joint'
        for p in adapters+stem:p.requires_grad_(not polish)
        order,extra=epoch_schedule(ep,polish)
        if rehearsal:order=order[:cfg['batch']]
        species=np.full(len(order),'Mouse')
        started=time.monotonic();norms=epoch_norms
        for j in range(offset if ep==ep0 else 0,len(order),cfg['batch']):
            if not meter.can_step(600):save(ep,j);raise RuntimeError('Budget pause; resume state preserved')
            ramp=min(1.,(updates+1)/cfg['lr_ramp_updates'])
            lrs=learning_rates(polish,ramp)
            for group,lr in zip(opt.param_groups,lrs):group['lr']=lr
            ids=order[j:j+cfg['batch']];names=species[j:j+cfg['batch']];opt.zero_grad(set_to_none=True)
            combined,norm,gradient=backward_step(ids,extra.get(j//cfg['batch']),ep,j//cfg['batch']);assert torch.isfinite(combined)
            norms.append(float(norm));opt.step();updates+=1
            if gradient and updates%cfg['checkpoint_updates']==0:print('ADDITIVE_GRADIENT',ep+1,updates,json.dumps(gradient),flush=True)
            if updates%cfg['checkpoint_updates']==0:
                save(ep,j+len(ids));print('STAGE2_PROGRESS',arm,stage,ep+1,j+len(ids),len(order),'CU',meter.record,flush=True)
        row=dict(epoch=ep+1,stage=stage,inner=objective('Mouse',inner),training=objective('Mouse',audit),sentinel=objective('Mouse',sentinel),
            seconds=time.monotonic()-started,gradient_norm_median=float(np.median(norms)) if norms else None,gradient_norm_max=float(np.max(norms)) if norms else None,
            primary_presentations=len(order),species_presentations={'Mouse':len(order),**{sp:len(data[sp]['train']) if not polish and arm=='joint' else 0 for sp in cfg['source_species']}},
            additional_profile_presentations=sum(len(ids) for ids,names in extra.values()),
            additional_paired_presentations=len(extra)*2*cfg['consistency_pairs_per_update'],
            auxiliary_trunk_ratio=cfg['additive']['trunk_gradient_ratio'] if arm=='joint' else 0.,gradient_bound_asserted_every_auxiliary_step=True,updates=updates)
        row['ortholog_diagnostic']=ortholog_diagnostic()
        row['motif_diagnostic']=motif_diagnostic()
        row['sentinel_pass']=row['sentinel']['profile']<=history[0]['sentinel']['profile']*(1+cfg['sentinel_relative_tolerance'])
        if row['sentinel_pass'] and selection(row['inner'])<best-1e-6:best=selection(row['inner']);best_state=state();best_epoch=ep+1
        history.append(row);R.atomic_torch(dict(state=state(),epoch=ep+1),out/f'epoch_{ep+1}.pt');epoch_norms=[];save(ep+1,0);offset=0
        print('STAGE2_EPOCH',arm,json.dumps(row),'CU',meter.record,flush=True)
        if stop_after_epoch is not None and ep+1==stop_after_epoch:print('REHEARSAL_INTERRUPTED',ep+1,flush=True);return
    # Exact phase endpoints are reported even if the training-inner selector prefers epoch zero.
    for epoch in sorted(set([cfg['epochs_joint'],cfg['epochs_joint']+cfg['epochs_polish'],best_epoch])):
        s=best_state if epoch==best_epoch else torch.load(out/f'epoch_{epoch}.pt',map_location='cpu',weights_only=False)['state']
        restore(s);export(epoch)
    R.atomic_torch(dict(state=best_state,epoch=best_epoch),out/'best.pt');meter.save()
    A.save_json(dict(status='complete',arm=arm,epochs=7,best_epoch=best_epoch,phase2A_epoch=5,phase2B_epoch=7,mean_frozen=True,
        fold3_used=False,compute=meter.record,checkpoint_sha=A.sha(out/'best.pt'),predictions_sha=A.sha(out/f'epoch_{best_epoch}_development.npz'),
        phase_prediction_sha={str(e):A.sha(out/f'epoch_{e}_development.npz') for e in [5,7]},readouts='pending CPU evaluation'),out/'complete.json')
    print('STAGE2_COMPLETE',arm,'selected',best_epoch,flush=True)
    if rehearsal:print('REHEARSAL_PASSED',arm,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['config','prepared','primate','source','parent','out']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--rate',type=float,required=True);p.add_argument('--arm',choices=['joint','mouse_control'],required=True)
    p.add_argument('--preflight-only',action='store_true')
    p.add_argument('--rehearsal',action='store_true');p.add_argument('--stop-after-epoch',type=int);p.add_argument('--deadline',type=float)
    p.add_argument('--initial',type=Path)
    p.add_argument('--count-cache',type=Path)
    p.add_argument('--stage-a',type=Path)
    args=p.parse_args();cfg=json.loads(args.config.read_text())
    precision=torch.tpu.precision(torch.tpu.Precision.HIGHEST) if cfg['device']=='tpu' and not args.preflight_only else contextlib.nullcontext()
    with precision:run(cfg,args.prepared,args.primate,args.source,args.parent,args.out,args.rate,args.arm,args.preflight_only,args.initial,args.count_cache,args.stage_a,args.rehearsal,args.stop_after_epoch,args.deadline)

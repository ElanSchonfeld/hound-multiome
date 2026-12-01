"""Measure frozen Borzoi inference and verify a learnable, frozen-RNA readout."""
from pathlib import Path
import argparse,hashlib,importlib.metadata as metadata,json,os,runpy,shutil,sys,threading,time
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'data/processed/baseline_v2';OUT=BASE/'borzoi_v1'
sys.path.insert(0,str(OUT/'python_packages'));sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import numpy as np
import pandas as pd
import psutil,pysam,torch
from scipy import sparse
from safetensors.torch import load_file
from borzoi_pytorch import Borzoi
from borzoi_pytorch.config_borzoi import BorzoiConfig
from borzoi_readout import FrozenRNAReadout,pool_interval

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def save(data,path):
    pending=path.with_suffix('.pending.json');pending.write_text(json.dumps(data,indent=2)+'\n');pending.replace(path)

def encoded(fasta,chrom,start,end):
    size=fasta.get_reference_length(chrom);left=max(0,start);right=min(size,end)
    sequence='N'*max(0,-start)+fasta.fetch(chrom,left,right).upper()+'N'*max(0,end-size)
    assert len(sequence)==end-start
    bases=np.frombuffer(sequence.encode(),dtype=np.uint8)
    return np.stack([bases==ord(c) for c in 'ACGT']).astype(np.float32),float(1-np.isin(bases,list(b'ACGT')).mean())

def gradients(features,peaks,device='cpu'):
    # Real fitting-cell counts and frozen selected RNA checkpoint; no validation/test labels.
    core=runpy.run_path(str(ROOT/'scripts/154_capacity_experiment.py'))
    selected=json.loads((BASE/'capacity_v1/validation_selection.json').read_text());run=BASE/'da2_42';variant=selected['selected_variant']['da2_42']
    checkpoint=BASE/'capacity_v1/da2_42'/variant/'seed42_n100/best.pt'
    assert sha(checkpoint)==selected['checkpoint_sha256'][f'da2_42/{variant}/seed42_n100']
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
    rna=core['Model'](ck['genes'],ck['peaks'],**core['CFG']['variants'][variant]);rna.load_state_dict(ck['state_dict'])
    torch.manual_seed(42);model=FrozenRNAReadout(rna).to(device).train();cells=pd.read_csv(run/'cells.csv',index_col=0)
    ids=np.flatnonzero(cells.split.eq('fit'))[:32];targets=pd.read_csv(run/'targets.csv');cols=targets.peak.tolist()
    ix=np.array([cols.index(p) for p in peaks]);raw=np.load(run/'rna.npy');x=torch.tensor(((raw[ids]-ck['mean'])/ck['std']).astype(np.float32));del raw
    y=torch.tensor(sparse.load_npz(run/'counts.npz').tocsr()[ids][:,ix].toarray(),dtype=torch.float32)
    # Probe-only feature scaling, not a saved production scaler.
    z=torch.tensor(features,dtype=torch.float32);sd=z.std(0,unbiased=False);z=(z-z.mean(0))/sd.clamp_min(1e-6)
    x=x.to(device);y=y.to(device);z=z.to(device)
    initial={k:v.clone() for k,v in rna.state_dict().items()};columns=torch.tensor(ix,device=device)
    with torch.no_grad():base=rna(x,columns);error=float((model(x,z,columns)-base).abs().max())
    assert error==0
    optimizer=torch.optim.SGD([p for p in model.parameters() if p.requires_grad],lr=.01)
    records=[]
    for step in range(3):
        optimizer.zero_grad();eta=model(x,z,columns).clamp(-18,12);loss=(eta.exp()-y*eta).mean();loss.backward()
        norms={name:float(p.grad.norm()) for name,p in model.named_parameters() if p.requires_grad}
        assert all(np.isfinite(v) for v in norms.values())
        if step==0:assert norms['dna_projection.weight']==0 and norms['rna_projection.weight']>0
        else:assert all(v>0 for v in norms.values()),norms
        records.append({'step':step,'loss':float(loss.detach()),'gradient_norms':norms});optimizer.step()
    frozen=all(torch.equal(v,initial[k]) for k,v in rna.state_dict().items())
    assert frozen and all(p.grad is None for p in rna.parameters()) and not rna.training
    return {'device':str(device),'fitting_cells':len(ids),'peaks':len(peaks),'initial_max_log_count_error':error,'rna_parameters_and_buffers_unchanged':frozen,'steps':records,'optimizer':'SGD without weight decay for the gradient diagnostic only; this is not a model training result','feature_scaling':'probe peaks only for the gradient check; production requires all fitting-defined peaks'}

def main(windows,device_name='auto',output_name='probe'):
    assert shutil.disk_usage('/').free>=20e9,'Need 20 GB local free space before inference'
    assert Path('/HOUND_DATA').is_dir()
    torch.set_num_threads(2);torch.manual_seed(42);np.random.seed(42)
    device=torch.device(('mps' if torch.backends.mps.is_available() else 'cpu') if device_name=='auto' else device_name)
    if device.type=='mps':torch.mps.set_per_process_memory_fraction(.7)
    config=json.loads((ROOT/'configs/borzoi_v1.json').read_text());folder=OUT/output_name;folder.mkdir(exist_ok=True)
    package=OUT/'python_packages/borzoi_pytorch'
    provenance={'configuration_sha256':sha(ROOT/'configs/borzoi_v1.json'),'checkpoint_sha256':sha(OUT/'checkpoint/model.safetensors'),'implementation_sha256':{p.name:sha(p) for p in package.glob('*.py')},'versions':{p:metadata.version(p) for p in ['borzoi-pytorch','torch','transformers','safetensors','pysam','einops']},'device':str(device),'physical_memory_GB':psutil.virtual_memory().total/1e9,'mps_allocator_fraction':.7 if device.type=='mps' else None,'seed':42}
    provenance['mps_cpu_fallback_enabled']=os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')=='1'
    if (folder/'provenance.json').exists():
        previous=json.loads((folder/'provenance.json').read_text())
        for key in ['checkpoint_sha256','implementation_sha256','versions','device','seed','mps_allocator_fraction','mps_cpu_fallback_enabled']:
            assert previous[key]==provenance[key],f'Incompatible probe resume: {key}'
        original=json.loads((folder/'configuration.json').read_text())
        current=json.loads(json.dumps(config))
        for value in [original,current]:
            value.pop('status',None);value['checkpoint'].pop('weights_downloaded',None)
            value['checkpoint'].pop('implementation_version',None)  # Exact package versions checked above.
        assert original==current,'Scientific configuration changed; do not mix probe results'
        save(provenance,folder/'resume_provenance.json')
    else:
        (folder/'configuration.json').write_bytes((ROOT/'configs/borzoi_v1.json').read_bytes())
        save(provenance,folder/'provenance.json')
    model=Borzoi(BorzoiConfig(**json.loads((OUT/'checkpoint/config.json').read_text())))
    state=load_file(str(OUT/'checkpoint/model.safetensors'));model.load_state_dict(state,strict=True);del state
    model.requires_grad_(False).eval().to(device)
    save({'stage':'checkpoint_loaded','device':str(device),'trainable_backbone_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad)},folder/'status.json')
    genome=ROOT/config['sequence']['reference'];fasta=pysam.FastaFile(str(genome))
    panel=pd.read_csv(OUT/'probe_peaks.csv').drop_duplicates('window_id').iloc[:windows]
    first=panel.iloc[0];mapping=pd.read_csv(OUT/'da2_42_peak_windows.csv.gz');local=mapping[mapping.window_id.eq(first.window_id)].iloc[:16]
    assert len(local)>=2
    jobs=[(f'window_{i:02d}',row,0,False) for i,row in enumerate(panel.itertuples())]
    jobs+=[('repeat',first,0,False),('shift32',first,32,False),('reverse_complement',first,0,True)]
    process=psutil.Process()
    for name,row,shift,reverse in jobs:
        path=folder/f'{name}.json'
        if path.exists():continue
        if shutil.disk_usage('/').free<20e9:
            save({'stage':'stopped_low_local_space','local_free_GB':shutil.disk_usage('/').free/1e9},folder/'status.json')
            raise RuntimeError('Local space dropped below 20 GB; completed probe results preserved')
        rows=local if name in ['window_00','repeat','shift32','reverse_complement'] else pd.DataFrame([row._asdict()])
        io_start=time.perf_counter();a,unknown=encoded(fasta,row.chrom,int(row.input_start)+shift,int(row.input_end)+shift)
        if reverse:a=a[[3,2,1,0],::-1].copy()
        x=torch.from_numpy(a).unsqueeze(0).to(device);io_seconds=time.perf_counter()-io_start
        peak={'rss':process.memory_info().rss,'driver':0,'tensor':0};stop=threading.Event()
        def monitor():
            while not stop.wait(.1):
                peak['rss']=max(peak['rss'],process.memory_info().rss)
                if device.type=='mps':
                    peak['driver']=max(peak['driver'],torch.mps.driver_allocated_memory());peak['tensor']=max(peak['tensor'],torch.mps.current_allocated_memory())
        thread=threading.Thread(target=monitor,daemon=True);thread.start()
        if device.type=='mps':torch.mps.synchronize()
        start=time.perf_counter()
        try:
            with torch.inference_mode():emb=model.get_embs_after_crop(x)
            if device.type=='mps':torch.mps.synchronize()
            seconds=time.perf_counter()-start
            assert list(emb.shape)==[1,1536,6144] and torch.isfinite(emb).all()
            if reverse:emb=emb.flip(-1)
            pooled=[]
            for p in rows.itertuples():
                pooled.append(pool_interval(emb[0],int(p.start),int(p.end),int(row.output_start)+shift).cpu().numpy())
            values=np.stack(pooled);assert np.isfinite(values).all()
            # Independent CPU implementation of overlap pooling on the first region.
            p=rows.iloc[0];origin=int(row.output_start)+shift;j=np.arange(6144);w=np.maximum(0,np.minimum(int(p.end),origin+(j+1)*32)-np.maximum(int(p.start),origin+j*32))
            manual=emb[0,:,w>0].cpu().numpy()@(w[w>0]/w.sum())
            pool_error=float(np.abs(manual-values[0]).max());np.testing.assert_allclose(manual,values[0],rtol=1e-5,atol=1e-5)
        finally:stop.set();thread.join()
        np.savez_compressed(folder/f'{name}.npz',features=values,peaks=rows.peak.to_numpy(dtype=str))
        result={'name':name,'window_id':row.window_id,'forward_seconds':seconds,'sequence_and_transfer_seconds':io_seconds,'output_shape':list(emb.shape),'pooled_shape':list(values.shape),'dtype':str(emb.dtype),'unknown_fraction':unknown,'peak_RSS_GB':peak['rss']/1e9,'peak_MPS_driver_GB':peak['driver']/1e9,'peak_MPS_tensor_GB':peak['tensor']/1e9,'pooling_max_abs_error':pool_error}
        save(result,path);print(json.dumps(result),flush=True)
        del emb,x,a
        if device.type=='mps':torch.mps.empty_cache()
    del model;fasta.close()
    if device.type=='mps':torch.mps.empty_cache()
    a=np.load(folder/'window_00.npz');comparisons={}
    for name in ['repeat','shift32','reverse_complement']:
        b=np.load(folder/f'{name}.npz');assert np.array_equal(a['peaks'],b['peaks'])
        comparisons[name]={'pearson':float(np.corrcoef(a['features'].ravel(),b['features'].ravel())[0,1]),'max_abs_difference':float(np.abs(a['features']-b['features']).max()),'relative_l2_difference':float(np.linalg.norm(a['features']-b['features'])/np.linalg.norm(a['features']))}
    np.testing.assert_allclose(a['features'],np.load(folder/'repeat.npz')['features'],rtol=1e-5,atol=1e-5)
    result={'status':'probe complete; no full feature extraction or readout experiment fitted','comparisons':comparisons,'gradient_check':gradients(a['features'],a['peaks'],device),'memory_note':'RSS and MPS driver allocation overlap on unified memory; do not add them. Peaks sampled every 0.1 seconds.'}
    timings=[json.loads(p.read_text()) for p in folder.glob('window_*.json')];t=[r['forward_seconds'] for r in timings];n=json.loads((OUT/'readiness.json').read_text())['unique_windows']
    result['cost']={'timed_windows':len(t),'median_forward_seconds':float(np.median(t)),'min_forward_seconds':min(t),'max_forward_seconds':max(t),'all_windows':n,'estimated_serial_forward_hours':float(np.median(t)*n/3600),'scope':'forward-only extrapolation; excludes full pooling, I/O, retries and readout fitting; first window includes cold-start work'}
    save(result,folder/'summary.json');save({'stage':'probe_complete','timed_windows':len(t)},folder/'status.json');print(json.dumps(result),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--windows',type=int,default=1);parser.add_argument('--device',choices=['auto','cpu'],default='auto');parser.add_argument('--output-name',choices=['probe','probe_torch291_mps'],default='probe');args=parser.parse_args();main(args.windows,args.device,args.output_name)

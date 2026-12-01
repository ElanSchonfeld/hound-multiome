"""Freeze Borzoi input manifests and readiness evidence without running the model."""
from pathlib import Path
import hashlib,json,shutil
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'data/processed/baseline_v2'
CONFIG=ROOT/'configs/borzoi_v1.json'

def map_peaks(targets,lengths,input_bp=524288,bins=6144,bin_bp=32):
    output_bp=bins*bin_bp;flank=(input_bp-output_bp)//2
    p=targets[['peak','chrom','start','end']].copy()
    assert p.peak.is_unique and (p.end>p.start).all()
    assert (p.end-p.start<=output_bp).all(),'Peak exceeds central output span'
    size=p.chrom.map(lengths);assert size.notna().all()
    assert ((p.start>=0)&(p.end<=size)).all(),'Peak outside mm10 chromosome'
    midpoint=(p.start+p.end)//2
    p['output_start']=(midpoint//output_bp)*output_bp
    crossing=(p.start<p.output_start)|(p.end>p.output_start+output_bp)
    p.loc[crossing,'output_start']=((midpoint[crossing]-output_bp//2)//bin_bp)*bin_bp
    p['input_start']=p.output_start-flank;p['input_end']=p.input_start+input_bp
    p['window_id']=p.chrom+':'+p.input_start.astype(str)+':'+p.input_end.astype(str)
    p['bin_start']=(p.start-p.output_start)//bin_bp
    p['bin_end']=(p.end-p.output_start+bin_bp-1)//bin_bp
    p['first_bin_overlap_bp']=np.minimum(p.end,p.output_start+(p.bin_start+1)*bin_bp)-p.start
    p['last_bin_overlap_bp']=p.end-np.maximum(p.start,p.output_start+(p.bin_end-1)*bin_bp)
    p['left_padding_bp']=np.maximum(0,-p.input_start)
    p['right_padding_bp']=np.maximum(0,p.input_end-size).astype(int)
    assert ((p.bin_start>=0)&(p.bin_end<=bins)&(p.bin_end>p.bin_start)).all()
    return p

def prepare():
    cfg=json.loads(CONFIG.read_text());genome=ROOT/cfg['sequence']['reference']
    assert Path('/HOUND_DATA').is_dir(),'External drive is not mounted'
    assert genome.exists() and Path(str(genome)+'.gzi').exists()
    # This metadata-only preparation writes to the external drive. Report the
    # startup constraint; downloads/inference must still wait for 20 GB locally.
    local_free=shutil.disk_usage('/').free
    fai=Path(str(genome)+'.fai');sizes=pd.read_csv(fai,sep='\t',header=None,index_col=0)[1].to_dict()
    out=BASE/'borzoi_v1';out.mkdir(exist_ok=True)
    windows=[];runs=[];hashes={};probes=[]
    for name in cfg['runs']:
        source=BASE/name;targets=pd.read_csv(source/'targets.csv');cells=pd.read_csv(source/'cells.csv',index_col=0)
        prepared=json.loads((source/'prepared.json').read_text())
        for file in ['targets.csv','cells.csv','features.csv','rna_scaling.npz','tuning_indices.npy']:
            digest=hashlib.sha256((source/file).read_bytes()).hexdigest()
            assert digest==prepared['files'][file],f'Changed baseline input: {name}/{file}'
            hashes[f'{name}/{file}']=digest
        p=map_peaks(targets,sizes);p.to_csv(out/f'{name}_peak_windows.csv.gz',index=False)
        windows.append(p[['window_id','chrom','input_start','input_end','output_start','left_padding_bp','right_padding_bp']])
        panel=np.load(source/'tuning_indices.npy');candidate=p.iloc[panel].drop_duplicates('window_id')
        candidate=candidate[(candidate.left_padding_bp==0)&(candidate.right_padding_bp==0)]
        probe=candidate.sample(n=8,random_state=42).copy();probe['run']=name;probes.append(probe)
        runs.append({'run':name,'fit_cells':int(cells.split.eq('fit').sum()),'validation_cells':int(cells.split.eq('validation').sum()),'test_cells':int(cells.split.eq('test').sum()),'targets':len(p),'windows':p.window_id.nunique(),'peaks_with_padded_context':int(((p.left_padding_bp+p.right_padding_bp)>0).sum()),'all_peaks_mapped':True})
    w=pd.concat(windows).drop_duplicates('window_id').sort_values(['chrom','input_start']);w.to_csv(out/'windows.csv.gz',index=False)
    pd.concat(probes).to_csv(out/'probe_peaks.csv',index=False)
    hashes['configuration']=hashlib.sha256(CONFIG.read_bytes()).hexdigest();hashes['reference_fai']=hashlib.sha256(fai.read_bytes()).hexdigest()
    weights=Path.home()/'.cache/huggingface/hub/models--johahi--borzoi-replicate-0-mouse/snapshots'/cfg['checkpoint']['revision']/'model.safetensors'
    report={'status':'input manifests prepared; no Borzoi inference or readout training performed','checkpoint':cfg['checkpoint'],'reference':str(genome.resolve()),'reference_size_bytes':genome.stat().st_size,'reference_integrity':'FAI coordinate checks complete; full reference hash and sequence probes pending at extraction','hashes':hashes,'runs':runs,'unique_windows':len(w),'pooled_float32_GB':sum(r['targets'] for r in runs)*1536*4/1e9,'unpooled_all_windows_float32_GB':len(w)*6144*1536*4/1e9,'weights_in_default_HF_cache':weights.exists(),'local_free_GB':shutil.disk_usage('/').free/1e9,'external_free_GB':shutil.disk_usage(genome).free/1e9,'remaining':['pin installed implementation and hash weights','probe sequence extraction, bin alignment, reverse complement and feature repeatability','measure one-window runtime and peak memory before full extraction','extract pooled features with resumable window checksums','fit and evaluate matched readout controls']}
    report['local_space_ready']=local_free>=20e9
    report['checkpoint_files_present']=(out/'checkpoint/model.safetensors').exists() and (out/'checkpoint/config.json').exists()
    probe=out/'probe_torch291_mps/status.json'
    if probe.exists():report['status']=f"Borzoi MPS {json.loads(probe.read_text())['stage']}; readout experiment not started"
    if (out/'probe_torch291_mps/summary.json').exists():
        report['remaining']=['complete resumable pooled-feature extraction','verify complete target coverage and fold feature order','fit and evaluate matched readout controls']
    extraction=out/'features/status.json'
    if extraction.exists():
        progress=json.loads(extraction.read_text())
        report['status']+=f"; feature extraction: {progress['stage']} ({progress.get('completed_windows',0):,}/{progress['total_windows']:,} windows)"
    provenance=out/'features/provenance.json'
    if provenance.exists():
        report['reference_integrity']='Full compressed-reference, FAI and GZI SHA256 pinned in features/provenance.json'
        report['hashes']['reference']=json.loads(provenance.read_text())['reference_sha256']
    readout=out/'readouts/status.json'
    if readout.exists():
        stage=json.loads(readout.read_text())['stage']
        report['status']=report['status'].replace('readout experiment not started',f'readouts: {stage}')
    if not report['local_space_ready']:report['remaining'].insert(0,'Restore at least 20 GB immediately free locally before downloads or inference; local APFS snapshots may retain relocated blocks')
    (out/'readiness.json').write_text(json.dumps(report,indent=2)+'\n')
    return report

if __name__=='__main__':print(json.dumps(prepare(),indent=2))

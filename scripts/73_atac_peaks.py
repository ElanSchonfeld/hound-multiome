"""Animal-specific family/subtype MACS3 discovery and common descriptive regions."""
from pathlib import Path
import os,json,subprocess,hashlib
os.environ['RAYON_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
import pandas as pd,polars as pl,numpy as np,snapatac2 as snap
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'reports/step1/atac_v1';OUT=ROOT/'data/processed/atac_v1'

def main():
 a=pd.read_csv(R/'atac_eligibility_initial.csv.gz',index_col=0);allpeaks={};coverage=[]
 for s in ['da2','da3']:
  target=OUT/f'{s}_eligible_fragments.h5ad'
  if not target.exists():
   source=snap.read(OUT/f'{s}_snap_fragments.h5ad',backed='r')
   ids=s+':'+pd.Index(source.obs_names);ix=np.flatnonzero(a.loc[ids,'ATAC_include_initial'].to_numpy())
   b=source.subset(obs_indices=ix.tolist(),out=target,inplace=False);source.close()
  else:b=snap.read(target,backed='r+')
  ids=s+':'+pd.Index(b.obs_names);meta=a.loc[ids]
  assert meta.ATAC_include_initial.all()
  for level in ['primary_family','primary_subtype']:
   directory=OUT/'peaks'/s/level;directory.mkdir(parents=True,exist_ok=True);done=directory/'complete.json'
   stats=meta.groupby(level).agg(cells=('barcode','size'),fragments=('fragtk_total_fragments','sum'))
   supported=set(stats.index[(stats.cells>=30)&(stats.fragments>=100000)])
   if not done.exists():
    print('MACS3',s,level,flush=True)
    result=snap.tl.macs3(b,groupby=meta[level].tolist(),qvalue=.01,shift=-100,extsize=200,blacklist=ROOT/'data/reference/mm10-blacklist.v2.bed.gz',tempdir=OUT/'tmp',inplace=False,n_jobs=2)
    mapping={}
    for i,(name,frame) in enumerate(sorted(result.items())):
     file=f'group_{i}.parquet';frame.write_parquet(directory/file);mapping[name]=file
    done.write_text(json.dumps(mapping,indent=2)+'\n')
   mapping=json.loads(done.read_text())
   for name,file in mapping.items():
    frame=pl.read_parquet(directory/file);coverage.append(dict(sample=s,level=level,group=name,cells=int(stats.loc[name,'cells']),fragments=int(stats.loc[name,'fragments']),peaks=frame.height,discovery_supported=name in supported))
    if name in supported:allpeaks[f'{s}_{level}_{name}']=frame
  b.close()
 pd.DataFrame(coverage).to_csv(R/'peak_discovery_groups.csv',index=False)
 merged=snap.tl.merge_peaks(allpeaks,snap.genome.mm10,half_width=250)
 merged.write_parquet(OUT/'merged_peaks_with_support.parquet')
 print('Merged columns',merged.columns,flush=True)
 regions=merged['Peaks'].to_list()
 rows=[]
 canonical={f'chr{i}' for i in range(1,20)}|{'chrX','chrY'}
 for p in regions:
  chrom,span=p.split(':');start,end=map(int,span.split('-'))
  if chrom in canonical:rows.append((chrom,start,end))
 tmp=OUT/'candidate_peaks.bed';pd.DataFrame(rows).sort_values([0,1]).to_csv(tmp,sep='\t',header=False,index=False)
 with (OUT/'common_peaks.bed').open('w') as out:subprocess.run(['/HOUND_BIN/bedtools','intersect','-v','-a',str(tmp),'-b',str(ROOT/'data/reference/mm10-blacklist.v2.bed.gz')],stdout=out,check=True)
 tmp.unlink()
 report={'family_decoding':'Parent of winning HMoE subtype, including Calb1:Sox6 -> Calb1; corrected deployed-repo convention','annotation_table_sha256':hashlib.sha256(a.to_csv().encode()).hexdigest(),'peak_calls':'SnapATAC2 2.9.0 / MACS3; each animal separately, families and subtypes; q=.01, shift=-100, extsize=200','discovery_support':'At least 30 eligible cells and 100,000 unique fragments per animal/group for inclusion in the union; technical discovery floor, not evidence of replicated subtype inference. Other cells retain annotations and can be quantified.','merge':'SnapATAC2 summit +/-250bp; greedy nonoverlap priority by p-value; canonical chromosomes; blacklist removed again after expansion. Discovery depth bias remains a sensitivity concern.','common_peaks':sum(1 for _ in (OUT/'common_peaks.bed').open()),'prediction_use':'Descriptive two-animal set only; not an automatically valid held-out modeling target universe.'}
 (R/'peak_manifest.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()

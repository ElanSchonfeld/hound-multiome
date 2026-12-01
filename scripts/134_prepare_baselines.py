"""Fitting-only peak discovery and RNA transforms for animal-held-out baselines."""
from pathlib import Path
import os,json,hashlib,shutil,subprocess,argparse
from importlib.metadata import version
for k in ['RAYON_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='2'
import hdf5plugin
import numpy as np,pandas as pd,polars as pl,anndata as ad,scanpy as sc,snapatac2 as snap
from scipy import sparse,io
from sklearn.model_selection import train_test_split
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'data/processed/baseline_v1'; RAW=ROOT/'data/processed/atac_v1'
CFG=json.loads((ROOT/'configs/baseline_v1.json').read_text())
PREPARATION_KEYS=['seeds','animals','validation_fraction','target_count','target_discovery','peak_qvalue','target_min_positive_fit','target_prevalence_range','target_panel','rna_features','rna_normalization']
PREPARATION={k:CFG[k] for k in PREPARATION_KEYS}
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def prepare(animal,seed):
 if shutil.disk_usage(ROOT).free<20e9:raise RuntimeError('Local free space below 20 GB; preserve data and resolve storage first')
 out=OUT/f'{animal}_{seed}';out.mkdir(parents=True,exist_ok=True)
 if (out/'prepared.json').exists():
  assert json.loads((out/'preparation_parameters.json').read_text())==PREPARATION,'Preparation parameters changed; use a new run version'
  return
 (out/'preparation_parameters.json').write_text(json.dumps(PREPARATION,sort_keys=True,indent=2)+'\n')
 a=pd.read_csv(ROOT/'reports/step1/atac_v1/atac_eligibility_final.csv.gz',index_col=0);a=a[a.ATAC_include].copy()
 fit,val=train_test_split(a.index[a['sample']==animal],test_size=CFG['validation_fraction'],random_state=seed,stratify=a.loc[a['sample']==animal,'primary_subtype'])
 a['split']='test';a.loc[fit,'split']='fit';a.loc[val,'split']='validation';a.to_csv(out/'cells.csv')
 if not (out/'targets.csv').exists():
  b=snap.read(RAW/f'{animal}_snap_fragments.h5ad',backed='r');ids=animal+':'+pd.Index(b.obs_names)
  ix=np.flatnonzero(ids.isin(fit));tmp=out/'fit_fragments.h5ad'
  if tmp.exists():tmp.unlink()
  f=b.subset(obs_indices=ix.tolist(),out=tmp,inplace=False);b.close();fm=a.loc[animal+':'+pd.Index(f.obs_names)]
  assert set(fm.index)==set(fit) and (fm.split=='fit').all()
  peaksdir=out/'peak_calls';peaksdir.mkdir(exist_ok=True)
  if not (peaksdir/'complete.json').exists():
   print('Discover',animal,seed,len(fm),flush=True)
   peaks=snap.tl.macs3(f,groupby=fm.primary_family.tolist(),qvalue=CFG['peak_qvalue'],shift=-100,extsize=200,blacklist=ROOT/'data/reference/mm10-blacklist.v2.bed.gz',tempdir=out,inplace=False,n_jobs=2)
   mapping={}
   for i,(g,p) in enumerate(sorted(peaks.items())):p.write_parquet(peaksdir/f'{i}.parquet');mapping[g]=f'{i}.parquet'
   (peaksdir/'complete.json').write_text(json.dumps(mapping))
  peaks={g:pl.read_parquet(peaksdir/p) for g,p in json.loads((peaksdir/'complete.json').read_text()).items()}
  regions=snap.tl.merge_peaks(peaks,snap.genome.mm10,half_width=250)['Peaks'].to_list()
  rows=[];canonical={f'chr{i}' for i in range(1,20)}|{'chrX','chrY'}
  for region in regions:
   chrom,span=region.split(':');start,end=map(int,span.split('-'))
   if chrom in canonical:rows.append((chrom,start,end))
  pd.DataFrame(rows).sort_values([0,1]).to_csv(out/'candidate.bed',sep='\t',index=False,header=False)
  with (out/'discovery.bed').open('w') as handle:subprocess.run(['/HOUND_BIN/bedtools','intersect','-v','-a',str(out/'candidate.bed'),'-b',str(ROOT/'data/reference/mm10-blacklist.v2.bed.gz')],stdout=handle,check=True)
  cm=snap.pp.make_peak_matrix(f,peak_file=out/'discovery.bed',file=out/'candidate_counts.h5ad',counting_strategy='fragment',chunk_size=250);cm.close();f.close()
  c=ad.read_h5ad(out/'candidate_counts.h5ad');binary=c.X.astype(bool).tocsr();n=np.asarray(binary.sum(0)).ravel();prev=n/len(fm)
  eligible=np.flatnonzero((n>=CFG['target_min_positive_fit'])&(prev>=CFG['target_prevalence_range'][0])&(prev<=CFG['target_prevalence_range'][1]));rng=np.random.default_rng(seed);selected=[];reasons={}
  def add(i,reason):
   i=int(i)
   if i not in reasons:selected.append(i);reasons[i]=reason
  for lo,hi in [(.01,.05),(.05,.1),(.1,.2),(.2,.800001)]:
   pool=eligible[(prev[eligible]>=lo)&(prev[eligible]<hi)]
   for i in rng.choice(pool,min(12,len(pool)),replace=False):add(i,f'prevalence {lo}-{hi}')
  for level in ['primary_family','primary_subtype']:
   for group in sorted(fm[level].unique()):
    mask=(fm[level]==group).to_numpy();ng=int(mask.sum());pos=np.asarray(binary[mask].sum(0)).ravel()
    # Jeffreys-smoothed fold enrichment, with at least five fitting positives in group.
    score=np.log2(((pos+.5)/(ng+1))/((n-pos+.5)/(len(fm)-ng+1)))
    pool=eligible[pos[eligible]>=5];order=pool[np.argsort(-score[pool],kind='stable')]
    for i in order[:2]:add(i,f'{level}:{group}')
  remaining=np.setdiff1d(eligible,selected)
  for i in rng.permutation(remaining):
   if len(selected)>=CFG['target_count']:break
   add(i,'random fill')
  selected=selected[:CFG['target_count']];assert len(selected)==CFG['target_count']
  bed=pd.read_csv(out/'discovery.bed',sep='\t',header=None)
  # Check package feature ordering against the requested BED before selecting.
  names=bed[0]+':'+bed[1].astype(str)+'-'+bed[2].astype(str);assert list(names)==list(c.var_names)
  target=bed.iloc[selected].copy();target.columns=['chrom','start','end'];target['peak']=names.iloc[selected].values;target['selection']=[reasons[i] for i in selected];target['fit_prevalence']=prev[selected];target['fit_positive']=n[selected]
  target.to_csv(out/'targets.csv',index=False);target[['chrom','start','end']].to_csv(out/'targets.bed',sep='\t',header=False,index=False)
  del c,binary
  for p in [tmp,out/'candidate_counts.h5ad',out/'candidate.bed']:p.unlink()
 targets=pd.read_csv(out/'targets.csv');counts=[]
 for sample in ['da2','da3']:
  path=out/f'{sample}_counts.h5ad'
  if not path.exists():
   b=snap.read(RAW/f'{sample}_snap_fragments.h5ad',backed='r');c=snap.pp.make_peak_matrix(b,peak_file=out/'targets.bed',file=path,counting_strategy='fragment',chunk_size=250);c.obs_names=(sample+':'+pd.Index(b.obs_names)).tolist();c.close();b.close()
  c=ad.read_h5ad(path);assert list(c.var_names)==targets.peak.tolist();counts.append(pd.DataFrame(c.X.toarray(),index=c.obs_names,columns=targets.peak))
 count=pd.concat(counts).loc[a.index];count.to_csv(out/'counts.csv.gz');(count>0).astype('int8').to_csv(out/'outcomes.csv.gz')
 raw=ad.read_h5ad(ROOT/'data/processed/da23_v1/da23_selected_v2/rna_counts.h5ad',backed='r');rna=raw[a.index].to_memory();raw.file.close()
 a['rna_counts_model']=np.asarray(rna.X.sum(1)).ravel();a['rna_genes_model']=np.asarray((rna.X>0).sum(1)).ravel();a.to_csv(out/'cells.csv')
 sc.pp.normalize_total(rna,target_sum=10000);sc.pp.log1p(rna);fr=rna[a.split=='fit'].copy();sc.pp.highly_variable_genes(fr,flavor='seurat',n_top_genes=CFG['rna_features'])
 genes=fr.var_names[fr.var.highly_variable];x=rna[:,genes].X.tocsr();io.mmwrite(out/'rna.mtx',x)
 pd.DataFrame({'feature':genes,'symbol':rna.var.loc[genes,'gene_symbol'].values}).to_csv(out/'features.csv',index=False)
 # Recounting must reproduce the fitting-only values used in target selection.
 assert np.array_equal((count.loc[fit]>0).sum(0).values,targets.fit_positive.values)
 manifest={'animal':animal,'seed':seed,'fit':len(fit),'validation':len(val),'test':int((a.split=='test').sum()),'targets':len(targets),'rna_features':len(genes),'candidate_regions':sum(1 for _ in (out/'discovery.bed').open()),'config_sha256':digest(out/'preparation_parameters.json'),'config_scope':'Fitting-only preparation parameters saved before computation; model settings excluded','cells_sha256':digest(out/'cells.csv'),'targets_sha256':digest(out/'targets.csv'),'features_sha256':digest(out/'features.csv'),'versions':{'snapatac2':snap.__version__,'scanpy':version('scanpy')},'target_count_reconciliation':'exact fitting positives reproduced by independent all-cell recount'}
 (out/'prepared.json').write_text(json.dumps(manifest,indent=2));print('Prepared',manifest,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--animal',choices=CFG['animals']);p.add_argument('--seed',type=int);args=p.parse_args()
 for seed in ([args.seed] if args.seed else CFG['seeds']):
  for animal in ([args.animal] if args.animal else CFG['animals']):prepare(animal,seed)

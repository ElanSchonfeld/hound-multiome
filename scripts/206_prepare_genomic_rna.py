"""Freeze genomic inputs and refit masked RNA representations, with resume checks."""
from pathlib import Path
import argparse,importlib.util,json
import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import joblib
from scipy import sparse
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'data/processed/baseline_v2'
OUT=BASE/'borzoi_v1/rna_genomic_v1'
CFG=json.loads((ROOT/'configs/rna_genomic_v1.json').read_text())


def module(name):
    spec=importlib.util.spec_from_file_location('genomic_'+name,ROOT/'scripts'/name)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def merged(regions):
    rows=[]
    for chrom,g in regions.groupby('chrom',sort=True):
        left=right=None
        for s,e in g.sort_values('start')[['start','end']].itertuples(index=False,name=None):
            if right is not None and s>right:rows.append((chrom,left,right));left=right=None
            if left is None:left=s
            right=max(right or e,e)
        if left is not None:rows.append((chrom,left,right))
    return pd.DataFrame(rows,columns=['chrom','start','end'])


def contained(q,regions):
    result=np.zeros(len(q),bool)
    for chrom,positions in q.groupby('chrom',sort=False).indices.items():
        r=regions[regions.chrom.eq(chrom)].sort_values('start')
        if r.empty:continue
        idx=np.searchsorted(r.start.to_numpy(),q.iloc[positions].start,side='right')-1
        result[positions]=(idx>=0)&(r.end.to_numpy()[np.maximum(idx,0)]>=q.iloc[positions].end.to_numpy())
    return result


def manifest():
    assert Path('/HOUND_DATA').is_dir();OUT.mkdir(exist_ok=True)
    audit=module('205_audit_genomic_inputs.py');native=module('195_fit_rna_programs.py')
    files=[ROOT/'configs/rna_genomic_v1.json',ROOT/'vendor/borzoi_splits/sequences_mouse.bed.gz',
        ROOT/'data/reference/gencode.vM25.annotation.gtf',ROOT/'cache/genomic_input_audit_v1/rna_gene_mask.csv.gz',
        ROOT/'scripts/205_audit_genomic_inputs.py',Path(__file__)]
    files += [BASE/'borzoi_v1'/f'{r}_peak_windows.csv.gz' for r in ['da2_42','da3_42']]
    record={'config':CFG,'sha256':{str(p.relative_to(ROOT)):native.sha(p) for p in files}}
    if (OUT/'manifest_provenance.json').exists():assert json.loads((OUT/'manifest_provenance.json').read_text())==record
    else:native.save(record,OUT/'manifest_provenance.json')
    if (OUT/'manifest_complete.json').exists():return
    original=json.loads((ROOT/'cache/genomic_input_audit_v1/summary.json').read_text())
    for path,expected in original['input_sha256'].items():assert native.sha(ROOT/path)==expected
    mask=pd.read_csv(files[3]);mask.to_csv(OUT/'rna_gene_mask.csv.gz',index=False)
    bed=pd.read_csv(files[1],sep='\t',names=['chrom','start','end','fold'])
    records=[]
    for run in ['da2_42','da3_42']:
        q=pd.read_csv(BASE/'borzoi_v1'/f'{run}_peak_windows.csv.gz');q['cache_run']=run;q['cache_row']=np.arange(len(q))
        q['genomic_split']='excluded';matches=[]
        for fold in sorted(bed.fold.unique()):matches.append(contained(q,merged(bed[bed.fold.eq(fold)])))
        hits=np.column_stack(matches);assert (hits.sum(1)<=1).all()
        for j,fold in enumerate(sorted(bed.fold.unique())):
            part='test' if fold==CFG['genomic']['test_fold'] else 'validation' if fold==CFG['genomic']['validation_fold'] else 'train'
            q.loc[hits[:,j],'genomic_split']=part
        q['exclusion_reason']=np.where(q.genomic_split.eq('excluded'),'not_fully_in_one_fold','')
        for part in ['train','validation','test']:
            folds=CFG['genomic']['train_folds'] if part=='train' else [CFG['genomic'][part+'_fold']]
            rows=q.genomic_split.eq(part);bad=audit.overlaps(q[rows],bed[~bed.fold.isin(folds)],'input_start','input_end')
            q.loc[q.index[rows][bad],'exclusion_reason']='context_overlaps_other_partition_targets'
        records.append(q)
    q=pd.concat(records,ignore_index=True)
    candidates=q[q.exclusion_reason.eq('')].copy()
    for part in ['train','validation','test']:
        rows=candidates.genomic_split.eq(part)
        other=candidates[~rows][['chrom','input_start','input_end']].rename(columns={'input_start':'start','input_end':'end'})
        bad=audit.overlaps(candidates[rows],other,'input_start','input_end')
        q.loc[candidates.index[rows][bad],'exclusion_reason']='cross_partition_full_context_overlap'
    q['eligible']=q.exclusion_reason.eq('')
    for part in ['train','validation','test']:
        chosen=q[q.eligible&q.genomic_split.eq(part)];other=q[q.eligible&~q.genomic_split.eq(part)]
        regions=other[['chrom','input_start','input_end']].rename(columns={'input_start':'start','input_end':'end'})
        assert not audit.overlaps(chosen,regions,'input_start','input_end').any()
    q.to_csv(OUT/'peak_manifest.csv.gz',index=False)
    native.save({'stage':'manifest_complete','eligible_rna_genes':int(mask.eligible.sum()),
        'peak_cache_rows':q.groupby(['cache_run','genomic_split','eligible']).size().rename('n').reset_index().to_dict('records'),
        'exclusions':q.exclusion_reason.value_counts().to_dict(),'full_context_cross_partition_overlap':0,
        'scope':CFG['genomic']['target_universe']},OUT/'manifest_complete.json')


def transform(a,fit):
    """a already contains only permitted genes, including for query library totals."""
    totals=np.asarray(a.X.sum(1)).ravel();assert (totals>0).all()
    fitting=a[fit].copy()
    sc.pp.highly_variable_genes(fitting,flavor=CFG['hvg_flavor'],batch_key=CFG['hvg_batch_key'],n_top_genes=CFG['pca_hvgs'])
    hvg=fitting.var_names[fitting.var.highly_variable]
    x=sparse.diags(10000/totals)@a[:,hvg].X.astype(float);x.data=np.log1p(x.data)
    scaler=StandardScaler().fit(x[fit].toarray());x=scaler.transform(x.toarray())
    pca=PCA(n_components=CFG['pca_components'],whiten=True,svd_solver='randomized',random_state=CFG['seed']).fit(x[fit])
    return totals,fitting,hvg,x,scaler,pca


def prepare(run):
    native=module('195_fit_rna_programs.py');dest=OUT/run;dest.mkdir(exist_ok=True)
    cellpath=BASE/'borzoi_v1/rna_pooled_v1/cells.csv' if run=='pooled' else BASE/run/'cells.csv'
    rawpath=ROOT/'data/processed/da23_v1/da23_selected_v2/rna_counts.h5ad'
    files=[cellpath,rawpath,OUT/'rna_gene_mask.csv.gz',ROOT/'configs/rna_genomic_v1.json',Path(__file__),ROOT/'scripts/195_fit_rna_programs.py']
    record={'sha256':{str(p.relative_to(ROOT)):native.sha(p) for p in files},'config':CFG}
    if (dest/'provenance.json').exists():assert json.loads((dest/'provenance.json').read_text())==record
    else:native.save(record,dest/'provenance.json')
    if (dest/'prepared.json').exists():return
    cells=pd.read_csv(cellpath,index_col=0);mask=pd.read_csv(OUT/'rna_gene_mask.csv.gz')
    raw=ad.read_h5ad(rawpath,backed='r');a=raw[cells.index,mask.loc[mask.eligible,'gene']].to_memory();raw.file.close();a.obs=cells
    a.X=sparse.csr_matrix(a.X);assert (a.X.data>=0).all() and (a.X.data==np.floor(a.X.data)).all()
    fit=np.flatnonzero(cells.split.eq('fit'));totals,fitting,hvg,x,scaler,pca=transform(a,fit)
    cells['rna_counts_permitted']=totals;a.obs=cells
    np.save(dest/'pca.npy',pca.transform(x).astype(np.float32));np.save(dest/'rna_hvg.npy',x.astype(np.float32))
    joblib.dump({'scaler':scaler,'pca':pca,'genes':hvg.to_list(),'library_genes':a.var_names.to_list()},dest/'pca_preprocessing.joblib')
    fitting.var.to_csv(dest/'hvg_selection.csv.gz');cells.to_csv(dest/'cells.csv')
    cells.groupby(['sample','primary_subtype','split']).size().rename('n').reset_index().rename(columns={'primary_subtype':'subtype'}).to_csv(dest/'split_support.csv',index=False)
    keep=np.asarray((a.X[fit]>0).sum(0)).ravel()>=max(3,int(np.ceil(len(fit)*CFG['minimum_fitting_detection_fraction'])))
    a=a[:,keep].copy();a.write_h5ad(dest/'counts.h5ad')
    native.save({'stage':'prepared','run':run,'cells':len(cells),'splits':cells.split.value_counts().to_dict(),'program_genes':a.n_vars,
        'permitted_library_genes':len(mask[mask.eligible]),'pca_hvgs':len(hvg),'normalization':CFG['normalization'],
        'labels_enter_program_fitting':False,'excluded_genes_enter_library_size':False},dest/'prepared.json')


def main(run,stage):
    assert Path('/HOUND_DATA').is_dir()
    if stage=='manifest':manifest();return
    assert (OUT/'manifest_complete.json').exists()
    if stage=='prepare':prepare(run);return
    native=module('195_fit_rna_programs.py');native.OUT=OUT/run;native.CFG=CFG;dest=OUT/run/stage
    if (dest/'complete.json').exists():return
    native.status(stage='fitting_'+stage,run=run,experiment=CFG['experiment'])
    a=ad.read_h5ad(OUT/run/'counts.h5ad')
    (native.fit_cnmf if stage=='cnmf' else native.fit_hpf)(a,dest)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',choices=CFG['runs'],default='pooled');p.add_argument('--stage',choices=['manifest','prepare','cnmf','schpf'],required=True)
    args=p.parse_args();main(args.run,args.stage)

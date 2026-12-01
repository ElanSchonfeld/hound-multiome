"""Fresh RNA QC and common-region ATAC recounting from raw Cell Ranger exports."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from step1_common import *
import numpy as np, pandas as pd, scanpy as sc, snapatac2 as snap, gzip, gc


def common_peaks():
    rows=[]
    for s in CONFIG['samples']:
        d=pd.read_csv(ROOT/'data/raw'/s/'atac_peaks.bed',sep='\t',header=None,comment='#',usecols=[0,1,2],names=['chrom','start','end'])
        rows.append(d)
    d=pd.concat(rows).sort_values(['chrom','start','end'])
    canonical={f'chr{i}' for i in range(1,20)}|{'chrX','chrY'}
    import subprocess
    bedtools='/HOUND_BIN/bedtools'
    source_bed=OUT/'tmp_source_peaks.bed';merged_bed=OUT/'tmp_merged_peaks.bed'
    d=d[d.chrom.isin(canonical)].copy()
    d[['start','end']]=d[['start','end']].astype('int64')
    d.to_csv(source_bed,sep='\t',header=False,index=False)
    with merged_bed.open('w') as f:subprocess.run([bedtools,'merge','-i',str(source_bed)],stdout=f,check=True)
    candidate=OUT/'tmp_common_peaks.bed'
    with candidate.open('w') as f:subprocess.run([bedtools,'intersect','-v','-a',str(merged_bed),'-b',str(ROOT/'data/reference/mm10-blacklist.v2.bed.gz')],stdout=f,check=True)
    peaks=pd.read_csv(candidate,sep='\t',header=None,names=['chrom','start','end'])
    merged=pd.read_csv(merged_bed,sep='\t',header=None)
    kept=peaks
    assert peaks[['start','end']].notna().all().all() and (peaks.end>peaks.start).all()
    existing=OUT/'common_peaks.bed'
    if existing.exists():
        pd.testing.assert_frame_equal(peaks,pd.read_csv(existing,sep='\t',header=None,names=['chrom','start','end']))
        candidate.unlink()
    else:candidate.rename(existing)
    source_bed.unlink();merged_bed.unlink()
    write_json(REPORT/'peak_construction.json',dict(input_peaks=len(d),merged_canonical=len(merged),blacklist_removed=len(merged)-len(kept),common_peaks=len(kept),width_quantiles=(peaks.end-peaks.start).quantile([0,.5,.9,.99,1]).to_dict(),method='bedtools merge and intersect -v: merge overlapping/bookended original sample peaks; remove any mm10 blacklist overlap; chr1-19,X,Y. Recount paired insertions in every sample. Exploratory regions, not prediction training-selected regions.'))


def prepare(s):
    done=OUT/f'{s}_prepare_complete.json'
    if done.exists(): status('prepare_resume',sample=s); return
    raw=ROOT/'data/raw'/s
    status('load_rna',sample=s)
    a=sc.read_10x_h5(raw/'filtered_feature_bc_matrix.h5',gex_only=True)
    # Stable gene IDs retain duplicate symbols without merging unrelated genes.
    a.var['gene_symbol']=a.var_names.astype(str)
    a.var_names=a.var['gene_ids'].astype(str)
    assert a.var_names.is_unique and a.obs_names.is_unique
    d=pd.read_csv(raw/'per_barcode_metrics.csv').set_index('barcode').loc[a.obs_names].copy()
    assert d.index.is_unique and (d.is_cell==1).all()
    d['rna_counts']=np.asarray(a.X.sum(1)).ravel()
    d['rna_genes']=a.X.getnnz(axis=1)
    assert np.array_equal(d.rna_counts,d.gex_umis_count), 'RNA denominator differs from source RNA UMI counts'
    d['pct_mt']=np.asarray(a.X[:,a.var.gene_symbol.str.lower().str.startswith('mt-').to_numpy()].sum(1)).ravel()/d.rna_counts*100
    d['frip']=d.atac_peak_region_fragments/d.atac_fragments.replace(0,np.nan)
    d['sample']=s;d['barcode']=d.index
    # Import permissive cells for sensitivity comparisons, not just the selected cutoff.
    d['permissive']=(d.rna_genes>=200)&(d.atac_fragments>=500)&(d.frip>=.1)&(d.pct_mt<=10)
    d['primary_basic']=(d.rna_genes>=CONFIG['rna_min_genes'])&(d.atac_fragments>=CONFIG['atac_min_fragments'])&(d.frip>=CONFIG['min_sample_frip'])&(d.pct_mt<=CONFIG['max_mito_percent'])
    a.obs=d
    a.write_h5ad(OUT/f'{s}_rna_raw.h5ad',compression='gzip')
    d['doublet_score']=np.nan;d['predicted_doublet']=False
    b=a[d.primary_basic].copy()
    status('scrublet',sample=s,cells=b.n_obs)
    sc.pp.scrublet(b,expected_doublet_rate=CONFIG['scrublet_expected_doublet_rate'],random_state=SEED,n_prin_comps=30,verbose=False)
    d.loc[b.obs_names,'doublet_score']=b.obs.doublet_score
    d.loc[b.obs_names,'predicted_doublet']=b.obs.predicted_doublet.astype(bool)
    write_json(REPORT/f'{s}_scrublet.json',dict(threshold=float(b.uns['scrublet']['threshold']),simulated_scores=b.uns['scrublet']['doublet_scores_sim'].tolist(),expected_doublet_rate=.06))
    d.to_csv(REPORT/f'{s}_qc.csv.gz')
    del a,b;gc.collect()
    fragpath=OUT/f'{s}_fragments.h5ad'
    status('import_fragments',sample=s,whitelist=int(d.permissive.sum()))
    # Cell Ranger ARC fragment barcodes are checked against the matrix barcode space below.
    fragments=snap.read(fragpath,backed='r+') if fragpath.exists() else snap.pp.import_fragments(raw/'atac_fragments.tsv.gz',chrom_sizes=snap.genome.mm10,
        file=fragpath,min_num_fragments=0,sorted_by_barcode=False,
        whitelist=d.index[d.permissive].tolist(),tempdir=OUT/'tmp',n_jobs=1)
    names=list(fragments.obs_names)
    assert set(names)==set(d.index[d.permissive]), 'Fragment/matrix barcode mismatch'
    fobs=fragments.obs[:].to_pandas();fobs.index=names
    # Fragment totals must agree before trusting modality pairing.
    count_diff=fobs.n_fragment.astype(float)-d.loc[names,'atac_fragments'].astype(float)
    auditpath=REPORT/f'{s}_fragment_integrity.csv.gz'
    if auditpath.exists():
        audit=pd.read_csv(auditpath,index_col=0).loc[names]
    else:
        alln=pd.Series(0,index=names,dtype='int64');included=alln.copy()
        status('independent_fragment_recount',sample=s)
        for block in pd.read_csv(raw/'atac_fragments.tsv.gz',sep='\t',header=None,comment='#',usecols=[0,3],names=['chrom','barcode'],chunksize=1000000):
            block=block[block.barcode.isin(alln.index)]
            alln=alln.add(block.barcode.value_counts(),fill_value=0).astype('int64')
            valid=block.chrom.isin(snap.genome.mm10.chrom_sizes)
            included=included.add(block.loc[valid,'barcode'].value_counts(),fill_value=0).astype('int64')
        audit=pd.DataFrame(dict(source_all=alln,source_included=included,snap=fobs.n_fragment))
        audit.to_csv(auditpath)
    assert np.array_equal(audit.source_included,fobs.n_fragment), 'Imported fragments differ from independent raw-file recount'
    source_difference=audit.source_all-d.loc[names,'atac_fragments']
    assert (abs(source_difference)/d.loc[names,'atac_fragments']).max()<.01, 'Raw file and source summary differ by >=1%; investigate'
    d.loc[names,'excluded_contig_fragments']=audit.source_all-audit.source_included
    d.loc[names,'fragment_file_minus_qc']=source_difference
    status('tss_enrichment',sample=s)
    snap.metrics.tsse(fragments,GTF,n_jobs=1)
    fobs=fragments.obs[:].to_pandas();fobs.index=names
    for col in ['tsse','n_fragment','frac_dup','frac_mito']:
        d[col]=fobs[col].reindex(d.index)
    d['pass_qc']=d.primary_basic & ~d.predicted_doublet & (d.tsse>=CONFIG['min_tsse'])
    d.to_csv(REPORT/f'{s}_qc.csv.gz')
    status('recount_common_peaks',sample=s,cells=len(names))
    peakpath=OUT/f'{s}_atac_common.h5ad'
    if peakpath.exists(): peakpath.unlink()
    peaks=snap.pp.make_peak_matrix(fragments,peak_file=OUT/'common_peaks.bed',file=peakpath,counting_strategy='paired-insertion',chunk_size=250)
    assert list(peaks.obs_names)==names
    peaks.close();fragments.close()
    sources={n:dict(path=str((raw/n).resolve()),bytes=(raw/n).stat().st_size,mtime_ns=(raw/n).stat().st_mtime_ns) for n in ['filtered_feature_bc_matrix.h5','atac_fragments.tsv.gz','per_barcode_metrics.csv','atac_peaks.bed']}
    for n in ['filtered_feature_bc_matrix.h5','per_barcode_metrics.csv','atac_peaks.bed']: sources[n]['sha256']=sha(raw/n)
    write_json(done,dict(sample=s,sources=sources,raw_cells=len(d),permissive=int(d.permissive.sum()),basic=int(d.primary_basic.sum()),retained=int(d.pass_qc.sum()),fragment_count_agreement=float((count_diff==0).mean()),raw_recount_exact=True,source_summary_difference_max=int(abs(source_difference).max()),excluded_contig_fragments=int((audit.source_all-audit.source_included).sum()),seed=SEED,config_sha256=sha(ROOT/'configs/step1.json')))
    status('sample_complete',sample=s,retained=int(d.pass_qc.sum()))

if __name__=='__main__':
    assert OUT.is_dir(), 'Create the external output link first'
    (OUT/'tmp').mkdir(exist_ok=True)
    if not (OUT/'common_peaks.bed').exists(): common_peaks()
    for sample in CONFIG['samples']: prepare(sample)
    status('prepare_complete')

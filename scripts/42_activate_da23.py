"""Materialize the DA2+DA3 project cohort; DA1 remains only in source/audit files."""
import sys,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from step1_common import *
import anndata as ad,numpy as np,pandas as pd


def main():
    assert Path('/HOUND_DATA/mouse').is_dir()
    source=ROOT/'data/processed/selection_v2';audit=REPORT/'selection_v2/cca_audit'
    target=ROOT/'data/processed/da23_v1';storage=source.resolve().parent/'da23_v1'
    storage.mkdir(exist_ok=True)
    if not target.exists():target.symlink_to(storage,target_is_directory=True)
    assert target.resolve()==storage
    report=REPORT/'da23_v1';report.mkdir(exist_ok=True)
    q=pd.read_csv(REPORT/'selection_v2/qc_decisions.csv.gz',index_col=0)
    active=q[q['sample'].isin(['da2','da3'])&q.sims_keep]
    assert len(active)==11044 and set(active['sample'])=={'da2','da3'}
    decision=q[['sample','sims_keep','qc_reason']].copy()
    decision['project_status']=np.where(decision['sample'].eq('da1'),'Excluded sample: DA1',
                                       np.where(decision.sims_keep,'Active RNA review','Excluded by RNA QC'))
    decision.to_csv(report/'source_cell_accounting.csv.gz')
    columns=['sample','barcode','rna_counts','rna_genes','pct_mt','atac_fragments','frip','tsse',
             'UMIs_per_gene','ratio_outlier','mitochondrial_outlier','sims_keep','qc_reason']
    a=ad.read_h5ad(source/'rna_counts.h5ad');a=a[active.index].copy()
    a.obs=active[[c for c in columns if c in active]].copy()
    assert np.array_equal(np.asarray(a.X.sum(1)).ravel(),a.obs.rna_counts.to_numpy())
    assert np.array_equal(np.asarray((a.X>0).sum(1)).ravel(),a.obs.rna_genes.to_numpy())
    a.write_h5ad(target/'rna_counts.h5ad',compression='gzip')
    m=pd.read_csv(audit/'da23_metadata.csv',index_col=0).loc[active.index]
    metadata=a.obs.copy()
    for seed in [42,123,2026]:metadata[f'cca_1.2_{seed}']=m[f'da23_cca_{seed}']
    metadata.to_csv(report/'metadata.csv')
    for filename,destination in [('umap_da23_cca.csv','umap.csv'),('da23_cca.csv','cca.csv')]:
        z=pd.read_csv(audit/filename,index_col=0).loc[active.index];z.to_csv(report/destination)
    for sample in ['da2','da3']:
        for suffix in ['csv','json']:
            path=REPORT/f'selection_v2/{sample}_scrublet.{suffix}'
            shutil.copyfile(path,report/path.name)
    for filename in ['da23_sct_pca.rds','da23_cca.rds']:
        link=target/filename
        if not link.exists():link.symlink_to(source.resolve()/filename)
    pd.crosstab(decision['sample'],decision.project_status).to_csv(report/'sample_accounting.csv')
    write_json(report/'cohort_manifest.json',dict(active_samples=['da2','da3'],excluded_samples=['da1'],
        exclusion_scope='all downstream analyses, feature selection, model fitting and evaluation',
        source_called=29850,sample_excluded=18513,RNA_QC_excluded=293,active_RNA_review=11044,
        by_sample=active['sample'].value_counts().to_dict(),raw_counts_preserved=True,
        SCT_PCA_CCA_refitted_without_DA1=True,atac_peak_set='pending DA2+DA3-only rebuild; legacy all-sample peaks are not active',
        minimum_RNA_information='pending explicit eligibility decision',identity='cluster review pending'))
    assert 18513+293+len(active)==len(q)
    print('Active cohort: DA2 3,863; DA3 7,181. DA1 excluded project-wide. Raw inputs preserved.')


if __name__=='__main__':main()

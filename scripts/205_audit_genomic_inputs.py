"""Audit RNA gene exclusion and cached DNA contexts before genomic refitting."""
from pathlib import Path
import hashlib,json,re
import anndata as ad
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'data/processed/baseline_v2/borzoi_v1'
OUT=ROOT/'cache/genomic_input_audit_v1'


def overlaps(query,regions,start='start',end='end'):
    """Any half-open overlap, including nested or overlapping reference intervals."""
    result=np.zeros(len(query),dtype=bool)
    for chrom,positions in query.groupby('chrom',sort=False).indices.items():
        ref=regions[regions.chrom.eq(chrom)].sort_values('start')
        if ref.empty:continue
        starts=ref.start.to_numpy();ends=np.maximum.accumulate(ref.end.to_numpy())
        q=query.iloc[positions];idx=np.searchsorted(starts,q[end].to_numpy(),side='left')-1
        result[positions]=(idx>=0)&(ends[np.maximum(idx,0)]>q[start].to_numpy())
    return result


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    bedpath=ROOT/'vendor/borzoi_splits/sequences_mouse.bed.gz'
    bed=pd.read_csv(bedpath,sep='\t',names=['chrom','start','end','fold'])
    held=bed[bed.fold.isin(['fold3','fold4'])]
    gtf=ROOT/'data/reference/gencode.vM25.annotation.gtf';rows=[]
    with gtf.open() as f:
        for line in f:
            if line.startswith('#'):continue
            p=line.rstrip().split('\t')
            if p[2]!='gene':continue
            gid=re.search(r'gene_id "([^"]+)"',p[8]).group(1).split('.')[0]
            rows.append((gid,p[0],int(p[3])-1,int(p[4])))
    genes=pd.DataFrame(rows,columns=['gene_id','chrom','start','end'])
    assert genes.gene_id.is_unique
    rawpath=ROOT/'data/processed/da23_v1/da23_selected_v2/rna_counts.h5ad'
    raw=ad.read_h5ad(rawpath,backed='r');var=raw.var.copy();raw.file.close()
    var['gene_id']=var.gene_ids.str.split('.').str[0];var['gene']=var.index
    panel=var[['gene','gene_id']].merge(genes,on='gene_id',how='left',validate='many_to_one')
    panel['excluded_heldout_overlap']=overlaps(panel,held)
    panel['missing_coordinate']=panel.chrom.isna()
    panel['eligible']=~(panel.excluded_heldout_overlap|panel.missing_coordinate)
    panel.to_csv(OUT/'rna_gene_mask.csv.gz',index=False)
    summary={'status':'input_audit_only','folds':{'test':'fold3','validation':'fold4'},
        'fold_source':'https://github.com/calico/borzoi#model-availability',
        'scope':'Official released-model fold assignment applied to mouse BED; target support and context exclusions must be finalized before fitting.',
        'gene_policy':'Exclude full GENCODE gene-body overlap with validation/test intervals; exclude unmatched coordinates. Recompute normalization from allowed genes before HVG selection and fitting.',
        'input_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [bedpath,gtf,rawpath,Path(__file__)]},
        'rna_genes':len(panel),'heldout_overlap':int(panel.excluded_heldout_overlap.sum()),
        'missing_coordinate':int(panel.missing_coordinate.sum()),'eligible':int(panel.eligible.sum()),'existing_program_panels':{},'peak_caches':{}}
    for name,folder in [('pooled',BASE/'rna_pooled_v1'),('da2',BASE/'rna_programs_v1/da2_42'),('da3',BASE/'rna_programs_v1/da3_42')]:
        path=folder/'counts.h5ad'
        if not path.exists():continue
        a=ad.read_h5ad(path,backed='r');names=a.var_names.to_list();a.file.close()
        part=panel.set_index('gene').loc[names]
        summary['existing_program_panels'][name]={'genes':len(part),'excluded':int((~part.eligible).sum()),'eligible':int(part.eligible.sum())}
    for run in ['da2_42','da3_42']:
        path=BASE/f'{run}_peak_windows.csv.gz';q=pd.read_csv(path)
        tags=[]
        for fold in sorted(bed.fold.unique()):tags.append(overlaps(q,bed[bed.fold.eq(fold)]))
        hits=np.column_stack(tags);n=hits.sum(1);q['fold']='unassigned'
        folds=np.array(sorted(bed.fold.unique()))
        q.loc[n==1,'fold']=folds[hits[n==1].argmax(1)];q.loc[n>1,'fold']='ambiguous'
        q['context_overlaps_other_partition']=False
        for group,foldset in [('train',['fold0','fold1','fold2','fold5','fold6','fold7']),('validation',['fold4']),('test',['fold3'])]:
            mask=q.fold.isin(foldset)
            q.loc[mask,'context_overlaps_other_partition']=overlaps(q[mask],bed[~bed.fold.isin(foldset)],'input_start','input_end')
        q.to_csv(OUT/f'{run}_context_audit.csv.gz',index=False)
        summary['peak_caches'][run]={'total':len(q),'fold_counts':q.fold.value_counts().to_dict(),
            'context_cross_partition':int(q.context_overlaps_other_partition.sum()),'source_sha256':sha(path)}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


def show():
    import matplotlib.pyplot as plt
    from IPython.display import display,Markdown
    path=OUT/'summary.json'
    if not path.exists():
        display(Markdown('Genomic input audit pending.'));return
    report=json.loads(path.read_text());panels=report['existing_program_panels']
    table=pd.DataFrame(panels).T.rename(index={'pooled':'Pooled cells','da2':'DA2 fitting','da3':'DA3 fitting'})
    with plt.rc_context({'font.size':13,'axes.titlesize':15}):
        fig,ax=plt.subplots(figsize=(9,4),layout='constrained')
        table[['eligible','excluded']].plot.barh(stacked=True,ax=ax,color=['#0072b2','#d55e00'])
        for bars in ax.containers:ax.bar_label(bars,label_type='center',color='white',fmt='%d',fontsize=12)
        ax.set(xlabel='RNA genes in the existing program input panel',ylabel='',title='Genomic masking changes every factor input panel')
        ax.legend(['Eligible under proposed mask','Excluded'],loc='upper center',bbox_to_anchor=(.5,-.2),ncol=2,frameon=False)
        fig.savefig(OUT/'gene_input_retention.pdf',bbox_inches='tight');display(fig);plt.close(fig)
    # Counts and excluded fractions are reported in the generated table.


if __name__=='__main__':main()

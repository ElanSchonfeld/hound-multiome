"""Stream GTF transcript fields, then reproduce the recorded Signac TSS-collapse rule."""
from pathlib import Path
import subprocess,re,csv
ROOT=Path(__file__).resolve().parents[1];target=ROOT/'reports/step1/atac_v1/protein_coding_transcripts.tsv'
target.parent.mkdir(parents=True,exist_ok=True)
with (ROOT/'data/reference/gencode.vM25.annotation.gtf').open() as source,target.open('w') as out:
    w=csv.writer(out,delimiter='\t');w.writerow(['seqnames','start','end','strand','gene_id','gene_name','gene_biotype'])
    for line in source:
        if line.startswith('#'):continue
        f=line.split('\t')
        if f[2]!='transcript' or 'gene_type "protein_coding";' not in f[8]:continue
        attr=dict(re.findall(r'(\w+) "([^"]*)"',f[8]))
        w.writerow([f[0],f[3],f[4],f[6],attr['gene_id'],attr['gene_name'],attr['gene_type']])
import pandas as pd,json
x=pd.read_csv(target,sep='\t');x=x[x.seqnames.isin([f'chr{i}' for i in range(1,20)]+['chrX','chrY'])]
g=x.groupby('gene_id',sort=False)
assert g.seqnames.nunique().max()==1 and g.strand.nunique().max()==1
# Signac CollapseToLongestTranscript actually takes min(start), max(end) per gene.
y=g.agg(chr=('seqnames','first'),start=('start','min'),end=('end','max'),strand=('strand','first'))
pos=y.start.where(y.strand.eq('+'),y.end).astype(int)
bed=pd.DataFrame({'chr':y.chr,'start':pos-1,'end':pos,'gene':y.index,'score':0,'strand':y.strand})
bed.to_csv(target.parent/'protein_coding_tss.bed',sep='\t',header=False,index=False)
(target.parent/'tss_reference.txt').write_text(f"TSS positions {len(bed)}\nGENCODE vM25 protein-coding gene extents; chr1-19,X,Y; 0-based BED\n")
(target.parent/'tss_reference_method.json').write_text(json.dumps({'method':'Exact recorded Signac GetTSSPositions/CollapseToLongestTranscript rule: protein coding, per-gene min transcript start/max transcript end, strand-aware 1bp TSS; convert to BED0.','implementation':'pandas groupby after repeated R GenomicRanges path segfaults; source functions retained in cache/signac_tss_positions.txt and signac_collapse.txt','n_tss':len(bed)},indent=2)+'\n')
print('Prepared',len(bed),'TSS positions')

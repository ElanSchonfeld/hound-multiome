"""Count each fragment overlapping the mm10 blacklist once; no filtering."""
from pathlib import Path
import subprocess,collections
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'reports/step1/atac_v1';OUT=ROOT/'data/processed/atac_v1'
a=pd.read_csv(ROOT/'reports/step1/da23_annotated_v1/annotations_primary.csv.gz',index_col=0)
for s in ['da2','da3']:
    result=R/f'{s}_blacklist_counts.csv'
    if result.exists():continue
    p=subprocess.Popen(['/HOUND_BIN/bedtools','intersect','-u','-a',str(OUT/f'{s}_primary_fragments.tsv.gz'),'-b',str(ROOT/'data/reference/mm10-blacklist.v2.bed.gz')],stdout=subprocess.PIPE,text=True)
    counts=collections.Counter()
    for line in p.stdout:
        if not line.startswith('#'):counts[line.split('\t')[3]]+=1
    assert p.wait()==0
    v=a.loc[a['sample'].eq(s),'barcode'].map(counts).fillna(0).astype(int);v.name='blacklist_fragments';v.to_csv(result)
    print(s,'blacklist',int(v.sum()),flush=True)

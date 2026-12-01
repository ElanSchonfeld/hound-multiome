"""Subset raw fragments by the frozen primary manifest; no additional QC filter."""
from pathlib import Path
import subprocess,pandas as pd,json
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'data/processed/atac_v1';R=ROOT/'reports/step1/atac_v1'
a=pd.read_csv(ROOT/'reports/step1/da23_annotated_v1/annotations_primary.csv.gz',index_col=0)
exe=ROOT/'cache/fragtk/bin/fragtk';binpath=Path('/HOUND_BIN')
for s in ['da2','da3']:
    target=OUT/f'{s}_primary_fragments.tsv.gz'
    whitelist=R/f'{s}_primary_barcodes.txt';whitelist.write_text('\n'.join(a.loc[a['sample'].eq(s),'barcode'])+'\n')
    if not target.exists():
        print('Filtering',s,flush=True);tmp=target.with_suffix('.pending.gz')
        with tmp.open('wb') as out:
            p=subprocess.Popen([str(exe),'filter','-f',str(ROOT/'data/raw'/s/'atac_fragments.tsv.gz'),'-c',str(whitelist)],stdout=subprocess.PIPE)
            q=subprocess.run([str(binpath/'bgzip'),'-@','2','-c'],stdin=p.stdout,stdout=out);p.stdout.close();status=p.wait()
            assert status==0 and q.returncode==0
        tmp.replace(target)
    subprocess.run([str(binpath/'tabix'),'-f','-p','bed',str(target)],check=True)
    print('Ready',s,target.stat().st_size,flush=True)

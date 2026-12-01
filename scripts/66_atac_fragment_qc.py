"""Fresh all-primary-cell QC with the fragtk backend used by Signac ATACqc."""
from pathlib import Path
import subprocess,json,hashlib
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'reports/step1/atac_v1';OUT=ROOT/'data/processed/atac_v1'
a=pd.read_csv(ROOT/'reports/step1/da23_annotated_v1/annotations_primary.csv.gz',index_col=0)
exe=ROOT/'cache/fragtk/bin/fragtk';bed=R/'protein_coding_tss.bed'
assert bed.is_file()
for sample in ['da2','da3']:
    cells=a.loc[a['sample'].eq(sample),'barcode'];assert cells.is_unique
    whitelist=R/f'{sample}_primary_barcodes.txt';whitelist.write_text('\n'.join(cells)+'\n')
    raw=ROOT/'data/raw'/sample/'atac_fragments.tsv.gz';out=R/f'{sample}_fragtk_qc.tsv.gz'
    if not out.exists():
        print('QC',sample,flush=True)
        subprocess.run([str(exe),'qc','--fragments',str(raw),'--bed',str(bed),'--cells',str(whitelist),'--outfile',str(out)],check=True)
    q=pd.read_csv(out,sep='\t',index_col=0)
    assert set(q.index)==set(cells),(sample,'fragment barcode mismatch')
    print(sample,'all primary barcodes present',len(q),flush=True)
frames=[]
for sample in ['da2','da3']:
    q=pd.read_csv(R/f'{sample}_fragtk_qc.tsv.gz',sep='\t',index_col=0);q.index=sample+':'+q.index;frames.append(q)
q=pd.concat(frames).loc[a.index];q=q.add_prefix('fragtk_');m=a.join(q)
m['TSS_background_floored']=m.fragtk_TSS_flank.lt(20)
m['TSS_previous_missing']=m.tsse.isna()
m['TSS_status']='measured';m.loc[~m.fragtk_TSS_enrichment.notna(),'TSS_status']='uncomputable'
m.to_csv(R/'all_primary_qc.csv.gz')
audit={'cells':len(m),'recovered_previous_missing':int((m.TSS_previous_missing&m.fragtk_TSS_enrichment.notna()).sum()),'missing_new':int(m.fragtk_TSS_enrichment.isna().sum()),'fragtk_version':subprocess.check_output([str(exe),'--version'],text=True).strip(),'reference_bed_sha256':hashlib.sha256(bed.read_bytes()).hexdigest(),'method':'Signac 1.17.1 ATACqc backend fragtk 1.7.0; direct argument-list invocation avoids wrapper shell quoting and ensures BED 0-based export. Protein-coding gene-extent TSS from GENCODE vM25, chr1-19,X,Y. All primary cells.','TSS_definition':'central 100bp mean insertion depth / mean depth in 100bp flanks at +/-2000bp; denominator floor 0.1 insertion/base; floor flag retained. Distinct from earlier SnapATAC2 score.','thresholds':'none applied','old_vs_new_Spearman':float(m[['tsse','fragtk_TSS_enrichment']].corr(method='spearman').iloc[0,1])}
(R/'qc_manifest.json').write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps(audit,indent=2))

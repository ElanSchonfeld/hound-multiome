"""Doublet exclusion v2: the final genotype calls for BOTH libraries replace qc_doublets_v1."""
from pathlib import Path
import hashlib
import pandas as pd

DATA = Path('/HOUND_DATA')
V1 = DATA / 'mouse/adult/mcgill_multiome/cleanstart/qc_doublets_v1/doublets.tsv'
OUT = DATA / 'mouse/adult/mcgill_multiome/cleanstart/qc_doublets_v2/doublets.tsv'
CALLS = {'da2': DATA / '_caches/demux_da2_full/final_dispositions_v2.tsv',
         'da3': DATA / '_caches/demux_joint/final_dispositions_v2_equalmix.tsv'}


def main():
    assert DATA.is_dir(), 'external volume not mounted'
    v1 = pd.read_csv(V1, sep='\t', index_col=0)
    calls = []
    for lib, f in CALLS.items():
        d = pd.read_csv(f, sep='\t')
        d.index = lib + ':' + d.barcode
        calls.append(d)
    calls = pd.concat(calls).reindex(v1.index)
    assert calls.disposition.notna().all(), 'final calls must cover every analysis nucleus'
    out = v1[['barcode', 'sample', 'split', 'primary_subtype']].copy()
    out['tier_v1'] = v1.tier
    out['tier'] = calls.disposition.eq('DOUBLET').map({True: 'genotype_supported', False: 'none'})
    out['tier_source'] = 'final genotype demux (307 DA3 equal-mix, 309 DA2)'
    out['genotype_disposition'] = calls.disposition
    out['animal'] = calls.animal
    out['doublet_prob'] = calls.doublet_prob
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, sep='\t')
    print(pd.crosstab([out['sample'], out.tier], out.split, margins=True).to_string())
    print('sha256', hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()

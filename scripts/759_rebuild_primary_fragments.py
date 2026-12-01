"""Rebuild atac_v1/{da2,da3}_primary_fragments.tsv.gz (+ .tbi) from the raw Cell Ranger ARC fragments."""
from pathlib import Path
import argparse, gzip, json
import numpy as np
import pandas as pd
import pysam
import snapatac2 as snap

ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); a = ap.parse_args()
MM = Path(a.data) / 'mouse/adult'; CS = MM / 'mcgill_multiome/cleanstart'
RAW = {'da2': MM / 'gaertner_elife/atac/ATAC/mcgill/2mo8Da-2/atac_fragments.tsv.gz',
       'da3': MM / 'mcgill_multiome/2mo8Da-3/2mo8Da-3/atac_fragments.tsv.gz'}
OUT = CS / 'atac_v1'; OUT.mkdir(exist_ok=True)
cells = pd.read_csv(CS / 'baseline_v2/da2_42/cells.csv')
res = {}
for s, raw in RAW.items():
    c = cells[cells['sample'].eq(s)].set_index('barcode')
    keep = set(c.index); n = dict.fromkeys(keep, 0)
    plain = OUT / f'{s}_primary_fragments.tsv'; target = OUT / f'{s}_primary_fragments.tsv.gz'
    if not target.exists():
        with gzip.open(raw, 'rt') as i, open(plain, 'w') as o:
            for line in i:
                if line[0] == '#':
                    continue
                b = line.split('\t', 4)[3]
                if b in keep:
                    o.write(line); n[b] += 1
        pysam.tabix_index(str(plain), preset='bed', force=True)       # bgzips to target, writes target.tbi, removes plain
    else:
        with gzip.open(target, 'rt') as i:
            for line in i:
                n[line.split('\t', 4)[3]] += 1
    got = pd.Series(n).reindex(c.index)
    h5 = snap.read(CS / f'rebuild_753/{s}_snap_fragments.h5ad', backed='r')
    q = h5.obs[:].to_pandas(); q.index = h5.obs_names; h5.close()
    sn = q['n_fragment'].reindex(c.index)
    res[s] = dict(nuclei=len(c), lines=int(got.sum()),
                  match_atac_fragments=int((got == c.atac_fragments).sum()),
                  match_fragtk_total=int((got == c.fragtk_total_fragments).sum()),
                  match_snap_unique=int((sn == c.snap_unique_fragments).sum()),
                  bytes=target.stat().st_size, tbi=Path(str(target) + '.tbi').exists())
    assert res[s]['match_fragtk_total'] == len(c) and res[s]['match_snap_unique'] == len(c)
    assert res[s]['tbi'], 'Tabix index missing'
(OUT / 'rebuild_759.json').write_text(json.dumps(res, indent=2) + '\n'); print(json.dumps(res, indent=2))

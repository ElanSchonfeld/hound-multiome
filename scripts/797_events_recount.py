"""Recount fragment overlap on training and validation peaks. Sort fragments within nucleus and peak, merge adjacent ends within one base, and verify the independent fragment tally."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd
import pysam
from scipy import sparse

TOL = 1          # bp, as script 795


def run(a):
    data = Path(a.data); CS = data / 'mouse/adult/mcgill_multiome/cleanstart'; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ids = np.load(a.prepared, allow_pickle=True)['cell_ids'].astype(str); row = {c: i for i, c in enumerate(ids)}; n = len(ids)
    man = pd.read_csv(CS / 'baseline_v2/borzoi_v1/rna_genomic_v1/peak_manifest.csv.gz')
    man = man[(man.cache_run == 'da2_42') & man.eligible]
    cells = pd.read_csv(CS / 'baseline_v2/da2_42/cells.csv', index_col=0)
    rows = cells.index.get_indexer(pd.Index(ids)); assert (rows >= 0).all()
    full = sparse.load_npz(CS / 'baseline_v2/da2_42/counts.npz').tocsr()[rows].tocsc()
    samples = sorted({c.split(':')[0] for c in ids})
    tabix = {s: pysam.TabixFile(str(CS / 'atac_v1' / f'{s}_primary_fragments.tsv.gz')) for s in samples}
    report = dict(nuclei=n, tolerance_bp=TOL, splits={})
    for split in ['train', 'validation']:
        m = man[man.genomic_split == split].reset_index(drop=True)
        if a.limit:
            m = m.iloc[:a.limit]
        I, J, F, E = [], [], [], []
        for j, (chrom, ps, pe) in enumerate(zip(m.chrom, m.start, m.end)):
            by = {}
            for s in samples:
                for line in tabix[s].fetch(chrom, ps, pe):
                    f = line.split('\t', 4); i = row.get(f'{s}:{f[3]}')
                    if i is not None and int(f[1]) < pe and int(f[2]) > ps:
                        by.setdefault(i, []).append((int(f[1]), int(f[2])))
            for i, fr in by.items():
                fr.sort(); ev = 1 + sum(abs(b[0] - x[1]) > TOL for x, b in zip(fr, fr[1:]))
                I.append(i); J.append(j); F.append(len(fr)); E.append(ev)
            if j % 20000 == 0:
                print(split, 'peak', j, flush=True)
        shape = (n, len(m)); rec = sparse.csr_matrix((F, (I, J)), shape=shape, dtype=np.int32); ev = sparse.csr_matrix((E, (I, J)), shape=shape, dtype=np.int32)
        stored = full[:, m.cache_row.to_numpy()].tocsr()
        differing = int((rec != stored).nnz); assert differing == 0, f'{split}: recount differs from the stored matrix in {differing} entries'
        sparse.save_npz(out / f'recount_{split}.npz', rec); sparse.save_npz(out / f'events_{split}.npz', ev)
        m[['peak', 'chrom', 'start', 'end', 'cache_row', 'window_id']].to_csv(out / f'peaks_{split}.csv.gz', index=False)
        report['splits'][split] = dict(peaks=len(m), fragments=int(rec.sum()), events=int(ev.sum()), entries=int(rec.nnz), entries_changed=int((rec != ev).nnz),
                                       recount_equals_stored=True, repeat_pairs=dict(before=int(rec.multiply(rec - sparse.csr_matrix(rec.shape, dtype=np.int32)).sum() - rec.sum()),
                                                                                    after=int(ev.multiply(ev).sum() - ev.sum())))
        print('SPLIT', split, json.dumps(report['splits'][split]), flush=True)
    report['code'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (out / 'events_recount.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True); p.add_argument('--prepared', required=True); p.add_argument('--out', required=True)
    p.add_argument('--limit', type=int, default=0)
    run(p.parse_args())

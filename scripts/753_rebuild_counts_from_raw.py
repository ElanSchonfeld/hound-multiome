"""Count Cell Ranger ARC fragments on manifest intervals for each whitelisted library. Join rows by sample and barcode and check any archived sparse matrix entry by entry."""
from pathlib import Path
import argparse, hashlib, json, os
os.environ.setdefault('RAYON_NUM_THREADS', '4')
import numpy as np
import pandas as pd
import snapatac2 as snap
from scipy import sparse

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()
D = Path(a.data); OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
MM = D / 'mouse/adult'
RAW = {'da2': MM / 'gaertner_elife/atac/ATAC/mcgill/2mo8Da-2/atac_fragments.tsv.gz',
       'da3': MM / 'mcgill_multiome/2mo8Da-3/2mo8Da-3/atac_fragments.tsv.gz'}
B2 = MM / 'mcgill_multiome/cleanstart/baseline_v2'
cells = pd.read_csv(B2 / 'da2_42/cells.csv')
reference = B2 / 'da2_42/counts.npz'
assert cells.cell_id.is_unique and len(cells) > 0

# peak intervals for every counts column, through cache_row
m = pd.read_csv(B2 / 'borzoi_v1/rna_genomic_v1/peak_manifest.csv.gz', usecols=['peak', 'chrom', 'start', 'end', 'cache_run', 'cache_row'])
m = m[m.cache_run.eq('da2_42')]          # the manifest also indexes the lost da3_42 matrix; its cache_rows are separate
per = m.groupby('cache_row').peak.nunique()
assert (per == 1).all(), 'a cache_row maps to two different intervals'
bed = m.drop_duplicates('cache_row').sort_values('cache_row').set_index('cache_row')
assert bed.index.tolist() == list(range(len(bed))), 'cache_row must be a contiguous zero-based column index'
bed[['chrom', 'start', 'end']].to_csv(OUT / 'columns.bed', sep='\t', header=False, index=False)

def fragment_key(path, barcodes):
    """Hash the compressed input and whitelist before reusing a per-library import."""
    fingerprint = hashlib.sha256()
    with path.open('rb') as reader:
        for block in iter(lambda: reader.read(2**20), b''):
            fingerprint.update(block)
    fingerprint.update(json.dumps([snap.__version__, 'mm10', barcodes]).encode())
    return fingerprint.hexdigest()


parts = []
for s in ['da2', 'da3']:
    bc = cells.loc[cells['sample'].eq(s), 'barcode'].tolist()
    h5 = OUT / f'{s}_snap_fragments.h5ad'
    signature = fragment_key(RAW[s], bc)
    stamp = h5.with_suffix('.sha256')
    if h5.is_file() and (not stamp.is_file() or stamp.read_text().strip() != signature):
        raise ValueError(f'Unverified or changed fragment cache: {h5}. Use a fresh output directory.')
    if not h5.exists():
        print('import', s, len(bc), flush=True)
        f = snap.pp.import_fragments(RAW[s], chrom_sizes=snap.genome.mm10, file=OUT / f'{s}_pending.h5ad', min_num_fragments=0,
                                     sorted_by_barcode=False, whitelist=bc, tempdir=OUT, n_jobs=1)
        f.close(); (OUT / f'{s}_pending.h5ad').replace(h5)
        stamp.write_text(signature + '\n')
    f = snap.read(h5, backed='r')
    assert set(f.obs_names) == set(bc), f'{s}: {len(set(bc) - set(f.obs_names))} whitelisted barcodes have no fragments'
    print('count', s, flush=True)
    c = snap.pp.make_peak_matrix(f, peak_file=OUT / 'columns.bed', counting_strategy='fragment', chunk_size=250)
    names = c.var_names.tolist()
    assert names == (bed.chrom + ':' + bed.start.astype(str) + '-' + bed.end.astype(str)).tolist()
    parts.append((s + ':' + pd.Index(c.obs_names), c.X.tocsr()))
    f.close()

order = parts[0][0].append(parts[1][0]).get_indexer(cells.cell_id)
assert (order >= 0).all()
X = sparse.vstack([p[1] for p in parts], format='csr')[order].astype(np.int32)
res = dict(shape=list(X.shape), total=int(X.sum()), snapatac2=snap.__version__,
           raw={k: str(v) for k, v in RAW.items()})
if reference.exists():
    old = sparse.load_npz(reference).tocsr()
    assert old.shape == X.shape and (X != old).nnz == 0, 'Recount differs from the archived matrix'
    res['archived_counts_identical'] = True
pending = OUT / 'counts.pending.npz'
sparse.save_npz(pending, X)
pending.replace(OUT / 'counts.npz')
(OUT / 'summary.json').write_text(json.dumps(res, indent=2) + '\n')
print(json.dumps(res, indent=2))

"""Recover the raw UMI matrix used by Figure 2 from the two Cell Ranger ARC H5 files."""
from pathlib import Path
import argparse
import h5py
import numpy as np
import pandas as pd
from scipy import sparse


def collect(cells, libraries):
    """Join barcodes within library, verify feature identity, then restore global nucleus order."""
    pieces, positions = [], []
    genes = None
    for sample, path in libraries.items():
        rows = np.flatnonzero(cells['sample'].eq(sample))
        if not len(rows):
            raise ValueError(f'No nuclei for {sample}')
        ids = cells.index[rows]
        if not all(i.startswith(sample + ':') for i in ids):
            raise ValueError(f'Nucleus prefix disagrees with library {sample}')
        with h5py.File(path) as f:
            g = f['matrix']
            bc = pd.Index(g['barcodes'].asstr()[:])
            idx = bc.get_indexer([i.split(':', 1)[1] for i in ids])
            if np.any(idx < 0):
                raise ValueError(f'Missing barcodes in {sample}')
            mask = g['features/feature_type'].asstr()[:] == 'Gene Expression'
            features = pd.DataFrame({k: g['features/' + k].asstr()[:][mask] for k in ('id', 'name')})
            if genes is not None and not features.equals(genes):
                raise ValueError('RNA feature IDs or names differ between libraries')
            genes = features
            x = sparse.csc_matrix((g['data'][:], g['indices'][:], g['indptr'][:]), shape=tuple(g['shape'][:]))
            pieces.append(x[:, idx][mask, :].T.tocsr())
            positions.extend(rows)
    if sorted(positions) != list(range(len(cells))) or not cells.index.is_unique:
        raise ValueError('Library partition does not cover each nucleus exactly once')
    counts = sparse.vstack(pieces, format='csr')[np.argsort(positions)]
    counts.eliminate_zeros()
    np.testing.assert_array_equal(np.asarray(counts.sum(1)).ravel(), cells.rna_counts)
    np.testing.assert_array_equal(counts.getnnz(axis=1), cells.rna_genes)
    return counts, genes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['data', 'prepared', 'cells', 'out']:
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    with np.load(a.prepared, allow_pickle=True) as prep:
        ids = prep['cell_ids'].astype(str)
    cells = pd.read_csv(a.cells, index_col=0).loc[ids]
    libraries = {'da2': a.data / 'mouse/adult/gaertner_elife/atac/ATAC/mcgill/2mo8Da-2/filtered_feature_bc_matrix.h5',
                 'da3': a.data / 'mouse/adult/mcgill_multiome/2mo8Da-3/2mo8Da-3/filtered_feature_bc_matrix.h5'}
    counts, genes = collect(cells, libraries)
    a.out.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(a.out / 'rna_counts.npz', counts)
    genes.to_csv(a.out / 'genes.csv.gz', index=False)


if __name__ == '__main__':
    main()

"""Export raw RNA to standard 10x HDF5 for Seurat annotation comparison."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from step1_common import *
import anndata as ad
import numpy as np
import h5py


def export(a, name, counts):
    assert np.all(counts.data >= 0) and np.all(counts.data == np.floor(counts.data))
    matrix = counts.T.tocsc()
    with h5py.File(OUT / f'{name}_counts.h5', 'w') as handle:
        g = handle.create_group('matrix')
        for key, value in dict(data=matrix.data, indices=matrix.indices,
                               indptr=matrix.indptr, shape=matrix.shape).items():
            g.create_dataset(key, data=value)
        g.create_dataset('barcodes', data=np.asarray(a.obs_names, dtype='S'))
        f = g.create_group('features')
        for key, value in dict(id=a.var_names, name=a.var_names,
                               feature_type=['Gene Expression']*a.n_vars,
                               genome=['mm10']*a.n_vars).items():
            f.create_dataset(key, data=np.asarray(value, dtype='S'))
    a.obs.to_csv(OUT / f'{name}_metadata.csv')


if __name__ == '__main__':
    ref = ad.read_h5ad(REFERENCE, backed='r')
    controls = ref[ref.obs.group.astype(str).eq('control')].to_memory()
    ref.file.close()
    export(controls, 'reference', controls.X)
    del controls
    query = ad.read_h5ad(OUT / 'rna.h5ad')
    # Retain every feature in the normalization denominator. Ambiguous symbols
    # get stable gene IDs and cannot match a symbol in reference transfer.
    symbols = query.var.gene_symbol.astype(str).copy()
    ambiguous = symbols.duplicated(keep=False)
    symbols.loc[ambiguous] = query.var_names[ambiguous]
    query.var_names = symbols
    assert query.var_names.is_unique
    export(query, 'query', query.layers['counts'])
    write_json(REPORT / 'annotation_export.json', {'query_cells':query.n_obs,
        'genes':query.n_vars, 'ambiguous_symbols_kept_as_ids':int(ambiguous.sum()),
        'representation':'raw integer RNA counts, full gene denominator retained'})

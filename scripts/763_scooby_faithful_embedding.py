"""Scooby's cell embedding for our nuclei, following its notebook cell by cell (analyze_neurips_anndata.ipynb)."""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
import scipy.sparse
import anndata as ad
import scanpy as sc
import pyranges as pr
import scvi
import torch


def main(config, data, variant):
    cfg = json.loads(config.read_text()); D = Path(data)
    assert variant in cfg['variants']
    out = D / cfg['output'] / variant; out.mkdir(parents=True, exist_ok=True)
    scvi.settings.seed = cfg['seed']
    q = np.load(D / cfg['prepared'], allow_pickle=True)
    cell_ids = pd.Index(q['cell_ids'].astype(str)); fit, val = q['fit'], q['val']
    sample_of = cell_ids.str.split(':').str[0]; barcode_of = cell_ids.str.split(':').str[1]

    # ---- RNA counts, Cell Ranger ARC filtered matrix, gene symbols
    parts = []
    for sample, folder in cfg['samples'].items():
        a = sc.read_10x_h5(D / folder / 'filtered_feature_bc_matrix.h5', gex_only=False)
        a = a[:, a.var.feature_types == 'Gene Expression'].copy(); a.var_names_make_unique()
        want = barcode_of[sample_of == sample]
        assert pd.Index(want).isin(a.obs_names).all(), f'{sample}: nuclei missing from the filtered matrix'
        a = a[want].copy(); a.obs_names = sample + ':' + a.obs_names.astype(str); parts.append(a)
    rna = ad.concat(parts, join='inner')[cell_ids].copy()
    rna.var['feature_types'] = 'GEX'

    # ---- ATAC fragment counts on the shared peak set
    base = D / cfg['baseline']
    order = pd.read_csv(base / cfg['cache_run'] / 'cells.csv', index_col=0).index
    rows = order.get_indexer(cell_ids); assert (rows >= 0).all()
    counts = scipy.sparse.load_npz(base / cfg['cache_run'] / 'counts.npz').tocsr()[rows]
    man = pd.read_csv(base / 'borzoi_v1/rna_genomic_v1/peak_manifest.csv.gz', usecols=['peak', 'chrom', 'start', 'end', 'cache_run', 'cache_row'])
    man = man[man.cache_run == cfg['cache_run']].drop_duplicates('cache_row').sort_values('cache_row')
    assert man.cache_row.tolist() == list(range(counts.shape[1]))
    atac = ad.AnnData(counts.astype(np.float32), obs=pd.DataFrame(index=cell_ids), var=pd.DataFrame(index=man.peak.to_numpy()))
    atac.var['feature_types'] = 'ATAC'
    atac.var['Chromosome'], atac.var['Start'], atac.var['End'] = man.chrom.to_numpy(), man.start.to_numpy(), man.end.to_numpy()
    atac.var['peak_name'] = atac.var_names

    # ---- genes and peaks in the validation and test folds
    sequences = pr.read_bed(str(D / cfg['output'] / cfg['sequences']))
    s_val = sequences[sequences.Name.isin([cfg['val_fold']])]; s_test = sequences[sequences.Name.isin([cfg['test_fold']])]
    s_train = sequences[~sequences.Name.isin([cfg['val_fold'], cfg['test_fold']])]
    gtf = pr.read_gtf(str(D / cfg['gtf']))
    genes = pr.PyRanges(gtf[gtf.Feature == 'gene'].df)
    val_genes = genes.overlap(s_val).overlap(s_train, invert=True)
    test_genes = genes.overlap(s_test).overlap(s_train, invert=True).overlap(s_val, invert=True)
    held_genes = set()
    for g in (val_genes, test_genes):
        g = g.df.drop_duplicates(subset='gene_name'); g = g[g.Chromosome.astype(str).str.contains('chr')]
        held_genes |= set(g.gene_name[g.gene_name.isin(rna.var_names)])
    peaks = pr.PyRanges(atac.var[['Chromosome', 'Start', 'End', 'peak_name']])
    val_peaks = peaks.overlap(s_val).overlap(s_train, invert=True)
    test_peaks = peaks.overlap(s_test).overlap(s_train, invert=True).overlap(s_val, invert=True)
    held_peaks = set(val_peaks.df.peak_name) | set(test_peaks.df.peak_name)
    rna_train = rna[:, ~rna.var_names.isin(held_genes)].copy()
    atac_train = atac[:, ~atac.var_names.isin(held_peaks)].copy()
    adata = ad.concat([rna_train, atac_train], axis=1)
    adata.obs['batch'] = pd.Categorical(sample_of.to_numpy())
    before = adata.shape
    sc.pp.filter_genes(adata, min_cells=int(adata.shape[0] * cfg['min_cell_fraction']))
    print('features', before, '->', adata.shape, 'held genes', len(held_genes), 'held peaks', len(held_peaks), flush=True)
    kept = pr.PyRanges(atac.var.loc[adata.var_names[adata.var.feature_types == 'ATAC'], ['Chromosome', 'Start', 'End']])
    leak = kept.overlap(s_val).overlap(s_train, invert=True)
    assert len(leak) == 0, 'a retained peak lies only in the validation fold'

    # ---- Poisson-MultiVI, default parameters
    train = adata if variant == 'all_cells' else adata[fit].copy()
    scvi.external.POISSONMULTIVI.setup_anndata(train, batch_key='batch')
    model = scvi.external.POISSONMULTIVI(train, n_genes=int((train.var['feature_types'] == 'GEX').sum()),
                                         n_regions=int((train.var['feature_types'] == 'ATAC').sum()), fully_paired=True)
    model.train(accelerator='gpu' if torch.cuda.is_available() else 'cpu', adversarial_mixing=False)
    model.save(str(out / 'poissonmultivi'), save_anndata=False, overwrite=True)
    if variant == 'all_cells':
        X = model.get_latent_representation()
    else:
        X = np.zeros((len(cell_ids), model.module.n_latent), np.float32)
        X[fit] = model.get_latent_representation()
        held = adata[val].copy(); scvi.external.POISSONMULTIVI.setup_anndata(held, batch_key='batch')
        X[val] = model.get_latent_representation(held)
    assert np.isfinite(X).all()
    emb = pd.DataFrame({'embedding': list(X.astype(np.float32)), 'obs_names': cell_ids})
    emb.to_parquet(out / 'embedding.pq')
    scipy.sparse.save_npz(out / 'no_neighbors.npz', scipy.sparse.csr_matrix((len(cell_ids), len(cell_ids))))
    weights = np.ones(len(cell_ids))
    if variant == 'heldout':
        weights[val] = 0
    np.save(out / 'cell_weights.npy', weights / weights.sum())
    (out / 'embedding_record.json').write_text(json.dumps(dict(
        variant=variant, cells=int(len(cell_ids)), fitted_on=int(len(train)), n_latent=int(X.shape[1]),
        genes=int((adata.var.feature_types == 'GEX').sum()), peaks=int((adata.var.feature_types == 'ATAC').sum()),
        held_genes=len(held_genes), held_peaks=len(held_peaks), scvi=scvi.__version__, config=cfg), indent=1))
    print('EMBEDDING_DONE', variant, X.shape, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--variant', required=True)
    main(**vars(p.parse_args()))

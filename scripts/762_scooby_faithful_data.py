"""Scooby's own training-data layout for our nuclei: stranded RNA coverage and ATAC insertions as SnapATAC2 AnnData."""
from pathlib import Path
import argparse, json
import pysam
import numpy as np
import pandas as pd
import scipy.sparse
import anndata as ad
import snapatac2_scooby as sp


def frags_to_insertions(data):
    """load_neurips_into_snapatac.ipynb (from scprinter): both ends of every paired fragment are insertions."""
    x = data.obsm['fragment_paired']
    insertion = scipy.sparse.csr_matrix(
        (np.ones(len(x.indices) * 2, dtype='uint16'), np.stack([x.indices, x.indices + x.data], axis=-1).reshape((-1)), x.indptr * 2),
        shape=x.shape)
    insertion.sort_indices(); insertion.sum_duplicates()
    data.obsm['insertion'] = insertion
    return data


def memory(a):
    """snapatac2-scooby 1.0.3 returns its own AnnData; the notebook's pandas-style edits need an in-memory anndata."""
    return a.to_memory() if hasattr(a, 'to_memory') else a


def main(config, data, threads):
    cfg = json.loads(config.read_text()); D = Path(data); out = D / cfg['output']
    (out / 'filtered_bam').mkdir(parents=True, exist_ok=True); (out / 'fragments').mkdir(exist_ok=True); (out / 'anndata').mkdir(exist_ok=True)
    q = np.load(D / cfg['prepared'], allow_pickle=True)
    cell_ids = pd.Index(q['cell_ids'].astype(str))
    sample_of = cell_ids.str.split(':').str[0]; barcode_of = cell_ids.str.split(':').str[1]
    chrom_sizes = getattr(sp.genome, cfg['genome'])

    for sample, folder in cfg['samples'].items():
        whitelist = barcode_of[sample_of == sample].tolist()
        assert len(whitelist) > 0
        # 1. filter the GEX BAM by tag
        bam = out / 'filtered_bam' / f'{sample}_tag.bam'
        if not bam.exists():
            pending = bam.with_suffix('.pending.bam'); pending.unlink(missing_ok=True)
            # subset-bam 1.1.0 reads the tag as a string and xf is an integer here, so it keeps nothing; same filter with samtools
            pysam.samtools.view('-b', '-@', str(threads), '-e', f"[{cfg['bam_tag']}]=={cfg['bam_tag_value']}", '-o', str(pending),
                                str(D / folder / 'gex_possorted_bam.bam'), catch_stdout=False)
            pending.replace(bam)
        print('filtered BAM', sample, bam.stat().st_size, flush=True)
        # 2. stranded fragment files, then one AnnData per strand
        frag = out / 'fragments' / f'{sample}.fragments.bed.gz'
        strands = {s: out / 'fragments' / f'{sample}.fragments.bed.{s}.gz' for s in ('plus', 'minus')}
        if not all(p.exists() for p in strands.values()):
            sp.pp.make_fragment_file(str(bam), output_file=str(frag), barcode_tag=cfg['barcode_tag'], umi_tag=cfg['umi_tag'], umi_regex=None,
                                     stranded=True, is_paired=False, shift_left=0, shift_right=0)
        for strand, path in strands.items():
            dest = out / 'anndata' / f'snapatac_{sample}_{strand}.h5ad'
            if dest.exists():
                continue
            a = sp.pp.import_fragments(str(path), chrom_sizes=chrom_sizes, min_num_fragments=0, n_jobs=threads, whitelist=whitelist)
            a = memory(a)
            assert a.obs_names.isin(whitelist).all()
            a.obs.index = sample + ':' + a.obs.index.astype(str)
            a.X = scipy.sparse.csr_matrix((a.obsm['fragment_single'].shape[0], 0))
            a.write(dest); print('RNA', sample, strand, a.shape, a.obsm['fragment_single'].nnz, flush=True)
        # 3. ATAC fragments to insertions
        dest = out / 'anndata' / f'snapatac_{sample}_atac.h5ad'
        if not dest.exists():
            a = sp.pp.import_fragments(str(D / folder / 'atac_fragments.tsv.gz'), chrom_sizes=chrom_sizes, min_num_fragments=0, n_jobs=threads,
                                  whitelist=whitelist, sorted_by_barcode=False)
            a = memory(a)
            assert a.obs_names.isin(whitelist).all()
            a.obs.index = sample + ':' + a.obs.index.astype(str)
            n_frag = int(a.obsm['fragment_paired'].nnz)
            a = frags_to_insertions(a)
            assert int(a.obsm['insertion'].sum()) == 2 * n_frag, 'insertions are not two per fragment'
            a.X = scipy.sparse.csr_matrix((a.obsm['insertion'].shape[0], 0))
            a.obsm.pop('fragment_paired')
            a.write(dest); print('ATAC', sample, a.shape, n_frag, 'fragments', flush=True)

    # 4. merge samples and reorder to one cell order
    record = {}
    for name in ('plus', 'minus', 'atac'):
        dest = out / f'snapatac_merged_{name}.h5ad'
        parts = [ad.read_h5ad(out / 'anndata' / f'snapatac_{s}_{name}.h5ad') for s in cfg['samples']]
        missing = cell_ids.difference(pd.Index(np.concatenate([p.obs_names for p in parts])))
        assert len(missing) == 0, f'{name}: {len(missing)} nuclei have no reads, e.g. {missing[:3].tolist()}'
        key = 'insertion' if name == 'atac' else 'fragment_single'
        # same result as their ad.concat, done by hand: anndata's concat builds a genome-length index per sample
        # for the obsm matrix (2.7e9 positions) and ran out of 64 GB
        obs = pd.concat([p.obs for p in parts]); order = obs.index.get_indexer(cell_ids)
        assert obs.index.is_unique and len({p.obsm[key].shape[1] for p in parts}) == 1
        m = ad.AnnData(X=scipy.sparse.csr_matrix((len(cell_ids), 0)), obs=obs.iloc[order])
        m.obsm[key] = scipy.sparse.vstack([p.obsm[key] for p in parts], format='csr')[order]
        m.uns = parts[0].uns.copy()                              # their notebook copies uns from the first sample
        assert m.obsm[key].nnz == sum(p.obsm[key].nnz for p in parts) or len(obs) > len(cell_ids)
        m.write(dest)
        record[name] = dict(cells=int(m.n_obs), entries=int(m.obsm[key].nnz), per_cell_median=float(np.median(np.diff(m.obsm[key].indptr))))
        assert (m.obs_names == cell_ids).all()
        print('MERGED', name, record[name], flush=True)
    (out / 'data_record.json').write_text(json.dumps(dict(record, cells=len(cell_ids), snapatac2_scooby=sp.__version__, config=cfg), indent=1))
    print('FAITHFUL_DATA_DONE', out, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--threads', type=int, default=8)
    main(**vars(p.parse_args()))

"""Data."""
from pathlib import Path
import glob, json
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'private_data'


def load(data_root=DATA):
    D = Path(data_root); B2 = D / 'mouse/adult/mcgill_multiome/cleanstart/baseline_v2'
    prep = np.load(D / 'cross_species/hound_local_program_diagnostic/v1/prepared.npz', allow_pickle=True)
    pid = prep['cell_ids'].astype(str)
    role = np.full(len(pid), '', object); role[prep['fit']] = 'fit'; role[prep['val']] = 'held'
    assert (role != '').all()

    info = pd.read_csv(B2 / 'borzoi_v1/rna_genomic_v1/pooled/cells.csv', index_col=0).loc[pid]
    nuc = pd.read_csv(sorted(glob.glob(str(ROOT / 'runs/ALT3_ALL_PEAKS/gallery/cache/*/views/nuclei.csv')))[0],
                      index_col='nucleus').loc[pid]
    folds = json.loads((ROOT / 'runs/ALT3_LEAVE_ANIMALS_OUT/folds.json').read_text())
    cells = pd.DataFrame(dict(subtype=info.primary_subtype, family=info.primary_family, role=role,
                              sample=info['sample'], animal=nuc.animal, batch=nuc.batch,
                              fold=[folds.get(a, -1) if isinstance(a, str) else -1 for a in nuc.animal],
                              UMAP1=nuc.UMAP1, UMAP2=nuc.UMAP2, atac_fragments=info.atac_fragments,
                              rna_counts=info.rna_counts), index=pd.Index(pid, name='nucleus'))

    u = pd.read_csv(B2 / 'borzoi_v1/rna_genomic_v1/pooled/schpf/usage.csv.gz', index_col=0).loc[pid]

    m = pd.read_csv(B2 / 'borzoi_v1/rna_genomic_v1/peak_manifest.csv.gz')
    m = m[m.cache_run.eq('da2_42') & m.eligible]
    parts = [m[m.genomic_split.eq(s)].sort_values('cache_row') for s in ['validation', 'train']]
    peaks = pd.concat(parts, ignore_index=True)[['peak', 'chrom', 'start', 'end', 'cache_row', 'genomic_split']]
    peaks['fold4'] = peaks.genomic_split.eq('validation')

    order = pd.read_csv(B2 / 'da2_42/cells.csv', index_col=0).index
    rows = order.get_indexer(pid); assert (rows >= 0).all()
    counts = sparse.load_npz(B2 / 'da2_42/counts.npz').tocsr()[rows][:, peaks.cache_row.to_numpy()].tocsr()

    z = np.load(ROOT / 'runs/ALT3_ALL_PEAKS/region_stats.npz')
    hound = {k: z[k] for k in z.files}
    assert hound['hp'].shape[1] == len(peaks) and int(hound['n_fold4']) == int(peaks.fold4.sum())
    return dict(cells=cells, factors=u.to_numpy(float), factor_names=u.columns.tolist(), peaks=peaks,
                counts=counts, hound=hound, design=prep['h'].astype(np.float64))

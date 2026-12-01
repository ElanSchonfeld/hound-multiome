"""Reconstruct development columns, stored counts and historical reference rates in the private workspace. The rebuilt training path computes its own count-model totals."""
from pathlib import Path
import argparse, importlib.util, json, sys
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import logsumexp
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from hound import sha, save_json
from hound_qc_calibration import restricted_totals


def _mod(rel, argv):
    spec = importlib.util.spec_from_file_location(Path(rel).stem, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    old, sys.argv = sys.argv, argv
    try:
        spec.loader.exec_module(m)
    finally:
        sys.argv = old
    return m


R = _mod('scripts/320_v2_rung0.py', ['320'])
C368 = _mod('scripts/368_hound_campaign.py', ['368'])
C749 = _mod('scripts/749_hound_contrast_calibration.py', ['749'])
rates683 = _mod('scripts/683_hound_readout_rates.py', ['683'])


def ceilings(y, seeds):
    """745's per-peak thinning ceiling, unchanged."""
    rr = []
    for s in seeds:
        half = y.copy(); half.data = np.random.default_rng(s).binomial(half.data, .5)
        a, b = half.toarray(), (y - half).toarray()
        A = R.residuals(a, *R.margins(a)); B = R.residuals(b, *R.margins(b))
        rr.append(R.colwise_r(A, B, 0)); del A, B, a, b
    return R.ceiling_of(np.nanmean(rr, 0))


def run(config):
    cfg = json.loads(config.read_text())
    root = ROOT / cfg['data_root']
    assert root.is_dir(), f'data root {root} missing'
    ka = cfg['known_answers']
    src = root / cfg['source_output']
    q = np.load(src / 'prepared.npz', allow_pickle=True)
    fit, val, cols = q['fit'], q['val'], q['development_columns']

    # ---- observed counts and peak tables
    man = pd.read_csv(root / cfg['manifest'])
    man = man[(man.cache_run == cfg['cache_run']) & man.eligible]
    cells = pd.read_csv(root / cfg['counts'] / 'cells.csv', index_col=0)
    rows = cells.index.get_indexer(pd.Index(q['cell_ids'].astype(str)))
    assert (rows >= 0).all()
    full = sparse.load_npz(root / cfg['counts'] / 'counts.npz').tocsr()[rows]
    train = man[man.genomic_split == 'train']
    rebuilt = full[:, train.cache_row.to_numpy()][:, q['train_columns']]
    kept = sparse.load_npz(src / 'train_counts.npz')
    assert rebuilt.shape == kept.shape and (rebuilt != kept).nnz == 0, 'train counts do not reproduce'
    print('KNOWN ANSWER train counts identical', rebuilt.shape, int(kept.sum()), flush=True)
    dev = man[man.genomic_split == 'validation'].reset_index(drop=True)
    y = full[:, dev.cache_row.to_numpy()].tocsr()
    assert list(y.shape) == ka['development_shape']
    sparse.save_npz(src / 'development_counts.npz', y)
    dev.to_csv(src / 'development_peaks.csv.gz', index=False)
    del full, rebuilt, kept

    # ---- frozen totals (approximate: stand-in restriction weights)
    orig = np.load(root / cfg['original_prepared'], allow_pickle=True)
    assert np.array_equal(orig['cell_ids'], q['cell_ids']) and np.array_equal(orig['h'], q['h'])
    retained = pd.Index(orig['reference_cell_ids']).get_indexer(orig['cell_ids'])
    stand = np.load(root / cfg['totals_stand_in'])
    logm = logsumexp(stand['count_values'], 0) - np.log(len(stand['count_values']))
    totals = restricted_totals(orig['reference_h'], orig['reference_fit'], retained[fit], stand['values'], logm)
    (src / 'oracles').mkdir(exist_ok=True)
    np.savez_compressed(src / 'oracles/frozen_totals.npz', totals=totals)

    # ---- rates
    out = root / cfg['rates']; out.mkdir(parents=True, exist_ok=True)
    for run_ in cfg['runs']:
        name = f"{run_['arm']}_s{run_['seed']}_e{run_['epoch']}"
        f = root / cfg['runs_root'] / f"arm_{run_['arm']}_seed{run_['seed']}" / run_['arm'] / f"epoch_{run_['epoch']}_development.npz"
        d = np.load(f)
        assert ('kind' not in d.files or str(d['kind']) == 'bilinear') and d['values'].shape[2] == 28
        np.testing.assert_array_equal(d['cell_ids'], q['cell_ids'])
        np.testing.assert_array_equal(d['count_values'], stand['count_values'])
        rates683.export(d['values'], q['h'], totals, fit, out / f'{name}.npy')
        save_json(dict(status='complete', run=run_, source=str(f.relative_to(root)), source_sha=sha(f),
                       code=sha(__file__), totals='approximate stand-in, see frozen_totals.rebuild.json'),
                  out / f'{name}.json')
        print('RATES', name, flush=True)

    # ---- known answers on the control, against 749's saved values
    blocks = np.unique(dev.iloc[cols].window_id, return_inverse=True)[1]
    yd = y[:, cols].tocsr()
    mu = np.asarray(np.load(out / f"{ka['arm']}.npy", mmap_mode='r'), float)[:, cols]
    nll = C749.poisson_nll(yd[val], mu[val])
    frac = C368.metric(yd[val], mu[val], blocks, 1, cfg['seed'])[0]['pooled_r_fraction']
    print('nll_heldout %.10f (749: %.10f)  pooled_r_fraction %.6f (749: %.6f)'
          % (nll, ka['nll_heldout'], frac, ka['pooled_r_fraction_heldout']), flush=True)
    assert abs(nll - ka['nll_heldout']) <= ka['nll_tol'] and abs(frac - ka['pooled_r_fraction_heldout']) <= ka['fraction_tol']

    # ---- per-peak gate table
    yv = yd[val].astype(np.int64)
    t = pd.DataFrame(dict(column=cols, peak=dev.peak.to_numpy()[cols], window_id=dev.window_id.to_numpy()[cols],
                          ceiling=ceilings(yv, cfg['thinning_seeds']),
                          heldout_fragments=np.asarray(yv.sum(0)).ravel()))
    gate = (t.heldout_fragments >= cfg['min_heldout_fragments']) & (t.ceiling >= cfg['min_ceiling'])
    assert int(gate.sum()) == ka['n_gated'], f'gate keeps {int(gate.sum())}, 749 recorded {ka["n_gated"]}'
    g = root / cfg['gate_table']; g.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(g, index=False)

    record = dict(train_counts_identical=True, development_shape=list(y.shape), development_fragments=int(y.sum()),
                  totals_stand_in=cfg['totals_stand_in'], totals_note=cfg['totals_note'],
                  nll_heldout=nll, nll_heldout_749=ka['nll_heldout'], nll_difference=nll - ka['nll_heldout'],
                  pooled_r_fraction=frac, pooled_r_fraction_749=ka['pooled_r_fraction_heldout'],
                  fraction_difference=frac - ka['pooled_r_fraction_heldout'],
                  n_gated=int(gate.sum()), runs=[f"{r['arm']}_s{r['seed']}_e{r['epoch']}" for r in cfg['runs']],
                  code=sha(__file__))
    save_json(record, src / 'oracles/frozen_totals.rebuild.json')
    (ROOT / cfg['output']).mkdir(parents=True, exist_ok=True)
    save_json(record, ROOT / cfg['output'] / 'summary.json')
    print('REBUILD COMPLETE', json.dumps(record, indent=1), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    run(**vars(p.parse_args()))

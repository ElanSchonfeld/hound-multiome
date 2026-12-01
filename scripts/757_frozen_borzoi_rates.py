"""Development rates of the plain frozen-Borzoi model (v2 rung 0), rebuilt from its surviving fitted head."""
from pathlib import Path
import argparse, importlib.util, json, sys
import numpy as np
import pandas as pd
from scipy import sparse
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from hound import save_json, sha
from convex_head import predict


def _mod(rel, argv):
    spec = importlib.util.spec_from_file_location(Path(rel).stem, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    old, sys.argv = sys.argv, argv
    try:
        spec.loader.exec_module(m)
    finally:
        sys.argv = old
    return m


C368 = _mod('scripts/368_hound_campaign.py', ['368'])


def run(config):
    cfg = json.loads(config.read_text())
    root = ROOT / cfg['data_root']
    assert root.is_dir(), f'data root {root} missing'
    src = root / cfg['source_output']
    head = np.load(root / cfg['head_inputs'], allow_pickle=True)
    q = np.load(src / 'prepared.npz', allow_pickle=True)
    orig = np.load(root / cfg['original_prepared'], allow_pickle=True)
    # the head was fitted on reference_h[reference_fit]; the current nuclei carry rows of the same matrix
    np.testing.assert_allclose(orig['reference_h'][orig['reference_fit']], head['h'], rtol=0, atol=1e-10)   # 2e-14 apart, roundoff
    rows = pd.Index(orig['reference_cell_ids']).get_indexer(q['cell_ids'])
    np.testing.assert_array_equal(orig['reference_h'][rows], q['h'])
    k, F = int(head['k']), head['z_fold4'].shape[1]
    assert len(head['theta']) == 1 + k + F + k * F
    y = sparse.load_npz(src / 'development_counts.npz')
    assert head['z_fold4'].shape[0] == y.shape[1]
    mu = predict(head['theta'], k, F, q['h'], np.zeros(len(q['h'])), head['z_fold4'])
    assert np.isfinite(mu).all() and (mu > 0).all()
    cols, val = q['development_columns'], q['val']
    meta = pd.read_csv(src / 'development_peaks.csv.gz')
    blocks = np.unique(meta.iloc[cols].window_id, return_inverse=True)[1]
    frac = C368.metric(y.tocsr()[val][:, cols].tocsr(), mu[val][:, cols], blocks, 1, cfg['seed'])[0]['pooled_r_fraction']
    print('pooled_r_fraction %.5f (record %.4f)' % (frac, cfg['known_answer_fraction']), flush=True)
    assert abs(frac - cfg['known_answer_fraction']) <= cfg['known_answer_tol'], 'peaks or nuclei are not aligned with the head'
    out = root / cfg['rates']
    np.save(out / f"{cfg['name']}.npy", np.asfortranarray(mu.astype(np.float32)))
    save_json(dict(status='complete', name=cfg['name'], pooled_r_fraction=float(frac), record=cfg['known_answer_fraction'],
                   head_inputs_sha=sha(root / cfg['head_inputs']), code=sha(__file__)), out / f"{cfg['name']}.json")
    print('RATES', cfg['name'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    run(**vars(p.parse_args()))

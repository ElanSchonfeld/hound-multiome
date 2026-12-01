"""Per-nucleus rate matrices for the readout arms (script 681), built exactly as script 612 builds HOUND's."""
from pathlib import Path
import argparse, json, sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from hound import sha, save_json
from hound_qc_calibration import calibrated_rates
import importlib.util, torch
from scipy.special import logsumexp
_spec = importlib.util.spec_from_file_location('arms681', ROOT / 'scripts/681_hound_readout_arms.py')
arms681 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(arms681)


def export(values, h, totals, fit, path):
    mu = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=(len(h), values.shape[1]), fortran_order=True)
    for j in range(0, values.shape[1], 256):
        r = calibrated_rates(h, values[:, j:j + 256], totals[:, j:j + 256], fit)
        assert np.isfinite(r).all() and (r > 0).all()
        mu[:, j:j + 256] = r
    mu.flush()
    return mu


def export_conditioned(values, label, h, totals, fit, path):
    """values (6, P, G, 28): each nucleus uses its own metacell's coefficients; then mixture_rates' normalisation."""
    mu = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=(len(h), values.shape[1]), fortran_order=True)
    for j in range(0, values.shape[1], 256):
        total = np.zeros((len(h), min(256, values.shape[1] - j)))
        for v in range(len(values)):
            W = np.asarray(values[v, j:j + 256], float)                    # (p, G, 28)
            eta = np.einsum('nf,npf->np', h, W.transpose(1, 0, 2)[label])
            total += np.exp(np.clip(eta - logsumexp(eta[fit], axis=0) + totals[v, j:j + 256], -30, 20)) / len(values)
        assert np.isfinite(total).all() and (total > 0).all()
        np.testing.assert_allclose(total[fit].sum(0), np.exp(totals[:, j:j + 256]).mean(0), rtol=1e-6)
        mu[:, j:j + 256] = total
    mu.flush()
    return mu


def export_hyperbolic(values, d, cells, depth, totals, fit, path):
    """values (6, P, 2d+1) float64 gyroplanes; same normalisation, clip and view mean as mixture_rates."""
    model = arms681.Hyperbolic(torch.tensor(cells), torch.tensor(depth), d, 0)
    mu = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=(len(cells), values.shape[1]), fortran_order=True)
    with torch.no_grad():
        for j in range(0, values.shape[1], 256):
            total = np.zeros((len(cells), min(256, values.shape[1] - j)))
            for v in range(len(values)):
                eta = model.eta_from(torch.tensor(values[v, j:j + 256]), model.cells, model.depth).numpy()
                total += np.exp(np.clip(eta - logsumexp(eta[fit], axis=0) + totals[v, j:j + 256], -30, 20)) / len(values)
            assert np.isfinite(total).all() and (total > 0).all()
            # mass check: fit-nucleus rates sum to the view-mean frozen total (exact absent clipping)
            np.testing.assert_allclose(total[fit].sum(0), np.exp(totals[:, j:j + 256]).mean(0), rtol=1e-6)
            mu[:, j:j + 256] = total
    mu.flush()
    return mu


def run(config):
    cfg = json.loads(config.read_text())
    assert cfg['compute_units'] == 0 and cfg['sealed_fold'] == 3 and np.__version__ == cfg['numpy_version']
    q = np.load(Path(cfg['source_output']) / 'prepared.npz')
    h, fit = q['h'], q['fit']
    totals = np.load(Path(cfg['source_output']) / 'oracles/frozen_totals.npz')['totals']
    parent = np.load(Path(cfg['reference']) / 'epoch_7_development.npz')
    np.testing.assert_array_equal(parent['cell_ids'], q['cell_ids'])
    out = Path(cfg['output'])
    # known answer
    check = out / 'rates_known_answer.npy'
    mu = export(parent['values'], h, totals, fit, check)
    ref = np.load(cfg['reference_rates'], mmap_mode='r')
    for s in range(0, len(h), 128):
        np.testing.assert_allclose(mu[s:s + 128], ref[s:s + 128], rtol=1e-6, atol=1e-6)
    del mu
    check.unlink()
    print('RATES_KNOWN_ANSWER passed', flush=True)
    for arm in cfg['arms']:
        folder = out / arm
        done = json.loads((folder / 'complete.json').read_text())
        dev = np.load(folder / 'development.npz')
        np.testing.assert_array_equal(dev['columns'], parent['columns'])
        np.testing.assert_array_equal(dev['views'], parent['views'])
        if 'kind' in dev.files and str(dev['kind']) == 'conditioned':
            np.testing.assert_array_equal(dev['cell_ids'], q['cell_ids'])
            export_conditioned(dev['values'], dev['metacell_label'], np.asarray(h, float), totals, fit, folder / 'full_rates.npy')
        elif 'kind' in dev.files and str(dev['kind']) == 'N4':
            d = int(dev['hyperbolic_dim'])
            cells = np.load(Path(cfg['hyperbolic']) / f'd{d}' / 'poincare.npy')
            assert cells.shape == (len(h), d)
            export_hyperbolic(dev['values'], d, cells, h[:, 27], totals, fit, folder / 'full_rates.npy')
        elif 'kind' in dev.files and str(dev['kind']) == 'E4':
            d = int(dev['hyperbolic_dim'])
            cells = arms681.EuclideanCells(torch.tensor(np.load(Path(cfg['hyperbolic']) / f'd{d}' / 'poincare.npy')),
                                           torch.tensor(h[:, 27]), d, 0).cells.numpy().astype(np.float64)
            export(dev['values'], cells, totals, fit, folder / 'full_rates.npy')
        else:
            export(dev['values'], h, totals, fit, folder / 'full_rates.npy')
        save_json(dict(status='complete', arm=arm, best_iteration=done['best_iteration'], code=sha(__file__),
                       development=sha(folder / 'development.npz'), known_answer='passed vs 612 reference.npy',
                       fold3_used=False, compute_units=0), folder / 'full_rates.json')
        print('RATES', arm, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    run(**vars(p.parse_args()))

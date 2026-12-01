"""Per-nucleus development rates for the finished Stage-B runs (script 684 on the cluster), for scoring by 687."""
from pathlib import Path
import argparse, json, sys, importlib.util
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from hound import sha, save_json
spec = importlib.util.spec_from_file_location('rates683', ROOT / 'scripts/683_hound_readout_rates.py')
rates683 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rates683)


def rates(dev, h, totals, fit, poincare, path):
    kind = str(dev['kind']) if 'kind' in dev.files else 'bilinear'
    if kind == 'N4':
        d = int(dev['hyperbolic_dim'])
        return rates683.export_hyperbolic(dev['values'], d, poincare(d), h[:, 27], totals, fit, path)
    if kind == 'conditioned':                      # trunk-conditioned arms: each nucleus reads its metacell's coefficients
        return rates683.export_conditioned(dev['values'], dev['metacell_label'], np.asarray(h, float), totals, fit, path)
    assert kind == 'bilinear' and dev['values'].shape[2] == h.shape[1]   # K programs + 1, any K
    return rates683.export(dev['values'], h, totals, fit, path)


def run(config):
    cfg = json.loads(config.read_text())
    assert cfg['compute_units'] == 0 and cfg['sealed_fold'] == 3 and np.__version__ == cfg['numpy_version']
    assert Path('/HOUND_DATA').is_dir()
    q = np.load(Path(cfg['source_output']) / 'prepared.npz')
    h, fit = q['h'], q['fit']
    totals = np.load(Path(cfg['source_output']) / 'oracles/frozen_totals.npz')['totals']
    poincare = lambda d: np.load(Path(cfg['hyperbolic']) / f'd{d}' / 'poincare.npy')
    out = Path(cfg['output'])
    out.mkdir(parents=True, exist_ok=True)
    parent = np.load(Path(cfg['reference']) / 'epoch_7_development.npz')
    mu = rates683.export(parent['values'][:, :512], h, totals[:, :512], fit, out / 'check.npy')
    np.testing.assert_allclose(mu, np.load(cfg['reference_rates'], mmap_mode='r')[:, :512], rtol=1e-6, atol=1e-6)
    c0 = np.load(Path(cfg['runs_root']) / 'arm_control_seed42/control/epoch_0_development.npz')
    np.testing.assert_array_equal(c0['cell_ids'], q['cell_ids'])
    mu = rates683.export(c0['values'][:, :512], h, totals[:, :512], fit, out / 'check.npy')
    np.testing.assert_allclose(mu, np.load(cfg['stage_a_control_rates'], mmap_mode='r')[:, :512], rtol=1e-5, atol=1e-6)
    del mu
    (out / 'check.npy').unlink()
    print('KNOWN_ANSWERS passed', flush=True)
    for run_ in cfg['runs']:
        name = f"{run_['arm']}_s{run_['seed']}_e{run_['epoch']}"
        if (out / f'{name}.json').exists():
            continue
        src = Path(cfg['runs_root']) / f"arm_{run_['arm']}_seed{run_['seed']}" / run_['arm'] / f"epoch_{run_['epoch']}_development.npz"
        dev = np.load(src)
        np.testing.assert_array_equal(dev['columns'], parent['columns'])
        np.testing.assert_array_equal(dev['cell_ids'], q['cell_ids'])
        rates(dev, h, totals, fit, poincare, out / f'{name}.npy')
        save_json(dict(status='complete', run=run_, source=str(src), source_sha=sha(src), code=sha(__file__),
                       fold3_used=False, compute_units=0), out / f'{name}.json')
        print('RATES', name, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    run(**vars(p.parse_args()))

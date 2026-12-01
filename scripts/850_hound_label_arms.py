"""Fit the program, family and subtype readouts on identical frozen DNA features. The number of fitted coefficients depends on the cell representation."""
import argparse, hashlib, importlib.util, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
_spec = importlib.util.spec_from_file_location('m829', ROOT / 'scripts/829_mouse_k_sensitivity.py')
M = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(M)

FEATURES_830 = 'neurips/829_features/cpu'
OUT = 'hound_rebuild/label_arms'
ARMS = {'k40': 'programs', 'subtype': 'subtype_onehot', 'family': 'family_onehot', 'depth': None, 'k40_permuted': 'programs'}
TOL = 2e-4


def out_dir(cfg, at, seed):
    return Path(cfg['root']) / OUT / ('frozen' if at == 'frozen' else f'final_regB_s{seed}')


def run_dir(cfg, seed):
    return Path(cfg['root']) / 'hound_rebuild/stage3' / f'arm_regB_seed{seed}' / 'regB'


def embeddings(path, d, cfg, seed):
    """851 shards -> z on training peaks (with their cache rows) and on every fold-4 peak in d['dev'] order; checks (b), (c)."""
    import torch
    files = sorted(Path(path).glob('shard_*_of_*.npz')); assert files, path
    n = int(files[0].stem.split('_of_')[1]); assert len(files) == n, (len(files), n)
    P = [np.load(f) for f in files]
    assert len({str(p['checkpoint_sha']) for p in P}) == 1 and {int(p['epoch']) for p in P} == {42}
    worst = max(float(p['known_answer_error']) for p in P); assert worst < TOL, ('(b) failed', worst)
    z = np.concatenate([p['z'] for p in P]).astype(np.float64); cr = np.concatenate([p['cache_row'] for p in P])
    dev = np.concatenate([p['is_dev'] for p in P]); col = np.concatenate([p['columns'] for p in P]); nt = int(P[0]['nt'])
    assert len(np.unique(col)) == len(col) and dev.sum() == int(P[0]['nv']) == len(d['dev'])
    pos = pd.Index(cr[dev]).get_indexer(d['dev'].cache_row.to_numpy()); assert (pos >= 0).all() and len(np.unique(pos)) == len(pos)
    z_dev = z[dev][pos]; k_dev = (col[dev] - nt)[pos]
    rows_tr = cr[~dev]; assert np.isin(rows_tr, d['train'].cache_row.to_numpy()).all()
    ck = torch.load(run_dir(cfg, seed) / 'epoch_42.pt', map_location='cpu', weights_only=False)
    assert M.sha(run_dir(cfg, seed) / 'epoch_42.pt') == str(P[0]['checkpoint_sha'])
    hd = {k: v.double().numpy() for k, v in ck['state']['head'].items()}
    w = hd['u'] + z_dev @ hd['W'].T; s = float(np.exp(np.clip(hd['log_temperature'], np.log(.5), np.log(4.))))
    coef = np.concatenate([w[:, :-1] * s, w[:, -1:]], 1)
    ref = np.load(run_dir(cfg, seed) / 'epoch_42_development.npz')['values'].astype(np.float64).mean(0)[k_dev]
    err = float(np.abs(coef - ref).max()); print('850 KNOWN ANSWER (c)', json.dumps(dict(seed=seed, peaks=len(ref), max_abs_error=err)), flush=True)
    assert err < TOL, ('(c) failed: the exported z do not reproduce the run\'s own saved coefficients', err)
    return z[~dev].astype(np.float32), rows_tr, z_dev, dict(shards=n, b_max=worst, c_max=err, train_peaks=int((~dev).sum()))


def readout(cfg, at, arm, seed, emb, rehearsal):
    import torch
    from convex_head import predict
    torch.set_num_threads(cfg['readout']['threads'])
    out = out_dir(cfg, at, seed) / ('rehearsal' if rehearsal else ''); dest = out / 'rates'; dest.mkdir(parents=True, exist_ok=True)
    d = M.load_mouse(cfg); head = d['head']
    q = np.load(Path(cfg['root']) / cfg['panel']['inputs'] / cfg['panel']['source_output'] / 'prepared.npz', allow_pickle=True)
    prow = d['cells'].index.get_indexer(q['cell_ids'].astype(str)); assert (prow >= 0).all()
    R = M.module(f'r320_{arm}', '320_v2_rung0.py'); H = R.H; rep = ARMS[arm]; extra = {}
    if rehearsal: H.CFG = dict(H.CFG, solver=dict(H.CFG['solver'], max_iter=cfg['rehearsal']['solver_max_iter']))
    if rep == 'programs':
        path = Path(cfg['root']) / cfg['out'] / 'programs/k40/usage.csv.gz'
        u = pd.read_csv(path, index_col=0); u.index = u.index.astype(str); U = u.loc[d['cells'].index].to_numpy(float)
        if arm.endswith('_permuted'): U = U[np.random.default_rng(cfg['permutation_seed']).permutation(len(U))]
        def representation(name, dd, U=U, path=path):
            assert name == 'schpf' and dd is d; return U, {str(path): M.sha(path)}
        H.representation = representation; rep = 'schpf'
    elif rep == 'family_onehot':
        fam = d['cells'].primary_family.astype(str); assert fam.nunique() == 3, fam.value_counts()
        def representation(name, dd, fam=fam):
            assert name == 'family_onehot' and dd is d; return pd.get_dummies(fam).sort_index(axis=1).to_numpy(float), {}
        H.representation = representation
    if arm == 'subtype': extra['subtypes'] = int(d['cells'].primary_subtype.nunique())
    R.ARMS = {arm: (rep, 'intact', 'primary')}
    tiers = out / 'readout/doublet_tiers.tsv'; tiers.parent.mkdir(parents=True, exist_ok=True)
    if not tiers.exists(): pd.DataFrame({'tier': 'none'}, index=d['cells'].index).to_csv(tiers, sep='\t')
    R.DOUBLETS = tiers; kept = R.restrict(d, 'primary')
    for s in d['ids']: np.testing.assert_array_equal(kept['ids'][s], d['ids'][s])
    z4 = np.asarray(head['z_fold4'], dtype=np.float64); d['z'] = {'train': z4}
    x = R.design(rep, 'intact', d)
    R.config_sha = lambda: hashlib.sha256(json.dumps({'script': 850, 'at': at, 'seed': seed, 'arm': R.ARMS[arm], 'solver': H.CFG['solver']},
                                                     sort_keys=True).encode()).hexdigest()
    if at == 'frozen':
        mu, fits = M.registered_fit(cfg, out, arm, rehearsal, d, x, R, prow, z4, Path(cfg['root']) / FEATURES_830, predict)
    else:
        z_tr, rows_tr, z_dev, check = embeddings(emb, d, cfg, seed)
        if rehearsal:
            keep = np.sort(np.random.default_rng(cfg['rehearsal']['seed']).choice(len(z_tr), cfg['rehearsal']['registered_fit_peaks'], replace=False))
            z_tr, rows_tr = z_tr[keep], rows_tr[keep]
        y = d['counts'][:, rows_tr].tocsr()[d['count_rows']]
        sub = dict(d, z={'train': z_tr}, y={'train': y}); xx = dict(x, perm={'train': np.arange(len(z_tr))})
        R.OUT = out / 'readout'; done = R.fit_arm(arm, sub, xx)
        theta = np.load(R.OUT / arm / 'theta.npy'); assert M.sha(R.OUT / arm / 'theta.npy') == done['theta_sha256']
        mu = predict(theta, done['k'], 256, x['h'][prow], np.zeros(len(prow)), z_dev)
        fits = {'final': {k: done[k] for k in ('k', 'iterations', 'converged', 'max_abs_gradient_float64', 'train_loss', 'seconds', 'clamped')}
                | {'fit_peaks': len(z_tr)} | check}
    assert np.isfinite(mu).all() and (mu > 0).all() and mu.shape == (len(prow), len(d['dev']))
    np.save(dest / f'{arm}.npy', np.asfortranarray(mu.astype(np.float32)))
    M.save({'arm': arm, 'at': at, 'seed': seed, 'design_columns': int(x['h'].shape[1]), 'dropped_constant_columns': x['dropped_constant_columns'],
            'fits': fits, 'embeddings': str(emb) if emb else None, 'rehearsal': rehearsal} | extra, dest / f'{arm}.json')
    print('850 RATES', at, seed, arm, json.dumps(fits, default=float), flush=True)


def score(cfg, at, seed):
    out = out_dir(cfg, at, seed); rates = out / 'rates'; rates.mkdir(parents=True, exist_ok=True)
    if at == 'frozen':
        base = json.loads((Path(cfg['root']) / cfg['out'] / 'registered/panel/panel_config.json').read_text())
        for a in ('k40', 'k16', 'depth'):
            link = rates / f'{a}.npy'
            if not link.exists(): link.symlink_to(Path(cfg['root']) / cfg['out'] / 'registered/rates' / f'{a}.npy')
        arms = [dict(name='k40', family='40 programs + depth (registered rung 0)', rates='k40'),
                dict(name='subtype', family='subtype label + depth', rates='subtype', reference='k40'),
                dict(name='k16_vs_subtype', family='16 programs + depth', rates='k16', reference='subtype'),
                dict(name='family', family='family label + depth', rates='family', reference='k40'),
                dict(name='depth', family='depth only', rates='depth', reference='k40'),
                dict(name='subtype_vs_depth', family='subtype label + depth', rates='subtype', reference='depth')]
        registered = pd.read_csv(Path(cfg['root']) / cfg['out'] / 'registered/panel/panel.csv').set_index('arm')
        FROZEN_K40 = float(registered.at['k40', 'pooled_r_fraction'])
        FROZEN_DEPTH = float(registered.at['depth', 'pooled_r_fraction'])
        ka = dict(known_answer_arm='k40', known_answer_fraction=FROZEN_K40, known_answer_tol=1e-9,
                  known_answer_delta=['k40', 'depth', 100 * (FROZEN_K40 - FROZEN_DEPTH), 1e-6])
        extra = {}
    else:
        P = Path(cfg['root']) / 'hound_rebuild/panel/stage3' / f'regB_s{seed}'
        base = json.loads((P / 'panel_config.json').read_text()); run = f'regB_s{seed}_e42'
        recorded = float(pd.read_csv(P / 'panel.csv').set_index('arm').loc[run, 'pooled_r_fraction'])
        runarm = {k: v for k, v in next(a for a in base['arms'] if a['name'] == run).items() if k != 'reference'}
        arms = [dict(runarm, family='HOUND regB as trained, pass 42', reference='k40'),
                dict(name='k40', family='40 programs + depth, refit on HOUND z', rates='k40'),
                dict(name='subtype', family='subtype label + depth', rates='subtype', reference='k40'),
                dict(name='family', family='family label + depth', rates='family', reference='k40'),
                dict(name='depth', family='depth only', rates='depth', reference='k40'),
                dict(name='k40_permuted', family='k40 usages permuted', rates='k40_permuted', reference='k40'),
                dict(name='k40_permuted_vs_depth', family='k40 usages permuted', rates='k40_permuted', reference='depth'),
                dict(name='subtype_vs_depth', family='subtype label + depth', rates='subtype', reference='depth')]
        ka = dict(known_answer_arm=run, known_answer_fraction=recorded, known_answer_tol=1e-9, known_answer_delta=[run, run, 0.0, 1e-9])
        extra = dict(runs_root=str(P / 'runs'))
    pc = dict(base, purpose=f'850: programs vs labels at a matched readout, {at} DNA features' + (f', regB seed {seed}' if at == 'final' else ''),
              output=str(out / 'panel'), rates=str(rates), arms=arms, shuffle_arm='k40', **ka, **extra)
    (out / 'panel').mkdir(parents=True, exist_ok=True); path = out / 'panel/panel_config.json'; path.write_text(json.dumps(pc, indent=1))
    V = M.module('m755', '755_hound_metric_panel.py', ['755']); V.run(path, None)
    t = pd.read_csv(out / 'panel/panel.csv').set_index('arm'); dt = pd.read_csv(out / 'panel/deltas_vs_reference.csv').set_index('arm')
    summary = dict(at=at, seed=seed, known_answers='passed (755 asserts)', fold3_used=False,
                   score={a: float(t.loc[a, 'pooled_r_fraction']) for a in t.index if a in {x['name'] for x in arms}},
                   deltas={a: [float(dt.loc[a, c]) for c in ('pooled_r_fraction', 'pooled_r_fraction_lo', 'pooled_r_fraction_hi')] for a in dt.index})
    if at == 'final':
        p, pd_ = dt.loc['k40_permuted'], dt.loc['k40_permuted_vs_depth']
        summary['known_answer_e'] = dict(permuted_minus_depth=[pd_.pooled_r_fraction, pd_.pooled_r_fraction_lo, pd_.pooled_r_fraction_hi],
                                         k40_minus_permuted=[-p.pooled_r_fraction, -p.pooled_r_fraction_hi, -p.pooled_r_fraction_lo],
                                         passed=bool(pd_.pooled_r_fraction_lo <= 0 and -p.pooled_r_fraction_hi > 0))
    M.save(summary, out / 'summary_850.json'); print('850 SUMMARY', json.dumps(summary, default=float), flush=True)
    if at == 'final': assert summary['known_answer_e']['passed'], 'known answer (e) failed: permuted programs do not sit at the depth floor'


def main():
    a = argparse.ArgumentParser(); a.add_argument('--config', required=True); a.add_argument('--stage', required=True, choices=['readout', 'score'])
    a.add_argument('--at', required=True, choices=['frozen', 'final']); a.add_argument('--arm', choices=sorted(ARMS)); a.add_argument('--seed', type=int)
    a.add_argument('--embeddings'); a.add_argument('--rehearsal', action='store_true'); a = a.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    if a.rehearsal: cfg = M.merge(cfg, cfg['rehearsal']['overrides'])
    assert (a.at == 'final') == (a.seed is not None)
    if a.stage == 'readout':
        assert a.arm and (a.at == 'final' or a.arm in ('subtype', 'family')) and ((a.at == 'final') == bool(a.embeddings))
        readout(cfg, a.at, a.arm, a.seed, a.embeddings, a.rehearsal)
    else:
        assert not a.rehearsal; score(cfg, a.at, a.seed)


if __name__ == '__main__':
    main()

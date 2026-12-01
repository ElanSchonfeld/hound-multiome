"""Score frozen, genome-tuned and cell-specific entrants on the same nuclei, columns and merged-event reference."""
from pathlib import Path
import argparse, importlib.util, json, shutil, sys
from scipy import sparse
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import hound_rebuild as HR
from convex_head import predict


def module(name, rel, argv):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel); m = importlib.util.module_from_spec(spec)
    old, sys.argv = sys.argv, argv
    try: spec.loader.exec_module(m)
    finally: sys.argv = old
    return m


def rates(cfg, arm, H, q, z4, dest):
    prow = pd.Index(H['ids']).get_indexer(q['cell_ids'].astype(str)); assert (prow >= 0).all()
    mean, std, P = HR.whitening(H['head'])
    if arm['kind'] == 'rung0':
        theta, k = HR.theta(cfg); z = z4; src = {'theta': str(HR.at(cfg, 'theta'))}
    elif arm['kind'] == 'stage2':
        run = HR.out_root(cfg, False) / 'V2' / arm['run']; ok = json.loads((run / 'run.json').read_text())
        theta = np.load(run / 'head_theta.npy'); k = cfg['programs_k'] + 1; assert len(theta) == 1 + k + 256 + 256 * k
        f = np.load(run / 'fold4_features.npy', mmap_mode='r'); assert f.shape == z4.shape[:1] + (1536,)
        z = np.empty(z4.shape, np.float64)
        for i in range(0, len(f), 4096): z[i:i + 4096] = ((np.asarray(f[i:i + 4096], np.float64) - mean) / std) @ P
        assert np.isfinite(z).all() and not (np.abs(f[:]).sum(1) == 0).any(), 'fold-4 features incomplete'
        src = {'run': str(run), 'head_theta_sha256': HR.sha(run / 'head_theta.npy'), 'fold4_sha256': HR.sha(run / 'fold4_features.npy'), 'run_json': ok}
    else:
        raise ValueError(arm['kind'])
    mu = predict(theta, k, 256, H['h'][prow], np.zeros(len(prow)), z)
    assert np.isfinite(mu).all() and (mu > 0).all()
    np.save(dest / f"{arm['name']}.npy", np.asfortranarray(mu.astype(np.float32)))
    HR.save(dict(arm=arm, k=k, inputs=src), dest / f"{arm['name']}.json")
    print('833 RATES', arm['name'], flush=True)


def stage3_source(cfg, p, H, base):
    """The rebuild scorer source folder (built once; every file checked)."""
    from scipy.special import logsumexp
    from hound_qc_calibration import restricted_totals
    src0 = Path(cfg['root']) / p['panel_root'] / p['source_output']; dst = HR.out_root(cfg, False) / 'panel_source' / p['source_output']
    if (dst / 'complete.json').exists(): return dst.parent
    dst.mkdir(parents=True, exist_ok=True); (dst / 'oracles').mkdir(exist_ok=True)
    for f in ('development_counts.npz', 'development_peaks.csv.gz', 'cells.csv'):
        if not (dst / f).is_symlink(): (dst / f).symlink_to(src0 / f)
    g = dst.parent / p['gate_table']
    if not g.is_symlink(): g.symlink_to(src0.parent / p['gate_table'])
    q = dict(np.load(src0 / 'prepared.npz', allow_pickle=True)); s3 = np.load(base['prepared'], allow_pickle=True)
    assert (q['cell_ids'].astype(str) == s3['cell_ids'].astype(str)).all() and (q['fit'] == s3['fit']).all() and (q['val'] == s3['val']).all()
    q['h'] = s3['h']; np.savez(dst / 'prepared.npz', **q)
    count = Path(base['parent']) / 'count_42'; done = json.loads((count / 'complete.json').read_text())
    assert HR.sha(count / 'development.npz') == done['predictions_sha']; cv = np.load(count / 'development.npz')['values']
    logm = logsumexp(cv, 0) - np.log(len(cv)); totals = np.repeat(logm[None], len(cv), 0)
    w = np.zeros((len(cv), cv.shape[1], s3['h'].shape[1])); fit = s3['fit']
    np.testing.assert_allclose(restricted_totals(s3['h'], fit, fit, w, logm), totals, rtol=0, atol=1e-12)
    np.savez_compressed(dst / 'oracles/frozen_totals.npz', totals=totals)
    HR.save(dict(count_model=str(count), count_predictions_sha256=done['predictions_sha'], h='K = 40 design (835 stage-3 prepared)',
                 totals='logsumexp over views minus log 6, no restriction (count model fitted on the stage-3 fit nuclei)'), dst / 'complete.json')
    return dst.parent


def stage3_arms(base, reference):
    root = Path(base['stage3_root']); arms = []
    for f in sorted(root.glob('arm_*_seed*/*/epoch_*_development.npz')):
        v = f.parent.name; seed = int(f.parent.parent.name.rsplit('seed', 1)[1]); k = int(f.name.split('_')[1])
        arms.append(dict(name=f'{v}_s{seed}_e{k}', family=f'HOUND stage 3 ({v}), pass {k}', kind='stage3', run=dict(arm=v, seed=seed, epoch=k), reference=reference))
    return arms


def run_tree(base, v, seed, out):
    """A runs_root for 755 holding ONE run: symlinks to its epoch exports, and epoch 0 = the 834 start's predictions
    (start_seed<s>/epoch_7_development.npz, written on CPU by --write-start), so the start is the run's pass-0 point."""
    root = Path(base['stage3_root']); d = out / 'runs' / f'arm_{v}_seed{seed}' / v; d.mkdir(parents=True, exist_ok=True)
    src = {0: root / f'start_seed{seed}' / 'epoch_7_development.npz'}
    for f in (root / f'arm_{v}_seed{seed}' / v).glob('epoch_*_development.npz'): src[int(f.name.split('_')[1])] = f
    for k, f in src.items():
        l = d / f'epoch_{k}_development.npz'
        if not l.is_symlink(): l.symlink_to(f)
        assert l.resolve() == f.resolve()
    done = root / f'arm_{v}_seed{seed}' / v / 'complete.json'
    return out / 'runs', sorted(src), json.loads(done.read_text()) if done.exists() else None


def direct_start_check(p, data_root, runs_root, v, seed, tmp, row):
    """804 pattern: the start arm's 755 pooled_r_fraction equals 368 metric() computed directly (1e-9)."""
    R740 = module('r740_833', 'scripts/740_hound_stage_b_rates.py', ['740']); C368 = module('c368_833', 'scripts/368_hound_campaign.py', ['368'])
    src = data_root / p['source_output']; q = np.load(src / 'prepared.npz', allow_pickle=True); cols, val, fit = q['development_columns'], q['val'], q['fit']
    y = sparse.load_npz(src / 'development_counts.npz').tocsr()[val][:, cols].tocsr().astype(np.int64)
    blocks = np.unique(pd.read_csv(src / 'development_peaks.csv.gz').iloc[cols].window_id, return_inverse=True)[1]
    dev = np.load(runs_root / f'arm_{v}_seed{seed}' / v / 'epoch_0_development.npz'); totals = np.load(src / 'oracles/frozen_totals.npz')['totals']
    mu = np.asarray(R740.rates(dev, q['h'], totals, fit, None, tmp / 'direct.npy'), float)[:, cols][val]; (tmp / 'direct.npy').unlink()
    met, _ = C368.metric(y, mu, blocks, 2, p['seed']); diff = abs(met['pooled_r_fraction'] - row)
    print('833 DIRECT START CHECK', json.dumps(dict(run=f'{v}_s{seed}', direct=met['pooled_r_fraction'], panel=row, difference=diff)), flush=True)
    assert diff <= 1e-9, ('755 start arm differs from 368 metric computed directly', diff)


def main():
    a = argparse.ArgumentParser(); a.add_argument('--config', required=True); a.add_argument('--panel', required=True); a.add_argument('--tmp', required=True)
    a.add_argument('--arms', nargs='*'); a.add_argument('--stage3', help='834 base config: also score every stage-3 pass found')
    a.add_argument('--run', nargs=2, metavar=('RECIPE', 'SEED'), help='with --stage3: score this one run (start + every pass) into --output')
    a.add_argument('--output'); a = a.parse_args(); cfg = HR.load_config(a.config); p = json.loads(Path(a.panel).read_text())
    arms = [x for x in p['arms'] if not a.arms or x['name'] in a.arms or x['name'] == p['known_answer_arm']]
    base = json.loads((ROOT / a.stage3).read_text()) if a.stage3 else None
    main_out = HR.out_root(cfg, False) / 'panel'; out = Path(a.output) if a.output else main_out; cache = out / 'per_arm'; cache.mkdir(parents=True, exist_ok=True)
    if a.run:   # one stage-3 run: the stage-1 known-answer arm and the stage-2 reference come from the main panel's cache (identical arm specs)
        assert base and a.output; v, seed = a.run[0], int(a.run[1])
        byname = {x['name']: x for x in p['arms']}; names = {p['known_answer_arm'], p['stage3_reference']}; todo = list(names)
        while todo:   # every reference of a kept arm is kept too (stage2_pass2 -> stage2_pass1 -> rung0_k40)
            r = byname[todo.pop()].get('reference')
            if r and r not in names: names.add(r); todo.append(r)
        arms = [x for x in p['arms'] if x['name'] in names]
        for x in arms:
            if not (cache / f"{x['name']}.npz").exists(): shutil.copyfile(main_out / 'per_arm' / f"{x['name']}.npz", cache / f"{x['name']}.npz")
    tmp = Path(a.tmp) / 'rates'; tmp.mkdir(parents=True, exist_ok=True)
    data_root = Path(cfg['root']) / p['panel_root']; q = np.load(data_root / p['source_output'] / 'prepared.npz', allow_pickle=True)
    H = HR.cells_and_h(cfg); m, pan = HR.panels(cfg)
    runs_root = Path(base['stage3_root']) if base else None
    if base:
        data_root = stage3_source(cfg, p, H, base)
        if a.run:
            runs_root, epochs, done = run_tree(base, v, seed, out)
            arms = arms + [dict(name=f'{v}_s{seed}_e{k}', family=f'HOUND stage 3 ({v}), ' + ('start' if k == 0 else f'pass {k}'), kind='stage3',
                                run=dict(arm=v, seed=seed, epoch=k), reference=p['stage3_reference']) for k in epochs]
        else: arms = arms + stage3_arms(base, p['stage3_reference'])
    meta = pd.read_csv(data_root / p['source_output'] / 'development_peaks.csv.gz')
    assert (meta.peak.to_numpy() == pan['validation'].peak.to_numpy()).all(), 'development table is not the fold-4 panel in cache_row order'
    z4 = np.asarray(H['head']['z_fold4'], np.float64)
    for arm in arms:
        if arm['kind'] != 'stage3' and not (cache / f"{arm['name']}.npz").exists(): rates(cfg, arm, H, q, z4, tmp)
    pc = {k: p[k] for k in ['seed', 'min_heldout_fragments', 'min_ceiling', 'min_subtype_nuclei', 'pseudocount_cpm', 'split_seeds', 'bootstrap_draws', 'shuffle_draws']}
    pc.update(purpose='833: mouse HOUND rebuild, every scored point on the 755 panel (merged-event counts, 554 held-out nuclei, fold-4 development peaks).',
              data_root=str(data_root), source_output=p['source_output'], rates=str(tmp), runs_root=str(runs_root) if base else 'unused', hyperbolic='unused',
              gate_table=p['gate_table'], output=str(out),
              arms=[{k: v for k, v in x.items() if k != 'kind'} if x['kind'] == 'stage3'   # 755 'run' arm: run = {arm, seed, epoch}
                    else {k: v for k, v in x.items() if k not in ('kind', 'run')} | {'rates': x['name']} for x in arms],   # rates arm (833's run = a folder name)
              shuffle_arm=p['known_answer_arm'], known_answer_arm=p['known_answer_arm'], known_answer_fraction=p['known_answer_fraction'],
              known_answer_tol=p['known_answer_tol'], known_answer_delta=[p['known_answer_arm'], p['known_answer_arm'], 0.0, p['known_answer_tol']])
    missing = {x['reference'] for x in pc['arms'] if x.get('reference')} - {x['name'] for x in pc['arms']}
    assert not missing, ('an arm names a reference that is not scored in this run', missing)
    path = out / 'panel_config.json'; path.write_text(json.dumps(pc, indent=1) + '\n')
    M = module('m755_833', 'scripts/755_hound_metric_panel.py', ['755'])
    paired = [x['name'] for x in arms if x.get('reference')]
    try:
        M.run(path, None)
    except KeyError:
        # 755's last line prints the deltas table; with no paired arm that table is empty and the print raises after
        # every output is written. Only that case is tolerated, and the written tables are checked below.
        if paired: raise
        print('833: no paired arm in this run, so 755 wrote an empty deltas table (its final print failed); tables checked below', flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    t = pd.read_csv(out / 'panel.csv'); assert set(x['name'] for x in arms) <= set(t.arm), 'panel.csv misses an arm'
    assert abs(float(t.set_index('arm').loc[p['known_answer_arm'], 'pooled_r_fraction']) - p['known_answer_fraction']) <= p['known_answer_tol']
    if paired:
        dt = pd.read_csv(out / 'deltas_vs_reference.csv'); assert set(paired) <= set(dt.arm), 'deltas table misses a paired arm'
    if a.run:
        row = float(t.set_index('arm').loc[f'{v}_s{seed}_e0', 'pooled_r_fraction']); direct_start_check(p, data_root, runs_root, v, seed, Path(a.tmp), row)
        HR.save(dict(run=f'{v}_s{seed}', scored_epochs=epochs, complete=done is not None, best_epoch=done['best_epoch'] if done else None,
                     all_scored=bool(done is not None and set(epochs) >= set(range(done['epochs'] + 1)))), out / 'run_status.json')
    print('833 PANEL DONE', out, flush=True)


if __name__ == '__main__':
    main()

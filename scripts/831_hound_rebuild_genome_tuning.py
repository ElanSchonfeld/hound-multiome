"""Apply the registered two-pass genome-tuning recipe. Adapter training starts from the frozen mouse trunk and excludes both development and sealed windows."""
from pathlib import Path
import argparse, hashlib, inspect, json, math, os, runpy, shutil, sys, time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'scripts/325_v2_trunk_pilot.py'
sys.path.insert(0, str(ROOT / 'src'))
import hound_rebuild as HR

OVERRIDES = """# G2 (scripts/831_hound_rebuild_genome_tuning.py): rebuild globals, after 325's definitions and before its command line
BASE = Path(_REB['borzoi_base'])
GENOME = Path(_REB['genome'])
DEV = _REB['device']
SYNC = torch.cuda.synchronize if DEV == 'cuda' else (lambda: None)
R.OUT = Path(_REB['v2_root']) / 'rung0'
OUT = R.OUT.parent / 'trunk_pilot'
prepare, score = _REB['prepare'], _REB['score']
MONITOR_EVERY = _REB['monitor_every']
"""
EDITS = {
    'G1': ("    assert Path('/HOUND_DATA').is_dir()\n    OUT.mkdir(parents=True, exist_ok=True); torch.manual_seed(SEED)\n",
           "    assert Path(_REB['root']).is_dir(), 'rebuild root missing'   # G1 (831)\n    OUT.mkdir(parents=True, exist_ok=True); torch.manual_seed(SEED)\n"),
    'G2': ("\n\nif __name__ == '__main__':\n", "\n\n" + OVERRIDES + "\n\nif __name__ == '__main__':\n"),
    'G3': ("                  f'{recent.seconds.mean():.1f} s/window', flush=True)\n",
           "                  f'{recent.seconds.mean():.1f} s/window', flush=True)\n"
           "            if _REB['deadline'] is not None and (step + 1) % math.lcm(SAVE_EVERY, ACCUM) == 0 and time.time() > _REB['deadline'] - _REB['margin']:   # G3 (831)\n"
           "                print('DEADLINE_STOP', step + 1, flush=True); sys.exit(3)\n"),
    'G4': ("                np.save(part, out); np.save(mask, done_w); print(f'fold-4 windows {i + 1}/{len(val_windows)}', flush=True)\n",
           "                np.save(part, out); np.save(mask, done_w); print(f'fold-4 windows {i + 1}/{len(val_windows)}', flush=True)\n"
           "                if _REB['deadline'] is not None and time.time() > _REB['deadline'] - _REB['margin']:   # G4 (831)\n"
           "                    print('DEADLINE_STOP fold-4', i + 1, flush=True); sys.exit(3)\n"),
    'G5': ("PILOT_WINDOWS, SAVE_EVERY, SMOKE_VAL_WINDOWS = 3, 1, 3\n",
           "PILOT_WINDOWS, SAVE_EVERY, SMOKE_VAL_WINDOWS = _REB['smoke_windows'], 1, 3   # G5 (831): --smoke only\n"),
}


def patched():
    text = SOURCE.read_text()
    for name, (old, new) in EDITS.items():
        assert text.count(old) == 1, (name, 'must match script 325 exactly once', text.count(old))
        text = text.replace(old, new)
    return text, compile(text, str(SOURCE), 'exec')


def v2(cfg, rehearsal): return HR.out_root(cfg, rehearsal) / 'V2'


def borzoi_base(cfg):
    """<out>/borzoi: checkpoint -> the mirror's public mouse Borzoi; windows.csv.gz from the peak manifest (830 rule)."""
    b = HR.out_root(cfg, False) / 'borzoi'; b.mkdir(parents=True, exist_ok=True)
    ck = b / 'checkpoint'
    if not ck.is_symlink(): ck.symlink_to(HR.at(cfg, 'checkpoint_dir'))
    assert ck.resolve() == HR.at(cfg, 'checkpoint_dir').resolve()
    assert HR.sha(ck / 'model.safetensors') == cfg['checkpoint_sha256'], 'public mouse Borzoi weights changed'
    w = HR.windows_table(HR.manifest(cfg)); path = b / 'windows.csv.gz'
    if path.exists(): pd.testing.assert_frame_equal(pd.read_csv(path), w, check_dtype=False)
    else: w.to_csv(path, index=False)
    return b


def link_head_inputs(cfg, root):
    d = root / 'head_inputs'; d.mkdir(parents=True, exist_ok=True); f = d / 'head_inputs.npz'
    if not f.is_symlink(): f.symlink_to(HR.at(cfg, 'head_inputs'))
    assert f.resolve() == HR.at(cfg, 'head_inputs').resolve()


class TrainFeatures:
    """830's regenerated frozen training features (rows = training peaks sorted by cache_row), indexed by cache_row."""

    def __init__(self, cfg, train):
        a = json.loads(HR.at(cfg, 'train_assemble').read_text())
        assert a['pass'] and a['features_sha256'] == cfg['train_features_sha256'], '830 assemble did not pass or features changed'
        tp = pd.read_csv(HR.at(cfg, 'train_peaks')); assert (tp.cache_row.to_numpy() == train.cache_row.to_numpy()).all()
        self.rows = train.cache_row.to_numpy(); self.F = np.load(HR.at(cfg, 'train_features'), mmap_mode='r')
        assert self.F.shape == (len(train), 1536)

    def __getitem__(self, cache_rows):
        cache_rows = np.asarray(cache_rows); i = np.searchsorted(self.rows, cache_rows)
        assert (i < len(self.rows)).all() and (self.rows[i] == cache_rows).all(), 'a requested row is not a training peak'
        return self.F[i]


def make_prepare(cfg, device, log):
    def prepare():
        import torch
        if device == 'cpu': torch.set_num_threads(cfg['cpu_threads'])
        H = HR.cells_and_h(cfg); m, pan = HR.panels(cfg); t, k = HR.theta(cfg)
        ka = HR.check_rung0_rates(cfg, H, t, k); log['rung0_rates_known_answer'] = ka
        print('STAGE2_KNOWN_ANSWER rung0 rates', json.dumps(ka), flush=True)
        assert HR.sha(HR.at(cfg, 'train_features')) == cfg['train_features_sha256'], 'train features sha'
        y = HR.counts(cfg, H['cells'], pan); mean, std, P = HR.whitening(H['head'])
        d = dict(regions={s: pan[s].cache_row.to_numpy() for s in pan}, y=y, ids={'fit': H['fit'], 'validation': H['val']}, cells=H['cells'])
        man = m[m.genomic_split.isin(['train', 'validation'])].reset_index(drop=True)   # fold 3 rows are never handed to 325
        log['inputs'] = dict(H['inputs'], theta_sha256=HR.sha(HR.at(cfg, 'theta')), k=k, fit_nuclei=int(len(H['fit'])),
                             train_peaks=int(len(pan['train'])), fold4_peaks=int(len(pan['validation'])))
        return dict(d=d, h=H['h'][H['fit']], fit=H['fit'], mean=mean, std=std, P=P, feats=TrainFeatures(cfg, pan['train']),
                    manifest=man, theta=t, k=k)
    return prepare


def skip_score(S):
    print('STAGE2_SCORE_SKIPPED: every pass is scored on the 755 panel by script 833', flush=True)


def run325(code, cfg, rehearsal, device, argv, deadline, log):
    h = dict(root=cfg['root'], borzoi_base=str(borzoi_base(cfg)), genome=str(HR.at(cfg, 'genome')), device=device,
             v2_root=str(v2(cfg, rehearsal)), prepare=make_prepare(cfg, device, log), score=skip_score,
             monitor_every=cfg['rehearsal']['monitor_every'] if rehearsal else cfg['stage2']['monitor_every'],
             smoke_windows=cfg['rehearsal']['smoke_windows'], deadline=deadline, margin=cfg['deadline_margin_s'])
    g = {'__name__': '__main__', '__file__': str(SOURCE), '_REB': h}
    sys.argv = [str(SOURCE)] + argv
    print('STAGE2_COMMAND', ' '.join(argv), flush=True)
    try:
        exec(code, g)
    except SystemExit as e:
        return g.get('OUT'), int(e.code or 0)
    return g['OUT'], 0


def flags(cfg, step, n, smoke=None):
    s = cfg['stage2']; f = (['--tower'] if s['tower'] else []) + ['--lr', str(s['lr']), '--accum', str(s['accum']), '--clip', str(s['clip']), '--warmup', str(s['warmup'])]
    if smoke: f = ['--smoke', str(smoke)] + f
    f += ['--order', s['order_name']]
    return f + (['--extend', str(n), '--repeat'] if step == 'pass2' else [])


def write_order(cfg, rehearsal):
    s = cfg['stage2']; dest = v2(cfg, rehearsal) / s['order_name']
    m = HR.manifest(cfg); tr = np.sort(m.loc[m.genomic_split.eq('train'), 'window_id'].unique())
    assert len(tr) == s['expected_training_windows'], ('training windows', len(tr))
    rng = np.random.default_rng; seed, nm, n0 = s['seed'], s['monitor_windows'], s['pilot_windows']
    order = rng(seed).choice(tr, n0, replace=False)                                    # 325 line 102 (--windows 2000)
    monitor = rng(seed + 1).choice(np.setdiff1d(tr, order), nm, replace=False)          # 325 line 109 / 113
    for n in s['extensions']:                                                          # 325 lines 118-127, non-repeat
        pool = np.setdiff1d(tr, np.concatenate([order, monitor]))
        order = np.concatenate([order, rng(seed + 2).choice(pool, n, replace=False)])
    assert len(np.unique(order)) == len(order) == len(tr) - nm == s['pass_windows'] and not set(order) & set(monitor)
    log = pd.DataFrame({'step': np.arange(len(order)), 'window': order})
    run = {'pilot_windows': int(n0), 'note': 'not a training run: the pass-1 window order read by 325 --order (831 write-order)',
           'training_windows': int(len(tr)), 'monitor_windows': int(nm), 'order_windows': int(len(order)), 'extensions': s['extensions'],
           'order_sha256': hashlib.sha256('\n'.join(order).encode()).hexdigest(),
           'monitor_sha256': hashlib.sha256('\n'.join(np.sort(monitor)).encode()).hexdigest(), 'rule': s['order_rule']}
    if (dest / 'run.json').exists():
        assert json.loads((dest / 'run.json').read_text()) == run and pd.read_csv(dest / 'train_log.csv').equals(log), 'pass-1 order changed'
    else:
        dest.mkdir(parents=True, exist_ok=True); log.to_csv(dest / 'train_log.csv', index=False); (dest / 'run.json').write_text(json.dumps(run, indent=2) + '\n')
    link_head_inputs(cfg, v2(cfg, rehearsal))
    print('PASS1_ORDER', json.dumps(run), flush=True)
    return run


def install_initialize(A, v2_root, step):
    """370 initialize() with its step check (18,746) replaced by `step`, executed in 370's own namespace so every caller
    of A.initialize (429, 684, 790 RESET) gets it; C.V2 = the rebuild V2 root (C.BORZOI stays the public weights)."""
    src = inspect.getsource(A.initialize); old = "    assert ck['step']==18746\n"
    assert src.count(old) == 1, 'initialize() changed in 370'
    exec(compile(src.replace(old, f"    assert ck['step']=={int(step)},('stage-2 state step',ck['step'])   # 831\n"), A.__file__, 'exec'), A.__dict__)
    A.C.V2 = Path(v2_root)
    return A


def module(name, file):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / file)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def finish_pass2(cfg, rehearsal, out, passes_windows):
    import torch
    ck = torch.load(out / 'state.pt', map_location='cpu', weights_only=False)
    assert ck['step'] == passes_windows, ('stage-2 step', ck['step'], passes_windows)
    ref = {'reference': out.name, 'reference_step': int(ck['step']), 'state_sha256': HR.sha(out / 'state.pt'),
           'b0_known_answer': json.loads((out.parent / out.name.rsplit('_rep', 1)[0] / 'run.json').read_text())['b0_known_answer_max_abs_difference']}
    A = install_initialize(module('accel_831', '370_hound_accelerator.py'), v2(cfg, rehearsal), ck['step'])
    model, _ = A.initialize(ref, 'cpu')   # 370 lines 44-53: adapter keys == state keys, strict load of the public weights
    ref['adapter_tensors'] = sum(k.endswith(('.A', '.B')) for k in model.state_dict()); del model
    (out.parent / 'reference.json').write_text(json.dumps(ref, indent=2) + '\n')
    print('STAGE2_REFERENCE', json.dumps(ref), flush=True)
    return ref


# ------------------------------------------------------------------ known answer on the October reference (CPU)
def ka_dir(cfg, rehearsal): return HR.out_root(cfg, rehearsal) / 'known_answer_stage2'


def ka_extract(cfg, rehearsal, shard, shards, deadline, limit=None):
    """Fold-4 features of the October reference state with 325's own functions (324 probe), 370 initialize's build."""
    T = runpy.run_path(str(ROOT / 'scripts/324_v2_trunk_probe.py')); probe = T['probe']; torch = probe['torch']
    torch.set_num_threads(cfg['cpu_threads'])
    ckdir = HR.at(cfg, 'checkpoint_dir'); state = HR.at(cfg, 'october_reference') / 'state.pt'
    assert HR.sha(state) == cfg['october_reference_sha256']
    model = probe['Borzoi'](probe['BorzoiConfig'](**json.loads((ckdir / 'config.json').read_text())))
    model.load_state_dict(probe['load_file'](str(ckdir / 'model.safetensors')), strict=True)
    model.requires_grad_(False); T['add_adapters'](model); tower = T['add_tower_adapters'](model); assert len(tower) == 11
    ck = torch.load(state, map_location='cpu', weights_only=False); assert ck['step'] == 18746
    keys = {k for k in model.state_dict() if k.endswith(('.A', '.B'))}; assert keys == set(ck['model'])
    res = model.load_state_dict(ck['model'], strict=False); assert not res.unexpected_keys; model.eval()
    m, pan = HR.panels(cfg); dev = pan['validation']; w = HR.windows_table(m).set_index('window_id')
    val_windows = np.sort(dev.window_id.unique()); mine = val_windows[shard::shards][:limit]
    out = ka_dir(cfg, rehearsal) / 'windows'; out.mkdir(parents=True, exist_ok=True)
    fasta = probe['pysam'].FastaFile(str(HR.at(cfg, 'genome'))); t0 = time.perf_counter(); new = 0
    for wid in mine:
        f = out / f"{wid.replace(':', '_')}.npz"
        if f.exists(): continue
        if deadline and time.time() > deadline - cfg['deadline_margin_s']: print('KA_DEADLINE_STOP', flush=True); return 3
        row = w.loc[wid]; rows = dev[dev.window_id.eq(wid)]
        arr, _ = probe['encoded'](fasta, row.chrom, int(row.input_start), int(row.input_end))
        with torch.no_grad():
            emb = T['features_tower'](model, torch.from_numpy(arr).unsqueeze(0), checkpoint=False)
            v = torch.stack([probe['pool_interval'](emb[0], int(p.start), int(p.end), int(row.output_start)) for p in rows.itertuples()]).numpy()
        tmp = f.with_name(f.stem + '.pending.npz'); np.savez(tmp, cache_row=rows.cache_row.to_numpy(), features=v.astype(np.float32)); tmp.replace(f); new += 1
        if new <= 2 or new % 25 == 0: print('KA_EXTRACT', json.dumps(dict(shard=shard, new=new, of=len(mine), seconds_per_window=(time.perf_counter() - t0) / new)), flush=True)
    fasta.close(); print('KA_EXTRACT_DONE', shard, new, flush=True)
    return 0


def ka_score(cfg, rehearsal):
    """368 metric (320 estimator) of the October reference, original 27 programs, stored counts, fit and validation."""
    import torch
    from convex_head import predict
    C368 = module('c368_831', '368_hound_campaign.py')
    H = HR.cells_and_h(cfg, 'original'); m, pan = HR.panels(cfg); dev = pan['validation']
    ck = torch.load(HR.at(cfg, 'october_reference') / 'state.pt', map_location='cpu', weights_only=False)['head']
    theta = np.concatenate([ck[n].detach().double().numpy().ravel() for n in ('b', 'u', 'v', 'W')])
    assert theta.shape == H['head']['theta'].shape and np.abs(theta - H['head']['theta']).max() == 0, 'October state head != head_inputs theta (368 load asserts equality)'
    F = np.full((len(dev), 1536), np.nan, np.float32); pos = pd.Series(np.arange(len(dev)), index=dev.cache_row)
    files = sorted((ka_dir(cfg, rehearsal) / 'windows').glob('*.npz'))
    for f in files:
        with np.load(f) as s: F[pos.loc[s['cache_row']].to_numpy()] = s['features']
    done = ~np.isnan(F).any(1); assert rehearsal or done.all(), f'{int((~done).sum())} fold-4 peaks not extracted'
    mean, std, P = HR.whitening(H['head']); z = ((F[done].astype(np.float64) - mean) / std) @ P
    _, block = np.unique(dev.window_id.to_numpy()[done], return_inverse=True)
    y = HR.counts(cfg, H['cells'], pan)['validation'][:, np.flatnonzero(done)]
    rec = json.loads((ROOT / cfg['known_answer_stage2']['record']).read_text()); res = {}
    for split, ids in (('fit', H['fit']), ('validation', H['val'])):
        mu = predict(theta, 28, 256, H['h'][ids], np.zeros(len(ids)), z)
        r, _ = C368.metric(y[ids], mu, block, 2, 42)
        res[split] = dict(pooled_r_fraction=r['pooled_r_fraction'], record=rec[split]['pooled_r_fraction'],
                          difference=r['pooled_r_fraction'] - rec[split]['pooled_r_fraction'], ceiling=r['ceiling'], n_cells=int(len(ids)))
    tol = cfg['known_answer_stage2']['tolerance']
    res.update(peaks=int(done.sum()), windows=len(files), tolerance=tol, rehearsal=rehearsal,
               passed=bool(all(abs(res[s]['difference']) <= tol for s in ('fit', 'validation'))))
    HR.save(res, ka_dir(cfg, rehearsal) / 'known_answer.json'); print('STAGE2_KNOWN_ANSWER october reference', json.dumps(res), flush=True)
    assert rehearsal or res['passed'], 'stage-2 known answer failed'
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path); p.add_argument('--step', choices=['write-order', 'pass1', 'pass2', 'known-answer', 'known-answer-score'])
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda'); p.add_argument('--rehearsal', action='store_true')
    p.add_argument('--deadline', type=float); p.add_argument('--shard', type=int, default=0); p.add_argument('--shards', type=int, default=1)
    p.add_argument('--check-edits', action='store_true')
    a = p.parse_args()
    text, code = patched()
    print('STAGE2_PATCH', dict(source=HR.sha(SOURCE), patched=hashlib.sha256(text.encode()).hexdigest(), edits=list(EDITS), launcher=HR.sha(__file__)), flush=True)
    if a.check_edits: return 0
    cfg = HR.load_config(a.config); assert Path(cfg['root']).is_dir(), 'rebuild root missing'
    assert not a.rehearsal or a.device == 'cpu'
    log = {}
    if a.step == 'known-answer': return ka_extract(cfg, a.rehearsal, a.shard, a.shards, a.deadline)
    if a.step == 'known-answer-score': ka_score(cfg, a.rehearsal); return 0
    V = v2(cfg, a.rehearsal)
    if not a.rehearsal:
        if a.step == 'write-order': write_order(cfg, False); return 0
        n = json.loads((V / cfg['stage2']['order_name'] / 'run.json').read_text())['order_windows']
        out, rc = run325(code, cfg, False, a.device, flags(cfg, a.step, n), a.deadline, log)
        if log: HR.save(log, out / f'inputs_{os.environ.get("SLURM_JOB_ID", "local")}.json')
        if rc: return rc
        if (out / 'STOPPED.json').exists(): print('STAGE2_STOPPED', (out / 'STOPPED.json').read_text(), flush=True); return 5
        assert (out / 'run.json').exists() and (out / 'fold4_features.npy').exists() and (out / 'head_theta.npy').exists()
        if a.step == 'pass2': finish_pass2(cfg, False, out, cfg['stage2']['passes'] * n)
        print('STAGE2_STEP_COMPLETE', a.step, out, flush=True)
        return 0
    # rehearsal: order, pass 1 (B = 0 known answer), pass 2 stopped by a passed deadline, pass 2 resumed, reference + initialize,
    # then the October-reference known-answer path on 2 fold-4 windows (code check only)
    write_order(cfg, True)
    smoke = V / 'smoke'; n = cfg['rehearsal']['smoke_windows']
    for old in V.glob('smoke*'): assert 'rehearsal' in old.parts; shutil.rmtree(old)   # a rehearsal starts empty
    out1, rc = run325(code, cfg, True, 'cpu', flags(cfg, 'pass1', n, smoke), None, log); assert rc == 0, rc
    if (out1 / 'STOPPED.json').exists(): print('STAGE2_STOPPED', (out1 / 'STOPPED.json').read_text(), flush=True); return 5
    run1 = json.loads((out1 / 'run.json').read_text()); assert run1['b0_known_answer_max_abs_difference'] < 1e-3 and len(run1['tower_adapters']) == 11
    out2, rc = run325(code, cfg, True, 'cpu', flags(cfg, 'pass2', n, smoke), time.time(), log)
    assert rc == 3, ('the passed deadline must stop pass 2 with exit 3', rc)
    import torch
    stop = (n // 4 + 1) * 4; assert n < stop < 2 * n
    assert torch.load(out2 / 'state.pt', map_location='cpu', weights_only=False)['step'] == stop, 'deadline stop not at the expected step'
    out2b, rc = run325(code, cfg, True, 'cpu', flags(cfg, 'pass2', n, smoke), None, log); assert rc == 0 and out2b == out2
    assert not (out2 / 'STOPPED.json').exists(), 'abort rule fired in the rehearsal'
    tl = pd.read_csv(out2 / 'train_log.csv'); assert list(tl.step) == list(range(2 * n)), 'resumed log is not steps 0..2n-1'
    mon = pd.read_csv(out2 / 'monitor_log.csv'); assert len(mon) >= 1, 'monitor never ran'
    ref = finish_pass2(cfg, True, out2, 2 * n)
    f4 = np.load(out2 / 'fold4_features.npy', mmap_mode='r'); assert f4.shape == (log['inputs']['fold4_peaks'], 1536)
    shutil.rmtree(ka_dir(cfg, True), ignore_errors=True)
    assert ka_extract(cfg, True, 0, 1, None, limit=2) == 0; kres = ka_score(cfg, True)
    report = dict(status='REHEARSAL_PASSED', b0_known_answer=run1['b0_known_answer_max_abs_difference'], tower_adapters=len(run1['tower_adapters']),
                  pass1_windows=run1['pilot_windows'], deadline_stop_step=stop, resumed_steps=int(len(tl)), monitor_rows=int(len(mon)),
                  monitor_last=mon.iloc[-1].to_dict(), fold4_features_shape=list(f4.shape), reference=ref['reference'],
                  reference_step=ref['reference_step'], adapter_tensors=ref['adapter_tensors'], seconds_per_window=float(tl.seconds.mean()),
                  rung0_rates_known_answer=log['rung0_rates_known_answer'], inputs=log['inputs'],
                  october_reference_path_on_2_windows=dict(peaks=kres['peaks'], fit=kres['fit']['pooled_r_fraction']), maxrss_GB=HR.maxrss_gb())
    (V / 'stage2_rehearsal_report.json').write_text(json.dumps(report, indent=2, default=float) + '\n')
    print('REHEARSAL_PASSED', json.dumps(report, default=float), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())

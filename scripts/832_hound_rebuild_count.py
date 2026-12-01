"""Train the short-context count model from the genome-tuned adapters. Select on inner training windows and export totals for the cell-specific model."""
from pathlib import Path
import argparse, hashlib, importlib.util, json, shutil, sys, time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'scripts/429_hound_v2_train.py'
sys.path.insert(0, str(ROOT / 'src'))
import hound_rebuild as HR


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / file)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


K1_OLD = "    init=torch.load(initial/'best.pt',map_location='cpu',weights_only=False)['state'];model.load_state_dict(init['adapters'],strict=False);model.eval()\n"
EDITS = {
    'K1': (K1_OLD, "    _before={k:v.detach().clone() for k,v in model.state_dict().items()}   # K1 (832)\n" + K1_OLD +
           "    _changed=[k for k,v in model.state_dict().items() if not torch.equal(v,_before[k])]\n"
           "    assert _KA is not None or not _changed,('K1: the count start is not the stage-2 reader',_changed[:5])\n"
           "    print('COUNT_START_KNOWN_ANSWER',dict(tensors=len(_before),adapters_loaded=len(init['adapters']),changed=len(_changed)),flush=True);del _before\n"),
    'K2': ("            if not meter.can_step(600):save(ep,j);return\n",
           "            if not meter.can_step(600) or (_DEADLINE is not None and time.time()>_DEADLINE-_MARGIN):save(ep,j);print('DEADLINE_STOP',ep,j,flush=True);return   # K2 (832)\n"),
    'K2b': ("        print('HOUND_V2_PREFLIGHT',mode,seed,speed,'projected CU',projected*rate/3600,flush=True)\n",
            "        print('HOUND_V2_PREFLIGHT',mode,seed,speed,'projected CU',projected*rate/3600,flush=True)\n"
            "        print('COUNT_WALLTIME',dict(projected_s=round(projected),left_s=None if _DEADLINE is None else round(_DEADLINE-time.time()),train=len(train),inner=len(inner)),flush=True)   # K2b (832)\n"),
    'K3': ("        R.atomic_torch(dict(state=state(),epoch=ep+1),out/f'epoch_{ep+1}.pt');save(ep+1,0);offset=0\n",
           "        R.atomic_torch(dict(state=state(),epoch=ep+1),out/f'epoch_{ep+1}.pt');save(ep+1,0);offset=0\n"
           "        if _STOP_AFTER==ep+1:print('STOPPED_AFTER_EPOCH',ep+1,flush=True);return   # K3 (832)\n"),
    'K6': ("    def loss_for(ids,training=False):\n",
           "    if _KA is not None:   # K6 (832): October count member's export path, no training\n"
           "        head.load_state_dict(init['head']);_ids=nt+np.asarray(_KA,int);_SPLIT.update(train=len(train),inner=len(inner))\n"
           "        with torch.no_grad():return np.stack([np.concatenate([one(_ids[j:j+cfg['microbatch']],view=v).cpu().numpy() for j in range(0,len(_ids),cfg['microbatch'])]) for v in views])\n"
           "    def loss_for(ids,training=False):\n"),
    'K7': ("                ix=ids[k:k+cfg['microbatch']];loss,_=loss_for(ix,True);assert torch.isfinite(loss)\n                (loss*len(ix)/len(ids)).backward()\n",
           "                ix=ids[k:k+cfg['microbatch']]\n"
           "                if _FLOPS is not None and not _FLOPS:   # K7 (832): count this microbatch's forward and backward\n"
           "                    from torch.utils.flop_counter import FlopCounterMode\n"
           "                    with FlopCounterMode(display=False) as _fc:\n"
           "                        loss,_=loss_for(ix,True);assert torch.isfinite(loss);(loss*len(ix)/len(ids)).backward()\n"
           "                    _FLOPS.update(train_flops=int(_fc.get_total_flops()),peaks=len(ix));print('COUNT_FLOPS',json.dumps(_FLOPS),flush=True);continue\n"
           "                loss,_=loss_for(ix,True);assert torch.isfinite(loss)\n                (loss*len(ix)/len(ids)).backward()\n"),
}
REHEARSAL_EDITS = {
    'K4a': ("    assert not set(m.iloc[train].window_id)&set(m.iloc[inner].window_id)\n",
            "    assert not set(m.iloc[train].window_id)&set(m.iloc[inner].window_id)\n"
            "    _SPLIT.update(train=len(train),inner=len(inner));train,inner=train[:64],inner[:4];a=dict(a,audit=a['audit'][:4])   # K4 (832): rehearsal slices\n"),
    'K4b': ("    ids=nt+np.arange(nv);saved=out/'development.npz'\n", "    nv=8;ids=nt+np.arange(nv);saved=out/'development.npz'   # K4 (832)\n"),
}
CPU_EDITS = {'K5a': ("'cuda'", '_DEV', 16), 'K5b': ('.cuda()', '.to(_DEV)', 2), 'K5c': ('torch.cuda.', '_CUDA.', 8)}
SPLIT_EDIT = ('K8', ("    assert not set(m.iloc[train].window_id)&set(m.iloc[inner].window_id)\n",
                     "    assert not set(m.iloc[train].window_id)&set(m.iloc[inner].window_id);_SPLIT.update(train=len(train),inner=len(inner))   # K8 (832)\n"))


class CPU:
    """684 lines 49-56, plus the two calls 429 also makes (822's stub)."""
    is_available = staticmethod(lambda: True)
    manual_seed_all = staticmethod(lambda seed: None)
    synchronize = staticmethod(lambda: None)
    get_rng_state_all = staticmethod(lambda: [])
    set_rng_state_all = staticmethod(lambda states: None)
    get_device_name = staticmethod(lambda: 'cpu')
    is_bf16_supported = staticmethod(lambda: True)


def patched(rehearsal, cpu):
    text = SOURCE.read_text(); names = []
    edits = dict(EDITS); edits.update(REHEARSAL_EDITS if rehearsal else dict([SPLIT_EDIT]))
    for name, (old, new) in edits.items():
        assert text.count(old) == 1, (name, 'must match script 429 exactly once', text.count(old))
        text = text.replace(old, new); names.append(name)
    if cpu:
        for name, (old, new, n) in CPU_EDITS.items():
            assert text.count(old) == n, (name, text.count(old), n)
            text = text.replace(old, new); names.append(name)
    return text, compile(text, str(SOURCE), 'exec'), names


def check_tokens(cfg, pan):
    """Tokens contract and 64 seeded rows re-read from the genome by 396's rule (822 check_tokens)."""
    import pysam
    S = module('short396_832', '396_hound_shortened.py')
    panel = pd.concat([pan['train'], pan['validation']], ignore_index=True)
    tok = np.load(HR.at(cfg, 'tokens'), mmap_mode='r'); assert tok.dtype == np.uint8 and tok.shape == (len(panel), 4096), tok.shape
    o4 = S.window_origins(panel, 4096); np.testing.assert_array_equal(S.window_origins(panel, 2048), o4 + 1024)
    fasta = pysam.FastaFile(str(HR.at(cfg, 'genome')))
    for i in np.sort(np.random.default_rng(42).choice(len(panel), 64, replace=False)):
        row = panel.iloc[i]; size = fasta.get_reference_length(row.chrom); left = int(o4[i]); right = left + 4096
        text = 'N' * max(0, -left) + fasta.fetch(row.chrom, max(0, left), min(size, right)).upper() + 'N' * max(0, right - size)
        chars = np.frombuffer(text.encode(), dtype=np.uint8)
        np.testing.assert_array_equal(tok[i], np.select([chars == ord(b) for b in 'ACGT'], [0, 1, 2, 3], default=4), err_msg=f'token row {i}')
    fasta.close()
    return dict(rows=len(panel), checked_rows=64)


def selection(cfg):
    """835's output for the rebuild programs: the stage-3 cohort (count fit nuclei) and the 415-level inner windows."""
    d = Path(cfg['root']) / cfg['count']['selection']; done = json.loads((d / 'complete.json').read_text())
    s3, cp = d / 'stage3_prepared.npz', d / 'count_prepared.npz'
    assert HR.sha(s3) == done['stage3_sha256'] and HR.sha(cp) == done['count_sha256'], '835 outputs changed'
    return np.load(s3, allow_pickle=True), np.load(cp, allow_pickle=True), done


def loader(cfg):
    """C.load replacement (hound_pair_data.load_frozen keys). Count cohort (decision 2026-11-27): the 3,114 stage-3 nuclei,
    fit = the 2,560 stage-3 fit nuclei; h = the rebuild design (z-scored on the 2,878 reference fit nuclei, as 536 keeps it)."""
    H = HR.cells_and_h(cfg); m, pan = HR.panels(cfg); s3, _, _ = selection(cfg)
    ids = pd.Index(H['ids']).get_indexer(s3['cell_ids'].astype(str)); assert (ids >= 0).all()
    np.testing.assert_allclose(H['h'][ids], s3['h'], rtol=0, atol=1e-12)
    cells = H['cells'].iloc[ids]; y = HR.counts(cfg, cells, pan)
    C = dict(ids=H['ids'][ids], h=H['h'][ids], fit=s3['fit'].astype(np.int64), val=s3['val'].astype(np.int64))
    assert len(C['fit']) == 2560 and len(C['val']) == 554
    return dict(cells=cells, h=C['h'], fit=C['fit'], val=C['val'], m=pan, y=y), C


def count_prepared(cfg, H, pan, rehearsal):
    """429 count-mode prepared: cell_ids, h (equality check only), inner and audit from 835's 415-level count prepared."""
    _, cp, done = selection(cfg)
    inner, audit = cp['inner'].astype(np.int64), cp['audit'].astype(np.int64)
    assert inner.max() < len(pan['train']) and audit.max() < len(pan['train'])
    path = HR.out_root(cfg, rehearsal) / 'count' / 'prepared_count.npz'; path.parent.mkdir(parents=True, exist_ok=True)
    nf = len(H['fit'])
    arrays = dict(cell_ids=H['ids'], h=H['h'], fit=H['fit'], val=H['val'], inner=inner, audit=audit,
                  groups=np.zeros(nf, np.int64), halves=np.zeros(nf, np.int64), exposure=np.zeros(nf, np.float32),
                  note=np.asarray(cfg['count']['unused_in_count_mode']))
    if path.exists():   # written once: 429 hashes it into its resume identity, and np.savez is not byte-stable
        with np.load(path) as old:
            assert set(old.files) == set(arrays) and all(np.array_equal(old[k], v) for k, v in arrays.items()), 'count prepared changed'
        return path
    np.savez(path.with_name('prepared_count.pending.npz'), **arrays)
    path.with_name('prepared_count.pending.npz').replace(path)
    return path


def link(path, target):
    if path.is_symlink() or path.exists(): assert path.resolve() == Path(target).resolve(), (path, 'points elsewhere')
    else: path.symlink_to(target)


def stage2_v2(cfg, rehearsal): return HR.out_root(cfg, rehearsal) / 'V2'


def prepare_inputs(cfg, rehearsal):
    """source/ and count_initial/ (from the stage-2 reference; rehearsal uses 831's rehearsal reference)."""
    import torch
    V = stage2_v2(cfg, rehearsal); ref = json.loads((V / 'reference.json').read_text())
    state = V / ref['reference'] / 'state.pt'; assert HR.sha(state) == ref['state_sha256'], 'stage-2 state changed since 831 recorded it'
    top = HR.out_root(cfg, rehearsal) / 'count'; src = top / 'source'; src.mkdir(parents=True, exist_ok=True)
    base = {'reference': ref['reference'], 'reference_step': ref['reference_step'], 'stage2_state_sha256': ref['state_sha256']}
    man = {'base_config': base, 'written_by': 'scripts/832_hound_rebuild_count.py'}
    if (src / 'manifest.json').exists(): assert json.loads((src / 'manifest.json').read_text()) == man, 'source manifest changed'
    else: (src / 'manifest.json').write_text(json.dumps(man, indent=2) + '\n')
    link(src / 'tokens4096.npy', HR.at(cfg, 'tokens')); link(src / 'state.pt', state)
    ini = top / 'count_initial'; ini.mkdir(exist_ok=True); best = ini / 'best.pt'
    if not best.exists():
        ck = torch.load(state, map_location='cpu', weights_only=False)
        tmp = ini / 'best.pending.pt'; torch.save({'state': {'adapters': ck['model'], 'head': {}}}, tmp); tmp.replace(best)
        HR.save({'sha256': HR.sha(best), 'from': str(state), 'state_sha256': ref['state_sha256'], 'rule': 'count model starts from the stage-2 reader'}, ini / 'initial.json')
    rec = json.loads((ini / 'initial.json').read_text()); assert rec['state_sha256'] == ref['state_sha256']
    return src, ini, rec['sha256'], ref


def namespace(cfg, device, rehearsal, deadline, stop_after, ka=None, flops=None, split=None):
    import torch
    cpu = device == 'cpu'; text, code, names = patched(rehearsal, cpu)
    ns = {'__name__': 'hound_v2_rebuild', '__file__': str(SOURCE), '_DEV': device, '_CUDA': CPU if cpu else torch.cuda,
          '_DEADLINE': deadline, '_MARGIN': cfg['deadline_margin_s'], '_STOP_AFTER': stop_after, '_KA': ka, '_FLOPS': flops,
          '_SPLIT': split if split is not None else {}}
    exec(code, ns)
    return ns, text, names


def config429(cfg, initial_sha):
    c = json.loads((ROOT / cfg['count']['base_config']).read_text()); c['source_checkpoint_sha'] = initial_sha; return c


def october_known_answer(cfg, device, rehearsal, prepared):
    """K6: the October count member 42 over the October stage-2 reference, exported by this job's 429 path."""
    G = module('g831_832', '831_hound_rebuild_genome_tuning.py')
    old = HR.at(cfg, 'october_count'); assert HR.sha(old / 'best.pt') == cfg['count']['october_best_sha256']
    saved = np.load(old / 'development.npz'); assert HR.sha(old / 'development.npz') == cfg['count']['october_predictions_sha256']
    n = cfg['count']['known_answer_columns']['rehearsal' if rehearsal else 'production']
    cols = np.sort(np.random.default_rng(42).choice(saved['values'].shape[1], n, replace=False))
    top = HR.out_root(cfg, rehearsal) / 'count' / 'known_answer'; src = top / 'source'; src.mkdir(parents=True, exist_ok=True)
    man = {'base_config': {'reference': HR.at(cfg, 'october_reference').name}, 'written_by': 'scripts/832_hound_rebuild_count.py known answer'}
    (src / 'manifest.json').write_text(json.dumps(man, indent=2) + '\n')
    link(src / 'tokens4096.npy', HR.at(cfg, 'tokens')); link(src / 'state.pt', HR.at(cfg, 'october_reference') / 'state.pt')
    ns, text, names = namespace(cfg, device, rehearsal, None, None, ka=cols)
    C, A = ns['C'], ns['A']; d, _ = loader(cfg); C.load = lambda b: d
    G.install_initialize(A, HR.at(cfg, 'october_v2'), 18746)
    run_dir = top / f'run_{int(time.time())}'
    values = ns['run'](config429(cfg, cfg['count']['october_best_sha256']), prepared, src, old, run_dir, cfg['count']['rate'], 'count', 42)
    c = config429(cfg, '')
    np.testing.assert_array_equal(saved['views'], np.asarray([(rc, s, b) for b in c['tta_background_seeds'] for rc in c['tta_rc'] for s in c['tta_shifts']], dtype=int))
    err = float(np.abs(values - saved['values'][:, cols]).max())
    res = dict(columns=int(n), views=int(values.shape[0]), max_abs_log_rate_difference=err, tolerance=cfg['count']['known_answer_tolerance'],
               passed=bool(err <= cfg['count']['known_answer_tolerance']), device=device)
    HR.save(res, top / f"known_answer_{'rehearsal' if rehearsal else device}.json")
    print('COUNT_OCTOBER_KNOWN_ANSWER', json.dumps(res), flush=True)
    assert res['passed'], 'the October count member does not reproduce its saved predictions through this path'
    return res


def run429(cfg, device, rehearsal, deadline, stop_after, flops=None):
    split = {}
    ns, text, names = namespace(cfg, device, rehearsal, deadline, stop_after, flops=flops, split=split)
    C, A = ns['C'], ns['A']; assert A.C is C
    G = module('g831_832b', '831_hound_rebuild_genome_tuning.py')
    src, ini, initial_sha, ref = prepare_inputs(cfg, rehearsal)
    d, H = loader(cfg); C.load = lambda b: d
    tok = check_tokens(cfg, d['m']); print('COUNT_TOKENS', json.dumps(tok), flush=True)
    G.install_initialize(A, stage2_v2(cfg, rehearsal), ref['reference_step'])
    prepared = count_prepared(cfg, H, d['m'], rehearsal)
    out = HR.out_root(cfg, rehearsal) / 'count' / f"count_{cfg['count']['seed']}"
    print('COUNT_PATCH', dict(source=HR.sha(SOURCE), patched=hashlib.sha256(text.encode()).hexdigest(), edits=names, launcher=HR.sha(__file__),
                              out=str(out), stop_after=stop_after, stage2=ref['reference']), flush=True)
    ns['run'](config429(cfg, initial_sha), prepared, src, ini, out, cfg['count']['rate'], 'count', cfg['count']['seed'])
    if split:
        exp = selection(cfg)[2]['record']['count_split']; got = {'train_peaks': split['train'], 'inner_peaks': split['inner']}
        res = dict(got, expected=exp, passed=got == exp)
        print('COUNT_SPLIT_KNOWN_ANSWER', json.dumps(res), flush=True)
        # October's split (127,835 / 12,101) is checked by 835's K = 27 replay; here 429's own split must equal the split
        # 835 recorded for the rebuild programs' 415-level windows (decision 2026-11-27, count.inner_decision).
        assert res['passed'], ('429 split differs from the 835 selection it was given', res)
        split = res
    return out, prepared, split


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path); p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--rehearsal', action='store_true'); p.add_argument('--deadline', type=float); p.add_argument('--stop-after-epoch', type=int)
    p.add_argument('--check-edits', action='store_true')
    a = p.parse_args()
    if a.check_edits:
        for r, c in ((False, False), (True, True)):
            text, _, names = patched(r, c); print('COUNT_PATCH', dict(source=HR.sha(SOURCE), patched=hashlib.sha256(text.encode()).hexdigest(), edits=names))
        return 0
    cfg = HR.load_config(a.config); assert Path(cfg['root']).is_dir(), 'rebuild root missing'
    assert not a.rehearsal or a.device == 'cpu'
    if not a.rehearsal:
        assert cfg['count'].get('inner_decision'), 'count inner windows: user decision pending (docs/hound_rebuild/plan.md decision 1)'
        out = HR.out_root(cfg, False) / 'count' / f"count_{cfg['count']['seed']}"
        if not (out / 'state.pt').exists() and not list((out.parent / 'known_answer').glob(f'known_answer_{a.device}.json')):
            d, H = loader(cfg); prepared = count_prepared(cfg, H, d['m'], False); del d
            october_known_answer(cfg, a.device, False, prepared)
        out, _, _ = run429(cfg, a.device, False, a.deadline, a.stop_after_epoch)
        return 0 if (out / 'complete.json').exists() else 3
    stale = HR.out_root(cfg, True) / 'count'
    if stale.exists(): assert 'rehearsal' in stale.parts; shutil.rmtree(stale)   # a rehearsal starts empty
    d, H = loader(cfg); prepared = count_prepared(cfg, H, d['m'], True); del d
    ka = october_known_answer(cfg, 'cpu', True, prepared)
    out, _, split = run429(cfg, 'cpu', True, time.time(), None)   # K2: a passed deadline saves at the first batch
    hist = json.loads((out / 'learning_curve.json').read_text()); assert [r['epoch'] for r in hist] == [0] and not (out / 'complete.json').exists()
    flops = {}
    out, _, _ = run429(cfg, 'cpu', True, None, 2, flops=flops)   # K3 + K7: resume, count one microbatch, stop after epoch 2
    hist = json.loads((out / 'learning_curve.json').read_text()); assert [r['epoch'] for r in hist] == [0, 1, 2] and not (out / 'complete.json').exists()
    assert flops.get('train_flops', 0) > 0, 'K7 did not count'
    out, _, _ = run429(cfg, 'cpu', True, None, None)
    c429 = json.loads((ROOT / cfg['count']['base_config']).read_text())
    done = json.loads((out / 'complete.json').read_text()); hist = json.loads((out / 'learning_curve.json').read_text())
    dev = np.load(out / 'development.npz')
    # K7 replaces the counted microbatch's update path by an identical one, so updates per epoch are unchanged
    assert [r['updates'] for r in hist] == list(range(c429['count_epochs'] + 1)), 'not one update per epoch'
    assert dev['values'].shape == (6, 8) and np.isfinite(dev['values']).all()
    report = dict(status='REHEARSAL_PASSED', october_known_answer=ka, count_split=split,
                  epochs=done['epochs'], updates=done['updates'], best_epoch=done['best_epoch'], train_peaks_rehearsal=done['train_peaks'],
                  inner_peaks_rehearsal=done['inner_peaks'], export_shape=list(dev['values'].shape), views=dev['views'].tolist(),
                  inner_curve=[round(r['inner']['total'], 6) for r in hist], flops_one_microbatch=flops,
                  train_flops_per_peak=flops['train_flops'] / flops['peaks'], throughput=json.loads((out / 'throughput.json').read_text()),
                  maxrss_GB=HR.maxrss_gb())
    (out / 'rehearsal_report.json').write_text(json.dumps(report, indent=2, default=float) + '\n')
    print('REHEARSAL_PASSED', json.dumps(report, default=float), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())

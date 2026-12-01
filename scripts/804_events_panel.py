"""The metric panel on merged-event counts: the registered scorecard from 2026-11-20 (user decision)."""
from pathlib import Path
import argparse, hashlib, json, os, runpy, sys
import numpy as np
import pandas as pd
from scipy import sparse
ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / 'configs/hound_metric_panel.json'
EVENTS = ROOT / 'configs/hound_metric_panel_events.json'
RECORD = ROOT / 'docs/hound_metric_panel_events/events_panel.json'
PATHS = dict(source_output='cross_species/hound_local_program_diagnostic/v1_events',
             gate_table='cross_species/hound_conditioning/stage_b_evaluation/n2_gallery/per_peak_gate_events.csv.gz',
             output='docs/hound_metric_panel_events')


def panel(argv):
    old = sys.argv; sys.argv = argv
    try:
        return runpy.run_path(str(ROOT / 'scripts/755_hound_metric_panel.py'))
    finally:
        sys.argv = old


def write_config():
    cfg = json.loads(MAIN.read_text()); cfg.update(PATHS)
    cfg['counts_note'] = ('Counts are merged events (abutting fragments of one nucleus counted once; scripts 795, 797), the registered scorecard '
                          'from 2026-11-20. Written by script 804 from configs/hound_metric_panel.json; edit that file, not this one.')
    EVENTS.write_text(json.dumps(cfg, indent=1)); return cfg


def prepare(events_dir):
    main = json.loads(MAIN.read_text()); root = ROOT / main['data_root']
    src = root / main['source_output']; dst = root / PATHS['source_output']; dst.mkdir(exist_ok=True)
    q = np.load(src / 'prepared.npz', allow_pickle=True); cols, val = q['development_columns'], q['val']
    stored = sparse.load_npz(src / 'development_counts.npz').tocsr()
    rec = sparse.load_npz(events_dir / 'recount_validation.npz').tocsr(); ev = sparse.load_npz(events_dir / 'events_validation.npz').tocsr()
    assert rec.shape == stored.shape and (rec != stored).nnz == 0, 'the recount is not the stored development matrix'
    first = sparse.load_npz(ROOT / 'docs/hound_metric_panel/linkage/development_events.npz').tocsr()
    assert (ev[:, cols] != first).nnz == 0, "797's merged counts differ from 795's on the development columns"
    assert ev.nnz == stored.nnz and (ev > stored).nnz == 0
    for name in ['prepared.npz', 'cells.csv', 'development_peaks.csv.gz', 'oracles']:
        link = dst / name
        if not link.exists():
            os.symlink(os.path.relpath(src / name, dst), link)
    sparse.save_npz(dst / 'development_counts.npz', ev.astype(stored.dtype))

    M = panel(['755']); R752 = runpy.run_path(str(next((ROOT / 'scripts').glob('752_*.py'))), run_name='not_main')
    seeds = json.loads((ROOT / 'configs/rebuild_development_inputs.json').read_text())['thinning_seeds']
    dev = pd.read_csv(src / 'development_peaks.csv.gz'); yv = ev[val][:, cols].tocsr().astype(np.int64)
    old = pd.read_csv(root / main['gate_table']); assert (old.column.to_numpy() == cols).all()
    t = pd.DataFrame(dict(column=cols, peak=dev.peak.to_numpy()[cols], window_id=dev.window_id.to_numpy()[cols],
                          ceiling=R752['ceilings'](yv, seeds), heldout_fragments=np.asarray(yv.sum(0)).ravel()))
    t.to_csv(root / PATHS['gate_table'], index=False)
    gate = lambda g: (g.heldout_fragments >= main['min_heldout_fragments']) & (g.ceiling >= main['min_ceiling'])

    blocks = np.unique(dev.iloc[cols].window_id, return_inverse=True)[1]; known = {}
    for arm in ['control_s42_e7', 'frozen_borzoi_rung0']:
        mu = np.asarray(np.load(root / main['rates'] / f'{arm}.npy', mmap_mode='r')[val][:, cols], float)
        met = {k: M['C368'].metric(y[val][:, cols].tocsr().astype(np.int64), mu, blocks, 2, main['seed'])[0] for k, y in [('stored', stored), ('events', ev)]}
        known[arm] = {k: dict(pooled_r=m['pooled_r'], ceiling=m['ceiling'], pooled_r_fraction=m['pooled_r_fraction'], thinning_half_r=m['thinning_half_r']) for k, m in met.items()}
        print('DIRECT', arm, {k: round(v['pooled_r_fraction'], 6) for k, v in known[arm].items()}, flush=True)
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    RECORD.write_text(json.dumps(dict(
        decision='2026-11-20: the scorecard is computed on merged-event counts', development_shape=list(ev.shape),
        fragments=int(stored.sum()), events=int(ev.sum()), entries_changed=int((ev != stored).nnz),
        gate=dict(stored=int(gate(old).sum()), events=int(gate(t).sum()), both=int((gate(old) & gate(t)).sum())),
        direct=known, code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), indent=1))
    write_config(); print('PREPARED', json.loads(RECORD.read_text())['gate'], flush=True)


def score(only):
    write_config(); M = panel(['755']); M['run'](EVENTS, only)
    rec = json.loads(RECORD.read_text())['direct']
    for arm, want in rec.items():
        f = ROOT / PATHS['output'] / 'per_arm' / f'{arm}.npz'
        if arm in only and f.exists():
            got = json.loads(str(np.load(f, allow_pickle=True)['row']))['pooled_r_fraction']
            assert abs(got - want['events']['pooled_r_fraction']) < 1e-9, (arm, got, want['events']['pooled_r_fraction'])
            print('KNOWN ANSWER', arm, got, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest='what', required=True)
    a = s.add_parser('prepare'); a.add_argument('--events-dir', type=Path, required=True)
    b = s.add_parser('score'); b.add_argument('--only', nargs='+', required=True)
    args = p.parse_args()
    prepare(args.events_dir) if args.what == 'prepare' else score(args.only)

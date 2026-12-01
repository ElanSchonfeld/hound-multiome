"""Prepare additional training regions and bind the input, count-cache and start-checkpoint identities for each recipe and seed."""
from pathlib import Path
import argparse, copy, hashlib, importlib.util, json, os, sys
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import hound_rebuild as HR

VARIANTS = ('gt', 'gtev', 'regB'); SEEDS = (42, 43, 44)


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / file); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def regions_dry(base, out):
    P = module('p802_837', '802_hound_regions_prepare.py')
    old = json.loads((ROOT / 'configs/hound_regions.json').read_text()); I = dict(old['inputs']); K = old['classes']
    prep = Path(base['prepared']); sel = json.loads((prep.parent / 'complete.json').read_text()); assert HR.sha(prep) == sel['stage3_sha256']
    I.update(trainer_prepared=str(prep), trainer_prepared_sha=sel['stage3_sha256'], parent_configs=str(out / 'parents'))
    a = np.load(prep, allow_pickle=True); ev = Path(I['events_dir'])
    m = pd.read_csv(ev / 'peaks_train.csv.gz'); Y = sparse.load_npz(ev / 'recount_train.npz').tocsr()[a['fit']].tocsc()
    ids = np.load(I['cell_ids'], allow_pickle=True)['cell_ids'].astype(str); assert (ids == a['cell_ids'].astype(str)).all()
    reads = np.asarray(Y.sum(0)).ravel(); nuclei = np.asarray((Y > 0).sum(0)).ravel()
    distal = P.tss_distal(m, I['gtf'], K['tss_flank'])
    train, inner, sentinel = a['train'], a['inner'], a['sentinel']
    iw = m.window_id.iloc[inner].unique(); in_inner = m.window_id.isin(iw).to_numpy(); current = np.zeros(len(m), bool); current[train] = True
    covered = (reads >= K['min_reads']) & (nuclei >= K['min_nuclei']); outside = ~in_inner
    sizes = dict(A=int((distal & covered & outside & ~current).sum()), B=int((distal & ~covered & (reads >= K['sparse_floor_reads']) & outside & ~current).sum()),
                 C=int((~distal & covered & outside).sum()))
    E = dict(training_split_regions=len(m), validation_split_regions=len(pd.read_csv(ev / 'peaks_validation.csv.gz')), distal=int(distal.sum()),
             columns=len(a['columns']), current=len(train), inner=len(inner), sentinel=len(sentinel), inner_windows=len(iw), **sizes)
    cfg = copy.deepcopy(old); cfg.update(inputs=I, expected=E, output=str(out), parent_arm='rebuildgtev', launcher='scripts/834_hound_rebuild_train.py',
                                         experiment='mouse HOUND rebuild (837 regions-dry): ' + old['experiment'])
    (out / 'parents').mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        c = json.loads((ROOT / f'configs/hound_rebuild_arm_gtev_seed{seed}.json').read_text())
        (out / 'parents' / f'hound_arm_rebuildgtev_seed{seed}.json').write_text(json.dumps(c, indent=1))
    path = out / 'hound_rebuild_regions.json'; path.write_text(json.dumps(cfg, indent=1) + '\n')
    print('837 REGIONS_DRY', json.dumps(dict(expected=E, config=str(path))), flush=True)


def regions_finish(base, out):
    rep = json.loads((out / 'regions_report.json').read_text()); assert rep['status'] == 'passed'
    for seed in SEEDS:
        c = json.loads((out / 'configs' / f'hound_arm_regB_seed{seed}.json').read_text())
        assert c['regions']['sha'] == rep['regions_sha'] and c['rebuild']['variant'] == 'gtev'
        c['rebuild'] = dict(c['rebuild'], recipe='regB', variant='regB'); c['scratch'] = dict(c['scratch'], launcher='scripts/834_hound_rebuild_train.py')
        (ROOT / f'configs/hound_rebuild_arm_regB_seed{seed}.json').write_text(json.dumps(c, indent=1))
    print('837 REGIONS_FINISH', rep['regions_sha'], flush=True)


def fill(base, base_rel, stage, root, seeds=SEEDS):
    """Live configs for one step: 'cache' (no shas; 834 --count-cache-only), 'start' (+ count cache sha; --write-start),
    'train' (+ the seed's start shas). base_config points at the base given here (production or rehearsal)."""
    live = root / ('configs' if stage == 'train' else f'configs_{stage}'); live.mkdir(parents=True, exist_ok=True); written = {}
    cache = root / 'cache' / 'Mouse_count_baseline.npz'
    if stage != 'cache':
        cdone = json.loads((root / 'cache' / 'run' / 'complete.json').read_text()); assert cdone['mode'] == 'count_cache' and HR.sha(cache) == cdone['cache_sha']
    for seed in seeds:
        if stage == 'train':
            sdone = json.loads((root / f'start_seed{seed}' / 'complete.json').read_text()); assert sdone['mode'] == 'write_start'
            assert sdone['count_cache_sha'] == cdone['cache_sha'] and HR.sha(root / f'start_seed{seed}' / 'best.pt') == sdone['checkpoint_sha']
        for v in (VARIANTS if stage == 'train' else ('gt',)):
            t = ROOT / f'configs/hound_rebuild_arm_{v}_seed{seed}.json'
            if not t.exists(): assert v == 'regB', t; print('837 FILL skip (no template yet)', t.name, flush=True); continue
            c = json.loads(t.read_text()); c['rebuild'] = dict(c['rebuild'], base_config=base_rel, template_sha256=HR.sha(t))
            if stage != 'cache': c['continuation_count_sha'] = cdone['cache_sha']
            if stage == 'train': c.update(continuation_checkpoint_sha=sdone['checkpoint_sha'], continuation_predictions_sha=sdone['predictions_sha'])
            p = live / t.name; text = json.dumps(c, indent=1)
            if p.exists(): assert p.read_text() == text, f'{p} exists with other content'
            else:   # atomic: the three start jobs fill the same files at the same time
                tmp = p.with_name(f'{p.name}.{os.getpid()}.pending'); tmp.write_text(text); tmp.replace(p)
            written[p.name] = HR.sha(p)
    print('837 FILL', stage, json.dumps(written), flush=True)


def main():
    a = argparse.ArgumentParser(); a.add_argument('--base', required=True); a.add_argument('step', choices=['regions-dry', 'regions-finish', 'fill'])
    a.add_argument('--stage', choices=['cache', 'start', 'train']); a.add_argument('--seeds', type=int, nargs='*', default=list(SEEDS)); a = a.parse_args(); base = json.loads((ROOT / a.base).read_text()); root = Path(base['stage3_root'])
    if a.step == 'regions-dry': regions_dry(base, root / 'regions')
    elif a.step == 'regions-finish': regions_finish(base, root / 'regions')
    else: fill(base, a.base, a.stage, root, tuple(a.seeds))


if __name__ == '__main__':
    main()

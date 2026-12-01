"""Train the cell-specific readout and adapters for the plain, merged-event and distal-region recipes. Validate each edit to the shared trainer before execution."""
from pathlib import Path
import hashlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
LAUNCHERS = {'gt': ROOT / 'scripts/790_hound_mouse_only_scratch.py', 'regB': ROOT / 'scripts/802_hound_regions_train.py'}
MARK = "\ntext = SOURCE.read_text()\n"
MODES = ('train', 'count_cache', 'write_start')

H7 = """        if sp=='Mouse' and _H['mode']!='count_cache':   # H7 (802's R5 on recipe gt): this job's totals path reproduces frozen totals it did not compute
            _k=cols[:8] if rehearsal else np.sort(np.random.default_rng(seed).choice(cols,256,False));_p=np.searchsorted(cols,_k);_err=0.
            _fz=np.load(frozen_count);np.testing.assert_array_equal(_fz['columns'],cols);_f=_fz['values'][:,_p]
            with torch.no_grad():
                for iv,view in enumerate(views):
                    for j in range(0,len(_k),infer):_err=max(_err,float((count_head(embedding(sp,_k[j:j+infer],view=view)).squeeze(1).cpu()-torch.tensor(_f[iv,j:j+infer])).abs().max()))
            np.testing.assert_array_equal(baseline[:,_p],_f);assert done.all() and _err<1e-3,('count totals known answer failed',_err)
            print('REGIONS_COUNT_KNOWN_ANSWER',dict(columns=len(_k),views=len(views),max_abs_error=_err,count_columns=len(cols)),flush=True)
"""
SAVE_COUNT = "        save_count();logM=logsumexp(baseline,0)-np.log(len(views));alpha=0.\n"
COUNT_STOP = """        save_count()
        if _H['mode']=='count_cache':   # H9: 3a stops here; stage-3 jobs copy this file (--count-cache) and assert its sha
            _done=dict(status='complete',mode='count_cache',cache=str(cache),cache_sha=A.sha(cache),columns=len(cols),views=len(views),rehearsal=rehearsal)
            A.save_json(_done,out/'complete.json');print('REBUILD_COUNT_CACHE_WRITTEN',json.dumps(_done),flush=True);return
        logM=logsumexp(baseline,0)-np.log(len(views));alpha=0.
"""
PARENT_OLD = """    parent_values=np.load(stage_a/'development.npz') if stage_a is not None else (np.load(initial_source/'epoch_7_development.npz') if continuation else np.load(profile/'development.npz'));parent_count=np.load(count/'development.npz')
    np.testing.assert_array_equal(parent_values['views'],views);np.testing.assert_array_equal(parent_count['views'],views)
    if not (out/'initial_development.npz').exists():
        R.atomic_npz(out/'initial_development.npz',columns=parent_values['columns'],values=parent_values['values'],count_values=parent_count['values'],cell_ids=parent_values['cell_ids'],views=parent_values['views'])
"""
PARENT_NEW = "    if _H['mode'] in ('write_start',):   # H10: no start predictions to read (write_start writes them)\n" \
             "        parent_count=np.load(count/'development.npz');np.testing.assert_array_equal(parent_count['views'],views)\n" \
             "    else:\n" + ''.join('    ' + line + '\n' for line in PARENT_OLD.splitlines())
STOPS = """    if _H['mode']=='write_start':   # H10: save the start (790's reset state) and its predictions, then stop
        assert not history and 'primate_head' in state();_s=state()
        if (out/'best.pt').exists():   # a resumed write: the saved start must be this state, bit for bit
            _o=torch.load(out/'best.pt',map_location='cpu',weights_only=False)['state']
            for _g in ('model','head'):
                assert set(_o[_g])==set(_s[_g])
                for _k,_v in _s[_g].items():torch.testing.assert_close(_o[_g][_k],_v,atol=0,rtol=0)
        else:R.atomic_torch(dict(state=_s,epoch=0),out/'best.pt')
        export(7)
        _done=dict(status='complete',mode='write_start',checkpoint_sha=A.sha(out/'best.pt'),predictions_sha=A.sha(out/'epoch_7_development.npz'),count_cache_sha=A.sha(frozen_count),k_plus_1=_H['K1'],rehearsal=rehearsal)
        A.save_json(_done,out/'complete.json');print('REBUILD_START_WRITTEN',json.dumps(_done),flush=True);return
"""

# name: (recipes, old, new, why). Anchors are text of the ORIGINAL 684 (the line is reported by --check-edits) and are
# applied after 790's (and 802's) edits, in this order.
EDITS = {
    'H0': (('gt', 'regB'), "C,A,R,S=V.C,V.A,V.R,V.S\n",
           "C,A,R,S=V.C,V.A,V.R,V.S\n_H['install'](C,A)   # H0: rebuild V2 root, initialize() from the rebuild base config; October mouse data roots point nowhere\n",
           "684 reads C.V2/head_inputs and calls A.initialize (684:164, 790 S2, 370:44-53 with mouse C.BORZOI/C.V2 and step 18,746); "
           "the rebuild versions are installed on the modules 684 itself loaded; C.GEN/C.BASE/C.BORZOI are set to a missing path so an October mouse read fails"),
    'H1': (('gt', 'regB'), "        assert cfg['cohort']=='new_qc' and cfg['mouse_peaks_per_joint_epoch']==49518\n",
           "        assert cfg['mouse_peaks_per_joint_epoch']==2*len(np.load(prepared)['train'])   # H1: pass length = two sweeps of this prepared training set\n",
           "pass length is two sweeps of the 835 training set (October: 2 x 24,759 = 49,518); the cohort check is replaced by the loader's own checks"),
    'H2': (('gt', 'regB'), "    profile=parent/f\"profile_{cfg['source_member']}\";count=parent/'count_42'\n    for path in (profile,count):\n",
           "    count=parent/'count_42'   # H2: no profile member; the count model is the rebuild count_42 (832)\n    for path in (count,):\n",
           "the profile member (hound_v2 profile_42) is October-chain and not used; 790 S2 resets everything it carried (spec 3.3 H2)"),
    'H3': (('gt', 'regB'), "    assert sum(q['ortholog_pairs'] for q in reports.values())>0,'No supported ortholog consistency pairs'\n",
           "    assert cfg['source_species']==[] and not reports   # H3: no primate species, so no ortholog pairs to require\n",
           "mouse-only recipes never use primate data; with source_species [] the sum is 0 and 684 stops (review item 1)"),
    'H4a': (('gt', 'regB'), "continuation=A.sha(initial_source/'best.pt') if continuation else None",
            "continuation=A.sha(initial_source/'best.pt') if continuation and _H['mode'] in ('train',) else None",
            "the start does not exist yet in modes count_cache and write_start"),
    'H4b': (('gt', 'regB'), "profile=A.sha(profile/'best.pt'),", "profile=None,rebuild=_H['identity'],",
            "identity: no profile member; adds launcher, recipe, mode, K + 1, base config, loader and patched-text hashes"),
    'H4c': (('gt', 'regB'), "source=A.sha(ROOT/'configs/hound_v1.json') if continuation else A.sha(source/'state.pt')",
            "source=A.sha(_H['base_path'])", "identity hashes the rebuild base config instead of the mouse hound_v1.json (spec 3.3 H4)"),
    'H5': (('gt', 'regB'),
           "    base=json.loads((ROOT/'configs/hound_v1.json').read_text()) if continuation else json.loads((source/'manifest.json').read_text())['base_config'];a=np.load(prepared)\n"
           "    if continuation:\n        from hound_pair_data import load_frozen\n        d=load_frozen(C,prepared)\n    else:d=C.load(base)\n",
           "    base=_H['base'];a=np.load(prepared)   # H5: the rebuild base config and loader (src/hound_rebuild.py)\n"
           "    assert continuation;d=_H['load'](base,prepared)\n",
           "mouse loader reads the drive's pooled cells, scHPF usage and da2_42 counts (hound_pair_data.py:7-28); the rebuild loader returns the same keys and itself checks h and G @ Y = counts"),
    'H8a': (('gt', 'regB'), "mask=np.ones(28),", "mask=np.ones(_H['K1']),",
            "K + 1 coefficients (K = 40 scHPF factors from 829 + log depth) instead of 28 (684:125)"),
    'H7': (('gt',), SAVE_COUNT, H7 + SAVE_COUNT,
           "802's R5 known answer on the gt recipe too: recompute 256 frozen columns x 6 views (8 in a rehearsal) and match the copied cache within 1e-3 (spec 3.3, 3a)"),
    'H9a': (('gt', 'regB'),
            "    if continuation:\n        assert A.sha(frozen_count)==cfg['continuation_count_sha']\n"
            "        assert A.sha(initial_source/'best.pt')==cfg['continuation_checkpoint_sha']\n"
            "        assert A.sha(initial_source/'epoch_7_development.npz')==cfg['continuation_predictions_sha']\n",
            "    if continuation and _H['mode']!='count_cache':   # H9: the frozen cache is what count_cache builds\n"
            "        assert A.sha(frozen_count)==cfg['continuation_count_sha']\n"
            "    if continuation and _H['mode'] in ('train',):   # H10: write_start writes the start\n"
            "        assert A.sha(initial_source/'best.pt')==cfg['continuation_checkpoint_sha']\n"
            "        assert A.sha(initial_source/'epoch_7_development.npz')==cfg['continuation_predictions_sha']\n",
            "the sha gates of 684:195-198 stay for every input that exists in the mode"),
    'H9b': (('gt', 'regB'), "        if continuation and sp=='Mouse' and not cache.exists():\n",
            "        if continuation and sp=='Mouse' and not cache.exists() and _H['mode']!='count_cache':   # H9: count_cache computes the cache\n",
            "684:209 copies the frozen cache; in count_cache mode there is none to copy"),
    'H9c': (('gt', 'regB'), "        def save_count():R.atomic_npz(cache,columns=cols,values=baseline,done=done,identity=np.asarray(json.dumps(key)))\n",
            "        def save_count():R.atomic_npz(cache,columns=cols,values=baseline,done=done,identity=np.asarray(json.dumps(key)))\n"
            "        if rehearsal and _H['mode']=='count_cache':done[:,8:]=True   # H9: a rehearsal fills 8 columns (684:530's export pattern)\n",
            "rehearsal shrink of the count-cache loop (spec 3.3, 3a)"),
    'H9d': (('gt', 'regB'), SAVE_COUNT, COUNT_STOP, "count_cache mode stops after save_count() and records the cache sha"),
    'H10a': (('gt', 'regB'), "    small=preflight_only or rehearsal\n",
             "    small=preflight_only or rehearsal or _H['mode']=='write_start'   # H10: the start is written on CPU\n",
             "write_start runs on CPU (684's CPU accelerator stub), so the GPU job checks itself against a different process"),
    'H10b': (('gt', 'regB'), "torch.set_num_threads(2)", "torch.set_num_threads(_H['threads'])",
             "write_start uses cfg['rebuild']['write_start_threads'] CPU threads (2 otherwise, as 684)"),
    'H10c': (('gt', 'regB'), "        initial=torch.load(initial_source/'best.pt',map_location='cpu',weights_only=False)['state']\n",
             "        initial=torch.load(initial_source/'best.pt',map_location='cpu',weights_only=False)['state'] if _H['mode'] in ('train',) else "
             "dict(model={},head={k:v.detach().cpu().clone() for k,v in head.state_dict().items()},primate_head={})   # H10: no start yet; 790 S2 resets below\n",
             "write_start (and count_cache, which stops earlier) has no start to load; the empty state loads nothing"),
    'H6': (('gt', 'regB'),
           "    init=torch.load(profile/'best.pt',map_location='cpu',weights_only=False)['state'];model.load_state_dict(init['adapters'],strict=False)\n"
           "    ref=init['head'] if continuation else torch.load(source/'state.pt',map_location='cpu',weights_only=False)['best_state']['head']\n"
           "    head=Specialist(ref,28).to(device);head.load_state_dict(init['head']);head.log_temperature.requires_grad_(False)\n",
           "    ref={'W':torch.zeros(_H['K1'],256),'u':torch.zeros(_H['K1'])}   # H6: zero readout reference (no profile member); 790 S2 then sets W random, u 0, temperature 1\n"
           "    head=_H['Specialist'](ref,_H['K1']).to(device);head.log_temperature.requires_grad_(False)   # H8: K + 1 rows (src/hound_specialist.py:9 asserts 28)\n",
           "spec 3.3 H6 and the K + 1 shape of src/hound_specialist.py:9 (a launcher subclass; the src file is unchanged)"),
    'H8b': (('gt', 'regB'), "        return torch.cat([w[:,:27]*scale,w[:,27:]],-1)\n",
            "        return torch.cat([w[:,:_H['K1']-1]*scale,w[:,_H['K1']-1:]],-1)   # H8: K factor columns, then depth\n",
            "readout temperature applies to the K factor columns, not to depth (684:306)"),
    'H10d': (('gt', 'regB'), PARENT_OLD, PARENT_NEW, "684:520-523 read the start's saved predictions, which write_start is about to write"),
    'H8c': (('gt', 'regB'), "values=np.zeros((*shape,28),np.float32)", "values=np.zeros((*shape,_H['K1']),np.float32)",
            "export width K + 1 (684:527)"),
    'H12': (('gt', 'regB'), "        err=0.;parity_ids=np.random.default_rng(seed).choice(nv,cfg['initial_parity_peaks'],False)\n",
            "        err=0.;parity_ids=np.random.default_rng(seed).choice(8 if rehearsal else nv,cfg['initial_parity_peaks'],False)   # H12 (834): a rehearsal start exports columns 0-7 only (684:530)\n",
            "rehearsal only: the start gate compares the 8 columns a rehearsal export fills (684:530 done[:,8:]=True); production draws from all nv columns, unchanged"),
    'H11': (('gt', 'regB'), "        pending.unlink(missing_ok=True)\n    if not history:\n",
            "        pending.unlink(missing_ok=True)\n" + STOPS + "    if not history:\n",
            "write_start: save the start and export it with 684's export()"),
}


def upstream(recipe):
    """790's EDITS (gt) or 802's EDITS, which are 790's plus R1..R7 (regB), from their files; nothing is run."""
    path = LAUNCHERS[recipe]; src = path.read_text(); assert src.count(MARK) == 1
    ns = {'__file__': str(path), '__name__': 'edits' + path.name[:3]}
    exec(compile(src.split(MARK)[0], str(path), 'exec'), ns)
    return ns['SOURCE'], dict(ns['EDITS']), hashlib.sha256(src.encode()).hexdigest()


def patch(recipe):
    source, edits, upstream_sha = upstream(recipe)
    original = text = source.read_text(); rows = []
    assert not set(edits) & set(EDITS)
    line = lambda s: original[:original.index(s)].count('\n') + 1 if original.count(s) == 1 else None
    for name, (old, new) in edits.items():
        assert text.count(old) == 1, (name, 'must match script 684 (after the earlier edits) exactly once', text.count(old))
        rows.append((name, LAUNCHERS[recipe].name if name.startswith('R') else '790_hound_mouse_only_scratch.py', line(old), text.count(old)))
        text = text.replace(old, new)
    for name, (recipes, old, new, why) in EDITS.items():
        if recipe not in recipes:
            continue
        assert text.count(old) == 1, (name, 'must match script 684 (after the earlier edits) exactly once', text.count(old))
        rows.append((name, Path(__file__).name, line(old), text.count(old)))
        text = text.replace(old, new)
    return source, compile(text, str(source), 'exec'), text, rows, hashlib.sha256(original.encode()).hexdigest(), upstream_sha


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def option(name, flag=False):
    """Remove one of this launcher's own options from sys.argv (684's argparse does not know them)."""
    if name not in sys.argv:
        return False if flag else None
    i = sys.argv.index(name); value = True if flag else sys.argv[i + 1]
    del sys.argv[i:i + (1 if flag else 2)]
    return value


if '--check-edits' in sys.argv:
    for recipe in LAUNCHERS:
        _, _, text, rows, source_sha, upstream_sha = patch(recipe)
        for name, where, at, count in rows:
            print(f'EDIT {recipe:4s} {name:5s} from {where:34s} 684 line {at if at else "(text of an earlier edit)"!s:>4s} matched {count}x')
        print('REBUILD_PATCH', dict(recipe=recipe, source=source_sha, upstream=upstream_sha, patched=hashlib.sha256(text.encode()).hexdigest(),
                                  edits=[r[0] for r in rows], compiled=True, launcher=sha(__file__)), flush=True)
    sys.exit(0)

mode = [m for m, on in (('count_cache', option('--count-cache-only', True)), ('write_start', option('--write-start', True))) if on]
checkpoint = None
assert len(mode) <= 1, ('choose one mode', mode); mode = mode[0] if mode else 'train'
assert '--stage-a' not in sys.argv and sys.argv[sys.argv.index('--arm') + 1] == 'mouse_control'
value = lambda name: sys.argv[sys.argv.index(name) + 1]
rehearsal = '--rehearsal' in sys.argv
cfg = json.loads(Path(value('--config')).read_text()); hc = cfg['rebuild']; recipe = hc['recipe']
assert recipe in LAUNCHERS and ('regions' in cfg) == (recipe == 'regB')
assert cfg['scratch']['start'] == 'genome_tuned' and cfg['source_species'] == [] and cfg['arm_change'] is None
assert not cfg['motif']['enabled'] and cfg['native_reference'] is None and cfg['sealed_test_open'] is False
assert mode == 'train' or recipe == 'gt', 'the count cache and the start are shared by the recipes of an arm: write them with the gt config'
need = {'train': ['mouse_peaks_per_joint_epoch', 'continuation_count_sha', 'continuation_checkpoint_sha', 'continuation_predictions_sha'],
        'count_cache': ['mouse_peaks_per_joint_epoch'], 'write_start': ['mouse_peaks_per_joint_epoch', 'continuation_count_sha']}
missing = [k for k in need[mode] if cfg.get(k) is None] + (['regions.sha'] if recipe == 'regB' and cfg['regions']['sha'] is None else [])
base_path = ROOT / hc['base_config']; base = json.loads(base_path.read_text())
missing += [k for k in ('schpf_k', 'reference', 'reference_step', 'borzoi_weights_sha256') if base.get(k) is None]
if missing:
    sys.exit(f'UNFILLED {missing}: write the upstream outputs first and put their values in the configs; nothing was run')
for flag, key in (('--prepared', 'prepared'), ('--source', 'source_dir'), ('--parent', 'parent')):
    assert Path(value(flag)) == Path(base[key]), (flag, 'differs from the base config', value(flag), base[key])

import numpy as np
import torch
sys.path.insert(0, str(ROOT / 'src'))
import pandas as pd
from scipy import sparse
import hound_rebuild as HR
from hound_specialist import Specialist

K1 = int(np.load(base['prepared'])['h'].shape[1]); assert K1 == base['schpf_k'] + 1, (K1, base['schpf_k'])
NOWHERE = Path('/nonexistent/hound_rebuild_reads_no_october_mouse_data')


class RebuildSpecialist(Specialist):
    """src/hound_specialist.py's Specialist with K + 1 coefficients where it hard-codes 28 (line 9) and 27 (line 18)."""
    def __init__(self, reference, dimensions):
        torch.nn.Module.__init__(self); old = reference['W'].shape[0]
        assert old == dimensions == K1
        self.W = torch.nn.Parameter(torch.zeros(dimensions, reference['W'].shape[1]))
        self.u = torch.nn.Parameter(torch.zeros(dimensions))
        with torch.no_grad():
            self.W[:old].copy_(reference['W'] / old ** 0.5)
            self.u[:old].copy_(reference['u'])
        self.log_temperature = torch.nn.Parameter(torch.tensor(0.))

    def forward(self, h, z):
        w = self.u + z @ self.W.T; k = K1 - 1
        depth = h[:, k:k + 1] @ w[:, k:k + 1].T
        return depth + self.log_temperature.clamp(np.log(.5), np.log(4.)).exp() * (h @ w.T - depth)


def install(C, A):
    def initialize(b, device):
        """370:44-53 with the public mouse Borzoi and the 831 genome-tuned reader named in the base config (sha from 831 reference.json)."""
        assert b is base
        T = C.module('324_v2_trunk_probe.py'); probe = T.probe
        assert sha(b['borzoi_weights']) == b['borzoi_weights_sha256']
        model = probe['Borzoi'](probe['BorzoiConfig'](**json.loads(Path(b['borzoi_config']).read_text())))
        model.load_state_dict(probe['load_file'](str(b['borzoi_weights'])), strict=True)
        model.requires_grad_(False); T.add_adapters(model); T.add_tower_adapters(model)
        ref = json.loads((Path(b['v2_root']) / 'reference.json').read_text()); assert ref['reference'] == b['reference'] and ref['reference_step'] == b['reference_step']
        assert sha(Path(b['v2_root']) / b['reference'] / 'state.pt') == ref['state_sha256'], 'stage-2 state changed since 831 recorded it'
        ck = torch.load(Path(b['v2_root']) / b['reference'] / 'state.pt', map_location='cpu', weights_only=False)
        assert ck['step'] == b['reference_step']
        keys = {k for k in model.state_dict() if k.endswith(('.A', '.B'))}; assert keys == set(ck['model'])
        result = model.load_state_dict(ck['model'], strict=False); assert not result.unexpected_keys
        return model.eval().to(device), T
    C.V2 = Path(base['v2_root']); C.GEN = C.BASE = C.BORZOI = NOWHERE; A.initialize = initialize


def load(b, prepared):
    """hound_pair_data.load_frozen keys from the rebuild inputs: the stage-3 cohort of the 835 selection, K = 40 design h,
    stored counts. Known answers: h equals the prepared h (1e-12); group sums of the fit nuclei equal the prepared counts."""
    rc = HR.load_config(ROOT / b['rebuild_config']); a = np.load(prepared, allow_pickle=True)
    H = HR.cells_and_h(rc); m, pan = HR.panels(rc)
    ids = pd.Index(H['ids']).get_indexer(a['cell_ids'].astype(str)); assert (ids >= 0).all()
    np.testing.assert_allclose(H['h'][ids], a['h'], rtol=0, atol=1e-12)
    cells = H['cells'].iloc[ids]; y = HR.counts(rc, cells, pan); g = a['groups']
    G = sparse.csr_matrix((np.ones(len(g)), (g, np.arange(len(g)))), shape=(int(g.max()) + 1, len(g)))
    assert np.array_equal((G @ y['train'][a['fit']][:, a['columns']]).toarray().astype(np.float32), a['counts']), 'loader counts are not the prepared counts'
    print('REBUILD_LOADER', dict(nuclei=len(ids), fit=len(a['fit']), val=len(a['val']), K1=a['h'].shape[1], columns=len(a['columns'])), flush=True)
    return dict(cells=cells, h=a['h'], fit=a['fit'], val=a['val'], m=pan, y=y)


source, code, text, rows, source_sha, upstream_sha = patch(recipe)
identity = dict(launcher=sha(__file__), recipe=recipe, mode=mode, k_plus_1=K1, base_config=sha(base_path), loader=sha(ROOT / 'src/hound_rebuild.py'),
                patched=hashlib.sha256(text.encode()).hexdigest(), upstream=upstream_sha)
_H = dict(mode=mode, K1=K1, base=base, base_path=base_path, install=install, load=load, Specialist=RebuildSpecialist, identity=identity,
          threads=hc['write_start_threads'] if mode == 'write_start' and not rehearsal else 2)
print('REBUILD_PATCH', dict(identity, source=source_sha, edits=[r[0] for r in rows]), flush=True)
exec(code, {'__name__': '__main__', '__file__': str(source), '_H': _H})

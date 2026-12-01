"""Mouse-only HOUND trained in ONE run from the public Borzoi weights, with its predictions saved after every pass."""
from pathlib import Path
import hashlib, sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'scripts/684_hound_arm_train.py'
RESET = """        head.load_state_dict(initial['head'])
    # S2: back to the public model (see scripts/790_hound_mouse_only_scratch.py)
    _start=cfg['scratch'].get('start','public');assert _start in ('public','genome_tuned')
    if _start=='public':
        _probe=T.probe
        _m=_probe['Borzoi'](_probe['BorzoiConfig'](**json.loads((C.BORZOI/'checkpoint/config.json').read_text())))
        _m.load_state_dict(_probe['load_file'](str(C.BORZOI/'checkpoint/model.safetensors')),strict=True)
        _m.requires_grad_(False);T.add_adapters(_m);T.add_tower_adapters(_m)
    else:_m,_=A.initialize(base,'cpu')   # public Borzoi + the mouse-only genome-wide adapter stage (hound_v1 'reference', step 18,746): where every HOUND stage began
    S.set_context(_m,cfg['context'],_m.crop);_m.eval()
    expand_attention(_m,cfg['attention_rank'])
    _public=_m.state_dict()
    _trained=[k for k in _public if k.endswith(('.A','.B')) or k.startswith('unet1.1.conv_layer.base.')]
    assert _start!='public' or all(float(_public[k].abs().max())==0. for k in _trained if k.endswith('.B')),'fresh adapters must be an exact identity'
    _loaded=model.load_state_dict({k:_public[k] for k in _trained},strict=False);assert not _loaded.unexpected_keys
    _now=model.state_dict();assert set(_now)==set(_public)
    for _k,_v in _public.items():torch.testing.assert_close(_now[_k].cpu(),_v,atol=0,rtol=0,msg=_k)
    with torch.no_grad():
        _g=torch.Generator().manual_seed(seed+790)
        head.W.copy_(torch.randn(head.W.shape,generator=_g)*cfg['scratch']['head_init_std']);head.u.zero_();head.log_temperature.zero_()
    print('SCRATCH_START',dict(start=_start,reset_tensors=len(_trained),all_tensors_equal_public=len(_public),head_init_std=cfg['scratch']['head_init_std']),flush=True)
    del _m,_public,_now
    rotation=None
"""
EVENTS = """    if cfg['scratch'].get('events'):   # S8: profile targets with abutting fragments of one nucleus merged into one event (scripts 795, 797)
        _e=cfg['scratch']['events'];_ids=np.load(_e['cell_ids'],allow_pickle=True)['cell_ids'].astype(str)
        _rows=pd.Index(_ids).get_indexer(pd.Index(a['cell_ids'].astype(str)));assert (_rows>=0).all()
        _pick=lambda f:sparse.load_npz(Path(_e['dir'])/f).tocsr()[_rows][fit][:,columns].tocsc()
        _y=data['Mouse']['y'];_rec=_pick('recount_train.npz');_ev=_pick('events_train.npz')
        assert _rec.shape==_y.shape and (_rec!=_y).nnz==0,'known answer failed: the recount from raw fragments is not this run\\'s count matrix'
        assert _ev.nnz==_y.nnz and (_ev>_y).nnz==0 and ((_ev>0)!=(_y>0)).nnz==0
        _tr=lookup[train];_scale=float(_ev[:,_tr].sum()/_y[:,_tr].sum())
        data['Mouse'].update(y=_ev.astype(_y.dtype),normalization=data['Mouse']['normalization']*_scale)
        print('EVENT_TARGETS',dict(fragments=int(_y.sum()),events=int(_ev.sum()),entries_changed=int((_ev!=_y).nnz),normalization_scale=_scale),flush=True)
"""
GATE = """        assert err<2e-4,('Known answer failed: the audited checkpoint does not reproduce its saved predictions',err)
        restore(_scratch);_again=state()
        for _g in ('model','head'):
            for _k,_v in _scratch[_g].items():torch.testing.assert_close(_again[_g][_k],_v,atol=0,rtol=0)
        with torch.no_grad():_w0=float(coefficients('Mouse',nt+parity_ids[:infer]).abs().max())
        assert _w0<1.,('The scratch start should allocate almost uniformly across nuclei',_w0)
        print('SCRATCH_GATE',dict(known_answer_error=err,start_coefficient_max=_w0),flush=True)
"""
EDITS = {
    'S1': ("assert cfg['epochs_joint']==5 and cfg['epochs_polish']==2 and cfg['polish_trainable']=='head_only'",
           "assert arm=='mouse_control' and stage_a is None and continuation and cfg['epochs_joint']==cfg['scratch']['epochs_joint'] and cfg['epochs_polish']==2 and cfg['polish_trainable']=='head_only'"),
    'S2': ("        head.load_state_dict(initial['head'])\n    rotation=None\n", RESET),
    'S3a': ("        err=0.;parity_ids=np.random.default_rng(seed).choice(nv,cfg['initial_parity_peaks'],False)\n",
            "        _scratch=state();restore(initial)   # S3: known answer on the audited checkpoint, then back to the scratch state\n"
            "        err=0.;parity_ids=np.random.default_rng(seed).choice(nv,cfg['initial_parity_peaks'],False)\n"),
    'S3b': ("        assert err<2e-4,('Initializer prediction jump',err)\n", GATE),
    'S3c': ("                assert error<2e-4,('Native initializer jump',sp,error)\n",
            "                assert arm=='mouse_control'   # S3: primate readouts are unused passengers here; their start gate does not apply\n"),
    'S4': ("        history.append(row);R.atomic_torch(dict(state=state(),epoch=ep+1),out/f'epoch_{ep+1}.pt');epoch_norms=[];save(ep+1,0);offset=0\n",
           "        history.append(row);R.atomic_torch(dict(state=state(),epoch=ep+1),out/f'epoch_{ep+1}.pt');epoch_norms=[];save(ep+1,0);offset=0\n"
           "        export(ep+1)   # S4\n"),
    'S5': ("    for epoch in sorted(set([cfg['epochs_joint'],cfg['epochs_joint']+cfg['epochs_polish'],best_epoch])):",
           "    for epoch in sorted(set(range(1,cfg['epochs_joint']+cfg['epochs_polish']+1))|{best_epoch}):"),
    'S6a': ("epochs=7,best_epoch=best_epoch,phase2A_epoch=5,phase2B_epoch=7,",
            "epochs=cfg['epochs_joint']+cfg['epochs_polish'],best_epoch=best_epoch,phase2A_epoch=cfg['epochs_joint'],phase2B_epoch=cfg['epochs_joint']+cfg['epochs_polish'],"),
    'S6b': ("for e in [5,7]}", "for e in [cfg['epochs_joint'],cfg['epochs_joint']+cfg['epochs_polish']]}"),
    'S8': ("y=d['y']['train'][fit][:,columns].tocsc())}\n    for sp in cfg['source_species']:", "y=d['y']['train'][fit][:,columns].tocsc())}\n" + EVENTS + "    for sp in cfg['source_species']:"),
}

text = SOURCE.read_text()
source_sha = hashlib.sha256(text.encode()).hexdigest()
for name, (old, new) in EDITS.items():
    assert text.count(old) == 1, (name, 'must match script 684 exactly once', text.count(old))
    text = text.replace(old, new)
code = compile(text, str(SOURCE), 'exec')
print('SCRATCH_PATCH', dict(source=source_sha, patched=hashlib.sha256(text.encode()).hexdigest(), edits=list(EDITS),
                            launcher=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), flush=True)
if '--check-edits' in sys.argv:
    sys.exit(0)
assert '--stage-a' not in sys.argv and sys.argv[sys.argv.index('--arm') + 1] == 'mouse_control'
exec(code, {'__name__': '__main__', '__file__': str(SOURCE)})

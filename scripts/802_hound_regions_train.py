"""HOUND change 1, launcher: train HOUND's cell-specific step on its current regions PLUS one class of regions it skips."""
from pathlib import Path
import hashlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
L790 = ROOT / 'scripts/790_hound_mouse_only_scratch.py'
src = L790.read_text()
MARK = "\ntext = SOURCE.read_text()\n"
assert src.count(MARK) == 1
ns = {'__file__': str(L790), '__name__': 'edits790'}
exec(compile(src.split(MARK)[0], str(L790), 'exec'), ns)            # 790's definitions only: SOURCE, EDITS (nothing is run)
SOURCE, EDITS = ns['SOURCE'], dict(ns['EDITS'])

R1_OLD = "    fit=d['fit'];nt=len(d['m']['train']);nv=len(d['m']['validation']);columns=a['columns']\n    assert len(train)*2==cfg['mouse_peaks_per_joint_epoch']\n"
R1_NEW = R1_OLD + """    # R1 (scripts/802_hound_regions_train.py): this arm's region set; the prepared file itself is unchanged
    _rg=cfg['regions'];_r=np.load(_rg['file']);assert A.sha(Path(_rg['file']))==_rg['sha'] and str(_r['prepared_sha'])==A.sha(prepared)
    assert _rg['pass_length']=='current_set' and _rg['loss_scale']=='arm_set' and _rg['added_ranking_weight']==0
    assert str(_r['panel_sha'])==hashlib.sha256('\\n'.join(d['m']['train'].peak).encode()).hexdigest(),'the region file indexes another peak table'
    train0,columns0=train,columns;np.testing.assert_array_equal(_r['base_train'],train0);np.testing.assert_array_equal(_r['base_columns'],columns0)
    assert np.array_equal(columns0,np.unique(columns0))
    added=np.array([],np.int64) if _rg['arm']=='same' else _r['added_'+_rg['arm']].astype(np.int64)
    if rehearsal:added=added[:8]
    _iw=d['m']['train'].window_id.isin(d['m']['train'].window_id.iloc[a['inner']].unique()).to_numpy()
    assert len(np.unique(added))==len(added) and (added>=0).all() and (added<nt).all() and not _iw[added].any() and not _iw[train0].any()
    assert not np.isin(added,np.r_[train0,a['inner'],a['sentinel']]).any()
    train=np.r_[train0,added].astype(train0.dtype);columns=np.union1d(columns0,added).astype(columns0.dtype)
    _rel0=np.zeros(len(columns),np.float32);_rel0[np.searchsorted(columns,columns0)]=a['reliability']   # stored weights; 0 on new columns
    _rel=_rel0.copy();_rel[np.searchsorted(columns,added)]=0.   # training: the ranking term is off for every added region
    _norm0=float(a['counts'][:,np.searchsorted(columns0,train0)].sum(0).mean())
    print('REGIONS',dict(arm=_rg['arm'],current=len(train0),added=len(added),train=len(train),columns=len(columns),new_count_columns=len(columns)-len(columns0),stored_weights_set_to_zero=int((_rel!=_rel0).sum())),flush=True)
"""
R2C = """    # R2c: the trainer's own loss-scale rule on the arm's set; the learning-curve rows keep the current set's scale and weights
    _q=data['Mouse'];_tot=np.asarray(_q['y'].sum(0)).ravel().astype(np.float32)
    np.testing.assert_array_equal(_tot[lookup[columns0]],a['counts'].sum(0))   # known answer: this run's count matrix is the one the prepared totals came from
    _q['normalization']=float(_tot[lookup[train]].mean());_q['normalization_report']=float(_tot[lookup[train0]].mean());assert _q['normalization_report']==_norm0
    _q['reliability_report']=torch.tensor(_rel0,device=device,dtype=torch.float32)
"""
R5_OLD = "        save_count();logM=logsumexp(baseline,0)-np.log(len(views));alpha=0.\n"
R5_NEW = """        if sp=='Mouse':   # R5 known answer: this job's totals path reproduces frozen totals it did not compute
            _k=np.sort(np.random.default_rng(seed).choice(columns0,8 if rehearsal else 256,False));_p=np.searchsorted(cols,_k);_err=0.
            _f=np.load(frozen_count)['values'][:,np.searchsorted(columns0,_k)]
            with torch.no_grad():
                for iv,view in enumerate(views):
                    for j in range(0,len(_k),infer):_err=max(_err,float((count_head(embedding(sp,_k[j:j+infer],view=view)).squeeze(1).cpu()-torch.tensor(_f[iv,j:j+infer])).abs().max()))
            np.testing.assert_array_equal(baseline[:,_p],_f);assert done.all() and _err<1e-3,('count totals known answer failed',_err)
            print('REGIONS_COUNT_KNOWN_ANSWER',dict(columns=len(_k),views=len(views),max_abs_error=_err,count_columns=len(cols)),flush=True)
""" + R5_OLD
R7_DEF = """    def _side(epoch):   # R7: loss on a fixed sample of the added regions, in a side file
        if not len(added):return
        _path=out/'regions_added_curve.json';_h=json.loads(_path.read_text()) if _path.exists() else []
        if any(r['epoch']==epoch for r in _h):return
        _ids=np.sort(np.random.default_rng(seed+802).choice(added,min(len(added),4 if rehearsal else 1024),False))
        _h.append(dict(epoch=epoch,regions=len(_ids),**objective('Mouse',_ids)));A.save_json(_h,_path)
    def selection(inner):
"""
R = {
    'R1': (R1_OLD, R1_NEW),
    'R2': ("reliability=a['reliability'],normalization=float(a['counts'][:,lookup[train]].sum(0).mean()) if continuation else",
           "reliability=_rel,normalization=_norm0 if continuation else"),
    'R2c': ("    if cfg['scratch'].get('events'):   # S8:", R2C + "    if cfg['scratch'].get('events'):   # S8:"),
    'R2b': ("        _tr=lookup[train];_scale=float(_ev[:,_tr].sum()/_y[:,_tr].sum())\n",
            "        _tr=lookup[train];_scale=float(_ev[:,_tr].sum()/_y[:,_tr].sum())\n"
            "        _t0=lookup[train0];data['Mouse']['normalization_report']*=float(_ev[:,_t0].sum()/_y[:,_t0].sum())   # R2b\n"),
    'R2d': ("        return profile_loss(eta,q['logM'][idx],y,q['groups'],q['group_exposure'],q['weights'],q['reliability'][idx],float(q['normalization']),cfg['profile_auxiliary_weight'],q.get('aux_groups'))\n",
            "        _cur=sp=='Mouse' and not training and predicted is None   # R2d: learning-curve rows on the current set's scale and weights\n"
            "        return profile_loss(eta,q['logM'][idx],y,q['groups'],q['group_exposure'],q['weights'],(q['reliability_report'] if _cur else q['reliability'])[idx],float(q['normalization_report'] if _cur else q['normalization']),cfg['profile_auxiliary_weight'],q.get('aux_groups'))\n"),
    'R3a': ("        return np.concatenate([rng.permutation(train) for _ in range(1 if polish else 2)]),{}\n",
            "        return np.concatenate([rng.permutation(train) for _ in range(1 if polish else 2)])[:len(train0)*(1 if polish else 2)],{}   # R3: a pass keeps its length\n"),
    'R3b': ("        expected=np.concatenate([expected_rng.permutation(train) for _ in range(1 if epoch>=5 else 2)])\n",
            "        expected=np.concatenate([expected_rng.permutation(train) for _ in range(1 if epoch>=5 else 2)])[:len(train0)*(1 if epoch>=5 else 2)]\n"),
    'R4': ("            import shutil\n            shutil.copyfile(frozen_count,cache)\n",
           "            _f=np.load(frozen_count);np.testing.assert_array_equal(_f['columns'],columns0);assert _f['done'].all()   # R4: frozen totals on the current columns, the rest filled below\n"
           "            _p=np.searchsorted(cols,columns0);_v=np.zeros(shape,np.float32);_d=np.zeros(shape,bool);_v[:,_p]=_f['values'];_d[:,_p]=True\n"
           "            R.atomic_npz(cache,columns=cols,values=_v,done=_d,identity=np.asarray(json.dumps(key)))\n"),
    'R5': (R5_OLD, R5_NEW),
    'R6': ("        if rehearsal:order=order[:cfg['batch']]\n",
           "        if rehearsal:order=np.r_[added[:cfg['batch']//2],order][:cfg['batch']].astype(order.dtype)   # R6: the rehearsal trains on added regions too\n"),
    'R7a': ("    def selection(inner):\n", R7_DEF),
    'R7b': ("        history.append(row);best=selection(row['inner']);best_state=state();save(0,0)\n",
            "        history.append(row);best=selection(row['inner']);best_state=state();save(0,0)\n        _side(0)   # R7\n"),
    'R7c': ("        export(ep+1)   # S4\n", "        export(ep+1)   # S4\n        _side(ep+1)   # R7\n"),
}
assert not set(R) & set(EDITS)
EDITS.update(R)

text = SOURCE.read_text()
for name, (old, new) in EDITS.items():
    assert text.count(old) == 1, (name, 'must match script 684 (after the earlier edits) exactly once', text.count(old))
    text = text.replace(old, new)
code = compile(text, str(SOURCE), 'exec')
print('REGIONS_PATCH', dict(source=hashlib.sha256(SOURCE.read_bytes()).hexdigest(), patched=hashlib.sha256(text.encode()).hexdigest(), edits=list(EDITS),
                            launcher790=hashlib.sha256(src.encode()).hexdigest(), launcher=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), flush=True)
if '--check-edits' in sys.argv:
    sys.exit(0)
assert '--stage-a' not in sys.argv and sys.argv[sys.argv.index('--arm') + 1] == 'mouse_control'
assert 'regions' in json.loads(Path(sys.argv[sys.argv.index('--config') + 1]).read_text()), 'this launcher needs a config written by scripts/802_hound_regions_prepare.py'
exec(code, {'__name__': '__main__', '__file__': str(SOURCE)})

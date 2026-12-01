"""Joint LoRA/head corrective arms, each starting at the immutable reference."""
import copy
import time
import numpy as np
import torch


def run_joint(R, d, cfg, out, targets, partition, objective, meter):
    A, C = R.A, R.C
    p = cfg['corrective']; name = 'joint_'+objective; dest = out/name; dest.mkdir(exist_ok=True)
    if (dest/'complete.json').exists():
        import json
        return json.loads((dest/'complete.json').read_text())
    fit, val = d['fit'], d['val']; tc = partition['train']; m = d['m']['train']
    torch.manual_seed(cfg['seed']); model, T = A.initialize(cfg, 'cuda')
    for n, v in model.named_parameters(): v.requires_grad_(n.endswith(('.A', '.B')))
    head = A.Bilinear(d['theta'], 28, 256).to('cuda')
    adapters = [v for v in model.parameters() if v.requires_grad]
    opt = torch.optim.Adam([dict(params=adapters, lr=p['adapter_lr']), dict(params=head.parameters(), lr=p['joint_head_lr'])])
    h = torch.tensor(d['h'], dtype=torch.float32, device='cuda')
    groups = torch.tensor(partition['groups'], device='cuda')
    target = {k:torch.tensor(targets['train'][k], dtype=torch.float32, device='cuda') for k in ('w', 'precision', 'gate', 'center')}
    lookup = {int(c):i for i, c in enumerate(tc)}
    windows = m.iloc[tc].window_id.unique(); order = []
    for ep in range(int(np.ceil(p['joint_windows']/len(windows)))):
        order.extend(np.random.default_rng(cfg['seed']+ep).permutation(windows))
    order = order[:p['joint_windows']]
    assert len(order) % p['joint_accum'] == 0
    wh = np.load(C.V2/'head_inputs/head_inputs.npz')
    mean, std, P = [torch.tensor(wh[k], dtype=torch.float32, device='cuda') for k in ('whiten_mean', 'whiten_std', 'whiten_P')]
    fasta = T.probe['pysam'].FastaFile(str(R.ROOT/'cache/genome/genome.bgzf.fa.gz'))
    def forward(rows, grad=False):
        r = rows.iloc[0]; arr, _ = T.probe['encoded'](fasta, r.chrom, int(r.input_start), int(r.input_end))
        emb = T.features_tower(model, torch.tensor(arr[None], device='cuda'), checkpoint=grad)
        raw = torch.stack([T.probe['pool_interval'](emb[0], int(r.start), int(r.end), int(rows.iloc[0].output_start)) for r in rows.itertuples()])
        return (raw-mean)/std@P
    def weights():
        return dict(adapters={k:v.detach().cpu().clone() for k,v in model.state_dict().items() if k.endswith(('.A', '.B'))},
                    head={k:v.detach().cpu().clone() for k,v in head.state_dict().items()})
    def load(value):
        model.load_state_dict(value['adapters'], strict=False); head.load_state_dict(value['head'])
    def evaluate(cols, draws, persist=False):
        panel = d['m']['validation'].iloc[cols]
        path = dest/'confirmation_partial.npz'
        q = dict(np.load(path)) if persist and path.exists() else dict(predictions=np.zeros((len(val), len(cols)), np.float32),
            coefficients=np.zeros((len(cols), 28), np.float32), done=np.zeros(len(cols), bool))
        for j, wid in enumerate(panel.window_id.unique()):
            ids = np.flatnonzero(panel.window_id.eq(wid))
            if q['done'][ids].all(): continue
            if not meter.can_step(60):
                if persist: R.atomic_npz(path, **q)
                meter.save(); return None
            with torch.no_grad():
                z = forward(panel.iloc[ids]); q['predictions'][:, ids] = head(h[val], z).clamp(-18, 12).exp().cpu().numpy()
                q['coefficients'][ids] = R.slopes(head, z).cpu().numpy()
            q['done'][ids] = True
            if persist and (j+1) % 32 == 0: R.atomic_npz(path, **q); meter.save()
        if persist: R.atomic_npz(path, **q)
        _, block = np.unique(panel.window_id, return_inverse=True)
        score, boot = C.metric(d['y']['validation'][val][:, cols], q['predictions'].astype(float), block, draws, cfg['seed'])
        score['selectivity'] = R.selectivity(q['coefficients'], targets['validation']['w'][cols], targets['train']['center'], targets['validation']['gate'][cols])
        return score, q, boot
    start = 0; best = -float('inf'); best_state = None; bad = 0; history = []; trained = False; training_seconds = 0.
    checkpoint = dest/'state.pt'
    if checkpoint.exists():
        ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
        assert ck['identity'] == A.sha(out/'manifest.json')
        load(ck['weights']); opt.load_state_dict(ck['optimizer'])
        start, best, best_state, bad, history, trained, training_seconds = (ck[k] for k in ('seen', 'best', 'best_state', 'bad', 'history', 'trained', 'training_seconds'))
        torch.set_rng_state(ck['rng']); torch.cuda.set_rng_state_all([x.cpu() for x in ck['cuda_rng']])
    def save(seen):
        R.atomic_torch(dict(identity=A.sha(out/'manifest.json'), weights=weights(), optimizer=opt.state_dict(),
            seen=seen, best=best, best_state=best_state, bad=bad, history=history, trained=trained,
            training_seconds=training_seconds, rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()), checkpoint)
        A.save_json(history, dest/'learning_curve.json'); meter.save()
    if not history:
        result = evaluate(partition['monitor'], p['monitor_bootstraps'])
        if result is None: return None
        score, q, _ = result
        ref = C.predict_panel(d, val, partition['monitor'])
        error = float(np.max(np.abs(np.log(q['predictions'])-np.log(ref))))
        assert error < p['fresh_reference_lograte_tolerance'], 'Fresh reference parity failed before updates'
        A.save_json(dict(max_lograte_error=error, identical_initial_checkpoint=True, separate_head_warmup=False,
            cached_full_development_score=p['reference_score'], fresh_monitor_score=score['pooled_r_fraction']), dest/'reference_parity.json')
        best = score['pooled_r_fraction']; best_state = weights(); history.append(dict(windows=0, updates=0, monitor=score, checkpoint_selected=True)); save(0)
        print(name, 'INITIAL', score, flush=True)
    seen = start
    if not trained and start > history[-1]['windows'] and start % p['joint_monitor_every'] == 0:
        result = evaluate(partition['monitor'], p['monitor_bootstraps'])
        if result is None: return None
        score, _, _ = result; selected = score['pooled_r_fraction'] > best+p['minimum_improvement']
        history.append(dict(windows=start, updates=start//p['joint_accum'], monitor=score, checkpoint_selected=selected))
        if selected: best = score['pooled_r_fraction']; best_state = weights(); bad = 0
        else: bad += 1
        trained = start == len(order) or (start >= p['joint_minimum_windows'] and bad >= p['joint_patience'])
        save(start)
    if not trained:
        for begin in range(start, len(order), p['joint_accum']):
            if not meter.can_step(600): save(begin); return None
            t0 = time.monotonic(); opt.zero_grad(); update = begin//p['joint_accum']+1
            scale = min(1., update/p['optimizer_lr_warmup_updates'])
            opt.param_groups[0]['lr'] = p['adapter_lr']*scale; opt.param_groups[1]['lr'] = p['joint_head_lr']*scale
            for wid in order[begin:begin+p['joint_accum']]:
                rows = m.loc[m.window_id.eq(wid)]; cols = rows.index.to_numpy(); ids = np.array([lookup[int(c)] for c in cols])
                y = torch.tensor(d['y']['train'][fit][:, cols].toarray(), dtype=torch.float32, device='cuda')
                z = forward(rows, True); eta = head(h[fit], z)
                if objective == 'poisson': loss = A.profile_loss(eta, y)
                elif objective == 'microstate': loss = R.microstate_loss(eta, y, groups, target['gate'][ids], p['profile_weight'])
                else:
                    total, _ = A.poisson_parts(eta, y)
                    loss = total.sum()+p['coefficient_weight']*R.coefficient_loss(R.slopes(head, z), target['w'][ids], target['precision'][ids], target['center'], p['cosine_weight'])
                assert torch.isfinite(loss); (loss/p['joint_accum']).backward()
            torch.nn.utils.clip_grad_norm_(adapters+list(head.parameters()), 1.); opt.step(); torch.cuda.synchronize()
            training_seconds += time.monotonic()-t0; seen = begin+p['joint_accum']; save(seen)
            if seen % 64 == 0: print(name, 'saved windows', seen, '/', len(order), flush=True)
            if seen % p['joint_monitor_every'] == 0 or seen == len(order):
                result = evaluate(partition['monitor'], p['monitor_bootstraps'])
                if result is None: return None
                score, _, _ = result
                selected = score['pooled_r_fraction'] > best+p['minimum_improvement']
                history.append(dict(windows=seen, updates=seen//p['joint_accum'], monitor=score, checkpoint_selected=selected))
                if score['pooled_r_fraction'] > best+p['minimum_improvement']:
                    best = score['pooled_r_fraction']; best_state = weights(); bad = 0
                else: bad += 1
                trained = seen == len(order) or (seen >= p['joint_minimum_windows'] and bad >= p['joint_patience'])
                save(seen); print(name, 'MONITOR', seen, score, flush=True)
                if trained: break
    load(best_state); R.atomic_torch(dict(weights=best_state), dest/'best.pt')
    cols = partition['confirmation']; evaluated = evaluate(cols, cfg['bootstrap_draws'], persist=True)
    if evaluated is None: return None
    score, q, boot = evaluated
    _, block = np.unique(d['m']['validation'].iloc[cols].window_id, return_inverse=True)
    refscore, rb = C.metric(d['y']['validation'][val][:, cols], C.predict_panel(d, val, cols), block, cfg['bootstrap_draws'], cfg['seed'])
    R.atomic_npz(dest/'confirmation.npz', columns=cols, predictions=q['predictions'], coefficients=q['coefficients'], bootstrap=boot)
    result = dict(arm=name, objective=objective, metrics=score, reference=refscore, delta=score['pooled_r_fraction']-refscore['pooled_r_fraction'],
        paired_ci=np.quantile(boot-rb, [.025, .975]).tolist(), best_windows=[x for x in history if x['checkpoint_selected']][-1]['windows'],
        windows_seen=seen, updates=seen//p['joint_accum'], training_seconds=training_seconds, initial_reference_preserved=True, fold3_used=False)
    A.save_json(result, dest/'complete.json'); meter.save(); print('COMPLETE', name, result, flush=True)
    fasta.close(); del model, head, opt; torch.cuda.empty_cache(); return result

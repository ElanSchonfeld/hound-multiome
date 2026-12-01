"""Corrective HOUND round: immutable reference, cross-fit targets, matched heads."""
from pathlib import Path
import argparse
import copy
import importlib.util
import json
import sys
import time
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('accelerator', ROOT/'scripts/370_hound_accelerator.py')
A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A)
C = A.C
from hound_corrective import (microstates, fit_oracle, crossfit_gain, reliability,
    microstate_loss, coefficient_loss, slopes, selectivity)


def atomic_torch(value, path):
    tmp = path.with_suffix('.pending.pt'); torch.save(value, tmp); tmp.replace(path)


def atomic_npz(path, **values):
    tmp = path.with_suffix('.pending.npz'); np.savez_compressed(tmp, **values); tmp.replace(path)


def prepare(d, cfg, out, meter):
    p = cfg['corrective']; fit = d['fit']; rng = np.random.default_rng(cfg['seed'])
    h = torch.tensor(d['h'][fit], dtype=torch.float32, device='cuda')
    groups = microstates(d['h'][fit], d['cells'].iloc[fit]['sample'], p['microstates'], cfg['seed'])
    halves = np.empty(len(fit), int)
    for g in np.unique(groups):
        ids = rng.permutation(np.flatnonzero(groups == g)); halves[ids] = np.arange(len(ids)) % 2
    assert set(halves) == {0, 1}
    pd.DataFrame(dict(cell_id=d['cells'].index[fit], microstate=groups, half=halves)).to_csv(out/'fitting_cells.csv', index=False)
    halves_gpu = torch.tensor(halves, device='cuda')
    # Sample whole training windows without reading ATAC or development outcomes.
    windows = d['m']['train'].window_id.unique().copy(); rng.shuffle(windows)
    tc = np.flatnonzero(d['m']['train'].window_id.isin(windows[:p['train_windows']]))
    panels = dict(train=tc, validation=np.arange(len(d['m']['validation'])))
    targets = {}
    for split, cols in panels.items():
        d['m'][split].iloc[cols].to_csv(out/(split+'_panel.csv'), index=False)
        path = out/(split+'_oracle.npz')
        if path.exists():
            q = dict(np.load(path)); np.testing.assert_array_equal(q['columns'], cols)
        else:
            q = dict(columns=cols, w=np.zeros((len(cols), 28), np.float32), b=np.zeros(len(cols), np.float32),
                     wa=np.zeros((len(cols), 28), np.float32), wb=np.zeros((len(cols), 28), np.float32),
                     gain=np.zeros(len(cols)), counts=np.zeros(len(cols)), done=np.zeros(len(cols), bool))
        for start in range(0, len(cols), p['oracle_batch']):
            ids = np.arange(start, min(start+p['oracle_batch'], len(cols)))
            if q['done'][ids].all(): continue
            if not meter.can_step(120): atomic_npz(path, **q); meter.save(); return None
            y = torch.tensor(d['y'][split][fit][:, cols[ids]].toarray(), dtype=torch.float32, device='cuda')
            w, b, history = fit_oracle(h, y, p['oracle_steps'], p['oracle_lr'], cfg['free_l2'])
            ws, bs = [], []
            for half in (0, 1):
                keep = halves_gpu == half
                ww, bb, _ = fit_oracle(h[keep], y[keep], p['oracle_steps'], p['oracle_lr'], cfg['free_l2'])
                ws.append(ww); bs.append(bb)
            q['w'][ids] = w.cpu(); q['b'][ids] = b.cpu()
            q['wa'][ids] = ws[0].cpu(); q['wb'][ids] = ws[1].cpu()
            q['gain'][ids] = crossfit_gain(h, y, halves_gpu, ws, bs)
            q['counts'][ids] = y.sum(0).cpu(); q['done'][ids] = True
            atomic_npz(path, **q); meter.save()
            print('oracle', split, int(q['done'].sum()), '/', len(cols), 'loss', history, flush=True)
        q['gate'] = reliability(q['wa'], q['wb'], d['h'][fit], q['gain'], q['counts'],
                                p['reliability_r_floor'], p['profile_sd_floor'], p['min_counts'])
        targets[split] = q
    tr = targets['train']; va = targets['validation']
    assert (tr['gate'] > 0).sum() >= 10, 'Too few reliable training peaks for coefficient supervision'
    # The variance floor and precision normalization are fitted on training peaks only.
    error = (tr['wa']-tr['wb'])**2/4
    floor = np.maximum(np.median(error, axis=0), p['precision_variance_floor'])
    precision = 1/(error+floor)
    cap = np.quantile(precision, p['precision_cap_quantile'], axis=0)
    precision = np.minimum(precision, cap)*tr['gate'][:, None]
    scale = precision[tr['gate'] > 0].mean()
    center = np.average(tr['w'], axis=0, weights=tr['gate'])
    for split, q in targets.items():
        q['precision'] = np.minimum(1/((q['wa']-q['wb'])**2/4+floor), cap)*q['gate'][:, None]/scale
        q['center'] = center; atomic_npz(out/(split+'_oracle.npz'), **q)
    # Half representative, half enriched; all selection labels use FITTING cells.
    vm = d['m']['validation']; vw = vm.window_id.unique().copy(); rng.shuffle(vw)
    candidate = np.flatnonzero(vm.window_id.isin(vw[:p['monitor_candidate_windows']]))
    assert len(candidate) >= p['monitor_peaks']
    abundance = np.asarray(pd.qcut(pd.Series(va['counts'][candidate]).rank(method='first'), 4, labels=False))
    chosen = []
    for group in np.unique(abundance):
        pool = candidate[abundance == group]; n = p['monitor_peaks']//len(np.unique(abundance))
        uniform = rng.choice(pool, n//2, replace=False)
        rest = np.setdiff1d(pool, uniform)
        enrichment = va['gate'][rest]*np.maximum(va['gain'][rest], 0)+1e-8
        extra = rng.choice(rest, n-len(uniform), replace=False, p=enrichment/enrichment.sum())
        chosen.extend(np.r_[uniform, extra])
    monitor = np.sort(chosen)
    # Exclude entire candidate windows from confirmation, including unselected peaks.
    confirmation = np.flatnonzero(~vm.window_id.isin(vw[:p['monitor_candidate_windows']]))
    assert len(monitor) >= 512 and not set(vm.iloc[monitor].window_id) & set(vm.iloc[confirmation].window_id)
    atomic_npz(out/'partition.npz', train=tc, monitor=monitor, confirmation=confirmation, groups=groups, halves=halves)
    report = dict(train_peaks=len(tc), monitor_peaks=len(monitor), confirmation_peaks=len(confirmation),
        reliable_train_peaks=int((tr['gate'] > 0).sum()), reliable_monitor_peaks=int((va['gate'][monitor] > 0).sum()),
        microstate_sizes=np.bincount(groups).tolist(), precision_floor=floor.tolist(), precision_cap=cap.tolist(),
        fold3_used=False, selection='fitting-cell ATAC only; equal abundance quartiles, half uniform and half cross-fit gain/reliability enriched',
        confirmation='remaining fold-4 windows; historically reused development, not a new final test')
    A.save_json(report, out/'preparation.json'); print('PREPARED', report, flush=True)
    return targets, dict(train=tc, monitor=monitor, confirmation=confirmation, groups=groups)


def cached_features(d, cfg, out, partition, mode, meter):
    """Checkpoint-specific features; true local 2048 context remains separate."""
    path = out/(mode+'_features.npz'); tc = partition['train']
    panel = pd.concat([d['m']['train'].iloc[tc], d['m']['validation']], ignore_index=True)
    width = 256 if mode == 'reference' else 1536
    q = dict(np.load(path)) if path.exists() else dict(z=np.zeros((len(panel), width), np.float32), done=np.zeros(len(panel), bool))
    if mode == 'reference':
        q['z'][len(tc):] = d['zval']; q['done'][len(tc):] = True
    if q['done'].all(): return q['z']
    model, T = A.initialize(cfg, 'cuda'); model.requires_grad_(False)
    fasta = T.probe['pysam'].FastaFile(str(ROOT/'cache/genome/genome.bgzf.fa.gz'))
    if mode == 'shortened':
        model.crop = torch.nn.Identity()
        for block in model.transformer: block[0].fn[1].positions = None
    units = panel.iloc[:len(tc)].window_id.unique() if mode == 'reference' else np.arange(len(panel))
    for i, unit in enumerate(units):
        ids = np.flatnonzero(panel.window_id.eq(unit)) if mode == 'reference' else np.array([unit])
        if q['done'][ids].all(): continue
        if not meter.can_step(60): atomic_npz(path, **q); meter.save(); return None
        rows = panel.iloc[ids]; row = rows.iloc[0]
        start = int(row.input_start) if mode == 'reference' else (int(row.start)+int(row.end))//2-1024
        end = int(row.input_end) if mode == 'reference' else start+2048
        arr, _ = T.probe['encoded'](fasta, row.chrom, start, end)
        with torch.no_grad():
            x = torch.tensor(arr[None], device='cuda')
            emb = T.features_tower(model, x, checkpoint=False) if mode == 'reference' else model.get_embs_after_crop(x)
            if mode == 'shortened': assert emb.shape[-1] == 64
            origin = int(row.output_start) if mode == 'reference' else start
            raw = torch.stack([T.probe['pool_interval'](emb[0], int(r.start), int(r.end), origin) for r in rows.itertuples()]).cpu().numpy()
            q['z'][ids] = d['whiten'](raw) if mode == 'reference' else raw
        q['done'][ids] = True
        if (i+1) % 64 == 0 or q['done'].all():
            atomic_npz(path, **q); meter.save(); print('features', mode, int(q['done'].sum()), '/', len(panel), flush=True)
    fasta.close(); del model; torch.cuda.empty_cache()
    return q['z']


class Local(torch.nn.Module):
    def __init__(self, width, bias, feature_width=None):
        super().__init__()
        if feature_width is None:
            self.encoder = torch.nn.Sequential(torch.nn.Conv1d(4, width, 15, padding=7), torch.nn.GELU(),
                torch.nn.MaxPool1d(4), torch.nn.Conv1d(width, width, 7, padding=3), torch.nn.GELU(),
                torch.nn.MaxPool1d(4), torch.nn.Conv1d(width, width, 5, padding=2), torch.nn.GELU(),
                torch.nn.AdaptiveAvgPool1d(1), torch.nn.Flatten())
        else: self.encoder = torch.nn.Sequential(torch.nn.Linear(feature_width, width), torch.nn.GELU())
        self.projection = torch.nn.Linear(width, 29)
        torch.nn.init.normal_(self.projection.weight, std=.001); torch.nn.init.zeros_(self.projection.bias)
        with torch.no_grad(): self.projection.bias[0] = bias

    def coefficients(self, x):
        a = self.projection(self.encoder(x)); return a[:, 0], a[:, 1:]


def sequence_tokens(d, partition, length, out, meter):
    path = out/('tokens_'+str(length)+'.npy')
    if path.exists(): return np.load(path, mmap_mode='r')
    panel = pd.concat([d['m']['train'].iloc[partition['train']], d['m']['validation']], ignore_index=True)
    T = C.module('324_v2_trunk_probe.py'); fasta = T.probe['pysam'].FastaFile(str(ROOT/'cache/genome/genome.bgzf.fa.gz'))
    arr = np.empty((len(panel), length), np.uint8)
    lut = np.full(256, 4, np.uint8); lut[[ord(b) for b in 'ACGT']] = np.arange(4)
    for i, r in enumerate(panel.itertuples()):
        start = (int(r.start)+int(r.end))//2-length//2
        seq = fasta.fetch(r.chrom, max(0, start), start+length).upper()
        seq = 'N'*max(0, -start)+seq; seq += 'N'*(length-len(seq))
        arr[i] = lut[np.frombuffer(seq.encode(), dtype=np.uint8)]
    fasta.close(); np.save(path, arr); meter.save(); return arr


def train_arm(d, cfg, out, targets, partition, name, objective, inputs, meter, local=False):
    p = cfg['corrective']; dest = out/name; dest.mkdir(exist_ok=True)
    if (dest/'complete.json').exists(): return json.loads((dest/'complete.json').read_text())
    tc = partition['train']; nt = len(tc); fit, val = d['fit'], d['val']
    h = torch.tensor(d['h'], dtype=torch.float32, device='cuda')
    groups = torch.tensor(partition['groups'], device='cuda')
    target = {k: torch.tensor(targets['train'][k], dtype=torch.float32, device='cuda') for k in ('w', 'precision', 'gate', 'center')}
    torch.manual_seed(cfg['seed'])
    if local:
        is_tokens = inputs.dtype == np.uint8
        model = Local(p['local_width'], float(np.log(d['y']['train'][fit][:, tc].mean())), None if is_tokens else inputs.shape[1]).to('cuda')
        if not is_tokens:
            mean = inputs[:nt].mean(0); sd = inputs[:nt].std(0); sd[sd < 1e-6] = 1
            inputs = (inputs-mean)/sd
            atomic_npz(dest/'feature_scaling.npz', mean=mean, std=sd)
        lr = p['local_lr']
    else: model = A.Bilinear(d['theta'], 28, 256).to('cuda'); is_tokens = False; lr = p['head_lr']
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    def coefficients(ids):
        x = torch.tensor(np.asarray(inputs[ids]), device='cuda')
        if is_tokens: x = torch.nn.functional.one_hot(x.long(), 5)[..., :4].permute(0, 2, 1).float()
        if local: return model.coefficients(x.float())
        z = x.float(); return model.b + z@model.v, slopes(model, z)
    def evaluate(cols, draws):
        predictions, ww = [], []
        with torch.no_grad():
            for j in range(0, len(cols), p['batch']):
                b, w = coefficients(nt+cols[j:j+p['batch']]); ww.append(w.cpu().numpy())
                predictions.append((h[val]@w.T+b).clamp(-18, 12).exp().cpu().numpy())
        mu = np.concatenate(predictions, 1); w = np.concatenate(ww)
        _, block = np.unique(d['m']['validation'].iloc[cols].window_id, return_inverse=True)
        score, boot = C.metric(d['y']['validation'][val][:, cols], mu.astype(float), block, draws, cfg['seed'])
        score['selectivity'] = selectivity(w, targets['validation']['w'][cols], targets['train']['center'], targets['validation']['gate'][cols])
        return score, mu, w, boot
    checkpoint = dest/'state.pt'; history = []; epoch = batch_start = updates = 0
    best = -float('inf'); best_state = None; bad = 0; trained = False; training_seconds = 0.
    if checkpoint.exists():
        ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
        assert ck['identity'] == A.sha(out/'manifest.json')
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer'])
        epoch, batch_start, updates = ck['epoch'], ck['batch_start'], ck['updates']
        best, best_state, bad, history, trained, training_seconds = (ck[k] for k in ('best', 'best_state', 'bad', 'history', 'trained', 'training_seconds'))
        torch.set_rng_state(ck['rng']); torch.cuda.set_rng_state_all([s.cpu() for s in ck['cuda_rng']])
    def save(ep, begin):
        atomic_torch(dict(identity=A.sha(out/'manifest.json'), model=model.state_dict(), optimizer=opt.state_dict(),
            epoch=ep, batch_start=begin, updates=updates, best=best, best_state=best_state, bad=bad, history=history,
            trained=trained, training_seconds=training_seconds, rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()), checkpoint)
        A.save_json(history, dest/'learning_curve.json'); meter.save()
    if not history:
        if not meter.can_step(180): meter.save(); return None
        initial, mu, _, _ = evaluate(partition['monitor'], p['monitor_bootstraps'])
        if not local:
            expected = C.predict_panel(d, val, partition['monitor'])
            error = float(np.max(np.abs(np.log(mu)-np.log(expected))))
            assert error < p['cached_reference_lograte_tolerance'], 'Reference head changed before training'
            A.save_json(dict(max_lograte_error=error, separately_warmed=False), dest/'reference_parity.json')
        best = initial['pooled_r_fraction']; best_state = copy.deepcopy(model.state_dict())
        history.append(dict(epoch=0, updates=0, monitor=initial, checkpoint_selected=True)); save(0, 0)
        print(name, 'INITIAL', initial, flush=True)
    for ep in range(epoch, p['epochs']):
        if trained: break
        order = np.random.default_rng(cfg['seed']+ep).permutation(nt)
        started = time.monotonic()
        for begin in range(batch_start if ep == epoch else 0, nt, p['batch']):
            if not meter.can_step(120): save(ep, begin); return None
            ids = order[begin:begin+p['batch']]
            y = torch.tensor(d['y']['train'][fit][:, tc[ids]].toarray(), dtype=torch.float32, device='cuda')
            b, w = coefficients(ids); eta = h[fit]@w.T+b; opt.zero_grad()
            if objective == 'poisson': loss = A.profile_loss(eta, y)
            elif objective == 'microstate': loss = microstate_loss(eta, y, groups, target['gate'][ids], p['profile_weight'])
            else:
                total, _ = A.poisson_parts(eta, y)
                loss = total.sum()+p['coefficient_weight']*coefficient_loss(w, target['w'][ids], target['precision'][ids], target['center'], p['cosine_weight'])
            assert torch.isfinite(loss); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step(); updates += 1
            # Checkpoint each minibatch; deterministic per-epoch order permits exact resume.
            save(ep, begin+len(ids))
        torch.cuda.synchronize(); elapsed = time.monotonic()-started; training_seconds += elapsed
        score, _, _, _ = evaluate(partition['monitor'], p['monitor_bootstraps'])
        selected = score['pooled_r_fraction'] > best+p['minimum_improvement']
        history.append(dict(epoch=ep+1, updates=updates, examples_seen=(ep+1)*nt, epoch_seconds=elapsed, monitor=score, checkpoint_selected=selected))
        if score['pooled_r_fraction'] > best+p['minimum_improvement']:
            best = score['pooled_r_fraction']; best_state = copy.deepcopy(model.state_dict()); bad = 0
        else: bad += 1
        trained = ep+1 == p['epochs'] or (ep+1 >= p['minimum_epochs'] and bad >= p['patience'])
        save(ep+1, 0); print(name, 'EPOCH', ep+1, 'seconds', round(elapsed, 1), 'score', score['pooled_r_fraction'], 'coefficient_r', score['selectivity']['mean_factor_r'], flush=True)
        batch_start = 0
    model.load_state_dict(best_state); atomic_torch(dict(model=best_state), dest/'best.pt')
    # Confirmation is read only after this arm's checkpoint has been fixed.
    if not meter.can_step(300): save(p['epochs'], 0); return None
    cols = partition['confirmation']; score, mu, w, boot = evaluate(cols, cfg['bootstrap_draws'])
    ref = C.predict_panel(d, val, cols)
    _, block = np.unique(d['m']['validation'].iloc[cols].window_id, return_inverse=True)
    refscore, refboot = C.metric(d['y']['validation'][val][:, cols], ref, block, cfg['bootstrap_draws'], cfg['seed'])
    atomic_npz(dest/'confirmation.npz', columns=cols, predictions=mu, coefficients=w, bootstrap=boot)
    result = dict(arm=name, objective=objective, metrics=score, reference=refscore,
        delta=score['pooled_r_fraction']-refscore['pooled_r_fraction'], paired_ci=np.quantile(boot-refboot, [.025, .975]).tolist(),
        best_epoch=[x for x in history if x['checkpoint_selected']][-1]['epoch'], updates=updates,
        train_peaks=nt, training_seconds=training_seconds, fold3_used=False,
        encoder='scratch local CNN' if local and is_tokens else 'frozen shortened Borzoi + local adapter' if local else 'frozen adopted full-context trunk + original bilinear head',
        initial_reference_preserved=not local)
    A.save_json(result, dest/'complete.json'); meter.save(); print('COMPLETE', name, result, flush=True)
    return result


def run(cfg, out, rate):
    assert torch.cuda.is_available(), 'CUDA unavailable: no cloud run occurred'
    torch.set_num_threads(2); torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
    out.mkdir(parents=True, exist_ok=True); p = cfg['corrective']
    identity = dict(config=cfg, sources={f:A.sha(ROOT/f) for f in ['scripts/384_hound_corrective.py', 'scripts/385_hound_corrective_joint.py', 'src/hound_corrective.py',
        'scripts/370_hound_accelerator.py', 'scripts/368_hound_campaign.py', 'scripts/324_v2_trunk_probe.py', 'src/hound.py']})
    if (out/'manifest.json').exists(): assert json.loads((out/'manifest.json').read_text()) == identity
    else: A.save_json(identity, out/'manifest.json')
    meter = A.Meter(out.parent/'compute_ledger.json', rate, 'corrective', p['stage_cap_cu'], p['campaign_floor_cu'])
    d = C.load(cfg)
    assert A.sha(d['reference']/'state.pt') == p['reference_checkpoint_sha']
    prepared = prepare(d, cfg, out, meter)
    if prepared is None: return
    targets, partition = prepared
    if not (out/'baseline.json').exists():
        cols = np.arange(len(d['m']['validation'])); _, block = np.unique(d['m']['validation'].window_id, return_inverse=True)
        baseline, _ = C.metric(d['y']['validation'][d['val']], C.predict_panel(d, d['val'], cols), block, cfg['bootstrap_draws'], cfg['seed'])
        assert abs(baseline['pooled_r_fraction']-p['reference_score']) < 1e-7
        A.save_json(baseline, out/'baseline.json'); print('REFERENCE', baseline, flush=True); meter.save()
    features = cached_features(d, cfg, out, partition, 'reference', meter)
    if features is None: return
    summary = {}
    for objective in ('poisson', 'microstate', 'coefficient'):
        name = 'reference_'+objective
        result = train_arm(d, cfg, out, targets, partition, name, objective, features, meter)
        if result is None: return
        summary[name] = result
    joint = C.module('385_hound_corrective_joint.py')
    for objective in ('poisson', 'microstate', 'coefficient'):
        result = joint.run_joint(sys.modules[__name__], d, cfg, out, targets, partition, objective, meter)
        if result is None: return
        summary['joint_'+objective] = result
    # Select the corrective objective on monitoring only, never confirmation.
    objectives = ['microstate', 'coefficient']
    selected = max(objectives, key=lambda s: max(x['monitor']['pooled_r_fraction'] for x in json.loads((out/('reference_'+s)/'learning_curve.json').read_text())))
    A.save_json(dict(objective=selected, selection='best fixed monitoring score among corrective objectives; confirmation not used'), out/'local_objective.json')
    del features
    for length in (501, 2048):
        tokens = sequence_tokens(d, partition, length, out, meter)
        name = 'cnn_'+str(length)+'_'+selected
        result = train_arm(d, cfg, out, targets, partition, name, selected, tokens, meter, local=True)
        if result is None: return
        summary[name] = result; del tokens
    features = cached_features(d, cfg, out, partition, 'shortened', meter)
    if features is None: return
    name = 'shortened_2048_'+selected
    result = train_arm(d, cfg, out, targets, partition, name, selected, features, meter, local=True)
    if result is None: return
    summary[name] = result
    A.save_json(summary, out/'summary.json')
    A.save_json(dict(status='complete', generator_qualified=False,
        reason='Predictor iteration does not itself pass the independent targeting, leakage and sequence-audit controls'), out/'complete.json')
    meter.save()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True); parser.add_argument('--rate', type=float, required=True)
    args = parser.parse_args(); run(json.loads(args.config.read_text()), args.out, args.rate)

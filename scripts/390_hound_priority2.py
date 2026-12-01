"""Priority 2: full-epoch, trainable local encoders; no frozen-feature or MSE arms."""
from pathlib import Path
import argparse
import copy
import importlib.util
import json
import sys
import time
import numpy as np
import pandas as pd
from scipy import sparse
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('corrective', ROOT/'scripts/384_hound_corrective.py')
R = importlib.util.module_from_spec(spec); sys.modules[spec.name] = R; spec.loader.exec_module(R)
A, C = R.A, R.C
from hound_local import LocalSequence, split_microstate_gate, epoch_gate


def prepare(d, cfg, source, out):
    old = dict(np.load(source/'partition.npz'))
    q = dict(np.load(source/'train_oracle.npz'))
    np.testing.assert_array_equal(q['columns'], old['train'])
    part = dict(train=np.arange(len(d['m']['train'])), monitor=old['monitor'],
                confirmation=old['confirmation'], groups=old['groups'], halves=old['halves'])
    fit = d['fit']; y = d['y']['train'][fit]
    gatepath = out/'training_reliability.npz'
    if not gatepath.exists():
        exposure = np.asarray(y.sum(1)).ravel(); ys = []; ex = []
        for half in (0, 1):
            ids = np.flatnonzero(old['halves'] == half)
            design = sparse.csr_matrix((np.ones(len(ids)), (old['groups'][ids], ids)),
                                       shape=(40, len(fit)))
            ys.append((design@y).toarray())
            ex.append(np.asarray(design@exposure).ravel())
        gate = split_microstate_gate(*ys, *ex, cfg['min_counts'], cfg['reliability_r_floor'], cfg['profile_sd_floor'])
        R.atomic_npz(gatepath, gate=gate, columns=part['train'])
    saved = np.load(gatepath); np.testing.assert_array_equal(saved['columns'], part['train'])
    gate = saved['gate']
    assert len(part['train']) == len(d['m']['train']) and len(part['monitor']) >= 1024
    assert not set(d['m']['train'].peak) & set(d['m']['validation'].peak)
    report = dict(training_peaks=len(gate), reliable_training_peaks=int((gate > 0).sum()),
        training_oracle_audit_peaks=len(q['columns']), monitor_peaks=len(part['monitor']),
        comparison_peaks=len(part['confirmation']), raw_counts=True, fold3_used=False,
        reliability='split fitting-cell microstate log fold changes, pseudocount 0.5; training-only exposure baseline',
        objective='original per-cell Poisson on ALL peaks + 9 * reliability * exact aggregate allocation loss',
        rna='unchanged fitting-standardized 27 scHPF factors plus log RNA depth; no depth regression')
    A.save_json(report, out/'preparation.json'); print('PREPARED', report, flush=True)
    return part, q, gate


def tokens(d, out):
    path = out/'tokens2048.npy'
    if path.exists(): return np.load(path, mmap_mode='r')
    panel = pd.concat([d['m']['train'], d['m']['validation']], ignore_index=True)
    probe = C.module('324_v2_trunk_probe.py').probe
    fasta = probe['pysam'].FastaFile(str(ROOT/'cache/genome/genome.bgzf.fa.gz'))
    pending = path.with_suffix('.pending.npy')
    arr = np.lib.format.open_memmap(pending, mode='w+', dtype=np.uint8, shape=(len(panel), 2048))
    for i, row in enumerate(panel.itertuples()):
        start = (int(row.start)+int(row.end))//2-1024
        x, _ = probe['encoded'](fasta, row.chrom, start, start+2048)
        arr[i] = np.where(x.sum(0) > 0, x.argmax(0), 4)
    arr.flush(); del arr; fasta.close(); pending.replace(path)
    return np.load(path, mmap_mode='r')


def make_model(name, cfg, bias):
    length = 501 if name == 'cnn501' else 2048
    tower = None
    if name == 'borzoi_cnn2048':
        C.module('324_v2_trunk_probe.py')  # Establish the pinned repository package path.
        from borzoi_pytorch.pytorch_borzoi_model import ConvDna, ConvBlock
        from safetensors import safe_open
        tower = torch.nn.Sequential(ConvDna(), torch.nn.Sequential(
            ConvBlock(512, 608, 5), torch.nn.MaxPool1d(2), ConvBlock(608, 736, 5),
            torch.nn.MaxPool1d(2), ConvBlock(736, 896, 5), torch.nn.MaxPool1d(2),
            ConvBlock(896, 1056, 5), torch.nn.MaxPool1d(2), ConvBlock(1056, 1280, 5)))
        state = {}
        with safe_open(str(C.BORZOI/'checkpoint/model.safetensors'), framework='pt', device='cpu') as f:
            for key in f.keys():
                if key.startswith('conv_dna.'): state['0.'+key[len('conv_dna.'):]] = f.get_tensor(key)
                elif key.startswith('res_tower.'): state['1.'+key[len('res_tower.'):]] = f.get_tensor(key)
        tower.load_state_dict(state, strict=True)
    return LocalSequence(length, cfg['width'], bias, tower)


def train(d, cfg, basecfg, source, out, part, oracle, gate, sequence, name, meter):
    dest = out/name; dest.mkdir(exist_ok=True)
    if (dest/'complete.json').exists(): return json.loads((dest/'complete.json').read_text())
    torch.manual_seed(cfg['seed']); torch.cuda.manual_seed_all(cfg['seed'])
    fit, val = d['fit'], d['val']; nt = len(part['train']); length = 501 if name == 'cnn501' else 2048
    yfit = d['y']['train'][fit].tocsc()
    model = make_model(name, cfg, float(np.log(yfit.mean()))).cuda()
    params = list(model.parameters()); assert all(p.requires_grad for p in params)
    if name == 'borzoi_cnn2048':
        opt = torch.optim.Adam([dict(params=model.encoder.parameters(), lr=cfg['borzoi_lr']),
            dict(params=list(model.norm.parameters())+list(model.projection.parameters()), lr=cfg['borzoi_head_lr'])])
    else: opt = torch.optim.Adam(params, lr=cfg['local_lr'])
    first_initial = next(model.encoder.parameters()).detach().cpu().clone()
    h = torch.tensor(d['h'], dtype=torch.float32, device='cuda')
    groups = torch.tensor(part['groups'], device='cuda'); g = torch.tensor(gate, device='cuda')
    va = dict(np.load(source/'validation_oracle.npz'))
    batch = cfg['borzoi_microbatch'] if name == 'borzoi_cnn2048' else cfg['batch']
    use_amp = torch.cuda.is_bf16_supported()
    def forward(ids):
        x = torch.tensor(np.asarray(sequence[ids]), device='cuda')
        if length == 501: x = x[:, 774:1275]
        x = torch.nn.functional.one_hot(x.long(), 5)[..., :4].permute(0, 2, 1).float()
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp): b, w = model.coefficients(x)
        return b.float(), w.float()
    def coefficients(ids):
        model.eval(); bs, ws = [], []
        with torch.no_grad():
            for j in range(0, len(ids), batch):
                b, w = forward(ids[j:j+batch]); bs.append(b.cpu().numpy()); ws.append(w.cpu().numpy())
        return np.concatenate(bs), np.concatenate(ws)
    def train_selectivity():
        _, w = coefficients(oracle['columns'])
        return R.selectivity(w, oracle['w'], oracle['center'], oracle['gate'])
    def evaluate(cols, draws):
        b, w = coefficients(nt+cols)
        mu = np.exp(np.clip(d['h'][val]@w.T+b, -18, 12))
        _, block = np.unique(d['m']['validation'].iloc[cols].window_id, return_inverse=True)
        score, boot = C.metric(d['y']['validation'][val][:, cols], mu, block, draws, cfg['seed'])
        score['selectivity'] = R.selectivity(w, va['w'][cols], oracle['center'], va['gate'][cols])
        return score, mu, w, boot
    history = []; epoch = offset = updates = bad = 0; trained = False; best = -float('inf')
    elapsed_before = 0.; best_epoch = 0; started = time.monotonic(); reason = None; best_state = None
    checkpoint = dest/'state.pt'
    identity = A.sha(out/'manifest.json')
    if checkpoint.exists():
        ck = torch.load(checkpoint, map_location='cpu', weights_only=False); assert ck['identity'] == identity
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer'])
        epoch, offset, updates, bad, history, trained, best, best_epoch, best_state, elapsed_before, reason = [ck[k] for k in
            ('epoch','offset','updates','bad','history','trained','best','best_epoch','best_state','seconds','reason')]
        first_initial = ck['first_initial']; torch.set_rng_state(ck['rng']); torch.cuda.set_rng_state_all(ck['cuda_rng'])
    def state(): return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    def save(ep, off):
        R.atomic_torch(dict(identity=identity, model=state(), optimizer=opt.state_dict(), epoch=ep, offset=off,
            updates=updates, bad=bad, history=history, trained=trained, best=best, best_epoch=best_epoch,
            best_state=best_state, seconds=elapsed_before+time.monotonic()-started, reason=reason,
            first_initial=first_initial, rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()), checkpoint)
        A.save_json(history, dest/'learning_curve.json'); meter.save()
    if not history:
        initial = train_selectivity(); score, _, _, _ = evaluate(part['monitor'], 200)
        best = score['pooled_r_fraction']; best_state = state()
        history.append(dict(epoch=0, updates=0, train_selectivity=initial, monitor=score)); save(0, 0)
        A.save_json(dict(parameters=sum(p.numel() for p in params), trainable_encoder_parameters=sum(p.numel() for p in model.encoder.parameters()),
            length=length, stride=model.stride, target_length=501, cached_embeddings=False, mixed_precision='bf16 encoder, fp32 count loss' if use_amp else 'fp32',
            pretrained=name=='borzoi_cnn2048', normalization='pretrained BatchNorm running statistics fixed, affine parameters trainable; LayerNorm head',
            initial_training_coefficient_r=initial['mean_factor_r']), dest/'architecture.json')
        print(name, 'INITIAL', 'train_r', initial['mean_factor_r'], 'monitor', best, flush=True)
    for ep in range(epoch, cfg['epochs']):
        if trained: break
        order = np.random.default_rng(cfg['seed']+ep).permutation(nt); ep_start = time.monotonic()
        first_grad = None
        for begin in range(offset if ep == epoch else 0, nt, cfg['batch']):
            arm_used = (elapsed_before+time.monotonic()-started)*meter.rate/3600
            if not meter.can_step(300) or arm_used > cfg['arm_cap_cu']:
                reason = 'budget_checkpoint'; save(ep, begin); return None
            ids = order[begin:begin+cfg['batch']]; opt.zero_grad(); model.train()
            # Keep pretrained normalization statistics fixed; all convolution weights remain trainable.
            for module in model.modules():
                if isinstance(module, torch.nn.BatchNorm1d): module.eval()
            for j in range(0, len(ids), batch):
                sub = ids[j:j+batch]
                y = torch.tensor(yfit[:, sub].toarray(), dtype=torch.float32, device='cuda')
                b, w = forward(sub); eta = h[fit]@w.T+b
                loss = R.microstate_loss(eta, y, groups, g[sub], cfg['profile_weight'])
                assert torch.isfinite(loss); (loss*len(sub)/len(ids)).backward()
            first_grad = float(next(model.encoder.parameters()).grad.norm())
            assert np.isfinite(first_grad) and first_grad > 0, 'No gradient reaches the sequence encoder'
            torch.nn.utils.clip_grad_norm_(params, 1.); opt.step(); updates += 1
            if updates % cfg['checkpoint_updates'] == 0:
                save(ep, begin+len(ids)); print(name, 'PROGRESS', ep+1, begin+len(ids), '/', nt, 'updates', updates, flush=True)
        torch.cuda.synchronize()
        tr = train_selectivity(); score, _, _, _ = evaluate(part['monitor'], 200)
        passed = epoch_gate(history[0]['train_selectivity'], tr, cfg['epoch1_correlation_tolerance'])
        delta = float((next(model.encoder.parameters()).detach().cpu()-first_initial).norm())
        assert delta > 0
        history.append(dict(epoch=ep+1, updates=updates, examples_seen=(ep+1)*nt, seconds=time.monotonic()-ep_start,
            train_selectivity=tr, monitor=score, correlation_above_initial=passed, first_conv_gradient_norm=first_grad,
            first_conv_weight_change=delta))
        if score['pooled_r_fraction'] > best+cfg['minimum_monitor_improvement']:
            best = score['pooled_r_fraction']; best_state = state(); best_epoch = ep+1; bad = 0
        else: bad += 1
        if ep == 0 and not passed: reason = 'epoch1_training_correlation_gate_failed'; trained = True
        elif ep+1 >= cfg['minimum_epochs'] and bad >= cfg['patience']: reason = 'development_early_stop'; trained = True
        elif ep+1 == cfg['epochs']: reason = 'epoch_cap'; trained = True
        save(ep+1, 0); offset = 0
        print(name, 'EPOCH', ep+1, 'train_r', tr['mean_factor_r'], 'reliable_train_r', tr['reliable']['mean_factor_r'],
              'monitor', score['pooled_r_fraction'], 'gate', passed, 'seconds', round(time.monotonic()-ep_start,1), flush=True)
    model.load_state_dict(best_state); R.atomic_torch(dict(model=best_state, epoch=best_epoch), dest/'best.pt')
    if not meter.can_step(300): save(cfg['epochs'], 0); return None
    cols = part['confirmation']; score, mu, w, boot = evaluate(cols, basecfg['bootstrap_draws'])
    _, block = np.unique(d['m']['validation'].iloc[cols].window_id, return_inverse=True)
    ref, rb = C.metric(d['y']['validation'][val][:, cols], C.predict_panel(d, val, cols), block, basecfg['bootstrap_draws'], cfg['seed'])
    assert abs(ref['pooled_r_fraction']-.14114982964410505) < 1e-7
    R.atomic_npz(dest/'confirmation.npz', columns=cols, predictions=mu.astype(np.float32), coefficients=w, bootstrap=boot)
    result = dict(arm=name, metrics=score, reference=ref, delta=score['pooled_r_fraction']-ref['pooled_r_fraction'],
        paired_ci=np.quantile(boot-rb, [.025,.975]).tolist(), best_epoch=best_epoch, epochs=history[-1]['epoch'],
        updates=updates, training_peaks=nt, reason=reason, epoch1_gate_passed=history[1]['correlation_above_initial'],
        fold3_used=False, seconds=elapsed_before+time.monotonic()-started)
    A.save_json(result,dest/'complete.json'); print('COMPLETE', name, result, flush=True); meter.save()
    del model, opt; torch.cuda.empty_cache(); return result


def run(cfg, basecfg, source, out, rate):
    assert torch.cuda.is_available(), 'No accessible CUDA; no experiment run'
    assert cfg['objective'] == 'full_poisson_plus_gated_microstate' and cfg['sealed_fold'] == 3
    torch.set_num_threads(2); torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    out.mkdir(exist_ok=True, parents=True)
    identity = dict(config=cfg, base_config=basecfg, source_files={s:A.sha(source/s) for s in
        ('manifest.json','partition.npz','train_oracle.npz','validation_oracle.npz')},
        code={s:A.sha(ROOT/s) for s in ('scripts/390_hound_priority2.py','src/hound_local.py','src/hound_corrective.py','scripts/384_hound_corrective.py')})
    if (out/'manifest.json').exists(): assert json.loads((out/'manifest.json').read_text()) == identity
    else: A.save_json(identity, out/'manifest.json')
    meter = A.Meter(out.parent/'compute_ledger.json', rate, 'priority2', cfg['stage_cap_cu'])
    d = C.load(basecfg); assert A.sha(d['reference']/'state.pt') == basecfg['corrective']['reference_checkpoint_sha']
    part, oracle, gate = prepare(d, cfg, source, out); sequence = tokens(d, out); meter.save()
    summary = {}
    for name in ('cnn501', 'cnn2048', 'borzoi_cnn2048'):
        if not meter.can_step(600): meter.save(); return
        result = train(d, cfg, basecfg, source, out, part, oracle, gate, sequence, name, meter)
        if result is None: return
        summary[name] = result; A.save_json(summary, out/'summary.json')
    A.save_json(dict(status='complete', fold3_used=False, generator_qualified=False), out/'complete.json'); meter.save()


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--config', type=Path, required=True)
    p.add_argument('--base-config', type=Path, required=True); p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True); p.add_argument('--rate', type=float, required=True)
    a = p.parse_args(); run(json.loads(a.config.read_text()), json.loads(a.base_config.read_text()), a.source, a.out, a.rate)

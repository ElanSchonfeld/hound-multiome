"""Local pilot of Borzoi trunk adaptation (v2 step 3 preparation; exploration, logged, not a ladder step)."""
from pathlib import Path
import importlib.util, json, math, runpy, shutil, sys, time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('rung0', ROOT / 'scripts/320_v2_rung0.py')
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
H = R.H
T324 = runpy.run_path(str(ROOT / 'scripts/324_v2_trunk_probe.py'))
probe = T324['probe']; torch = probe['torch']
BASE = probe['OUT']
OUT = R.OUT.parent / 'trunk_pilot'
PILOT_WINDOWS, SAVE_EVERY, LR_ADAPTER, LR_HEAD, SEED = 1000, 50, 1e-4, 1e-5, 42
SMOKE_VAL_WINDOWS = None   # --smoke: limit fold-4 windows (code-path test only)
GENOME = ROOT / 'cache/genome/genome.bgzf.fa.gz'   # local copy (sha256-identical to the drive copy); drive reads hit I/O errors
DEV = 'cuda' if torch.cuda.is_available() else 'mps'
SYNC = torch.cuda.synchronize if DEV == 'cuda' else torch.mps.synchronize
EXTEND, EXTEND_FROM = 0, None   # --extend N [--from NAME]: continue a finished run on N new windows
REPEAT = False                  # --repeat with --extend: draw from all non-monitor training windows (a further pass)
TOWER, ORDER_FROM = False, None  # --tower: adapters on the convolution tower too; --order NAME: NAME's windows in its order
OVERFIT = None             # --overfit N P: train on N fixed windows for P passes (can the setup learn at all?)
ACCUM, CLIP, WARMUP = 1, None, 0   # --accum windows per update, --clip gradient-norm cap, --warmup updates (linear)
MONITOR_WINDOWS, MONITOR_EVERY, ABORT_AT = 20, 25, 0.05   # held-out training windows, checked every 25 updates; stop if 5% worse than frozen


def prepare():
    """Everything fixed from the baseline: whitening, cell design, fit-cell counts, head start, windows."""
    d = R.restrict(H.load(), 'primary'); x = R.design('schpf', 'intact', d); fit = d['ids']['fit']
    feats = np.load(BASE / 'features/da2_42.npy', mmap_mode='r')
    ztr = np.asarray(feats[d['regions']['train']], dtype=np.float64)
    mean, std = ztr.mean(0), ztr.std(0); std[std < 1e-8] = np.inf
    w, V = np.linalg.eigh(np.cov((ztr - mean) / std, rowvar=False, bias=True)); w, V = w[::-1], V[:, ::-1]
    keep = w >= H.CFG['dna_projection']['min_eigenvalue_fraction'] * w[0]; P = V[:, keep] / np.sqrt(w[keep])
    z_check = ((ztr[:5] - mean) / std) @ P
    assert np.allclose(z_check, d['z']['train'][:5], atol=1e-4), 'whitening does not reproduce the baseline'
    manifest = pd.read_csv(H.GEN / 'peak_manifest.csv.gz').query("cache_run == 'da2_42' and eligible")
    return dict(d=d, h=x['h'][fit], fit=fit, mean=mean, std=std, P=P, feats=feats, manifest=manifest,
                theta=np.load(R.OUT / 'schpf/theta.npy'), k=json.loads((R.OUT / 'schpf/complete.json').read_text())['k'])


class Head(torch.nn.Module):
    """The convex head's log-rate, eta = h W z / sqrt(k) + b + h u + z v, as trainable torch parameters."""

    def __init__(self, theta, k, F):
        super().__init__()
        t = lambda a: torch.nn.Parameter(torch.tensor(np.asarray(a), dtype=torch.float32))
        self.k = k; self.b = t(theta[:1]); self.u = t(theta[1:1 + k]); self.v = t(theta[1 + k:1 + k + F])
        self.W = t(theta[1 + k + F:].reshape(k, F))

    def forward(self, h, z):
        return (h @ self.W) @ z.T / math.sqrt(self.k) + (self.b + h @ self.u)[:, None] + (z @ self.v)[None, :]

    def theta(self):
        return np.concatenate([p.detach().cpu().double().numpy().ravel() for p in (self.b, self.u, self.v, self.W)])


def poisson(eta, y):
    eta = eta.clamp(-18, 12)
    return (eta.exp() - y * eta).mean()


def main():
    assert Path('/HOUND_DATA').is_dir()
    OUT.mkdir(parents=True, exist_ok=True); torch.manual_seed(SEED)
    S = prepare(); dev = DEV
    windows = pd.read_csv(BASE / 'windows.csv.gz').set_index('window_id')
    m = S['manifest']
    train_windows = np.sort(m.loc[m.genomic_split.eq('train'), 'window_id'].unique())
    pilot = np.random.default_rng(SEED).choice(train_windows, PILOT_WINDOWS, replace=False)
    if OVERFIT:
        pilot = np.tile(np.random.default_rng(SEED).choice(train_windows, OVERFIT[0], replace=False), OVERFIT[1])
    val_windows = np.sort(m.loc[m.genomic_split.eq('validation'), 'window_id'].unique())
    col = {s: {r: i for i, r in enumerate(S['d']['regions'][s])} for s in ('train', 'validation')}
    # frozen features for the pilot windows, copied into RAM: reading the external-drive memmap during
    # training crashed the process with SIGBUS (exit 138) when the drive stalled
    monitor = np.random.default_rng(SEED + 1).choice(np.setdiff1d(train_windows, pilot), MONITOR_WINDOWS, replace=False)
    if ORDER_FROM:
        src = R.OUT.parent / ORDER_FROM; n0 = json.loads((src / 'run.json').read_text())['pilot_windows']
        draw0 = np.random.default_rng(SEED).choice(train_windows, n0, replace=False)
        monitor = np.random.default_rng(SEED + 1).choice(np.setdiff1d(train_windows, draw0), MONITOR_WINDOWS, replace=False)
        pilot = pd.read_csv(src / 'train_log.csv').sort_values('step').window.to_numpy()
        assert not set(pilot) & set(monitor), 'order source overlaps the monitor'
        if SMOKE_VAL_WINDOWS:
            pilot = pilot[:PILOT_WINDOWS]
    if EXTEND:
        source = OUT.parent / OUT.name.removesuffix(f"_{'rep' if REPEAT else 'ext'}{EXTEND}")
        pilot = pd.read_csv(source / 'train_log.csv').sort_values('step').window.to_numpy()   # the source's windows, in training order
        assert torch.load(source / 'state.pt', map_location='cpu')['step'] == len(pilot), 'source run is not finished'
        pool = np.setdiff1d(train_windows, monitor if REPEAT else np.concatenate([pilot, monitor]))
        new = np.random.default_rng(SEED + (3 + source.name.count('_rep') if REPEAT else 2)).choice(pool, EXTEND, replace=False)
        if not (OUT / 'state.pt').exists():
            for f in ('state.pt', 'train_log.csv', 'monitor_log.csv'):
                shutil.copy(source / f, OUT / f)
        pilot = np.concatenate([pilot, new])
    need = np.sort(m.loc[m.window_id.isin(np.concatenate([pilot, monitor])) & m.genomic_split.eq('train'), 'cache_row'].unique())
    frozen_rows = dict(zip(need, np.asarray(S['feats'][need], dtype=np.float32))); del S['feats']
    ytr = S['d']['y']['train'][S['fit']].tocsc()
    mean, std, P = (torch.tensor(a, dtype=torch.float32, device=dev) for a in (S['mean'], np.where(np.isinf(S['std']), 1e30, S['std']), S['P']))
    whiten = lambda f: ((f - mean) / std) @ P
    model = probe['Borzoi'](probe['BorzoiConfig'](**json.loads((BASE / 'checkpoint/config.json').read_text())))
    model.load_state_dict(probe['load_file'](str(BASE / 'checkpoint/model.safetensors')), strict=True)
    model.requires_grad_(False).eval(); T324['add_adapters'](model)
    tower = T324['add_tower_adapters'](model) if TOWER else []
    assert not TOWER or len(tower) == 11, tower
    model.to(dev); extract = T324['features_tower'] if TOWER else T324['features']
    adapters = [p for n, p in model.named_parameters() if n.endswith('.A') or n.endswith('.B')]
    for p in adapters: p.requires_grad_(True)
    head = Head(S['theta'], S['k'], P.shape[1]).to(dev)
    theta0 = Head(S['theta'], S['k'], P.shape[1]).to(dev).requires_grad_(False)
    h = torch.tensor(S['h'], dtype=torch.float32, device=dev)
    opt = torch.optim.Adam([{'params': adapters, 'lr': LR_ADAPTER}, {'params': head.parameters(), 'lr': LR_HEAD}])
    base_lr = [g['lr'] for g in opt.param_groups]
    fasta = [probe['pysam'].FastaFile(str(GENOME))]

    def pooled(window_id, rows, grad):
        row = windows.loc[window_id]
        for attempt in range(3):
            try:
                arr, _ = probe['encoded'](fasta[0], row.chrom, int(row.input_start), int(row.input_end)); break
            except OSError:
                if attempt == 2: raise
                time.sleep(30); fasta[0] = probe['pysam'].FastaFile(str(GENOME))
        x = torch.from_numpy(arr).unsqueeze(0).to(dev)
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            emb = extract(model, x, checkpoint=grad)
            return torch.stack([probe['pool_interval'](emb[0], int(p.start), int(p.end), int(row.output_start)) for p in rows.itertuples()])

    ck = OUT / 'state.pt'; log_path = OUT / 'train_log.csv'; start_step = 0; log = []
    if ck.exists():
        state = torch.load(ck, map_location=dev)
        model.load_state_dict(state['model'], strict=False); head.load_state_dict(state['head']); opt.load_state_dict(state['opt'])
        start_step = state['step']; log = pd.read_csv(log_path).to_dict('records')
    def batch(wid):
        rows = m[(m.window_id == wid) & m.genomic_split.eq('train')]
        y = torch.tensor(ytr[:, [col['train'][r] for r in rows.cache_row]].toarray(), dtype=torch.float32, device=dev)
        frozen = torch.tensor(np.stack([frozen_rows[r] for r in rows.cache_row]), dtype=torch.float32, device=dev)
        return rows, y, frozen

    def monitor_check():
        """Mean loss of the adapted model on held-out training windows, minus the frozen baseline's."""
        a, b = [], []
        for wid in monitor:
            rows, y, frozen = batch(wid)
            with torch.no_grad():
                a.append(float(poisson(head(h, whiten(pooled(wid, rows, grad=False))), y))); b.append(float(poisson(theta0(h, whiten(frozen)), y)))
        return float(np.mean(a) - np.mean(b)), float(np.mean(b))
    mon_path = OUT / 'monitor_log.csv'
    mon = pd.read_csv(mon_path).to_dict('records') if (ck.exists() and mon_path.exists()) else []
    first_check = None; updates = start_step // ACCUM
    for step in range(start_step, len(pilot)):
        wid = pilot[step]; rows, y, frozen = batch(wid)
        t0 = time.perf_counter()
        f = pooled(wid, rows, grad=True)
        if step == 0:   # known answer at B = 0 in true fp32: CUDA convolutions otherwise run in TF32 (about 1e-3 off on an L4)
            tf32 = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
            torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
            first_check = float((pooled(wid, rows, grad=False) - frozen).abs().max())
            torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = tf32
            assert first_check < 1e-3, f'adapted trunk at B = 0 differs from frozen features: {first_check}'
        loss = poisson(head(h, whiten(f)), y)
        with torch.no_grad():
            base = float(poisson(theta0(h, whiten(frozen)), y))
        (loss / ACCUM).backward()
        if (step + 1) % ACCUM == 0:
            updates += 1
            for g, lr in zip(opt.param_groups, base_lr):
                g['lr'] = lr * min(1.0, updates / WARMUP) if WARMUP else lr
            if CLIP:
                torch.nn.utils.clip_grad_norm_(adapters + list(head.parameters()), CLIP)
            opt.step(); opt.zero_grad()
            if not OVERFIT and updates % MONITOR_EVERY == 0:
                diff, frozen_mean = monitor_check()
                mon.append(dict(update=updates, window=step + 1, monitor_difference=diff, relative=diff / frozen_mean))
                pd.DataFrame(mon).to_csv(mon_path, index=False)
                print(f'update {updates}: held-out monitor adapted - frozen {diff:+.3e} ({100 * diff / frozen_mean:+.2f}%)', flush=True)
                if diff / frozen_mean > ABORT_AT:
                    pd.DataFrame(log).to_csv(log_path, index=False)
                    H.save({'status': f'stopped at update {updates}: held-out monitor {100 * diff / frozen_mean:+.1f}% worse than frozen'}, OUT / 'STOPPED.json')
                    print('stopping: held-out loss diverged', flush=True); return
        SYNC()
        log.append(dict(step=step, window=wid, regions=len(rows), loss=float(loss), frozen_baseline_loss=base,
                        difference=float(loss) - base, seconds=time.perf_counter() - t0,
                        **({'gpu_gb': torch.cuda.max_memory_allocated() / 1e9} if DEV == 'cuda' else {})))
        if (step + 1) % SAVE_EVERY == 0 or step + 1 == len(pilot):
            for attempt in range(3):   # the external drive drops out briefly (2026-10-18 11:24: 'parent directory does not exist')
                try:
                    torch.save({'model': {k: v for k, v in model.state_dict().items() if k.endswith('.A') or k.endswith('.B')},
                                'head': head.state_dict(), 'opt': opt.state_dict(), 'step': step + 1}, ck.with_suffix('.pending'))
                    ck.with_suffix('.pending').replace(ck); pd.DataFrame(log).to_csv(log_path, index=False); break
                except (OSError, RuntimeError):
                    if attempt == 2: raise
                    time.sleep(30)
            recent = pd.DataFrame(log[-SAVE_EVERY:])
            print(f'step {step + 1}: mean loss - frozen over last {len(recent)} windows {recent.difference.mean():+.3e}, '
                  f'{recent.seconds.mean():.1f} s/window', flush=True)
    if OVERFIT:
        return
    # fold-4 features from the adapted trunk, in the baseline's region order; resumable in chunks
    fv = OUT / 'fold4_features.npy'
    if not fv.exists():
        part, mask = OUT / 'fold4_features.partial.npy', OUT / 'fold4_done.npy'
        out = np.load(part) if part.exists() else np.zeros((len(S['d']['regions']['validation']), 1536), np.float32)
        done_w = np.load(mask) if mask.exists() else np.zeros(len(val_windows), bool)
        for i, wid in enumerate(val_windows[:SMOKE_VAL_WINDOWS]):
            if done_w[i]: continue
            rows = m[(m.window_id == wid) & m.genomic_split.eq('validation')]
            out[[col['validation'][r] for r in rows.cache_row]] = pooled(wid, rows, grad=False).cpu().numpy(); done_w[i] = True
            if (i + 1) % 100 == 0:
                np.save(part, out); np.save(mask, done_w); print(f'fold-4 windows {i + 1}/{len(val_windows)}', flush=True)
        np.save(fv.with_suffix('.pending.npy'), out); fv.with_suffix('.pending.npy').replace(fv)
    np.save(OUT / 'head_theta.npy', head.theta())
    if (OUT / 'STOPPED.json').exists():
        return
    H.save({'pilot_windows': len(pilot) if ORDER_FROM else PILOT_WINDOWS, 'tower_adapters': tower, 'order_from': ORDER_FROM, 'cuda_tf32_convolutions': bool(torch.backends.cudnn.allow_tf32) if DEV == 'cuda' else None, 'extended_by': EXTEND, 'repeat': REPEAT, 'accum': ACCUM, 'clip': CLIP, 'warmup': WARMUP, 'lr_adapter': LR_ADAPTER, 'lr_head': LR_HEAD, 'seed': SEED, 'rank': T324['RANK'],
            'b0_known_answer_max_abs_difference': first_check, 'train_windows_available': int(len(train_windows)),
            'fold4_windows': int(len(val_windows))}, OUT / 'run.json')
    score(S)


def score(S):
    """320's registered metric for the adapted model, paired with the baseline (as 323's compare)."""
    spec = importlib.util.spec_from_file_location('rung1', ROOT / 'scripts/323_v2_rung1_specificity_loss.py')
    M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
    d = S['d']; x = R.design('schpf', 'intact', d)
    f = np.load(OUT / 'fold4_features.npy').astype(np.float64)
    z = (((f - S['mean']) / S['std']) @ S['P'])
    d2 = {**d, 'z': {**d['z'], 'validation': z.astype(np.float32)}}
    theta = np.load(OUT / 'head_theta.npy'); arm = OUT / 'adapted'; arm.mkdir(exist_ok=True)
    np.save(arm / 'theta.npy', theta)
    done = {'k': S['k'], 'theta_sha256': H.sha(arm / 'theta.npy')}
    H.save(done, arm / 'complete.json')
    manifest = S['manifest'].set_index('cache_row')
    _, block = np.unique(manifest.loc[d['regions']['validation'], 'window_id'].to_numpy(), return_inverse=True)
    R.OUT = OUT; obs_by_split = {}
    for cs in R.EVALUATIONS:
        obs = R.observed_stats(d2, cs, block)
        R.score_arm('adapted', d2, x, done, obs, cs, block)
        obs_by_split[cs] = {k: v for k, v in obs.items() if k != 'O'}; del obs
    R.OUT = M.RUNG0
    table = M.compare({'schpf': M.RUNG0 / 'schpf', 'trunk_pilot': arm}, obs_by_split, np.bincount(block).astype(float))
    table.to_csv(OUT / 'pilot_comparison.csv', index=False)
    print(table.round(4).to_string(index=False))


if __name__ == '__main__':
    if DEV == 'mps': torch.mps.set_per_process_memory_fraction(.9)
    torch.set_num_threads(2)
    TOWER = '--tower' in sys.argv
    if TOWER:
        OUT = OUT.parent / 'trunk_tower'
    if '--smoke' in sys.argv:
        OUT = Path(sys.argv[sys.argv.index('--smoke') + 1]); PILOT_WINDOWS, SAVE_EVERY, SMOKE_VAL_WINDOWS = 3, 1, 3
    if '--overfit' in sys.argv:
        j = sys.argv.index('--overfit'); OVERFIT = (int(sys.argv[j + 1]), int(sys.argv[j + 2]))
        OUT = OUT.parent / f'trunk_overfit_{OVERFIT[0]}x{OVERFIT[1]}'; SAVE_EVERY = OVERFIT[0]
    if '--windows' in sys.argv:
        PILOT_WINDOWS = int(sys.argv[sys.argv.index('--windows') + 1]); OUT = OUT.parent / f'{OUT.name}_w{PILOT_WINDOWS}'
    if '--lr' in sys.argv:
        LR_ADAPTER = float(sys.argv[sys.argv.index('--lr') + 1]); OUT = OUT.parent / f'{OUT.name}_lr{LR_ADAPTER:g}'
    for flag, cast in (('--accum', int), ('--clip', float), ('--warmup', int)):
        if flag in sys.argv:
            globals()[flag[2:].upper()] = cast(sys.argv[sys.argv.index(flag) + 1])
    if ACCUM > 1 or CLIP or WARMUP:
        OUT = OUT.parent / f'{OUT.name}_acc{ACCUM}_clip{CLIP}_wu{WARMUP}'
    if '--from' in sys.argv:
        EXTEND_FROM = sys.argv[sys.argv.index('--from') + 1]; OUT = OUT.parent / EXTEND_FROM
    REPEAT = '--repeat' in sys.argv
    if '--order' in sys.argv:
        ORDER_FROM = sys.argv[sys.argv.index('--order') + 1]; OUT = OUT.parent / f'{OUT.name}_ordered'
    if '--extend' in sys.argv:
        EXTEND = int(sys.argv[sys.argv.index('--extend') + 1]); OUT = OUT.parent / f"{OUT.name}_{'rep' if REPEAT else 'ext'}{EXTEND}"
    if '--score' in sys.argv:
        score(prepare())
    else:
        main()

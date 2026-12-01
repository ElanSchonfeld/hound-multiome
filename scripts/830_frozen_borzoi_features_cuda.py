"""Extract fp32 Borzoi features by overlap-weighted pooling of bins. Validate the archived training-only whitening transform before assembling the feature matrix."""
from pathlib import Path
import argparse, hashlib, json, os, runpy, sys, time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def save(value, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.pending'); tmp.write_text(json.dumps(value, indent=2, default=float) + '\n'); tmp.replace(path)


def inp(cfg, key): return Path(cfg['root']) / cfg['mirror'] / cfg['inputs'][key]


def tables(cfg, out):
    """Peaks (da2_42 eligible, train + fold 4) and the window order; the order is frozen on first use."""
    m = pd.read_csv(inp(cfg, 'peak_manifest')); m = m[m.cache_run.eq('da2_42') & m.eligible & m.genomic_split.isin(['train', 'validation'])]
    m = m.sort_values('cache_row').reset_index(drop=True)
    w = m.groupby('window_id', sort=False).agg(chrom=('chrom', 'first'), input_start=('input_start', 'first'), input_end=('input_end', 'first'),
                                                output_start=('output_start', 'first'), split=('genomic_split', 'first'),
                                                n_output=('output_start', 'nunique'), n_split=('genomic_split', 'nunique')).reset_index()
    assert (w.n_output == 1).all() and (w.input_end - w.input_start == 524288).all()
    assert (w.n_split == 1).all(), 'a window holds peaks of two splits'
    rng = np.random.default_rng(cfg['seed']); f4 = w[w.split.eq('validation')]
    check = f4.iloc[np.sort(rng.choice(len(f4), cfg['check_windows'], replace=False))]
    order = pd.concat([check.assign(role='check'), w[w.split.eq('train')].assign(role='train')], ignore_index=True)
    path = out / 'windows.csv'
    if path.exists(): pd.testing.assert_frame_equal(pd.read_csv(path), order[['window_id', 'chrom', 'input_start', 'input_end', 'output_start', 'split', 'role']], check_dtype=False)
    else: path.parent.mkdir(parents=True, exist_ok=True); order[['window_id', 'chrom', 'input_start', 'input_end', 'output_start', 'split', 'role']].to_csv(path, index=False)
    return m, order


def extract(cfg, out, device_name, only_check, deadline, limit, task=0, tasks=1):
    sys.path.insert(0, str(inp(cfg, 'python_packages')))       # 160 line 4 (OUT/python_packages), cluster path
    probe = runpy.run_path(str(ROOT / 'scripts/160_probe_borzoi.py'))
    torch = probe['torch']
    m, order = tables(cfg, out); groups = m.groupby('window_id', sort=False).indices
    device = torch.device(device_name)
    if device.type == 'cuda':
        assert torch.cuda.is_available(), 'CUDA requested but not available'
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; torch.backends.cudnn.benchmark = False
    torch.manual_seed(cfg['seed']); np.random.seed(cfg['seed'])
    ck = inp(cfg, 'checkpoint')
    model = probe['Borzoi'](probe['BorzoiConfig'](**json.loads((ck / 'config.json').read_text())))
    state = probe['load_file'](str(ck / 'model.safetensors')); model.load_state_dict(state, strict=True); del state
    model.requires_grad_(False).eval().to(device)
    prov = {'device': str(device), 'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else None, 'torch': torch.__version__,
            'weights_sha256': sha(ck / 'model.safetensors'), 'genome_sha256': sha(inp(cfg, 'genome')),
            'implementation_sha256': {p.name: sha(p) for p in (inp(cfg, 'python_packages') / 'borzoi_pytorch').glob('*.py')},
            'tf32': False, 'script_sha256': sha(__file__)}
    save(prov, out / f'provenance_{os.environ.get("SLURM_JOB_ID", "local")}.json')
    fasta = probe['pysam'].FastaFile(str(inp(cfg, 'genome'))); (out / 'windows').mkdir(parents=True, exist_ok=True)
    todo = order[order.role.eq('check')] if only_check else order
    if tasks > 1: todo = todo[todo.index % tasks == task]                    # CPU array: window i goes to task i mod tasks
    new, durations = 0, []
    for i, row in todo.iterrows():
        rec = out / 'windows' / f'{i:05d}.json'; shard = rec.with_suffix('.npz')
        if rec.exists():
            r = json.loads(rec.read_text()); assert r['window_id'] == row.window_id and sha(shard) == r['sha256']; continue
        if limit and new >= limit: break
        if deadline and time.time() > deadline - cfg['deadline_margin_s']:
            print('830 DEADLINE: stopping cleanly, resubmit to resume', flush=True); break
        start = time.perf_counter(); rows = m.iloc[groups[row.window_id]]
        array, unknown = probe['encoded'](fasta, row.chrom, int(row.input_start), int(row.input_end))
        x = torch.from_numpy(array).unsqueeze(0).to(device)
        with torch.inference_mode():
            emb = model.get_embs_after_crop(x)
            assert list(emb.shape) == [1, 1536, 6144] and torch.isfinite(emb).all()
            values = torch.stack([probe['pool_interval'](emb[0], int(p.start), int(p.end), int(row.output_start)) for p in rows.itertuples()]).cpu().numpy()
        if device.type == 'cuda': torch.cuda.synchronize()
        assert values.shape == (len(rows), 1536) and np.isfinite(values).all()
        pending = shard.with_name(shard.stem + '.pending.npz')
        np.savez_compressed(pending, features=values, peaks=rows.peak.to_numpy(dtype=str)); pending.replace(shard)
        seconds = time.perf_counter() - start; durations.append(seconds); new += 1
        save({'window_id': row.window_id, 'role': row.role, 'peaks': len(rows), 'sha256': sha(shard), 'unknown_fraction': unknown, 'wall_seconds': seconds}, rec)
        del emb, x, array
        if new <= 3 or new % 100 == 0:
            print('830 EXTRACT', json.dumps({'window': int(i), 'new': new, 'median_seconds': float(np.median(durations)),
                                             'remaining_windows': int(len(todo) - (i + 1))}), flush=True)
    fasta.close()
    print('830 EXTRACT done', json.dumps({'new': new, 'median_seconds': float(np.median(durations)) if durations else None}), flush=True)


def whitener(cfg):
    h = np.load(inp(cfg, 'head_inputs')); return h['whiten_mean'], h['whiten_std'], h['whiten_P'], h['z_fold4']


def check(cfg, out, rehearsal):
    m, order = tables(cfg, out); mean, std, P, z4 = whitener(cfg)
    dev = m[m.genomic_split.eq('validation')].reset_index(drop=True); pos = pd.Series(np.arange(len(dev)), index=dev.peak)
    assert len(dev) == len(z4)
    feats, rows, used = [], [], []
    for i in np.flatnonzero(order.role.eq('check').to_numpy()):
        shard = out / 'windows' / f'{i:05d}.npz'
        if not shard.exists():
            assert rehearsal, f'check window {i} not extracted'; continue
        with np.load(shard) as s: feats.append(s['features']); rows.append(pos.loc[s['peaks']].to_numpy()); used.append(int(i))
    F = np.concatenate(feats).astype(np.float64); r_ = np.concatenate(rows)
    Z = ((F - mean) / std) @ P; ref = z4[r_]
    col_r = [float(np.corrcoef(Z[:, j], ref[:, j])[0, 1]) for j in range(Z.shape[1])] if len(Z) > 2 else []
    res = dict(windows=used, peaks=int(len(Z)), pearson_r=float(np.corrcoef(Z.ravel(), ref.ravel())[0, 1]), max_abs=float(np.abs(Z - ref).max()),
               median_abs=float(np.median(np.abs(Z - ref))), min_column_r=float(np.min(col_r)) if col_r else None,
               raw_feature_scale=float(np.abs(F).mean()), tolerance=dict(r_min=cfg['known_answers']['fold4_r_min'], max_abs=cfg['known_answers']['fold4_max_abs']))
    res['pass'] = bool(res['pearson_r'] >= res['tolerance']['r_min'] and res['max_abs'] <= res['tolerance']['max_abs'])
    save(res, out / 'check.json'); print('830 KNOWN ANSWER fold4', json.dumps(res), flush=True)
    assert res['pass'], 'regenerated fold-4 features do not match head_inputs z_fold4'


def assemble(cfg, out):
    m, order = tables(cfg, out); mean, std, P, _ = whitener(cfg)
    train = m[m.genomic_split.eq('train')].sort_values('cache_row').reset_index(drop=True); pos = pd.Series(np.arange(len(train)), index=train.peak)
    pending = out / 'train_features.pending.npy'
    A = np.lib.format.open_memmap(pending, mode='w+', dtype='float32', shape=(len(train), 1536)); seen = np.zeros(len(train), bool)
    for i in np.flatnonzero(order.role.eq('train').to_numpy()):
        rec = json.loads((out / 'windows' / f'{i:05d}.json').read_text()); shard = out / 'windows' / f'{i:05d}.npz'
        assert sha(shard) == rec['sha256']
        with np.load(shard) as s:
            t = pos.loc[s['peaks']].to_numpy(); assert not seen[t].any(); A[t] = s['features']; seen[t] = True
    assert seen.all(), f'{int((~seen).sum())} training peaks missing'
    A.flush(); del A; pending.replace(out / 'train_features.npy'); train[['cache_row', 'peak', 'window_id']].to_csv(out / 'train_peaks.csv', index=False)
    A = np.load(out / 'train_features.npy', mmap_mode='r'); S = np.zeros((256, 256)); s1 = np.zeros(256)
    for a in range(0, len(A), 8192):
        Z = ((np.asarray(A[a:a + 8192], np.float64) - mean) / std) @ P; S += Z.T @ Z; s1 += Z.sum(0)
    n = len(A); mu = s1 / n; cov = S / n - np.outer(mu, mu)
    res = dict(rows=n, max_abs_cov_minus_identity=float(np.abs(cov - np.eye(256)).max()), max_abs_mean=float(np.abs(mu).max()),
               tolerance=cfg['known_answers']['identity_max_abs'], features_sha256=sha(out / 'train_features.npy'))
    res['pass'] = bool(res['max_abs_cov_minus_identity'] <= res['tolerance'])
    save(res, out / 'assemble.json'); print('830 KNOWN ANSWER identity', json.dumps(res), flush=True)
    assert res['pass'], 'whitened regenerated training rows are not identity-covariance'


def main():
    a = argparse.ArgumentParser(); a.add_argument('--config', required=True); a.add_argument('--mode', choices=['extract', 'check', 'assemble'], required=True)
    a.add_argument('--device', default='cuda'); a.add_argument('--only-check', action='store_true'); a.add_argument('--deadline', type=float)
    a.add_argument('--rehearsal', action='store_true'); a.add_argument('--shard', type=int, default=0); a.add_argument('--shards', type=int, default=1)
    a.add_argument('--out'); a = a.parse_args()
    cfg = json.loads(Path(a.config).read_text()); out = Path(cfg['root']) / (a.out or cfg['out'])
    if a.rehearsal: out = out / cfg['rehearsal']['directory']
    sys.path.insert(0, str(ROOT / 'src'))
    if a.mode == 'extract':
        extract(cfg, out, cfg['rehearsal']['device'] if a.rehearsal else a.device, a.only_check or a.rehearsal, a.deadline,
                cfg['rehearsal']['windows'] if a.rehearsal else 0, a.shard, a.shards)
    elif a.mode == 'check': check(cfg, out, a.rehearsal)
    else: assemble(cfg, out)


if __name__ == '__main__':
    main()

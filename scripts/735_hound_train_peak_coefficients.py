"""HOUND coefficients for every training-split peak, so ALT3 can search 164k peaks instead of 24k."""
from pathlib import Path
import argparse, json, os, runpy, sys, time
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
from hound import sha, save_json
from hound_rank import expand_attention
from hound_v2 import padded_insert
from hound_tpu import stable_norms
from hound_locus_shape import spatial_bins
from hound_local_attention_audit import FactorSpatialPooling
from hound_shape_data import encode

DATA = Path('/HOUND_DATA/cross_species')
CFG = json.loads((DATA / 'hound_factor_calibration/v1/spatial/identity.json').read_text())['config']
OUT = DATA / 'hound_train_peaks/v1'
FASTA = json.loads((ROOT / 'configs/hound_spatial_shape_data.json').read_text())['fasta']
GEN = ROOT / 'data/processed/baseline_v2/borzoi_v1/rna_genomic_v1'


def train_peaks():
    m = pd.read_csv(GEN / 'peak_manifest.csv.gz').query("cache_run == 'da2_42' and eligible")
    t = m[m.genomic_split.eq('train')].sort_values('cache_row').reset_index(drop=True)
    assert len(t) == 139936, len(t)
    return t


def prepare():
    import pysam
    OUT.mkdir(parents=True, exist_ok=True)
    peaks = train_peaks(); fa = pysam.FastaFile(FASTA)
    cores = np.full((len(peaks), 501), 255, np.uint8)
    for i, r in enumerate(peaks.itertuples()):
        s = encode(fa.fetch(r.chrom, int(r.start), int(r.end)))
        assert len(s) == 501, (i, len(s)); cores[i] = s
    valid = (cores < 4).all(1)
    a = np.load(CFG['shape_targets'])
    tr = a['indices'][:28524]; assert (tr < len(peaks)).all()
    assert np.array_equal(cores[tr], a['cores'][:28524]), 'cores differ from the 28,524 already used'
    np.save(OUT / 'cores.npy', cores); np.save(OUT / 'valid.npy', valid)
    peaks[['chrom', 'start', 'end', 'cache_row']].to_csv(OUT / 'peaks.csv.gz', index=False)
    save_json(dict(n=len(peaks), valid=int(valid.sum()), with_N=int((~valid).sum()),
                   matches_existing=28524, fasta=FASTA, code=sha(__file__)), OUT / 'prepare.json')
    print('PREPARE', len(peaks), 'valid', int(valid.sum()), flush=True)


def build(threads):
    torch.set_num_threads(threads)
    ref = Path(CFG['reference']); assert sha(ref / 'best.pt') == CFG['reference_checkpoint_sha']
    V = runpy.run_path(str(ROOT / 'scripts/429_hound_v2_train.py')); A, C, S = V['A'], V['C'], V['S']
    model, T = A.initialize(json.loads((ROOT / 'configs/hound_v1.json').read_text()), 'cpu')
    S.set_context(model, 2048, model.crop); expand_attention(model, 32)
    state = torch.load(ref / 'best.pt', map_location='cpu', weights_only=False)['state']
    loaded = model.load_state_dict(state['model'], strict=False); assert not loaded.unexpected_keys
    model.requires_grad_(False).eval(); stable_norms(model)
    wh = np.load(C.V2 / 'head_inputs/head_inputs.npz')
    mean, std, P = [torch.tensor(wh[k], dtype=torch.float32) for k in ['whiten_mean', 'whiten_std', 'whiten_P']]
    W = state['head']['W'].float(); u = state['head']['u'].float()
    temperature = state['head']['log_temperature'].clamp(np.log(.5), np.log(4)).exp()
    background = torch.tensor(np.random.default_rng(1042).integers(0, 4, 2048))
    views = np.load(ref / 'epoch_7_development.npz')['views']
    widths = np.load(CFG['shape_targets'])['widths']
    cache = Path(CFG['spatial_cache']); fi = np.load(cache / 'feature_indices.npz')
    pool = FactorSpatialPooling(fi['widths'], False)
    pool.load_state_dict(torch.load(CFG['pooling_checkpoint'], map_location='cpu', weights_only=False)['model'])
    pool.requires_grad_(False)

    def forward(cores, v):
        """script 610's forward, unchanged, plus 612's pool_only step."""
        n = len(cores); rc = torch.full((n,), bool(views[v, 0]))
        x, start = padded_insert(torch.tensor(cores), torch.full((n,), int(views[v, 1])), rc, background[None].expand(n, -1))
        with torch.inference_mode():
            tower = T.features_tower(model, x, False); pooled = S.pool_targets(tower, start, start + 501, torch.zeros_like(start))
            w = u + (pooled - mean) / std @ P @ W.T; w[:, :27] *= temperature
            feats, wd = spatial_bins(tower.transpose(1, 2), start, left_padding=6 if rc[0] else 5)
            if rc[0]: feats = feats.flip(1); wd = wd.flip(1)
            torch.testing.assert_close(wd.float(), torch.tensor(widths)[None].expand(n, -1), rtol=0, atol=0)
            b = u + (feats - mean) / std @ P @ W.T; b[:, :, :27] *= temperature
            assert float(abs((b * (wd / 501)[:, :, None]).sum(1) - w).max()) < 1e-4
            pw = pool(w, b)
        return w.numpy(), pw.numpy()
    return forward, pool


def verify():
    forward, pool = build(2)
    a = np.load(CFG['shape_targets']); dev = a['cores'][a['development']]
    sp = DATA / 'hound_factor_calibration/v1/spatial'
    fw = np.load(sp / 'coefficients.npy', mmap_mode='r'); fb = np.load(sp / 'bin_coefficients.npy', mmap_mode='r')
    ids = np.random.default_rng(0).choice(len(dev), 16, replace=False); ids.sort(); worst = 0.
    for v in range(6):
        w, pw = forward(dev[ids], v)
        with torch.no_grad():
            ref = pool(torch.tensor(np.asarray(fw[v, ids])), torch.tensor(np.asarray(fb[v, ids]))).numpy()
        np.testing.assert_allclose(w, fw[v, ids], atol=1e-4, rtol=1e-5)
        np.testing.assert_allclose(pw, ref, atol=1e-4, rtol=1e-5)
        worst = max(worst, float(abs(pw - ref).max()))
    save_json(dict(peaks=ids.tolist(), views=6, max_abs_pooled_difference=worst, passed=True), OUT / 'verify.json')
    print('VERIFY passed, max abs pooled difference', worst, flush=True)


def bench():
    cores = np.load(OUT / 'cores.npy', mmap_mode='r'); valid = np.load(OUT / 'valid.npy')
    ids = np.flatnonzero(valid)[:64]; rows = []
    for threads in [1, 2, 4]:
        forward, _ = build(threads)
        for batch in [8, 32]:
            forward(np.asarray(cores[ids[:batch]]), 1); t = time.monotonic()
            for k in range(2): forward(np.asarray(cores[ids[k * batch % 32:k * batch % 32 + batch]]), 1)
            rows.append(dict(threads=threads, batch=batch, peak_views_per_second=2 * batch / (time.monotonic() - t)))
            print(rows[-1], flush=True)
    save_json(rows, OUT / 'bench.json')


def run(worker, workers, threads, batch):
    os.nice(10); forward, _ = build(threads)
    cores = np.load(OUT / 'cores.npy', mmap_mode='r'); valid = np.load(OUT / 'valid.npy'); n = len(cores)
    def mm(name):
        p = OUT / f'{name}.npy'
        return np.lib.format.open_memmap(p, mode='r+' if p.exists() else 'w+', dtype=np.float32, shape=(6, n, 28))
    if worker == 0:
        mm('coefficients'); mm('pooled')
    else:
        while not (OUT / 'pooled.npy').exists(): time.sleep(5)
        time.sleep(5)
    W_ = np.load(OUT / 'coefficients.npy', mmap_mode='r+'); PW = np.load(OUT / 'pooled.npy', mmap_mode='r+')
    dp = OUT / f'done_worker{worker}.npy'; done = np.load(dp) if dp.exists() else np.zeros((6, n), bool)
    mine = np.flatnonzero(valid & (np.arange(n) % workers == worker))
    total = 6 * len(mine); t0 = time.monotonic(); start = int(done[:, mine].sum()); last = start
    for v in range(6):
        todo = mine[~done[v, mine]]
        for j in range(0, len(todo), batch):
            ids = todo[j:j + batch]; w, pw = forward(np.asarray(cores[ids]), v)
            W_[v, ids] = w; PW[v, ids] = pw; done[v, ids] = True
            k = int(done[:, mine].sum())
            if k - last >= 1024 or k == total:
                W_.flush(); PW.flush(); np.save(dp, done); last = k
                rate = (k - start) / max(time.monotonic() - t0, 1e-9)
                save_json(dict(worker=worker, done=k, total=total, peak_views_per_second=rate,
                               remaining_hours=(total - k) / max(rate, 1e-9) / 3600), OUT / f'progress_worker{worker}.json')
    W_.flush(); PW.flush(); np.save(dp, done)
    save_json(dict(status='complete', worker=worker, workers=workers, peaks=len(mine), fold3_used=False,
                   code=sha(__file__)), OUT / f'complete_worker{worker}.json')
    print('WORKER_COMPLETE', worker, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['prepare', 'verify', 'bench', 'run'])
    ap.add_argument('--worker', type=int, default=0); ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--threads', type=int, default=2); ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--out', type=Path, default=None, help='folder holding cores.npy / valid.npy (default: training peaks)')
    a = ap.parse_args(); assert Path('/HOUND_DATA').is_dir()
    if a.out is not None: OUT = a.out
    OUT.mkdir(parents=True, exist_ok=True)
    {'prepare': prepare, 'verify': verify, 'bench': bench}.get(a.stage, lambda: run(a.worker, a.workers, a.threads, a.batch))()

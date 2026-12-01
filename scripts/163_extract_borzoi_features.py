"""Resumable MPS extraction of frozen, interval-pooled Borzoi peak features."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import json
import os
import runpy
import shutil
import time

ROOT = Path(__file__).resolve().parents[1]
probe = runpy.run_path(str(ROOT / 'scripts/160_probe_borzoi.py'))
np, pd, torch = (probe[k] for k in ['np', 'pd', 'torch'])
sha, save = (probe[k] for k in ['sha', 'save'])
BASE = probe['OUT']
OUT = BASE / 'features'


def frame_hash(frame):
    # Gzip header timestamps change when notebook preparation rewrites manifests.
    return hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()


def storage_check():
    assert Path('/HOUND_DATA').is_dir(), 'External drive disconnected'
    assert shutil.disk_usage('/').free >= 20e9, 'Local free space below 20 GB'
    assert shutil.disk_usage(OUT).free >= 10e9, 'External free space below 10 GB'


def assemble(config, mappings, windows, groups, manifest):
    """Write fold matrices in exactly the frozen target order, without a dense copy."""
    arrays, positions, seen = {}, {}, {}
    for name, frame in mappings.items():
        arrays[name] = np.lib.format.open_memmap(
            OUT / f'{name}.pending.npy', mode='w+', dtype='float32', shape=(len(frame), 1536))
        positions[name] = {p: i for i, p in enumerate(frame.peak)}
        seen[name] = np.zeros(len(frame), dtype=bool)
    for i, row in enumerate(windows.itertuples()):
        storage_check()
        path = OUT / 'windows' / f'{i:05d}.npz'
        record = json.loads(path.with_suffix('.json').read_text())
        assert sha(path) == record['sha256'], f'Corrupted shard: {path}'
        with np.load(path) as data:
            peaks, values = data['peaks'], data['features']
            expected = manifest.iloc[groups[row.window_id]].peak.to_numpy(dtype=str)
            assert np.array_equal(peaks, expected)
            assert values.shape == (len(peaks), 1536) and np.isfinite(values).all()
            for name in config['runs']:
                selected = [(j, positions[name][p]) for j, p in enumerate(peaks) if p in positions[name]]
                if not selected:
                    continue
                source, target = np.array(selected).T
                assert not seen[name][target].any(), 'Duplicate feature assignment'
                arrays[name][target] = values[source]
                seen[name][target] = True
    outputs = {}
    for name, array in arrays.items():
        assert seen[name].all(), f'Missing targets in {name}'
        array.flush()
        path = OUT / f'{name}.npy'
        (OUT / f'{name}.pending.npy').replace(path)
        mappings[name][['peak']].to_csv(OUT / f'{name}_peaks.csv', index=False)
        outputs[name] = {'shape': list(array.shape), 'sha256': sha(path),
                         'peak_order_sha256': sha(OUT / f'{name}_peaks.csv')}
    save(outputs, OUT / 'matrices.json')


def main(limit):
    assert Path('/HOUND_DATA').is_dir()
    OUT.mkdir(exist_ok=True)
    lock = (OUT / 'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    storage_check()
    assert torch.backends.mps.is_available(), 'This extraction requires local MPS'
    assert os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') != '1'
    summary = json.loads((BASE / 'probe_torch291_mps/summary.json').read_text())
    assert summary['cost']['timed_windows'] == 16
    assert summary['gradient_check']['device'] == 'mps'
    assert summary['gradient_check']['rna_parameters_and_buffers_unchanged']
    config = json.loads((ROOT / 'configs/borzoi_v1.json').read_text())
    windows = pd.read_csv(BASE / 'windows.csv.gz')
    probe_windows = pd.read_csv(BASE / 'probe_peaks.csv').window_id.drop_duplicates().tolist()
    order = probe_windows + windows.loc[~windows.window_id.isin(probe_windows), 'window_id'].tolist()
    windows = windows.set_index('window_id').loc[order].reset_index()
    mappings = {name: pd.read_csv(BASE / f'{name}_peak_windows.csv.gz') for name in config['runs']}
    for name, frame in mappings.items():
        targets = pd.read_csv(BASE.parent / name / 'targets.csv')
        pd.testing.assert_frame_equal(frame[['peak', 'chrom', 'start', 'end']], targets[['peak', 'chrom', 'start', 'end']])
    joined = pd.concat(mappings.values(), ignore_index=True)
    assert joined.groupby('peak').window_id.nunique().max() == 1
    manifest = joined.drop_duplicates('peak').sort_values(['window_id', 'start', 'end']).reset_index(drop=True)
    groups = manifest.groupby('window_id', sort=False).indices
    assert set(groups) == set(windows.window_id) and windows.window_id.is_unique
    genome = ROOT / config['sequence']['reference']
    save({'stage': 'verifying_inputs', 'pid': os.getpid(), 'total_windows': len(windows)}, OUT / 'status.json')
    print('Hashing reference, checkpoint and manifests before extraction.', flush=True)
    provenance = {'sequence': config['sequence'], 'checkpoint': config['checkpoint'],
                  'reference_sha256': sha(genome), 'fai_sha256': sha(str(genome) + '.fai'),
                  'gzi_sha256': sha(str(genome) + '.gzi'),
                  'weights_sha256': sha(BASE / 'checkpoint/model.safetensors'),
                  'windows_sha256': frame_hash(windows),
                  'fold_mapping_sha256': {k: frame_hash(v) for k, v in mappings.items()},
                  'script_sha256': sha(__file__),
                  'probe_script_sha256': sha(ROOT / 'scripts/160_probe_borzoi.py'),
                  'pooling_script_sha256': sha(ROOT / 'src/borzoi_readout.py'),
                  'versions': {k: probe['metadata'].version(k) for k in ['torch', 'borzoi-pytorch', 'safetensors', 'pysam']},
                  'implementation_sha256': {p.name: sha(p) for p in (BASE / 'python_packages/borzoi_pytorch').glob('*.py')},
                  'device': 'mps', 'seed': 42, 'dtype': 'float32', 'mps_allocator_fraction': .7}
    verified = json.loads((BASE / 'probe_torch291_mps/provenance.json').read_text())
    assert provenance['weights_sha256'] == verified['checkpoint_sha256']
    assert provenance['implementation_sha256'] == verified['implementation_sha256']
    for key, value in provenance['versions'].items():
        assert value == verified['versions'][key], f'Package changed: {key}'
    if (OUT / 'provenance.json').exists():
        assert json.loads((OUT / 'provenance.json').read_text()) == provenance, 'Incompatible extraction resume'
    else:
        save(provenance, OUT / 'provenance.json')
        manifest.to_csv(OUT / 'peak_manifest.csv.gz', index=False)
    (OUT / 'windows').mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.mps.set_per_process_memory_fraction(.7)
    model = probe['Borzoi'](probe['BorzoiConfig'](**json.loads((BASE / 'checkpoint/config.json').read_text())))
    state = probe['load_file'](str(BASE / 'checkpoint/model.safetensors'))
    model.load_state_dict(state, strict=True)
    del state
    model.requires_grad_(False).eval().to('mps')
    fasta = probe['pysam'].FastaFile(str(genome))
    done, new, durations = 0, 0, []
    status = {'stage': 'extracting', 'pid': os.getpid(), 'total_windows': len(windows)}
    for i, row in enumerate(windows.itertuples()):
        storage_check()
        path = OUT / 'windows' / f'{i:05d}.npz'
        record_path = path.with_suffix('.json')
        if record_path.exists():
            record = json.loads(record_path.read_text())
            assert record['window_id'] == row.window_id and sha(path) == record['sha256']
            done += 1
            continue
        if limit and new >= limit:
            break
        start = time.perf_counter()
        rows = manifest.iloc[groups[row.window_id]]
        array, unknown = probe['encoded'](fasta, row.chrom, int(row.input_start), int(row.input_end))
        x = torch.from_numpy(array).unsqueeze(0).to('mps')
        with torch.inference_mode():
            embedding = model.get_embs_after_crop(x)
            assert list(embedding.shape) == [1, 1536, 6144]
            assert torch.isfinite(embedding).all()
            values = torch.stack([probe['pool_interval'](embedding[0], int(p.start), int(p.end), int(row.output_start)) for p in rows.itertuples()]).cpu().numpy()
        assert values.shape == (len(rows), 1536) and np.isfinite(values).all()
        probe_error = None
        if i < len(probe_windows):
            with np.load(BASE / f'probe_torch291_mps/window_{i:02d}.npz') as check:
                positions = {p: j for j, p in enumerate(rows.peak)}
                matched = values[[positions[p] for p in check['peaks']]]
                np.testing.assert_allclose(matched, check['features'], rtol=1e-5, atol=1e-5)
                probe_error = float(np.abs(matched - check['features']).max())
        pending = path.with_suffix('.pending.npz')
        np.savez_compressed(pending, features=values, peaks=rows.peak.to_numpy(dtype=str))
        pending.replace(path)
        record = {'window_id': row.window_id, 'peaks': len(rows), 'sha256': sha(path),
                  'unknown_fraction': unknown, 'padding_bp': int(row.left_padding_bp + row.right_padding_bp),
                  'probe_max_abs_difference': probe_error,
                  'wall_seconds': time.perf_counter() - start,
                  'mps_driver_GB': torch.mps.driver_allocated_memory() / 1e9}
        save(record, record_path)
        del embedding, x, array, values
        torch.mps.empty_cache()
        done += 1
        new += 1
        durations.append(record['wall_seconds'])
        status = {'stage': 'extracting', 'pid': os.getpid(), 'completed_windows': done,
                  'total_windows': len(windows), 'median_window_wall_seconds': float(np.median(durations)),
                  'remaining_hours_estimate': float(np.median(durations) * (len(windows) - done) / 3600),
                  'local_free_GB': shutil.disk_usage('/').free / 1e9, 'updated_unix': time.time()}
        save(status, OUT / 'status.json')
        if new <= 3 or new % 25 == 0:
            print(json.dumps(status), flush=True)
    del model
    fasta.close()
    torch.mps.empty_cache()
    status['completed_windows'] = done
    status['updated_unix'] = time.time()
    status['stage'] = 'bounded_check_complete' if done < len(windows) else 'assembling_fold_matrices'
    save(status, OUT / 'status.json')
    if done == len(windows):
        assemble(config, mappings, windows, groups, manifest)
        status['stage'] = 'features_complete'
        status['readout_training'] = 'not started'
        save(status, OUT / 'status.json')
    print(json.dumps(status), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=0, help='New windows to extract; zero processes all.')
    args = parser.parse_args()
    try:
        main(args.limit)
    except Exception as error:
        if OUT.exists() and not isinstance(error, BlockingIOError):
            path = OUT / 'status.json'
            status = json.loads(path.read_text()) if path.exists() else {}
            status.update(stage='stopped', error=repr(error), updated_unix=time.time())
            save(status, path)
        raise

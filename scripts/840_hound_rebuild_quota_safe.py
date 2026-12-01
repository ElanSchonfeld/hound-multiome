"""Hound rebuild quota safe."""
from pathlib import Path
import errno, os, runpy, shutil, sys, tempfile, time

ROOT = Path(__file__).resolve().parents[1]
TARGET = Path(os.environ.get('QUOTA_SAFE_TARGET') or ROOT / 'scripts/834_hound_rebuild_train.py')
SHARED = os.environ.get('QUOTA_SAFE_SHARED', '/HOUND_WORK/')   # overridden only by the offline test
RETRIES, WAIT = int(os.environ.get('QUOTA_RETRIES', 120)), 60
LOCAL = Path(tempfile.mkdtemp(prefix=f"hound_840_{os.environ.get('SLURM_JOB_ID', 'local')}_", dir='/tmp'))


def shared(p):
    return isinstance(p, (str, os.PathLike)) and str(Path(p).resolve()).startswith(SHARED)


def copy_with_retry(src, dst):
    for attempt in range(RETRIES + 1):
        try:
            shutil.copyfile(src, dst); os.remove(src); return
        except OSError as e:
            if e.errno not in (errno.EDQUOT, errno.ENOSPC) or attempt == RETRIES: raise
            print(f'QUOTA_RETRY {attempt + 1}/{RETRIES} {dst}: {e.strerror}; waiting {WAIT} s', flush=True); time.sleep(WAIT)


def wrap(original, suffix):
    def f(file, *args, **kwargs):
        if not shared(file): return original(file, *args, **kwargs)
        target = str(file) if (suffix is None or str(file).endswith(suffix)) else str(file) + suffix   # numpy appends .npz / .npy
        local = LOCAL / f'{len(os.listdir(LOCAL))}_{Path(target).name}'
        out = original(str(local), *args, **kwargs); copy_with_retry(local, target); return out
    return f


def wrap_torch(original):
    """torch.save(obj, f, ...): the path is the SECOND argument."""
    def f(obj, file, *args, **kwargs):
        if not shared(file): return original(obj, file, *args, **kwargs)
        local = LOCAL / f'{len(os.listdir(LOCAL))}_{Path(file).name}'
        out = original(obj, str(local), *args, **kwargs); copy_with_retry(local, str(file)); return out
    return f


def main():
    import numpy as np
    np.savez_compressed = wrap(np.savez_compressed, '.npz'); np.savez = wrap(np.savez, '.npz'); np.save = wrap(np.save, '.npy')
    import torch
    torch.save = wrap_torch(torch.save)
    _write_text = Path.write_text
    def write_text(self, data, *args, **kwargs):
        if not shared(self): return _write_text(self, data, *args, **kwargs)
        local = LOCAL / f'{len(os.listdir(LOCAL))}_{self.name}'; n = _write_text(local, data, *args, **kwargs); copy_with_retry(local, self); return n
    Path.write_text = write_text
    print('QUOTA_SAFE', dict(local=str(LOCAL), retries=RETRIES, wait_s=WAIT, wrapped=['numpy.savez_compressed', 'numpy.savez', 'numpy.save', 'torch.save', 'Path.write_text']), flush=True)
    sys.argv = [str(TARGET)] + sys.argv[1:]
    try:
        runpy.run_path(str(TARGET), run_name='__main__')
    finally:
        shutil.rmtree(LOCAL, ignore_errors=True)   # this process's own node-local scratch only


if __name__ == '__main__':
    main()

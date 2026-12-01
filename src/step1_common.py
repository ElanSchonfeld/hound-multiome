"""Shared paths and run bookkeeping for the fresh Step 1 analysis."""
from pathlib import Path
import os, json, hashlib, datetime
ROOT = Path(__file__).resolve().parents[1]
for key, value in {'NUMBA_CACHE_DIR':str(ROOT/'cache/numba'), 'MPLCONFIGDIR':str(ROOT/'cache/matplotlib'), 'NUMBA_NUM_THREADS':'2', 'OPENBLAS_NUM_THREADS':'2', 'OMP_NUM_THREADS':'2', 'RAYON_NUM_THREADS':'2'}.items():
    os.environ[key] = value
CONFIG = json.loads((ROOT/'configs/step1.json').read_text())
SEED = CONFIG['seed']
OUT = ROOT/'data/processed/step1_v1'
REPORT = ROOT/'reports/step1'
REPORT.mkdir(exist_ok=True, parents=True)
FIG = ROOT/'reports/figures/step1'
FIG.mkdir(exist_ok=True, parents=True)
GTF = ROOT/'data/reference/gencode.vM25.annotation.gtf'
REFERENCE = ROOT/'data/reference/dopamine_reference_counts.h5ad'

def write_json(path, obj):
    path = Path(path)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, indent=2, default=str)+'\n')
    tmp.replace(path)

def status(phase, **kwargs):
    row=dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(), phase=phase, **kwargs)
    print(json.dumps(row),flush=True)
    with (REPORT/'progress.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2), b''): h.update(b)
    return h.hexdigest()

"""Scooby split score."""
from pathlib import Path
import hashlib, sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE / '765_scooby_faithful_score.py'
if not SOURCE.is_file():
    SOURCE = HERE.parents[0] / 'scripts/765_scooby_faithful_score.py'

EDITS = {
    'F1': ("man.genomic_split.eq('validation')",
           "man.genomic_split.eq(_F['split'])",
           "the scored columns are the eligible da2_42 peaks of this split, in manifest (cache_row) order"),
    'F2': ("    OUT = run / ('score_rehearsal' if rehearsal else wpath.stem); OUT.mkdir(exist_ok=True)\n",
           "    OUT = run / ((('score_rehearsal_' if rehearsal else '') + wpath.stem + '_' + _F['split'])); OUT.mkdir(exist_ok=True)\n",
           "a separate output folder per split: a fold-3 run never writes over a stored fold-4 rates.npy"),
    'F3': ("code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), config=cfg, run=y), indent=1))",
           "code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), config=cfg, run=y,\n"
           "                                                    split=_F['split'], launcher=_F['launcher'], patched=_F['patched']), indent=1))",
           "provenance records the split and the launcher / patched-text hashes"),
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def patch():
    original = text = SOURCE.read_text(); rows = []
    for name, (old, new, why) in EDITS.items():
        assert text.count(old) == 1, (name, 'must match script 765 exactly once', text.count(old))
        at = original[:original.index(old)].count('\n') + 1 if original.count(old) == 1 else None
        rows.append((name, at, why))
        text = text.replace(old, new)
    return text, rows, hashlib.sha256(original.encode()).hexdigest()


def option(name):
    """Remove one of this launcher's own options from sys.argv (765's argparse does not know them)."""
    if name not in sys.argv:
        return None
    i = sys.argv.index(name); value = sys.argv[i + 1]
    del sys.argv[i:i + 2]
    return value


if __name__ == '__main__':
    text, rows, source_sha = patch()
    patched_sha = hashlib.sha256(text.encode()).hexdigest()
    if '--check-edits' in sys.argv:
        for name, at, why in rows:
            print(f'EDIT {name} 765 line {at} matched 1x: {why}')
        print('SPLIT_PATCH', dict(source=str(SOURCE), source_sha256=source_sha, patched=patched_sha,
                                  launcher=sha(__file__), edits=[r[0] for r in rows], compiled=True), flush=True)
        compile(text, str(SOURCE), 'exec')
        sys.exit(0)
    split = option('--split')
    assert split in ('validation', 'test'), "--split must be 'validation' (the development fold, fold 4) or 'test' (sealed fold 3)"
    print('SPLIT_PATCH', dict(split=split, source=str(SOURCE), source_sha256=source_sha, patched=patched_sha,
                              launcher=sha(__file__), edits=[r[0] for r in rows]), flush=True)
    if split == 'test':
        print('845: scoring genome fold 3 SEQUENCE. No fold-3 count is read here; the sealed score is PLAN.md step 9.', flush=True)
    sys.argv[0] = str(SOURCE)
    exec(compile(text, str(SOURCE), 'exec'),
         {'__name__': '__main__', '__file__': str(SOURCE),
          '_F': dict(split=split, launcher=sha(__file__), patched=patched_sha)})

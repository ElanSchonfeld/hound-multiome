"""Build a relocatable, private execution tree for the numbered analysis scripts."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def restore(value, original):
    """Resolve only marked study fields. An edited public parameter takes precedence."""
    if isinstance(value, dict):
        return {k: restore(v, original.get(k) if isinstance(original, dict) else None) for k, v in value.items()}
    if isinstance(value, list):
        return [restore(v, original[i] if isinstance(original, list) and i < len(original) else None)
                for i, v in enumerate(value)]
    if isinstance(value, str) and value.startswith('@private:'):
        if original is None:
            raise ValueError(f'Missing private protocol value {value}')
        return original
    return value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, required=True, help='Private workspace on a volume with room for training')
    p.add_argument('--data', type=Path, required=True, help='Private data root, including mouse/, cross_species/, _reference/')
    p.add_argument('--protocol', type=Path, required=True, help='Lab protocol.json (archival configs and reference checks)')
    p.add_argument('--bin', type=Path, default=Path(sys.executable).parent, help='Directory containing bedtools and the demux executables')
    args = p.parse_args()
    work, data = args.work.resolve(), args.data.resolve()
    code = work / 'hound_rebuild/code'
    if ROOT == work or ROOT in work.parents or data == work or ROOT in data.parents or data == ROOT:
        p.error('Choose private directories outside the source checkout and distinct data and work roots.')
    for path in [data, args.protocol]:
        if not path.exists():
            p.error(f'Missing {path}')
    if code.exists():
        p.error(f'{code} already exists. Use a fresh work directory for a changed protocol.')
    work.mkdir(parents=True, exist_ok=True)
    # Some upstream launchers patch exact source strings. All copies must receive identical path substitutions.
    # Restrict characters interpolated into legacy quoted Python, R and JSON string literals.
    paths = {'/HOUND_WORK': work, '/HOUND_DATA': data, '/HOUND_CODE': code, '/HOUND_PROJECT': code.parent,
             '/HOUND_VOLUME': work / 'volume', '/HOUND_BIN': args.bin.resolve(), '/HOUND_HOME': Path.home()}
    for path in paths.values():
        if any(c in str(path) for c in ['"', "'", '\\', '\n', '\r', '`', '$']):
            p.error(f'Legacy launchers require a path without quote, escape or expansion characters: {path}')
    def relocate(text):
        for tag, path in paths.items():
            text = text.replace(tag, str(path))
        return text

    private = json.loads(args.protocol.read_text())
    required = json.loads((ROOT / 'workflow/private_configs.json').read_text())
    missing = sorted(set(required) - set(private))
    if missing:
        p.error('Missing archived configs: ' + ', '.join(missing))
    code.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.configure-', dir=code.parent) as tmp:
        target = Path(tmp) / 'code'
        for group in ('scripts', 'src', 'configs'):
            dest = target / group
            dest.mkdir(parents=True)
            for f in sorted((ROOT / group).iterdir()):
                if f.suffix not in {'.py', '.R', '.json'}:
                    continue
                rel = str(f.relative_to(ROOT))
                if f.suffix == '.json':
                    text = json.dumps(restore(json.loads(f.read_text()), private.get(rel)), indent=2)
                else:
                    text = f.read_text()
                (dest / f.name).write_text(relocate(text) + ('\n' if f.suffix == '.json' else ''))
        for rel in required:
            if not (target / rel).exists():
                (target / rel).write_text(relocate(json.dumps(private[rel], indent=2)) + '\n')
        (target / 'private_data').symlink_to(data, target_is_directory=True)
        (target / 'data').mkdir()
        studies = data / 'mouse/adult/mcgill_multiome/cleanstart'
        (target / 'data/processed').symlink_to(studies, target_is_directory=True)
        (target / 'data/raw').mkdir()
        for lib in ['da1', 'da2', 'da3']:
            sample = ('mouse/adult/mcgill_multiome/2mo8Da-3/2mo8Da-3' if lib == 'da3' else
                      f'mouse/adult/gaertner_elife/atac/ATAC/mcgill/2mo8Da-{lib[-1]}')
            (target / 'data/raw' / lib).symlink_to(data / sample, target_is_directory=True)
        (target / 'docs').mkdir()
        (target / 'runs').mkdir()
        for link in (work / 'private_data', work / 'volume/Awatramani Lab/data'):
            link.parent.mkdir(parents=True, exist_ok=True)
            if link.is_symlink() and link.resolve() == data:
                continue
            if link.exists() or link.is_symlink():
                p.error(f'Existing path points elsewhere: {link}')
            link.symlink_to(data, target_is_directory=True)
        target.rename(code)
    print(code)


if __name__ == '__main__':
    main()

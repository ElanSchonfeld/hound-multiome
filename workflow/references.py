"""Fetch the small public reference files and verify their recorded SHA-256 digests."""
from pathlib import Path
import argparse
import hashlib
import json
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def fetch(url, expected, dest):
    if dest.exists():
        data = dest.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'Unexpected digest for {dest}')
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, required=True)
    a = p.parse_args()
    work = a.work.resolve()
    code = work / 'hound_rebuild/code'
    if not (code / 'configs/mouse_k_sensitivity.json').is_file():
        p.error('Configure the private workspace first')
    for entry in json.loads((ROOT / 'workflow/references.json').read_text()):
        fetch(entry['url'], entry['sha256'], code / entry['target'])
    cfg = json.loads((code / 'configs/scooby_faithful_embedding.json').read_text())
    source = code / 'vendor/borzoi_splits/sequences_mouse.bed.gz'
    for dest in [work / 'scooby/sequences_mouse.bed.gz', work / 'private_data' / cfg['output'] / cfg['sequences']]:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if dest.read_bytes() != source.read_bytes():
                raise ValueError(f'Fold definition differs at {dest}')
        else:
            dest.symlink_to(source)


if __name__ == '__main__':
    main()

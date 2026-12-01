"""ALT5: HOUND-native ranking. Run the pre-registered rule and its comparators on fold 4."""
from pathlib import Path
import json, shutil, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import alt5_candidates as A5


def main():
    assert Path('/HOUND_DATA').is_dir(), 'external volume not mounted'
    p = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / 'configs/alt5_candidates.json').read_text())
    assert 'fold3' not in str(p['peaks']), 'fold 4 only; fold 3 is a separate, single run'
    od = A5.run(p)
    figs = Path(p['figures']); figs.mkdir(parents=True, exist_ok=True)
    for f in ('candidates.csv', 'all_arms.csv', 'selection.csv', 'summary_table.csv',
              'summary.json', 'parameters.json'):
        shutil.copy(od / f, figs / f)
    print('cache  :', od)
    print('results:', figs)


if __name__ == '__main__':
    main()

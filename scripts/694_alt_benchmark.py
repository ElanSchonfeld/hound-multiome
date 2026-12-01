"""Benchmark every candidate-ranking method on identical nuclei, halves and metrics."""
from pathlib import Path
import json, shutil, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import alt_benchmark as BM


def main():
    assert Path('/HOUND_DATA').is_dir(), 'external volume not mounted'
    p = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / 'configs/alt_benchmark.json').read_text())
    od = BM.run(p)
    figs = Path(p['figures']); figs.mkdir(parents=True, exist_ok=True)
    for f in ('table1_select_A_score_B.csv', 'table2_score_B2_with_ceiling.csv',
              'picks_scored_on_B.csv', 'picks_scored_on_B2.csv', 'selection.csv',
              'summary.json', 'parameters.json'):
        shutil.copy(od / f, figs / f)
    print('cache  :', od)
    print('results:', figs)


if __name__ == '__main__':
    main()

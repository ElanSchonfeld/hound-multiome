"""ALT3 candidates: compute both lists, the held-out/animal figure and the tables (per-pick figures: 631)."""
from pathlib import Path
import json, shutil, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import alt3_candidates as A3


def main():
    assert Path('/HOUND_DATA').is_dir(), 'external volume not mounted'
    p = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / 'configs/alt3_candidates.json').read_text())
    od = A3.run(p)
    figs = Path(p['figures'])
    figs.mkdir(parents=True, exist_ok=True)
    fig = A3.animal_figure(od); fig.savefig(figs / 'held_out_and_animals.png', dpi=150); plt.close(fig)
    for f in ('candidates.csv', 'candidates.bed', 'per_animal.csv', 'within_setlevel.csv', 'summary.json', 'parameters.json'):
        shutil.copy(od / f, figs / f)
    print('figures:', figs)


if __name__ == '__main__':
    main()

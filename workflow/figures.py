"""Render the numbered final-report figures from a private analysis directory."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

CODE = Path(__file__).resolve().parents[1]
PLOTS = {int(p.name[3]): p for p in sorted((CODE / 'figures').glob('fig[1-8]_*.py'))
         if p.name != 'fig8_extract.py'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', required=True, type=Path, help='Private cleanstart-style tree with docs, runs, configs, reports')
    parser.add_argument('--data', required=True, type=Path, help='Private lab data root containing mouse/ and cross_species/')
    parser.add_argument('--settings', required=True, type=Path, help='Curated picks, embedding paths and archived controls')
    parser.add_argument('--output', required=True, type=Path, help='Directory for regenerated PNG and PDF pairs')
    parser.add_argument('--only', type=int, nargs='+', choices=range(1, 9), default=list(PLOTS))
    parser.add_argument('--label-panel', type=Path, help='Use fresh 850 frozen panel.csv for Figure 8')
    parser.add_argument('--k-panel', type=Path, help='Use fresh 829 registered panel.csv for the depth, permutation and 16-program arms')
    args = parser.parse_args()
    for p in (args.inputs, args.data, args.settings, args.label_panel, args.k_panel):
        if p and not p.exists():
            parser.error(f'Input does not exist: {p}')
    env = dict(os.environ, MPLBACKEND='Agg', HOUND_REPORT_INPUTS=str(args.inputs.resolve()),
               HOUND_RAW_DATA=str(args.data.resolve()), HOUND_FIGURES_OUT=str(args.output.resolve()),
               HOUND_FIGURE_SETTINGS=str(args.settings.resolve()))
    for key, panel in [('HOUND_LABEL_PANEL', args.label_panel), ('HOUND_K_PANEL', args.k_panel)]:
        if panel:
            env[key] = str(panel.resolve())
    for number in args.only:
        print(f'Figure {number}: {PLOTS[number].name}', flush=True)
        subprocess.run([sys.executable, str(PLOTS[number])], env=env, check=True)


if __name__ == '__main__':
    main()

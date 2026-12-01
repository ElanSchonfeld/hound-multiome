"""Shared style, private input paths and score-table access."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import os
import json

# The three roots may live on different volumes. Importing style reads no study data.
ROOT = Path(os.environ.get('HOUND_REPORT_INPUTS', '.')).resolve()
OUT = Path(os.environ.get('HOUND_FIGURES_OUT', 'output/figures')).resolve()
DATA_ROOT = Path(os.environ.get('HOUND_RAW_DATA', ROOT / 'private_data')).resolve()
CODE = Path(__file__).resolve().parents[1]


def settings():
    """Curated example choices and recorded controls are part of the private study bundle."""
    return json.loads(Path(os.environ['HOUND_FIGURE_SETTINGS']).read_text())


def score(arm):
    """Read a fractional score, either from a regenerated panel or an explicit archival record."""
    import pandas as pd
    panel = os.environ.get('HOUND_LABEL_PANEL' if arm in ('family', 'subtype', 'k40') else 'HOUND_K_PANEL')
    if panel:
        return float(pd.read_csv(panel).set_index('arm').at[arm, 'pooled_r_fraction'])
    return float(settings()['recorded_scores'][arm])


plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 15, 'axes.titlesize': 16, 'axes.labelsize': 15,
    'xtick.labelsize': 14, 'ytick.labelsize': 14, 'legend.fontsize': 14, 'figure.titlesize': 17,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 1.2,
    'axes.grid': True, 'grid.color': '#e3e3e3', 'grid.linewidth': 0.8, 'axes.axisbelow': True,
    'savefig.dpi': 200, 'figure.facecolor': 'white', 'savefig.facecolor': 'white',
})

# stage colours: one blue ramp for the shared stages, distinct hues for the phase-2 recipes
STAGE = {'start': '#9ecae1', 'p1': '#4a8fc7', 'p2': '#1f5a96'}
RECIPE = {'gt': '#3a3a3a', 'gtev': '#7b5ea7', 'regB': '#c0612b'}
SCOOBY = '#2a9d8f'
FLOOR = '#9a9a9a'    # shaded no-information band only: a fill, never text
# Standing instruction: no grey text anywhere in this report.  MUTED survives only so the
# many call sites keep working; it IS ink.  Anything that needs to recede does so by size or
# position, not by going grey.
INK = '#222222'; MUTED = INK


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'{name}.png'); fig.savefig(OUT / f'{name}.pdf'); plt.close(fig)
    print('wrote', OUT / f'{name}.png')

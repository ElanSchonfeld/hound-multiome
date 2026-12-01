"""Figures for the Step 3 prediction views (340 outputs; config: prediction_views). Read-only, nothing is refitted."""
from pathlib import Path
import json, textwrap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
from scipy.stats import chi2
from IPython.display import display, Markdown, Image

ROOT = Path(__file__).resolve().parents[1]
INK, INK2, GRID, BACK = '#0b0b0b', '#52514e', '#e6e5e1', '#dcdcdc'
STYLE = {'font.size': 10.5, 'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.labelsize': 10.5, 'xtick.labelsize': 10,
         'ytick.labelsize': 10, 'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK,
         'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 100, 'savefig.dpi': 200}
PALETTE = json.loads((ROOT / 'configs/subtype_palette.json').read_text())['colors']
ROLES = ['top pick 1', 'top pick 2', 'typical pick', 'miss']


def roles_of(sel):
    """Roles actually present, top picks in rank order first."""
    have = list(dict.fromkeys(sel.role))
    tops = sorted([r for r in have if r.startswith('top pick ')], key=lambda r: int(r.rsplit(' ', 1)[1]))
    return tops + [r for r in ROLES if r in have and not r.startswith('top pick ')]
SETS = [('fit + validation', 'smoothed_all'), ('validation', 'smoothed_validation')]


def load(view_dir):
    v = Path(view_dir)
    return (pd.read_csv(v / 'regions.csv'), pd.read_csv(v / 'nuclei.csv'), dict(np.load(v / 'values.npz')),
            pd.read_csv(v / 'pseudobulk.csv'), json.loads((v / 'run.json').read_text()))


def order_groups(sel):
    fams = sorted(sel.query("level == 'family'").group.unique())
    subs = [s for s in PALETTE if s in set(sel.query("level == 'subtype'").group)]
    return [('family', f) for f in fams] + [('subtype', s) for s in subs]


FOOTER_WIDTH = 116      # characters that fit across 10 inches at 9.5 pt


def _footer(fig, text, fontsize=9.5, color=INK2, va='top', y=-0.085, width=FOOTER_WIDTH, **_):
    """Draw a footer below the axes, wrapped to the figure's own width.
    An unwrapped footer line is wider than the figure, and a fully tight bbox then stretches the canvas
    out to that line: every panel shrinks and the rest of the width becomes whitespace. Wrapping here
    and clamping the width in _emit fixes both ends of that."""
    wrapped = '\n'.join(l for para in str(text).split('\n') for l in (textwrap.wrap(para, width) or ['']))
    fig.text(0.01, y, wrapped, fontsize=fontsize, color=color, va=va, linespacing=1.45)


def _vertical_bbox(fig):
    """Tight in the VERTICAL direction only, clamped to the figure's own width, so a footer can never
    widen the canvas. Returns inches, which is what savefig(bbox_inches=...) wants."""
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = fig.get_size_inches()
    return Bbox.from_extents(0.0, min(bb.y0, 0.0), w, max(bb.y1, h))


def _emit(fig, fig_dir, name):
    """Save a PNG export, and show the live figure inline as JPEG (quality 90): dense scatter maps are ~5x smaller than as
    PNG, which keeps the notebook under the 100 MB file limit with 49 gallery figures."""
    import io
    fig_dir = Path(fig_dir); fig_dir.mkdir(parents=True, exist_ok=True)
    box = _vertical_bbox(fig)
    fig.savefig(fig_dir / f'{name}.png', dpi=150, bbox_inches=box)
    buf = io.BytesIO(); fig.savefig(buf, format='jpeg', dpi=100, bbox_inches=box, pil_kwargs={'quality': 90})
    display(Image(data=buf.getvalue(), format='jpeg')); plt.close(fig)


def _map(ax, xy, v, limits, raw=False, size=4):
    """One map panel. Raw: grey = 0, fragments capped at 3. Otherwise its own p02 to p98 scale (capped at both ends)."""
    o = np.argsort(np.nan_to_num(v, nan=-1))
    if raw:
        z = v[o] == 0
        ax.scatter(*xy[o][z].T, s=size * .6, c=BACK, rasterized=True, linewidths=0)
        ax.scatter(*xy[o][~z].T, s=size * 1.8, c=np.minimum(v[o][~z], 3), cmap='magma_r', vmin=0, vmax=3.5, rasterized=True, linewidths=0)
    else:
        lo, hi = np.nanpercentile(v, [2, 98]); hi = hi if hi > lo else lo + 1e-9
        ax.scatter(*xy[o].T, s=size, c=np.clip(v[o], lo, hi), cmap='viridis', vmin=lo, vmax=hi, rasterized=True, linewidths=0)
    ax.set(xlim=limits[0], ylim=limits[1], xticks=[], yticks=[]); ax.set_aspect('equal')
    for sp in ax.spines.values():
        sp.set_visible(False)


def _region_row(fig, gs, i, j, val, xy, limits, is_val):
    """Raw, smoothed and model maps of one region (column j of val), fit + validation then validation only."""
    for k, (sname, skey) in enumerate(SETS):
        m = np.ones(len(xy), bool) if k == 0 else is_val
        for c, (v, raw) in enumerate([(val['observed'][m, j], True), (val[skey][m, j], False), (val['predicted'][m, j], False)]):
            ax = fig.add_subplot(gs[1 + i, 1 + 3 * k + c])
            _map(ax, xy[m], v, limits, raw=raw, size=4 if k == 0 else 10)
            if i == 0:
                ax.set_title(['raw', 'smoothed', 'model'][c], fontsize=10.5)


def _header(fig, gs, xy, limits, is_val, colour_fn, title_fn, name, kind):
    for k, (sname, _) in enumerate(SETS):
        ax = fig.add_subplot(gs[0, 1 + 3 * k]); m = np.ones(len(xy), bool) if k == 0 else is_val
        colour_fn(ax, m, 4 if k == 0 else 10)
        ax.set(xlim=limits[0], ylim=limits[1], xticks=[], yticks=[]); ax.set_aspect('equal'); ax.axis('off')
        ax.set_title(title_fn(m), fontsize=10, fontweight='normal')
        t = fig.add_subplot(gs[0, 2 + 3 * k:4 + 3 * k]); t.axis('off')
        t.text(0.03, 0.5, f'{sname} nuclei\n\nraw: fragments (grey = 0)\nsmoothed: 20 ATAC neighbours\nmodel: predicted', va='center',
               fontsize=10.5, linespacing=1.35)
    lab = fig.add_subplot(gs[0, 0]); lab.axis('off')
    lab.text(0, .5, f'{name}\n{kind}', va='center', fontsize=12, fontweight='bold')


def poisson_ci(k):
    """Exact 95% Poisson interval for a count, so a bar built on 0 or 1 fragments shows how little it says."""
    k = np.asarray(k, dtype=float)
    return np.where(k > 0, chi2.ppf(.025, 2 * k) / 2, 0.0), chi2.ppf(.975, 2 * k + 2) / 2


def _strip(ax, i, ob, pr, highlight, labels, title, counts=None, totals=None, label='', last=True):
    """One region's strip: observed bars and predicted dots (linear values), each as a fraction of its own maximum.
    With counts, each observed bar carries its 95% Poisson interval: the small subtypes rest on 0 to 1 fragments,
    so a flat bar there is not evidence the region is closed in that subtype."""
    scale = lambda v: v / max(np.nanmax(v), 1e-12)
    x = np.arange(len(labels))
    ax.bar(x, scale(ob), width=.72, color=['#eb6834' if h else '#b9b8b3' for h in highlight], edgecolor='none')
    if counts is not None:
        mx = max(np.nanmax(ob), 1e-12)
        lo, hi = poisson_ci(counts)
        lo, hi = lo / np.maximum(totals, 1) * 1e6 / mx, hi / np.maximum(totals, 1) * 1e6 / mx
        v = scale(ob)
        ax.errorbar(x, v, yerr=[np.clip(v - lo, 0, None), np.clip(hi - v, 0, None)], fmt='none', ecolor=INK2, lw=1, capsize=2, zorder=2)
    ax.scatter(x, scale(pr), s=22, color=INK, zorder=3, linewidths=0)
    ax.set_xlim(-.6, len(labels) - .4); ax.set_ylim(0, 1.12); ax.set_yticks([])
    ax.set_ylabel(label, rotation=0, ha='right', va='center', fontsize=10)
    for sp in ('left', 'top', 'right'):
        ax.spines[sp].set_visible(False)
    if i == 0:
        ax.set_title(title, fontsize=10.5, loc='left')
    if not last:
        ax.set_xticks([])
    else:
        ax.set_xticks(x, labels, rotation=55 if len(labels) > 10 else 0, ha='right' if len(labels) > 10 else 'center', fontsize=10)
        ax.tick_params(axis='x', length=0)

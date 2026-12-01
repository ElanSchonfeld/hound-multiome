"""Fig8 programs vs labels."""
from style import score, settings
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from style import ROOT, save, INK, MUTED

DATA = ROOT / 'reports/final_report/data'
UMAP = ROOT / settings()['label_embedding']
PALETTE = ROOT / 'configs/subtype_palette.json'
PROG_C = '#c0612b'
FINAL = None   # from 850's final-stage summaries: {'programs': pct, 'subtype': pct, 'delta': (d, lo, hi), 'seeds': n}


def load():
    ex = pd.read_csv(DATA / 'fig8_example.csv'); um = pd.read_csv(UMAP).set_index('nucleus')
    assert set(ex.nucleus) == set(um.index), 'UMAP and panel nuclei differ'
    assert (ex.subtype.to_numpy() == um.loc[ex.nucleus, 'subtype'].to_numpy()).all()
    ex = ex.join(um[['UMAP1', 'UMAP2', 'family']], on='nucleus')
    return ex, json.loads(PALETTE.read_text())


def umap(fig, rect, ex, values, order, title, cbar=None, **kw):
    ax = fig.add_axes(rect)
    sc = ax.scatter(ex.UMAP1.to_numpy()[order], ex.UMAP2.to_numpy()[order], c=np.asarray(values)[order], s=9, lw=0,
                    rasterized=True, **kw)
    ax.set_aspect('equal', adjustable='datalim')                                     # true UMAP proportions
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(title, loc='left', fontsize=14.5, color=INK, pad=4)
    if cbar:
        c = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.01); c.ax.tick_params(labelsize=13); c.set_label(cbar, fontsize=13)
    return ax


def header(fig, y, letter, title, sub=None):
    fig.text(0.03, y, letter, fontsize=18, fontweight='bold', color=INK, va='top')
    fig.text(0.07, y, title, fontsize=16, color=INK, va='top')
    if sub: fig.text(0.07, y - 0.030, sub, fontsize=13.5, color=MUTED, va='top', linespacing=1.3)


GAIN = [(name, 100 * (score(arm) - score('depth')), color) for name, arm, color in [
    ('family label', 'family', '#9dbfe3'), ('subtype label', 'subtype', '#1f5a96'),
    ('40 gene programs', 'k40', PROG_C)]]


def draw(final=FINAL):
    ex, pal = load()
    pal = pal['colors']
    order = np.random.default_rng(42).permutation(len(ex))                            # fixed-seed draw order
    fig = plt.figure(figsize=(10, 10))
    fig.text(0.03, 0.985, 'Figure 8', fontsize=18, fontweight='bold', color=INK, va='top')
    fig.text(0.172, 0.985, 'Gene programs and subtype labels', fontsize=18, color=INK, va='top')
    fig.text(0.03, 0.948, 'Frozen DNA features and a shared solver; readout size varies with the cell input',
             fontsize=13.5, color=MUTED, va='top')

    # ---- A: the two descriptions
    fig.text(0.03, 0.895, 'A', fontsize=18, fontweight='bold', color=INK, va='top')
    fig.text(0.07, 0.895, 'What the model is told about each nucleus', fontsize=16, color=INK, va='top')
    a1 = umap(fig, [0.02, 0.50, 0.45, 0.33], ex, [pal[s] for s in ex.subtype], order, 'Subtype label (18 categories)')
    for fam, g in ex.groupby('family'):
        a1.text(g.UMAP1.median(), g.UMAP2.median(), fam, fontsize=14, fontweight='bold', color=INK, ha='center',
                va='center', bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.85))
    plo, phi = np.percentile(ex.program_usage, [2, 98])
    umap(fig, [0.50, 0.50, 0.39, 0.33], ex, ex.program_usage, order, 'Gene program score (1 of 40)',
         cbar=None, cmap='viridis', vmin=plo, vmax=phi)

    # ---- B: what each description adds
    fig.text(0.03, 0.435, 'B', fontsize=18, fontweight='bold', color=INK, va='top')
    fig.text(0.07, 0.435, 'Gain in development score over sequencing depth alone', fontsize=16, color=INK, va='top')
    b = fig.add_axes([0.27, 0.10, 0.64, 0.27])
    for i, (name, v, col) in enumerate(GAIN):
        b.barh(i, v, color=col, height=0.6)
        b.text(v + 0.2, i, f'+{v:.1f}', va='center', fontsize=16, color=INK, fontweight='bold' if i == 2 else 'normal')
    b.set_yticks(range(len(GAIN))); b.set_yticklabels([g[0] for g in GAIN], fontsize=15)
    b.set_xlim(0, 15.5); b.set_xticks([0, 4, 8, 12]); b.set_ylim(-0.6, 2.6); b.grid(axis='y', visible=False)
    b.set_xlabel('percentage points (held-out nuclei, frozen Borzoi)')
    x = 13.6                                                                          # bracket: programs vs subtype
    b.plot([x - 0.25, x, x, x - 0.25], [1, 1, 2, 2], color=INK, lw=1.8, clip_on=False)
    b.text(x + 0.2, 1.5, f'{GAIN[2][1] / GAIN[1][1]:.1f}\u00d7', va='center', fontsize=18, fontweight='bold', color=PROG_C)
    if final:
        fig.text(0.03, 0.015, f'After HOUND training (mean of {final["seeds"]} seeds): programs {final["programs"]:.1f}%, '
                 f'labels {final["subtype"]:.1f}%', fontsize=13.5, color=INK, va='bottom')
    return fig


if __name__ == '__main__':
    save(draw(), 'Figure8_programs_vs_labels')

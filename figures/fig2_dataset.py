"""Fig2 dataset."""
import sys
import colorsys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Patch, Rectangle
from scipy import sparse

from style import ROOT, save, INK, MUTED  # noqa: F401  (MUTED is never used for text)

from style import DATA_ROOT, settings

RNA = DATA_ROOT / 'cross_species/rna_rebuild/v1'

FAM_COLOUR = {'Sox6': '#1f5a96', 'Calb1': '#c0612b', 'Gad2': '#1b7a6b'}
FAM_ORDER = ['Sox6', 'Calb1', 'Gad2']
LIB_COLOUR = {'da2': '#3f3f3f', 'da3': '#c3c3c3'}

# marker genes, in display order (top to bottom), with the block each belongs to
MARKERS = [('dopamine\nmachinery', ['Slc18a2', 'Ddc', 'Slc6a3', 'Th']),
           ('midbrain DA\nlineage', ['Nr4a2', 'En1', 'Lmx1b']),
           ('family\nmarkers', ['Sox6', 'Calb1', 'Gad2']),
           ('other\ncell types', ['Mog', 'Aqp4', 'Cx3cr1', 'Tph2'])]


def shades(base, n):
    """n colours of one hue, light to dark, so order is readable without telling hues apart."""
    h, l, s = colorsys.rgb_to_hls(*[int(base[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return [colorsys.hls_to_rgb(h, x, s) for x in np.linspace(0.74, 0.32, n)]


def main():
    # Assemble only the cell columns this plot uses. Avoid loading the complete ATAC matrix.
    with np.load(DATA_ROOT / 'cross_species/hound_local_program_diagnostic/v1/prepared.npz', allow_pickle=True) as prepared:
        ids = prepared['cell_ids'].astype(str)
        fit, held = prepared['fit'], prepared['val']
    assert np.array_equal(np.sort(np.r_[fit, held]), np.arange(len(ids)))
    base = DATA_ROOT / 'mouse/adult/mcgill_multiome/cleanstart/baseline_v2'
    pooled = pd.read_csv(base / 'borzoi_v1/rna_genomic_v1/pooled/cells.csv', index_col=0)
    cells = pooled.loc[ids, ['primary_subtype', 'primary_family', 'sample', 'rna_counts']].rename(
        columns={'primary_family': 'family', 'primary_subtype': 'subtype'})
    views = pd.read_csv(ROOT / settings()['gallery_cache'] / 'views/nuclei.csv', index_col='nucleus')
    assert cells.index.is_unique and views.index.is_unique
    assert np.array_equal(views.loc[ids, 'subtype'], cells.subtype)
    cells = cells.join(views.loc[ids, ['animal', 'UMAP1', 'UMAP2']])
    cells['role'] = 'fit'
    cells.loc[ids[held], 'role'] = 'held'

    # ---- counts, all recomputed here ------------------------------------------------------------
    n = len(cells)
    lib_n = cells['sample'].value_counts()
    fam_n = cells.family.value_counts()
    role_n = cells.role.value_counts()
    sub_n = cells.subtype.value_counts()
    n_animals = cells.animal.nunique()
    per_lib_animals = cells.groupby('sample').animal.nunique()
    assert set(per_lib_animals) == {8}, per_lib_animals.to_dict()
    assert sorted(fam_n.index) == sorted(FAM_ORDER)

    # subtype order: family, then size descending.  This fixes the numbers used in B and D.
    order = [s for f in FAM_ORDER for s in sub_n.index if s.split(':')[0] == f]
    number = {s: i + 1 for i, s in enumerate(order)}
    sub_colour = {}
    for f in FAM_ORDER:
        fs = [s for s in order if s.split(':')[0] == f]
        for s, c in zip(fs, shades(FAM_COLOUR[f], len(fs))):
            sub_colour[s] = c

    # ---- marker RNA ------------------------------------------------------------------------------
    genes = pd.read_csv(RNA / 'genes.csv.gz')
    X = sparse.load_npz(RNA / 'rna_counts.npz').tocsc()
    assert X.shape[0] == n, (X.shape, n)
    totals = np.asarray(X.sum(1)).ravel()
    assert np.abs(totals - cells.rna_counts.to_numpy()).max() == 0, 'RNA matrix is not in cells order'
    gi = {g: i for i, g in enumerate(genes.name)}
    flat = [g for _, gs in MARKERS for g in gs]
    det = pd.DataFrame(index=flat, columns=FAM_ORDER, dtype=float)
    for g in flat:
        v = np.asarray(X[:, gi[g]].todense()).ravel() > 0
        for f in FAM_ORDER:
            det.loc[g, f] = 100 * v[(cells.family == f).to_numpy()].mean()

    # ---- figure ----------------------------------------------------------------------------------
    fig = plt.figure(figsize=(10, 10))
    fig.text(0.055, 0.980, 'Figure 2', fontsize=19, fontweight='bold', color=INK, va='top')
    fig.text(0.200, 0.980, 'The dataset', fontsize=19, color=INK, va='top')
    fig.text(0.055, 0.944,
             f'{n:,} nuclei  ·  {sub_n.size} subtypes in {fam_n.size} families  ·  '
             f'{role_n["fit"]:,} fitting, {role_n["held"]} held out',
             fontsize=14.5, color=INK, va='top')

    def head(letter, lx, tx, y, title):
        fig.text(lx, y, letter, fontsize=19, fontweight='bold', color=INK, va='top')
        fig.text(tx, y, title, fontsize=14.5, color=INK, va='top')

    # A - families ---------------------------------------------------------------------------------
    fig.text(0.015, 0.908, 'A', fontsize=19, fontweight='bold', color=INK, va='top')
    for x, f in zip([0.040, 0.168, 0.296], FAM_ORDER):
        fig.text(x, 0.908, f'{f} {fam_n[f]:,}', fontsize=14.5, color=FAM_COLOUR[f], va='top')
    ax = fig.add_axes([0.040, 0.520, 0.330, 0.375])
    for f in FAM_ORDER:
        m = (cells.family == f).to_numpy()
        ax.scatter(cells.UMAP1[m], cells.UMAP2[m], s=6, c=FAM_COLOUR[f], linewidths=0, alpha=0.85)
    for f in FAM_ORDER:
        m = cells.family == f
        ax.text(cells.UMAP1[m].median(), cells.UMAP2[m].median(), f, fontsize=16, fontweight='bold',
                color=FAM_COLOUR[f], ha='center', va='center',
                path_effects=[pe.withStroke(linewidth=4.5, foreground='white')])
    umap_axes(ax)

    # B - subtypes ---------------------------------------------------------------------------------
    head('B', 0.422, 0.450, 0.908, 'Subtypes, named at right')
    ax = fig.add_axes([0.385, 0.520, 0.335, 0.375])
    for s in order:
        m = (cells.subtype == s).to_numpy()
        ax.scatter(cells.UMAP1[m], cells.UMAP2[m], s=6, c=[sub_colour[s]], linewidths=0, alpha=0.9)
    for s in order:
        m = cells.subtype == s
        ax.text(cells.UMAP1[m].median(), cells.UMAP2[m].median(), str(number[s]), fontsize=15,
                fontweight='bold', color=FAM_COLOUR[s.split(':')[0]], ha='center', va='center',
                path_effects=[pe.withStroke(linewidth=4.5, foreground='white')])
    umap_axes(ax)

    # B's key: one row per subtype, outside the points.  Swatch in the subtype's own shade, then the
    # number drawn on the cloud and the full name, both in the family colour (as in D).
    dy = 0.0214                                     # 15.4 pt rows, so 13 pt text cannot touch
    for i, s in enumerate(order):
        yr = 0.8885 - i * dy
        fig.add_artist(Rectangle((0.740, yr - 0.0073), 0.0146, 0.0146, transform=fig.transFigure,
                                 facecolor=sub_colour[s], edgecolor='none'))
        fig.text(0.784, yr, str(number[s]), fontsize=13, color=FAM_COLOUR[s.split(':')[0]],
                 ha='right', va='center')
        fig.text(0.791, yr, s, fontsize=13, color=FAM_COLOUR[s.split(':')[0]],
                 ha='left', va='center')

    # C - marker detection -------------------------------------------------------------------------
    head('C', 0.015, 0.060, 0.468, 'Nuclei detecting each gene (%)')
    ax = fig.add_axes([0.140, 0.075, 0.235, 0.335])
    M = det.to_numpy(float)
    ax.imshow(M, cmap='Blues', vmin=0, vmax=100, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f'{M[i, j]:.0f}', ha='center', va='center', fontsize=13,
                    color='white' if M[i, j] >= 55 else INK)
    ax.set_xticks(range(3), FAM_ORDER, fontsize=13.5)
    for t, f in zip(ax.get_xticklabels(), FAM_ORDER):
        t.set_color(FAM_COLOUR[f])
        t.set_fontweight('bold')
    ax.set_yticks(range(len(flat)), flat, fontsize=13)
    ax.tick_params(length=0)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    row = 0
    for label, gs in MARKERS:
        if row:
            ax.axhline(row - 0.5, color='white', lw=3)
        ax.text(2.75, row + (len(gs) - 1) / 2, label, fontsize=13, color=INK, va='center', ha='left')
        row += len(gs)
    ax.set_xlim(-0.5, 2.5)

    # D - subtype sizes ----------------------------------------------------------------------------
    head('D', 0.505, 0.550, 0.468,
         f'Subtype sizes, {per_lib_animals["da3"]} animals per library')
    ax = fig.add_axes([0.750, 0.075, 0.195, 0.335])
    y = np.arange(len(order))
    da2 = np.array([int(((cells.subtype == s) & (cells['sample'] == 'da2')).sum()) for s in order])
    da3 = np.array([int(((cells.subtype == s) & (cells['sample'] == 'da3')).sum()) for s in order])
    assert (da2 + da3).sum() == n
    ax.barh(y, da2, color=LIB_COLOUR['da2'], height=0.74, label=f'DA2  {lib_n["da2"]:,}')
    ax.barh(y, da3, left=da2, color=LIB_COLOUR['da3'], height=0.74, label=f'DA3  {lib_n["da3"]:,}')
    for yi, s in zip(y, order):
        ax.text(da2[yi] + da3[yi] + 8, yi, str(da2[yi] + da3[yi]), fontsize=13, color=INK,
                va='center', ha='left')
    ax.set_yticks(y, [f'{number[s]}  {s}' for s in order], fontsize=13)
    for t, s in zip(ax.get_yticklabels(), order):
        t.set_color(FAM_COLOUR[s.split(':')[0]])
    ax.invert_yaxis()
    ax.set_ylim(len(order) - 0.3, -0.7)
    ax.set_xlim(0, 430)
    ax.set_xticks([0, 200, 400])
    ax.tick_params(axis='x', labelsize=13)
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel('nuclei', fontsize=13.5, color=INK)
    ax.grid(axis='y', visible=False)
    ax.legend(loc='lower right', bbox_to_anchor=(1.0, 1.005), ncol=2, fontsize=13, frameon=False,
              handlelength=1.1, handleheight=1.1, borderpad=0.2, columnspacing=1.4,
              handletextpad=0.5)
    save(fig, 'Figure2_dataset')


def umap_axes(ax):
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel('RNA embedding (UMAP)', fontsize=13.5, color=INK, labelpad=6)


if __name__ == '__main__':
    main()

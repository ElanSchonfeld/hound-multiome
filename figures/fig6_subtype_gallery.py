"""Fig6 subtype gallery."""
from style import settings
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import ROOT, save, INK  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.image as mpimg  # noqa: E402

CACHE = ROOT / settings()['gallery_cache']
GALLERY = ROOT / 'runs/ALT_BENCHMARK/gallery/alt3_all_peaks'

# ---- EDITABLE: which peak is shown for each subtype, and the row order ----
# subtype -> (pick number within that subtype in candidates.csv, nearest gene)
PICKS = settings()['gallery_picks']
# --------------------------------------------------------------------------

# browser crop geometry inside each gallery PNG (see docstring)
BROWSER_TITLE_Y = [365, 666, 966, 1267, 1568, 1868]
BROWSER_X = (2115, 2531)
BROWSER_DY = (33, 178)
FLANK_BP = 10000          # each browser window is the peak plus this on each side
SCALE_BP = 10000          # length of the re-drawn scale bar

GREY = '#d9d9d9'          # all nuclei
PINK = '#d81b60'          # this subtype's nuclei / its territory
ORANGE = '#cc4400'        # nuclei carrying fragments
TRACK_T = '#c0392b'       # red coverage track, sampled from the gallery PNGs
TRACK_R = '#2d77a6'       # blue coverage track, sampled from the gallery PNGs


def load():
    cand = pd.read_csv(CACHE / 'candidates.csv')
    nuc = pd.read_csv(CACHE / 'views/nuclei.csv')
    vals = np.load(CACHE / 'views/values.npz', allow_pickle=True)
    return cand, nuc, vals, list(vals['regions'])


def choose(cand, target, want):
    """Resolve (pick number, gene) against candidates.csv; fail loudly on a mismatch."""
    pick, gene = want
    rows = cand[cand.target == target].reset_index(drop=True)
    assert len(rows) == 6, f'{target}: {len(rows)} picks, expected 6'
    hit = rows[rows.nearest_gene == gene]
    assert len(hit) == 1, f'{target}: {gene} matched {len(hit)} picks'
    row = rows.iloc[pick - 1]
    assert row.nearest_gene == gene, \
        f'{target}: pick {pick} is {row.nearest_gene}, not {gene}'
    return row, pick


def browser_crop(target, pick):
    """Crop this pick's coverage tracks out of the subtype gallery PNG.

    The crop must hold no inherited text: it is checked for near-black pixels,
    which in these renders are only ever text, an axis line or a peak box, and
    the check fails loudly if the geometry ever moves.
    """
    path = GALLERY / f"{target.replace(':', '_')}.png"
    assert path.exists(), path
    img = mpimg.imread(path)
    t = BROWSER_TITLE_Y[pick - 1]
    out = img[t + BROWSER_DY[0]:t + BROWSER_DY[1], BROWSER_X[0]:BROWSER_X[1], :3]
    assert out.shape[0] == BROWSER_DY[1] - BROWSER_DY[0], out.shape
    assert out.shape[1] == BROWSER_X[1] - BROWSER_X[0], out.shape
    dark = int((out.max(axis=2) < 0.35).sum())
    assert dark == 0, f'{target} pick {pick}: {dark} dark pixels in the crop'
    return out


def put(fig, x, y, txt, **kw):
    """Text placed in inches: x from the left edge, y down from the top edge."""
    return fig.text(x / FIG_W, 1.0 - y / FIG_H, txt, va='center', **kw)


def rect(x, y, w, h):
    """Axes rectangle in inches, y measured down from the top edge."""
    return [x / FIG_W, 1.0 - (y + h) / FIG_H, w / FIG_W, h / FIG_H]


def segments(fig, x, y, parts, fontsize):
    """Draw differently coloured text segments on one line, packed by measured width."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    for txt, colour in parts:
        t = put(fig, x, y, txt, fontsize=fontsize, color=colour, ha='left')
        x += t.get_window_extent(renderer=rend).width / fig.dpi
    return x


def territory(x, y, xlim, ylim, frac=0.85):
    """Grid and level enclosing ~`frac` of the target nuclei (gaussian-smoothed 2D histogram)."""
    nb = 48
    xe = np.linspace(*xlim, nb + 1)
    ye = np.linspace(*ylim, nb + 1)
    h, _, _ = np.histogram2d(x, y, bins=[xe, ye])
    g = np.exp(-0.5 * (np.arange(-6, 7) / 2.0) ** 2)
    g /= g.sum()
    for axis in (0, 1):
        h = np.apply_along_axis(lambda m: np.convolve(m, g, mode='same'), axis, h)
    xc = 0.5 * (xe[:-1] + xe[1:])
    yc = 0.5 * (ye[:-1] + ye[1:])
    dens = h[np.clip(np.searchsorted(xc, x) - 1, 0, nb - 1),
             np.clip(np.searchsorted(yc, y) - 1, 0, nb - 1)]
    return xc, yc, h.T, float(np.quantile(dens, 1.0 - frac))


def mark(ax, terr):
    xc, yc, hh, level = terr
    ax.contourf(xc, yc, hh, levels=[level, hh.max() + 1], colors=[PINK],
                alpha=0.16, zorder=0)
    ax.contour(xc, yc, hh, levels=[level], colors=[PINK], linewidths=2.2, zorder=6)


def bare(ax, xlim, ylim):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color('#bdbdbd')
        s.set_linewidth(1.0)
    ax.set_aspect('equal')


# ---- layout: nine subtypes in two column groups, all sizes in inches ----
# Five subtypes read down the left group, four down the right; the tenth cell is
# left empty. Panel sizes and font sizes are both in inches/points on this one
# version, which is what the row height allows once four panels sit in a cell.
FIG_W, FIG_H = 20.0, 14.9
GROUP_X = [0.0, 10.0]                  # left edge of each column group
ROWS_PER_COL = 5
CELL_TOP, CELL_H = 3.15, 2.30          # first cell top, and one subtype's height
LBL_X = 0.25                           # the row label block
UMAP_W = 1.25                          # square UMAP panels
UMAP_X = [2.60, 4.10, 5.60]
BROW_XI, BROW_WI = 7.00, 2.80          # browser image, aspect-matched height
PEAK_BP = 501                          # every peak shown here is this wide
F_BODY, F_NAME, F_COL = 22, 25, 19
F_COORD, F_TITLE, F_SUB = 23, 30, 27


def main():
    cand, nuc, vals, regions = load()
    x = nuc.UMAP1.to_numpy()
    y = nuc.UMAP2.to_numpy()
    pad = 0.04 * (x.max() - x.min())
    xlim = (x.min() - pad, x.max() + pad)
    ylim = (y.min() - pad, y.max() + pad)
    held = (nuc.split == 'validation').to_numpy()
    assert held.sum() == 554, held.sum()
    n_all = len(nuc)

    picks = []
    for target, want in PICKS.items():
        r, pick = choose(cand, target, want)
        j = regions.index(int(r.region))
        obs = vals['observed'][:, j]
        is_t = (nuc.subtype == target).to_numpy()
        n_t = int((is_t & held).sum())
        k_t = int((obs[is_t & held] > 0).sum())
        n_r = int(((~is_t) & held).sum())
        k_r = int((obs[(~is_t) & held] > 0).sum())
        pt = k_t / n_t
        pr = k_r / n_r
        assert abs(pt - r.penetrance_target) < 1e-6, (target, pt, r.penetrance_target)
        assert abs(pr - r.penetrance_rest) < 1e-6, (target, pr, r.penetrance_rest)
        picks.append((target, pick, r, j, is_t))
        print(f'{target:14s} pick {pick}  {r.nearest_gene:9s} region {int(r.region):7d}  '
              f'{r.chrom}:{int(r.start)}-{int(r.end)}  good={bool(r.good)}  '
              f'held-out log2={r.obs_log2_B:+.2f}  '
              f'target {k_t}/{n_t} = {100 * pt:.1f}%  others {k_r}/{n_r} = {100 * pr:.2f}%  '
              f'(subtype {int(is_t.sum())} of {n_all} nuclei)')

    fig = plt.figure(figsize=(FIG_W, FIG_H))

    put(fig, 0.25, 0.50, 'Figure 6', fontsize=F_TITLE, fontweight='bold', color=INK,
        ha='left')
    put(fig, 2.70, 0.50, 'Candidate enhancers for nine dopamine subtypes',
        fontsize=F_SUB, color=INK, ha='left')
    put(fig, 0.25, 1.08, 'pink: this subtype and its territory.   '
                         'orange: nuclei with fragments.   model: HOUND.',
        fontsize=F_BODY, color=INK, ha='left')
    segments(fig, 0.25, 1.48, [
        ('browser, mm10:  ', INK),
        ('upper track this subtype', TRACK_T),
        (',  ', INK),
        ('lower track all other nuclei', TRACK_R),
        (',  yellow marks the peak.', INK)], F_BODY)
    put(fig, 0.25, 1.88, 'each browser label is the peak start, and every peak is '
                         '501 bp.   percentages and log2 enrichment are on held-out '
                         'nuclei.', fontsize=F_BODY, color=INK, ha='left')
    put(fig, 0.25, 2.28, 'each browser row has its own vertical scale, shared by its '
                         'two tracks.', fontsize=F_BODY, color=INK, ha='left')

    for gx in GROUP_X:
        for cx, name in zip(UMAP_X, ['location', 'measured', 'model']):
            put(fig, gx + cx + UMAP_W / 2, 2.70, name, fontsize=F_COL, color=INK,
                ha='center')
        put(fig, gx + BROW_XI + BROW_WI / 2, 2.70, 'genome browser', fontsize=F_COL,
            color=INK, ha='center')
        # colour key for the model column
        bar = fig.add_axes(rect(gx + UMAP_X[2], 2.90, UMAP_W, 0.07))
        bar.imshow(np.linspace(0, 1, 256)[None, :], aspect='auto', cmap='viridis')
        bar.set_xticks([])
        bar.set_yticks([])
        bar.grid(False)
        put(fig, gx + UMAP_X[2] - 0.10, 2.935, 'low', fontsize=F_BODY, color=INK,
            ha='right')
        put(fig, gx + UMAP_X[2] + UMAP_W + 0.10, 2.935, 'high', fontsize=F_BODY,
            color=INK, ha='left')

    for i, (target, pick, r, j, is_t) in enumerate(picks):
        gx = GROUP_X[i // ROWS_PER_COL]
        yt = CELL_TOP + (i % ROWS_PER_COL) * CELL_H      # top of this cell
        obs = vals['observed'][:, j]
        axes = [fig.add_axes(rect(gx + cx, yt + 0.52, UMAP_W, UMAP_W))
                for cx in UMAP_X]
        terr = territory(x[is_t], y[is_t], xlim, ylim)

        # ---- 1. where this subtype is ----
        ax = axes[0]
        ax.scatter(x, y, s=2.6, c=GREY, linewidths=0, zorder=1)
        ax.scatter(x[is_t], y[is_t], s=8, c=PINK, linewidths=0, zorder=3)
        bare(ax, xlim, ylim)

        # ---- 2. measured fragments ----
        ax = axes[1]
        ax.scatter(x, y, s=2.6, c=GREY, linewidths=0, zorder=1)
        pos = obs > 0
        ax.scatter(x[pos], y[pos], s=15 + 13 * (obs[pos] - 1), c=ORANGE,
                   linewidths=0, zorder=4)
        mark(ax, terr)
        bare(ax, xlim, ylim)

        # ---- 3. model, on its own scale ----
        ax = axes[2]
        v = vals['predicted'][:, j]
        hi = np.quantile(v, 0.995)
        order = np.argsort(v)
        ax.scatter(x[order], y[order], s=3.5, c=v[order], cmap='viridis',
                   vmin=0.0, vmax=hi if hi > 0 else v.max(), linewidths=0, zorder=1)
        mark(ax, terr)
        bare(ax, xlim, ylim)

        # ---- 4. genome browser: coverage tracks cropped out of the gallery
        #         render, every label re-drawn here at 13 pt or more ----
        crop = browser_crop(target, pick)
        bh = BROW_WI * crop.shape[0] / crop.shape[1]          # inches
        axb = fig.add_axes(rect(gx + BROW_XI, yt + 0.44, BROW_WI, bh))
        axb.imshow(crop, interpolation='lanczos')
        axb.set_xticks([])
        axb.set_yticks([])
        axb.grid(False)
        for s in axb.spines.values():
            s.set_visible(False)

        # which track is which, as a colour bar beside each track (no text to shrink)
        for colour, (ya, yb) in ((TRACK_T, (1.00, 0.54)), (TRACK_R, (0.48, 0.02))):
            axb.plot([-0.012, -0.012], [ya, yb], transform=axb.transAxes,
                     color=colour, lw=5.0, clip_on=False, solid_capstyle='butt')

        # window coordinates, re-drawn above the tracks. Every peak here is 501 bp
        # (asserted), so the label is the start and the header states the width.
        assert int(r.end) - int(r.start) == PEAK_BP, (target, int(r.end) - int(r.start))
        put(fig, gx + BROW_XI, yt + 0.28, f'{r.chrom}:{int(r.start):,}',
            fontsize=F_COORD, color=INK, ha='left')

        # 10 kb scale bar, re-drawn from the window width
        win = PEAK_BP + 2 * FLANK_BP
        f = SCALE_BP / win
        x0 = 0.5 - f / 2.0
        yb = -0.14 / bh                                       # 0.14 in below the image
        for xa, xz, ya, yz in ((x0, x0 + f, yb, yb),
                               (x0, x0, yb - 0.05 / bh, yb + 0.05 / bh),
                               (x0 + f, x0 + f, yb - 0.05 / bh, yb + 0.05 / bh)):
            axb.plot([xa, xz], [ya, yz], transform=axb.transAxes, color=INK,
                     lw=2.2, clip_on=False, solid_capstyle='butt')
        put(fig, gx + BROW_XI + BROW_WI / 2, yt + 0.44 + bh + 0.40, '10 kb',
            fontsize=F_BODY, color=INK, ha='center')

        # ---- row label ----
        put(fig, gx + LBL_X, yt + 0.34, target, fontsize=F_NAME, fontweight='bold',
            color=PINK, ha='left')
        for k, txt in enumerate([
                f'near {r.nearest_gene}',
                f'{100 * r.penetrance_target:.0f}% of target',
                f'{100 * r.penetrance_rest:.1f}% of others',
                f'{r.obs_log2_B:+.2f} log2']):
            put(fig, gx + LBL_X, yt + 0.84 + k * 0.38, txt, fontsize=F_BODY,
                color=INK, ha='left')

    save(fig, 'Figure6_subtype_gallery')


if __name__ == '__main__':
    main()

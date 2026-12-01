"""Fig7 within subtype."""
from style import settings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.colors import ListedColormap
from sklearn.neighbors import NearestNeighbors

from style import ROOT, save, INK

CACHE = ROOT / settings()['gallery_cache']
GALLERY = ROOT / 'runs/ALT_BENCHMARK/gallery/alt3_all_peaks'
SHOW, BROWSER_PICK, BROWSER_GENE = settings()['within_example']
SEED, NN_UMAP, MIN_DIST, K_SMOOTH, N_FOIL, MIN_NUCLEI = 42, 15, 0.3, 20, 20, 100

BROWSER_TITLE_Y = [365, 666, 966, 1267, 1568, 1868]
BROWSER_X = (2115, 2531)
BROWSER_DY = (33, 178)
FLANK_BP, SCALE_BP, PEAK_BP = 10000, 10000, 501

GREY = '#d9d9d9'          # zero counts (a point colour, never text)
PINK = '#d81b60'          # this subtype and its territory
ORANGE = '#cc4400'        # a nucleus carrying a fragment
TRACK_T, TRACK_R = '#c0392b', '#2d77a6'
DIV = 'RdBu_r'


# ================================================================ values

def _resid_on_depth(v, logdepth):
    X = np.c_[np.ones_like(logdepth), logdepth]
    return v - X @ np.linalg.lstsq(X, v, rcond=None)[0]


def animal_colours(animals):
    """Pool-1 animals warm, pool-2 animals cool, no animal call light grey."""
    p1 = sorted(a for a in animals if isinstance(a, str) and a.startswith('da2'))
    p2 = sorted(a for a in animals if isinstance(a, str) and not a.startswith('da2'))
    warm = plt.get_cmap('YlOrRd')(np.linspace(.35, .95, max(len(p1), 1)))
    cool = plt.get_cmap('GnBu')(np.linspace(.40, .95, max(len(p2), 1)))
    return {**dict(zip(p1, warm)), **dict(zip(p2, cool))}


def territory(x, y, xlim, ylim, frac=0.85):
    """Grid and level enclosing ~frac of the target nuclei (gaussian-smoothed 2D histogram)."""
    nb = 48
    xe, ye = np.linspace(*xlim, nb + 1), np.linspace(*ylim, nb + 1)
    h, _, _ = np.histogram2d(x, y, bins=[xe, ye])
    g = np.exp(-0.5 * (np.arange(-6, 7) / 2.0) ** 2); g /= g.sum()
    for axis in (0, 1):
        h = np.apply_along_axis(lambda m: np.convolve(m, g, mode='same'), axis, h)
    xc, yc = 0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:])
    dens = h[np.clip(np.searchsorted(xc, x) - 1, 0, nb - 1),
             np.clip(np.searchsorted(yc, y) - 1, 0, nb - 1)]
    return xc, yc, h.T, float(np.quantile(dens, 1.0 - frac))


def browser_crop(target, pick):
    """Crop this pick's coverage tracks out of the subtype gallery PNG (no inherited text)."""
    path = GALLERY / f"{target.replace(':', '_')}.png"
    assert path.exists(), path
    img = mpimg.imread(path)
    t = BROWSER_TITLE_Y[pick - 1]
    out = img[t + BROWSER_DY[0]:t + BROWSER_DY[1], BROWSER_X[0]:BROWSER_X[1], :3]
    assert out.shape[:2] == (BROWSER_DY[1] - BROWSER_DY[0],
                             BROWSER_X[1] - BROWSER_X[0]), out.shape
    dark = int((out.max(axis=2) < 0.35).sum())
    assert dark == 0, f'{target} pick {pick}: {dark} dark pixels in the crop'
    return out


def values():
    import umap as umap_lib
    z = np.load(CACHE / 'views/values.npz', allow_pickle=True)
    reg = list(np.asarray(z['regions']).astype(int))
    obs, sm_all, pred = z['observed'], z['smoothed_all'], z['predicted']
    hdr, hb, h, beta = z['hound_depth_removed'], z['half_B'], z['h'], z['beta']
    nuc = pd.read_csv(CACHE / 'views/nuclei.csv')
    cand = pd.read_csv(CACHE / 'candidates.csv')
    fit = nuc.split.eq('fit').to_numpy()
    held = nuc.split.eq('validation').to_numpy()
    assert len(nuc) == 3114 and held.sum() == 554, (len(nuc), held.sum())

    # ---- the aggregate over every (subtype, region) pair, and its mismatched-region foil
    rng = np.random.default_rng(SEED)
    real, foil = [], []
    for _, r in cand.iterrows():
        c = reg.index(int(r.region))
        w = np.where(fit & nuc.subtype.eq(r.target).to_numpy())[0]
        if len(w) < MIN_NUCLEI:
            continue
        frag = obs[w, c] > 0

        def delta(order_col):
            o = np.argsort(hdr[w, order_col], kind='stable')
            t = np.array_split(np.arange(len(o)), 3)
            return frag[o][t[2]].mean() - frag[o][t[0]].mean()

        other = [reg.index(int(x)) for x in cand.loc[~cand.target.eq(r.target), 'region'].unique()]
        other = [c2 for c2 in other if c2 != c]
        real.append(delta(c))
        foil.append(np.mean([delta(c2) for c2 in rng.choice(other, N_FOIL, replace=False)]))
    real, foil = np.asarray(real), np.asarray(foil)

    # ---- the subtype shown and its 6 candidate regions
    rows = cand[cand.target.eq(SHOW)].reset_index(drop=True)
    assert len(rows) == 6, len(rows)
    own = [reg.index(int(x)) for x in rows.region]
    br = rows.iloc[BROWSER_PICK - 1]
    assert br.nearest_gene == BROWSER_GENE, (br.nearest_gene, BROWSER_GENE)
    assert int(br.end) - int(br.start) == PEAK_BP, (br.start, br.end)
    cb = reg.index(int(br.region))
    kt = int((obs[(nuc.subtype.eq(SHOW).to_numpy()) & held, cb] > 0).sum())
    nt = int((nuc.subtype.eq(SHOW).to_numpy() & held).sum())
    assert abs(kt / nt - br.penetrance_target) < 1e-6, (kt / nt, br.penetrance_target)

    # ---- all-nuclei views, the 6 regions pooled
    xy = nuc[['UMAP1', 'UMAP2']].to_numpy()
    is_t = nuc.subtype.eq(SHOW).to_numpy()
    allv = dict(xy=xy, is_t=is_t,
                measured=obs[:, own].sum(1),
                smoothed=sm_all[:, own].sum(1),
                model=pred[:, own].sum(1))

    # ---- subtype-only embedding and the ordered line
    m = np.where(fit & is_t)[0]
    zz = (h[m, :27] - h[m, :27].mean(0)) / np.maximum(h[m, :27].std(0), 1e-9)
    knn = NearestNeighbors(n_neighbors=K_SMOOTH, metric='euclidean').fit(zz).kneighbors(
        zz, return_distance=False)
    logdepth = np.log(nuc.lib.to_numpy()[m])
    pr = hdr[np.ix_(m, own)].mean(1)
    frag = (obs[np.ix_(m, own)] > 0).any(1)
    heldb = (hb[np.ix_(m, own)] > 0).any(1)
    meas = _resid_on_depth(obs[np.ix_(m, own)].sum(1).astype(float), logdepth)
    # The last design column is RNA depth. Only biological program columns can label this panel.
    n_programs = h.shape[1] - 1
    assert beta.shape[0] == h.shape[1] + 1
    contrib = h[m, :n_programs].std(0) * np.abs(beta[1:1 + n_programs][:, own].sum(1))
    k = int(np.argmax(contrib)); sgn = float(np.sign(beta[1 + k, own].sum()))
    u = umap_lib.UMAP(n_neighbors=NN_UMAP, min_dist=MIN_DIST,
                      random_state=SEED).fit_transform(zz)
    sm = lambda v: v[knn].mean(1)
    maps = [('measured', sm(meas)), ('HOUND', sm(pr)), (f'RNA program {k}', sm(h[m, k] * sgn))]
    maps = [(t, (v - v.mean()) / max(v.std(), 1e-12)) for t, v in maps]

    o = np.argsort(pr, kind='stable')
    thirds = np.array_split(np.arange(len(o)), 3)
    edges = np.quantile(pr, np.linspace(0, 1, 6))
    b = np.clip(np.searchsorted(edges, pr, side='right') - 1, 0, 4)
    det = np.array([heldb[b == q].mean() for q in range(5)])
    nn = np.array([(b == q).sum() for q in range(5)])
    se = np.sqrt(det * (1 - det) / np.maximum(nn, 1))

    animals = nuc.animal.to_numpy()[m]
    acol = animal_colours(set(animals))
    arr = np.array([acol.get(a, (.86, .86, .86, 1)) if isinstance(a, str) else (.86, .86, .86, 1)
                    for a in animals])

    print(f'{SHOW}: {int(is_t.sum())} of {len(nuc)} nuclei, {len(m)} fit; '
          f'{int(frag.sum())} with a fragment in one of 6 regions '
          f'({", ".join(rows.nearest_gene)}); thirds '
          f'{[round(float(frag[o][t].mean()), 3) for t in thirds]}; '
          f'held-out fifths {np.round(det, 3)} on n {nn}')
    print(f'browser region: {br.chrom}:{int(br.start)}-{int(br.end)} ({br.nearest_gene}), '
          f'held-out target penetrance {kt}/{nt}')
    print(f'aggregate over {len(real)} pairs: real {real.mean():+.4f} '
          f'({(real > 0).mean():.3f} positive), mismatched regions {foil.mean():+.4f}')
    return dict(all=allv, u=u, maps=maps, pr=pr, order=o, frag=frag, thirds=thirds,
                det=det, se=se, arr=arr, n=len(m), n_sub=int(is_t.sum()), n_all=len(nuc),
                real=real, foil=foil, br=br, crop=browser_crop(SHOW, BROWSER_PICK))


# ================================================================ drawing

def bare(ax, xlim, ylim):
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True); s.set_color('#bdbdbd'); s.set_linewidth(1.0)
    ax.set_aspect('equal')


def strip(fig, rect, label):
    ax = fig.add_axes(rect)
    ax.set_yticks([0]); ax.set_yticklabels([label], size=13.5, color=INK)
    ax.set_xticks([]); ax.grid(False); ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return ax


def main():
    A = values()
    allv, xy = A['all'], A['all']['xy']
    pad = .04 * (xy[:, 0].max() - xy[:, 0].min())
    xlim = (xy[:, 0].min() - pad, xy[:, 0].max() + pad)
    ylim = (xy[:, 1].min() - pad, xy[:, 1].max() + pad)

    fig = plt.figure(figsize=(10, 10))

    fig.text(.012, .990, 'Figure 7', weight='bold', size=19, color=INK, va='top')
    fig.text(.012, .957, 'HOUND predicts which nuclei inside one subtype are open',
             size=17, color=INK, va='top')

    # ============================================================= A, all nuclei
    fig.text(.012, .920, 'A', weight='bold', size=18, color=INK, va='top')
    fig.text(.058, .922, f'All {A["n_all"]:,} nuclei, six candidate regions pooled',
             size=15, color=INK, va='top')

    row_y, row_h, xs = .700, .165, [.075, .293, .511, .729]
    ax = fig.add_axes([xs[0], row_y, row_h, row_h])
    ax.scatter(*xy[~allv['is_t']].T, s=2.4, c=GREY, linewidths=0, rasterized=True)
    ax.scatter(*xy[allv['is_t']].T, s=4.5, c=PINK, linewidths=0, rasterized=True)
    xc, yc, hh, lev = territory(*xy[allv['is_t']].T, xlim, ylim)
    ax.contour(xc, yc, hh, levels=[lev], colors=[PINK], linewidths=2.0, zorder=6)
    bare(ax, xlim, ylim)
    ax.set_title(SHOW, size=14, color=INK, pad=6)

    meas = allv['measured']
    ax = fig.add_axes([xs[1], row_y, row_h, row_h])
    ax.scatter(*xy[meas == 0].T, s=2.4, c=GREY, linewidths=0, rasterized=True)
    ax.scatter(*xy[meas > 0].T, s=6.0, c=ORANGE, linewidths=0, rasterized=True)
    bare(ax, xlim, ylim); ax.set_title('measured: ATAC fragments', size=14, color=INK, pad=6)

    for j, key in enumerate(['smoothed', 'model']):
        v = allv[key]
        lo, hi = np.quantile(v, [.02, .98])
        ax = fig.add_axes([xs[2 + j], row_y, row_h, row_h])
        order = np.argsort(v)
        ax.scatter(*xy[order].T, c=v[order], cmap='viridis', vmin=lo, vmax=hi, s=3.2,
                   linewidths=0, rasterized=True)
        bare(ax, xlim, ylim); ax.set_title(key, size=14, color=INK, pad=6)

    fig.text(.075, .682, 'orange: has a fragment',
             size=13, color=INK, va='top')
    bar = fig.add_axes([.530, .664, .140, .013])
    bar.imshow(np.linspace(0, 1, 256)[None, :], aspect='auto', cmap='viridis')
    bar.set_xticks([]); bar.set_yticks([]); bar.grid(False)
    fig.text(.520, .6705, 'low', size=13, color=INK, va='center', ha='right')
    fig.text(.680, .6705, 'high', size=13, color=INK, va='center', ha='left')
    fig.text(.745, .682, 'smoothed and model,\neach on its own scale', size=13,
             color=INK, va='top', linespacing=1.5)

    # ============================================================= B, the subtype alone
    fig.text(.012, .638, 'B', weight='bold', size=18, color=INK, va='top')
    fig.text(.058, .640, f'{SHOW} alone, {A["n"]} nuclei', size=15, color=INK, va='top')

    vlim = 2.2
    for j, (title, v) in enumerate(A['maps']):
        ax = fig.add_axes([.075 + j * .185, .435, .148, .148])
        sc = ax.scatter(A['u'][:, 0], A['u'][:, 1], c=v, cmap=DIV, vmin=-vlim, vmax=vlim,
                        s=22, linewidths=0, rasterized=True)
        ax.set_title(title, size=14, color=INK, pad=6)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color('#cccccc')
        ax.set_aspect('equal', adjustable='datalim')
    cax = fig.add_axes([.645, .455, .015, .104])
    cb = fig.colorbar(sc, cax=cax, ticks=[-2, 0, 2])
    cb.ax.tick_params(labelsize=13)
    fig.text(.700, .507, 'deviation from\nthe subtype\nmean (sd)', size=13, color=INK,
             va='center', ha='left', linespacing=1.55)

    # the nuclei in a line
    pr, o, frag, thirds = A['pr'], A['order'], A['frag'], A['thirds']
    pct = ' | '.join(f'{frag[o][t].mean():.0%}' for t in thirds)
    fig.text(.075, .408, 'the same nuclei in a line, ordered by the model',
             size=14, color=INK, va='top')
    fig.text(.075, .381, f'share carrying a fragment, by third:  {pct}',
             size=14, color=INK, va='top', weight='bold')

    for (lab, y0, hgt, kind) in [('model', .312, .026, 'pred'),
                                 ('fragment', .283, .026, 'frag'),
                                 ('animal', .261, .018, 'animal')]:
        ax = strip(fig, [.150, y0, .430, hgt], lab)
        if kind == 'pred':
            ax.imshow(pr[o][None, :], aspect='auto', cmap='viridis', interpolation='nearest')
        elif kind == 'frag':
            ax.imshow(frag[o][None, :].astype(float), aspect='auto', vmin=0, vmax=1,
                      cmap=ListedColormap(['white', INK]), interpolation='nearest')
        else:
            ax.imshow(A['arr'][o][None, :, :3], aspect='auto', interpolation='nearest')
        for t in thirds[1:]:
            ax.axvline(t[0] - .5, color=INK if kind == 'frag' else 'white', lw=1.4)
    fig.text(.150, .251, 'low', size=13, color=INK, va='top', ha='left')
    fig.text(.580, .251, 'high', size=13, color=INK, va='top', ha='right')

    # held-out detection in fifths
    axd = fig.add_axes([.160, .100, .215, .098])
    axd.errorbar(np.arange(5), A['det'] * 100, yerr=1.96 * A['se'] * 100, fmt='o',
                 color=INK, ms=8, capsize=3, lw=1.8, zorder=3)
    axd.plot(np.arange(5), A['det'] * 100, '-', color=INK, lw=1.4, zorder=2)
    axd.set_xticks(range(5), ['low', '', '', '', 'high'], size=13.5)
    axd.set_xlim(-.5, 4.5); axd.set_ylim(bottom=0)
    axd.set_xlabel('the model, fifths', size=14, color=INK, labelpad=4)
    axd.set_ylabel('with a\nfragment (%)', size=14, color=INK, labelpad=6)
    axd.tick_params(labelsize=13.5)
    axd.set_title('held-out half, 95% intervals', size=14, color=INK, pad=7, loc='left')

    # genome browser for one region
    br = A['br']
    fig.text(.680, .400, f'one of the six regions\n{br.chrom}:{int(br.start):,}  (mm10)',
             size=13.5, color=INK, va='top', linespacing=1.5)
    bx, bw = .680, .290
    bh = bw * A['crop'].shape[0] / A['crop'].shape[1]
    axb = fig.add_axes([bx, .250, bw, bh])
    axb.imshow(A['crop'], aspect='auto', interpolation='nearest')
    axb.set_xticks([]); axb.set_yticks([]); axb.grid(False)
    for sp in axb.spines.values():
        sp.set_visible(False)
    frac = SCALE_BP / (PEAK_BP + 2 * FLANK_BP)
    sb = fig.add_axes([bx, .236, bw, .004]); sb.axis('off')
    sb.set_xlim(0, 1); sb.set_ylim(0, 1)
    sb.plot([0, frac], [.5, .5], color=INK, lw=2.0, solid_capstyle='butt')
    fig.text(bx + frac * bw + .012, .238, '10 kb', size=13, color=INK, va='center')
    fig.text(bx, .216, 'upper track: this subtype', size=13, color=TRACK_T, va='top')
    fig.text(bx, .190, 'lower track: all other nuclei', size=13, color=TRACK_R, va='top')
    fig.text(bx, .164, 'yellow marks the peak', size=13, color=INK, va='top')
    fig.text(bx, .128, 'one colour per animal: the\nordering is not one animal\nor one pool',
             size=13, color=INK, va='top', linespacing=1.6)

    fig.text(.030, .035,
             f'over {len(A["real"])} subtype and region pairs, top third minus bottom: '
             f'{A["real"].mean() * 100:+.1f} points, and '
             f'{A["foil"].mean() * 100:+.1f} for mismatched regions',
             size=13, color=INK, va='top')

    save(fig, 'Figure7_within_subtype')


if __name__ == '__main__':
    main()

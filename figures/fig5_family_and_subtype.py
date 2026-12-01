"""Fig5 family and subtype."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from style import ROOT, save, INK

BENCH = ROOT / 'runs/ALT_BENCHMARK'

ARMS = ['alt5_jeffreys', 'wilcoxon', 'logfc']
# the figure names one model, "HOUND", and never an internal arm name; which arm it is and
# why is in this script's docstring, for Methods
HOUND_C = '#c0612b'
COMPARATORS = [('wilcoxon', 'compared with the Wilcoxon test', '#2b6ca3', 's', 11),
               ('logfc', 'compared with log fold change', '#6a4ea0', 'D', 9.5)]

# (plain-word row label, column in the summary file)
ROWS_SUB = [
            ('top-of-list precision', 'p_at_6'),
            ('purity of the picks', 'precision'),
            ('reach', 'recall'),
            ('purity and reach combined', 'f1'),
            ('penetrance in target nuclei', 'penetrance'),
            ('coherence (0 = none)', 'moran_z_B'),
            ('fewer scattered picks', 'frac_incoherent'),
            ('positive within individual animals', 'animals')]
ROWS_FAM = [
            ('top-of-list precision', 'p_at_6'),
            ('purity of the picks', 'precision'),
            ('reach', 'recall'),
            ('purity and reach combined', 'f1'),
            ('coherence (0 = none)', 'moran_z_B'),
            ('positive within individual animals', 'animals')]

LOWER_IS_BETTER = {'frac_incoherent'}

XLIM = (0.52, 9.6)
XTICKS = [0.5, 1, 2, 4, 8]
XLABELS = ['0.5x', '1x', '2x', '4x', '8x']
OFF = 0.26                      # vertical offset of the two marks inside a readout row


def read_values():
    """Summary rows for the three arms, and the no-information precision comparators."""
    fam = pd.read_csv(BENCH / 'family_level_summary.csv').set_index('arm').loc[ARMS]
    sub = pd.read_csv(BENCH / 'full_suite_summary.csv').set_index('arm').loc[ARMS]
    fpick = pd.read_csv(BENCH / 'family_level_picks.csv')
    spick = pd.read_csv(BENCH / 'full_suite_picks.csv')
    fpick = fpick[fpick.arm.isin(ARMS)]
    spick = spick[spick.arm.isin(ARMS)]
    fam_chance = {t: float(g.precision_chance.unique()[0])
                  for t, g in fpick.groupby('target')}
    per_sub = spick.groupby('target').precision_chance.first()
    sub_chance = float(spick.precision_chance.mean())
    n_fam = int(fpick.groupby('arm').size().iloc[0])
    n_sub = int(spick.groupby('arm').size().iloc[0])
    return fam, sub, fam_chance, sub_chance, per_sub, n_fam, n_sub


def ratios(table, col):
    """HOUND over each standard test, flipped where a smaller number is the better one."""
    h = float(table.loc[ARMS[0], col])
    out = []
    for arm, _, _, _, _ in COMPARATORS:
        v = float(table.loc[arm, col])
        out.append(v / h if col in LOWER_IS_BETTER else h / v)
    return out


def n_ahead(table, rows):
    """Readouts on which HOUND is ahead of both standard tests."""
    return sum(1 for _, col in rows if min(ratios(table, col)) > 1.0 + 1e-9)


def draw_panel(ax, table, rows, top_pad=0.5):
    n = len(rows)
    ax.set_xscale('log')
    ax.set_xlim(*XLIM)
    ax.set_ylim(n - 0.4, -top_pad)
    ax.set_xticks(XTICKS)
    ax.set_xticklabels(XLABELS, fontsize=14, color=INK)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows], fontsize=14, color=INK)
    ax.tick_params(axis='y', length=0, pad=8)
    ax.tick_params(axis='x', length=4, width=1.1, colors=INK, labelcolor=INK)
    ax.xaxis.set_minor_locator(plt.NullLocator())
    for side, on in (('left', False), ('right', False), ('top', False), ('bottom', True)):
        ax.spines[side].set_visible(on)
    ax.spines['bottom'].set_color(INK)
    ax.grid(False)

    for x in XTICKS[1:]:
        ax.axvline(x, lw=0.9, color='#e6e6e6', zorder=0)
    ax.axvline(1.0, lw=2.2, color=INK, zorder=5)

    for i, (_, col) in enumerate(rows):
        ax.axhspan(i - 0.5, i + 0.5, color='#f6f6f6' if i % 2 else 'white', lw=0, zorder=-1)
        for k, (arm, _, colour, marker, ms) in enumerate(COMPARATORS):
            r = ratios(table, col)[k]
            y = i + (OFF if k else -OFF)
            ax.plot([1.0, r], [y, y], lw=2.6, color=colour, zorder=6,
                    solid_capstyle='round', alpha=0.9)
            ax.plot([r], [y], marker, ms=ms, color=colour, zorder=7,
                    markeredgecolor='white', markeredgewidth=1.1)


def main():
    fam, sub, fam_chance, sub_chance, per_sub, n_fam, n_sub = read_values()
    print('family level\n', fam[[c for _, c in ROWS_FAM]].round(4).to_string())
    print('subtype level\n', sub[[c for _, c in ROWS_SUB]].round(4).to_string())
    print('chance precision: family', {k: round(v, 4) for k, v in fam_chance.items()},
          ' subtype mean', round(sub_chance, 4),
          'range', round(per_sub.min(), 4), round(per_sub.max(), 4))
    lead_sub, lead_fam = n_ahead(sub, ROWS_SUB), n_ahead(fam, ROWS_FAM)
    print('ahead on both standard tests: subtype', lead_sub, 'of', len(ROWS_SUB),
          ' family', lead_fam, 'of', len(ROWS_FAM))
    allr = [r for t, rows in ((sub, ROWS_SUB), (fam, ROWS_FAM)) for _, c in rows
            for r in ratios(t, c)]
    print('ratio range', round(min(allr), 3), round(max(allr), 3))

    fig = plt.figure(figsize=(10, 10))
    ax_a = fig.add_axes([0.335, 0.495, 0.635, 0.247])
    ax_b = fig.add_axes([0.335, 0.151, 0.635, 0.181])
    draw_panel(ax_a, sub, ROWS_SUB, top_pad=1.1)
    draw_panel(ax_b, fam, ROWS_FAM, top_pad=0.6)

    fig.text(0.030, 0.961, 'Figure 5', fontsize=19, fontweight='bold', color=INK)
    fig.text(0.030, 0.928, 'Ranking candidate regions within families and subtypes',
             fontsize=16.5, color=INK)

    handles = [plt.Line2D([], [], ls='-', lw=2.6, marker=m, ms=ms, color=c, label=lab)
               for _, lab, c, m, ms in COMPARATORS]
    fig.legend(handles=handles, fontsize=14, loc='upper left', frameon=False, ncol=2,
               bbox_to_anchor=(0.022, 0.912), handletextpad=0.5, columnspacing=2.2,
               handlelength=2.4, labelcolor=INK)

    # the side of the tie line that means better, written once, inside the top panel
    ax_a.text(0.015, -0.72, 'HOUND worse', fontsize=13.5, color=INK, ha='left',
              va='center', transform=ax_a.get_yaxis_transform())
    ax_a.text(0.985, -0.72, 'HOUND better', fontsize=13.5, color=INK, ha='right',
              va='center', transform=ax_a.get_yaxis_transform())

    # panel A, subtype
    fig.text(0.030, 0.844, 'A', fontsize=19, fontweight='bold', color=INK)
    fig.text(0.062, 0.846, 'Picking regions for one subtype', fontsize=15.5, color=INK)
    fig.text(0.062, 0.818, f'{n_sub} picks per method, 6 for each of 17 subtypes',
             fontsize=13.5, color=INK)
    fig.text(0.062, 0.792, f'Chance purity across subtypes: {sub_chance:.1%} ({per_sub.min():.1%} to {per_sub.max():.1%})', fontsize=13.5, color=INK)
    fig.text(0.062, 0.764, f'HOUND is ahead of both standard tests on {lead_sub} of '
             f'{len(ROWS_SUB)} readouts', fontsize=14.5, color=HOUND_C)

    # panel B, family
    fig.text(0.030, 0.430, 'B', fontsize=19, fontweight='bold', color=INK)
    fig.text(0.062, 0.432, 'Picking regions for a whole cell family', fontsize=15.5,
             color=INK)
    fig.text(0.062, 0.404, f'{n_fam} picks per method, 6 for each of 3 families',
             fontsize=13.5, color=INK)
    fig.text(0.062, 0.378, 'Chance purity by family: ' + ', '.join(f'{k} {v:.0%}' for k, v in fam_chance.items()), fontsize=13.5, color=INK)
    fig.text(0.062, 0.350, f'HOUND is ahead of both standard tests on {lead_fam} of '
             f'{len(ROWS_FAM)} readouts', fontsize=14.5, color=HOUND_C)

    fig.text(0.653, 0.092, 'how many times better than the standard test  (1x = tie)',
             fontsize=14, color=INK, ha='center')
    fig.text(0.062, 0.044, 'Each comparison uses the held-out count half of the same nuclei.'
             '', fontsize=14, color=INK)
    fig.text(0.062, 0.016, 'Purity is measured against other dopamine neurons.',
             fontsize=14, color=INK)

    save(fig, 'Figure5_picks')


if __name__ == '__main__':
    main()

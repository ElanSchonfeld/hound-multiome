"""Fig3 training phases."""
from style import score
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from style import ROOT, save, INK, MUTED, STAGE, RECIPE, FLOOR

D = ROOT / 'docs/hound_rebuild'
s12 = pd.read_csv(D / 'stage12_panel.csv').set_index('arm')
cur = pd.read_csv(D / 'stage3_summary/curves_per_run.csv')
cur = cur[cur.epoch >= 1]
floor = pd.read_csv(D / 'stage3_summary/shuffled_floor.csv').set_index('arm')

# sequencing-depth-only reference: script 829 'depth' arm, pooled_r_fraction (see docstring)
DEPTH_ONLY = score('depth')

best = cur.loc[cur.groupby(['recipe', 'seed']).pooled_r_fraction.idxmax()]
bg = best.groupby('recipe').pooled_r_fraction
MEAN = (bg.mean() * 100).round(6)
for recipe, block in cur.groupby('recipe'):
    assert set(block.seed) == {42, 43, 44}
    assert set(block.epoch) == set(range(1, 43))
    assert len(block.drop_duplicates(['epoch', 'seed'])) == len(block) == 126

stages = [('Starting\nfit', 'rung0_k40', STAGE['start']),
          ('Phase 1\npass 1', 'stage2_pass1', STAGE['p1']),
          ('Phase 1\npass 2', 'stage2_pass2', STAGE['p2'])]
recipes = [('gt', 'Phase 2\nplain'), ('gtev', 'Phase 2\n+ merged\nevents'), ('regB', 'Phase 2\n+ distal\nregions')]
END1 = s12.loc['stage2_pass2', 'pooled_r_fraction'] * 100

# one model is HOUND; the other two phase-2 recipes were tested and not adopted, so they are drawn
# as background comparison in one grey LINE colour, never as peers of the adopted recipe.  Their
ADOPTED = 'regB'
GREY = '#8f8f8f'
COL = {'gt': GREY, 'gtev': GREY, ADOPTED: RECIPE[ADOPTED]}

fig = plt.figure(figsize=(10, 10))
fig.text(0.035, 0.980, 'Figure 3', fontsize=18, fontweight='bold', color=INK, va='top')
fig.text(0.182, 0.980, 'What each training phase adds to HOUND', fontsize=18, color=INK, va='top')

# ------------------------------------------------------------------ panel A
a = fig.add_axes([0.135, 0.625, 0.835, 0.272])
xs, ys = [], []
for i, (lab, arm, col) in enumerate(stages):
    y = s12.loc[arm, 'pooled_r_fraction'] * 100
    a.scatter(i, y, s=240, color=col, edgecolor='white', linewidth=2, zorder=4)
    a.annotate(f'{y:.1f}', (i, y), textcoords='offset points', xytext=(0, 15), ha='center',
               fontsize=14, color=INK)
    xs.append(i); ys.append(y)
a.plot(xs, ys, color=STAGE['p2'], lw=2.4, zorder=3)
for j, (r, lab) in enumerate(recipes):
    i = 3 + j
    on = r == ADOPTED
    v = best[best.recipe == r].pooled_r_fraction.to_numpy() * 100
    a.plot([2, i], [ys[-1], v.mean()], color=COL[r], lw=1.6 if on else 1.0, ls=':', zorder=2)
    a.vlines(i, v.min(), v.max(), color=COL[r], lw=4 if on else 3, zorder=3)
    a.scatter(i, v.mean(), s=260 if on else 150, marker='D', color=COL[r],
              edgecolor='white', linewidth=2 if on else 1.2, zorder=4)
    a.annotate(f'{v.mean():.1f}', (i, v.max()), textcoords='offset points', xytext=(0, 13), ha='center',
               fontsize=15 if on else 14, color=INK if on else MUTED,
               fontweight='bold' if on else 'normal')
    a.annotate(f'{v.min():.2f}–{v.max():.2f}', (i, v.min()), textcoords='offset points',
               xytext=(0, -27), ha='center', fontsize=13, color=MUTED)
a.text(5.75, 30.0, 'HOUND', ha='right', va='bottom', fontsize=14, fontweight='bold',
       color=RECIPE[ADOPTED])
a.text(3.5, 30.0, 'tested, not adopted', ha='center', va='bottom', fontsize=13, color=INK)

f_m = floor.loc['shuffled nuclei, mean', 'pooled_r_fraction'] * 100
f_sd = floor.loc['shuffled nuclei, sd', 'pooled_r_fraction'] * 100
a.axhspan(f_m - 2 * f_sd, f_m + 2 * f_sd, color=FLOOR, alpha=0.30, lw=0, zorder=1)
a.text(5.72, f_m + 2 * f_sd + 0.4, f'nuclei shuffled {f_m:.1f} \u00b1 {f_sd:.1f}%', ha='right',
       va='bottom', fontsize=13, color=MUTED)
a.axhline(DEPTH_ONLY * 100, color=MUTED, lw=1.6, ls='--', zorder=2)
a.text(5.72, DEPTH_ONLY * 100 + 0.4, f'sequencing depth only {DEPTH_ONLY*100:.1f}%', ha='right',
       va='bottom', fontsize=13, color=MUTED)
a.axvspan(2.5, 5.8, color='#f6efe9', zorder=0, lw=0)
a.set_xticks(range(6)); a.set_xticklabels([s[0] for s in stages] + [r[1] for r in recipes], fontsize=13)
a.set_xlim(-0.6, 5.8); a.set_ylim(-2.5, 33.5)
a.set_yticks([0, 5, 10, 15, 20, 25])
a.set_ylabel('Match to measured\naccessibility (%)', fontsize=15)
a.set_title('A   The staged jump (phase 2: mean and range of 3 seeds)', loc='left', fontsize=16, pad=10)

# ------------------------------------------------------------------ panel B
b = fig.add_axes([0.135, 0.178, 0.835, 0.282])
for r, _ in recipes:                                  # rejected first, adopted drawn on top
    on = r == ADOPTED
    g = cur[cur.recipe == r].groupby('epoch').pooled_r_fraction
    m, lo, hi = g.mean() * 100, g.min() * 100, g.max() * 100
    if on:
        b.fill_between(m.index, lo, hi, color=COL[r], alpha=0.20, lw=0, zorder=4)
    b.plot(m.index, m, color=COL[r], lw=3.0 if on else 1.5, ls='--' if r == 'gtev' else '-',
           zorder=6 if on else 3)
    bb = best[best.recipe == r]
    b.scatter(bb.epoch, bb.pooled_r_fraction * 100, s=120 if on else 60, marker='D',
              facecolor='white', edgecolor=COL[r], linewidth=1.8 if on else 1.2,
              zorder=7 if on else 5)
b.plot([], [], color=RECIPE[ADOPTED], lw=3.0, label='HOUND')
b.plot([], [], color=GREY, lw=1.5, label='tested, not adopted (2 recipes)')
b.scatter([], [], s=110, marker='D', facecolor='white', edgecolor=MUTED, linewidth=1.8,
          label='best development checkpoint')
b.axhline(END1, color=STAGE['p2'], lw=2, ls=':', zorder=2)
b.text(42.5, END1 - 0.12, f'end of phase 1: {END1:.1f}%', color=STAGE['p2'], fontsize=14,
       va='top', ha='right')
b.text(42.5, 23.60, 'comparison recipes', color=INK, fontsize=13,
       va='top', ha='right')
b.set_xlim(0, 43); b.set_ylim(19.9, 26.4)
b.set_xticks([1, 10, 20, 30, 40])
b.set_xlabel('Phase-2 pass over the training peaks', fontsize=15)
b.set_ylabel('Match to measured\naccessibility (%)', fontsize=15)
b.set_title('B   Pass by pass: development score by recipe',
            loc='left', fontsize=16, pad=10)
b.legend(loc='upper center', bbox_to_anchor=(0.5, -0.31), ncol=2, frameon=False, fontsize=14,
         handlelength=2.4, columnspacing=1.6, labelspacing=0.5)

save(fig, 'Figure3_training_phases')

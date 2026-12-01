"""Fig4 benchmark."""
from style import score
import csv
import json
import statistics
from collections import defaultdict

import numpy as np
from matplotlib.lines import Line2D

from style import ROOT, save, INK, MUTED, RECIPE, SCOOBY, STAGE

SCOOBY_PAPER = '#12736a'
import matplotlib.pyplot as plt

PCT = 100.0
UNIT = 1e18

# ----------------------------------------------------------------- panel A data
flops = json.loads((ROOT / 'docs/hound_rebuild/stage3_summary/flops.json').read_text())
x_step1 = flops['stage1_forward'] / UNIT
x_step2 = flops['stage2_train'] / UNIT
x_count = flops['count_train'] / UNIT
x_joint = flops['stage3_joint_train'] / UNIT
x_polish = flops['stage3_polish_forward'] / UNIT

JOINT_PASSES, POLISH_PASSES = 40, 2
base = x_step1 + x_step2 + x_count                      # spent before pass 1 of step 3


def hound_x(epoch):
    """Compute spent so far, in 1e18 FLOPs, after `epoch` cell-specific passes."""
    joint = min(epoch, JOINT_PASSES) * x_joint / JOINT_PASSES
    polish = max(epoch - JOINT_PASSES, 0) * x_polish / POLISH_PASSES
    return base + joint + polish


curves = defaultdict(list)
with open(ROOT / 'docs/hound_rebuild/stage3_summary/curves_per_run.csv') as fh:
    for r in csv.DictReader(fh):
        curves[(r['recipe'], int(r['epoch']))].append(float(r['pooled_r_fraction']) * PCT)

EPOCHS = sorted({e for _, e in curves if e >= 1})     # pass 0 is not a trained checkpoint
hound = {}
for rec in ('gt', 'gtev', 'regB'):
    mean = [statistics.mean(curves[(rec, e)]) for e in EPOCHS]
    lo = [min(curves[(rec, e)]) for e in EPOCHS]
    hi = [max(curves[(rec, e)]) for e in EPOCHS]
    hound[rec] = (np.array([hound_x(e) for e in EPOCHS]), np.array(mean), np.array(lo), np.array(hi))

# ---- development-best checkpoint, per seed then averaged over seeds
per_run = defaultdict(dict)
with open(ROOT / 'docs/hound_rebuild/stage3_summary/curves_per_run.csv') as fh:
    for r in csv.DictReader(fh):
        per_run[(r['recipe'], int(r['seed']))][int(r['epoch'])] = float(r['pooled_r_fraction']) * PCT

dev_best = {}
for rec in ('gt', 'gtev', 'regB'):
    picks = []
    for seed in (42, 43, 44):
        c = per_run[(rec, seed)]
        e = max((e for e in c if e >= 1), key=lambda e: c[e])
        picks.append((seed, e, c[e]))
    vals = [v for _, _, v in picks]
    dev_best[rec] = dict(
        picks=picks,
        x=statistics.mean(hound_x(e) for _, e, _ in picks),
        mean=statistics.mean(vals), lo=min(vals), hi=max(vals),
    )

REGISTERED_PASS = json.loads(
    (ROOT / 'docs/hound_rebuild/regB_vs_gt_dev_best.json').read_text())['dev_best_pass']
for rec in ('gt', 'regB'):
    for seed, e, _ in dev_best[rec]['picks']:
        assert REGISTERED_PASS[f'{rec}_s{seed}'] == e, (rec, seed, e)
stage12 = {}
with open(ROOT / 'docs/hound_rebuild/stage12_panel.csv') as fh:
    for r in csv.DictReader(fh):
        stage12[r['arm']] = float(r['pooled_r_fraction']) * PCT
steps12 = [
    (x_step1, stage12['rung0_k40']),
    (x_step1 + 0.5 * x_step2, stage12['stage2_pass1']),
    (x_step1 + x_step2, stage12['stage2_pass2']),
]

floor_mean = floor_sd = None
with open(ROOT / 'docs/hound_rebuild/stage3_summary/shuffled_floor.csv') as fh:
    for r in csv.DictReader(fh):
        if r['arm'].endswith('mean'):
            floor_mean = float(r['pooled_r_fraction']) * PCT
        elif r['arm'].endswith('sd'):
            floor_sd = float(r['pooled_r_fraction']) * PCT

PER_ARM = ROOT / 'docs/hound_metric_panel_events/per_arm'
UNITS_PER_PASS = 36952   # windows per Scooby pass, configs/scooby_interim_curve_rebuild.json


def scooby_curve(pattern, flops_file):
    per_pass = json.loads((ROOT / 'docs/hound_metric_panel/flops' / flops_file).read_text())
    step = per_pass['train_flops_per_unit'] * UNITS_PER_PASS / UNIT
    xs, ys = [], []
    for k in range(1, 41):
        path = PER_ARM / (pattern.format(k=k) + '.npz')
        if not path.is_file():
            raise FileNotFoundError(path)
        with np.load(path, allow_pickle=True) as z:
            row = json.loads(str(z['row']))
        xs.append(k * step)
        ys.append(row['pooled_r_fraction'] * PCT)
    return np.array(xs), np.array(ys), 40 * step


sc_code_x, sc_code_y, sc_code_total = scooby_curve('scooby_public_heldout_e{k}', 'scooby_code.json')
sc_paper_x, sc_paper_y, sc_paper_total = scooby_curve('scooby_exact_heldout_e{k}', 'scooby_paper.json')


def dev_best_of(xs, ys):
    """Same checkpoint rule as HOUND: the pass with the best development score."""
    i = int(np.argmax(ys))
    return float(xs[i]), float(ys[i])


sc_code_bx, sc_code_by = dev_best_of(sc_code_x, sc_code_y)
sc_paper_bx, sc_paper_by = dev_best_of(sc_paper_x, sc_paper_y)
CHEAPER = sc_paper_bx / dev_best['regB']['x']     # how much less compute HOUND's best needed

# ----------------------------------------------------------------- panel B data
# Every method on the SAME metric, the same 554 held-out nuclei and the same development
# peaks, so the rows are directly comparable.  The two no-information references and the
# depth-only model are measured at the starting fit (readout on frozen features), which is
# where a model carrying no real cell state is measured; that is stated on the panel.
#   depth only          829 registered panel.csv, arm 'depth'
#   programs shuffled   829 registered panel.csv, arm 'k27_permuted' (usages permuted across
#                       nuclei, seed 42, depth left intact)
# Both figures agree to the digit with reports/final_report/scripts/fig7_cell_programs.py.
DEPTH_ONLY = 100 * score('depth')
PROGRAMS_SHUFFLED = 100 * score('k27_permuted')

NOINFO = '#8a8a8a'          # bar fill for the no-information references; never used for text
LADDER = [
    ('HOUND', dev_best['regB']['mean'], RECIPE['regB'], 'model'),
    ('Scooby, paper version', sc_paper_by, SCOOBY_PAPER, 'model'),
    ('Scooby, code version', sc_code_by, SCOOBY, 'model'),
    ('sequencing depth only', DEPTH_ONLY, NOINFO, 'floor'),
    ('gene programs shuffled\nbetween nuclei', PROGRAMS_SHUFFLED, NOINFO, 'floor'),
    ('nuclei shuffled', floor_mean, NOINFO, 'floor'),
]

# ----------------------------------------------------------------- draw
fig = plt.figure(figsize=(10, 10))

fig.text(0.035, 0.972, 'Figure 4', fontsize=18, fontweight='bold', color=INK, va='top')
fig.text(0.175, 0.972, 'HOUND against published and standard baselines',
         fontsize=17, color=INK, va='top')

# ---- panel A
fig.text(0.035, 0.930, 'A', fontsize=17, fontweight='bold', color=INK, va='top')
fig.text(0.072, 0.930, 'Accuracy for the training compute it costs',
         fontsize=15, color=INK, va='top')

axA = fig.add_axes([0.105, 0.640, 0.855, 0.250])
axA.set_xscale('log')

axA.axhline(floor_mean, color=NOINFO, lw=1.4, ls=(0, (1, 2)), zorder=1)

for x, y in steps12:
    axA.plot([x], [y], marker='H', ms=13, color=STAGE['p2'], zorder=5,
             markeredgecolor='white', markeredgewidth=0.8)

SHOWN = 'regB'            # the adopted recipe; the report presents one model, so one curve
x, mean, lo, hi = hound[SHOWN]
axA.fill_between(x, lo, hi, color=RECIPE[SHOWN], alpha=0.18, lw=0, zorder=3)
axA.plot(x, mean, '-', color=RECIPE[SHOWN], lw=2.8, zorder=4)
axA.plot([dev_best[SHOWN]['x']], [dev_best[SHOWN]['mean']], 'D', ms=10,
         color=RECIPE[SHOWN], zorder=6, markeredgecolor='white', markeredgewidth=1.0)

axA.plot(sc_paper_x, sc_paper_y, '--', color=SCOOBY_PAPER, lw=2.0, zorder=2,
         marker='o', ms=3.2, markeredgewidth=0)
axA.plot(sc_code_x, sc_code_y, '-', color=SCOOBY, lw=2.2, zorder=2,
         marker='o', ms=3.2, markeredgewidth=0)

axA.set_xlim(0.036, 21)
axA.set_ylim(-2.6, 29.5)
axA.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10])
axA.set_xticklabels(['0.05', '0.1', '0.2', '0.5', '1', '2', '5', '10'])
axA.set_yticks([0, 5, 10, 15, 20, 25])
axA.set_xlabel('Training compute spent (× 10¹⁸ floating-point operations, log scale)',
               fontsize=14, labelpad=6)
axA.set_ylabel('Match to measured\naccessibility (%)', fontsize=14, linespacing=1.3)
axA.tick_params(labelsize=14)

axA.annotate(f"{dev_best[SHOWN]['mean']:.1f}%", xy=(dev_best[SHOWN]['x'], dev_best[SHOWN]['mean']),
             xytext=(7, 7), textcoords='offset points', fontsize=14, color=RECIPE[SHOWN],
             fontweight='bold', va='center', ha='left')
axA.annotate(f'{sc_paper_by:.1f}%', xy=(sc_paper_bx, sc_paper_by), xytext=(-5, 13),
             textcoords='offset points', fontsize=14, color=SCOOBY_PAPER,
             fontweight='bold', va='center', ha='right')
axA.annotate(f'{sc_code_by:.1f}%', xy=(sc_code_bx, sc_code_by), xytext=(-5, -40),
             textcoords='offset points', fontsize=14, color=SCOOBY,
             fontweight='bold', va='center', ha='right')
axA.plot([sc_paper_bx], [sc_paper_by], 'D', ms=9, color=SCOOBY_PAPER, zorder=6,
         markeredgecolor='white', markeredgewidth=1.0)
axA.plot([sc_code_bx], [sc_code_by], 'D', ms=9, color=SCOOBY, zorder=6,
         markeredgecolor='white', markeredgewidth=1.0)

axA.text(0.025, 0.975, f'HOUND reaches its best score\non about {CHEAPER:.0f}× less compute',
         transform=axA.transAxes, fontsize=14, color=INK, ha='left', va='top', linespacing=1.4)

handlesA = [
    Line2D([], [], color=RECIPE[SHOWN], lw=2.8, label='HOUND (mean of 3 seeds)'),
    Line2D([], [], color=SCOOBY_PAPER, lw=2.0, ls='--', label='Scooby, paper version'),
    Line2D([], [], color=SCOOBY, lw=2.2, label='Scooby, code version'),
    Line2D([], [], color=STAGE['p2'], lw=0, marker='H', ms=12,
           label='HOUND before cell-specific training'),
    Line2D([], [], color=INK, lw=0, marker='D', ms=9, label='best development checkpoint'),
]
axA.legend(handles=handlesA, loc='upper center', bbox_to_anchor=(0.47, -0.22),
           ncol=2, fontsize=13.5, frameon=False, handlelength=2.4,
           columnspacing=1.6, labelspacing=0.45)

# ---- panel B
fig.text(0.035, 0.455, 'B', fontsize=17, fontweight='bold', color=INK, va='top')
fig.text(0.072, 0.455, 'Against every comparator, on the same measurement',
         fontsize=15, color=INK, va='top')

axB = fig.add_axes([0.335, 0.180, 0.545, 0.240])
for i, (label, v, colour, kind) in enumerate(LADDER):
    y = -i
    axB.barh([y], [v], height=0.60, color=colour, zorder=2,
             edgecolor='white', linewidth=0.8)
    axB.text(v + 0.45, y, f'{v:.1f}%', fontsize=14, color=colour if kind == 'model' else INK,
             fontweight='bold' if kind == 'model' else 'normal', va='center', ha='left')

axB.axvline(0, color=INK, lw=1.2, zorder=3)
axB.set_yticks([-i for i in range(len(LADDER))])
axB.set_yticklabels([r[0] for r in LADDER], fontsize=13.5, linespacing=1.25)
axB.set_ylim(-len(LADDER) + 0.45, 0.60)
axB.set_xlim(-1.6, 30.5)
axB.set_xticks([0, 10, 20, 25])
axB.set_xticklabels(['0', '10', '20', '25'])
axB.set_xlabel('Match to measured accessibility (%)', fontsize=14, labelpad=5)
axB.tick_params(labelsize=14)
axB.set_axisbelow(True)

fig.text(0.072, 0.088,
         '554 held-out nuclei, development peaks, for every row of both panels.\n'
         "100% = one half of each nucleus's reads predicting the other half.\n"
         "Scooby's nucleus description uses RNA and ATAC; HOUND's uses RNA only.",
         fontsize=13.5, color=INK, va='top', linespacing=1.5)

save(fig, 'Figure4_benchmark')

# ----------------------------------------------------------------- printed record
print(f'HOUND compute: step1 {x_step1:.4f}, step2 {x_step2:.4f}, count {x_count:.4f}, '
      f'step3 {x_joint + x_polish:.4f}, total {hound_x(42):.4f} units')
for rec in ('gt', 'gtev', 'regB'):
    x, mean, lo, hi = hound[rec]
    d = dev_best[rec]
    print(f'HOUND {rec}: dev-best {d["mean"]:.4f}% (range {d["lo"]:.4f}-{d["hi"]:.4f}) '
          f'from passes {[e for _, e, _ in d["picks"]]} at mean x {d["x"]:.4f}; '
          f'last pass {mean[-1]:.3f}%; first drawn pass {mean[0]:.3f}%')
print(f'HOUND steps 1-2: ' + ', '.join(f'{y:.3f}% at {x:.4f}' for x, y in steps12))
print(f'Scooby code (held-out nuclei): dev-best {sc_code_by:.3f}% at {sc_code_bx:.3f} units; '
      f'last pass {sc_code_y[-1]:.3f}% at {sc_code_total:.3f} units ({len(sc_code_y)} drawn)')
print(f'Scooby paper (held-out nuclei): dev-best {sc_paper_by:.3f}% at {sc_paper_bx:.3f} units; '
      f'last pass {sc_paper_y[-1]:.3f}% at {sc_paper_total:.3f} units ({len(sc_paper_y)} drawn)')
print(f'compute ratio at each best checkpoint, Scooby paper / HOUND: {CHEAPER:.1f}x')
print(f'shuffled floor: {floor_mean:.3f}% +- {floor_sd:.3f}%')
for label, v, _, kind in LADDER:
    print(f'panel B {label.replace(chr(10), " ")} [{kind}]: {v:.4f}%')

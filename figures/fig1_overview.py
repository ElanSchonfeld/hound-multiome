"""Fig1 overview."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from style import save, INK, ROOT
import pandas as pd
phase = pd.read_csv(ROOT / "docs/hound_rebuild/stage12_panel.csv").set_index("arm").pooled_r_fraction
curves = pd.read_csv(ROOT / "docs/hound_rebuild/stage3_summary/curves_per_run.csv")
best = curves.query("recipe == 'regB' and epoch >= 1").groupby("seed").pooled_r_fraction.max().mean()

LAB = ('#6b6b6b', '#f2f2f2')      # lab data
PRE = ('#a8792a', '#faf0dc')      # pretrained
OURS = ('#1f5a96', '#e7eff8')     # trained here
EVAL = ('#8a2f8a', '#f7eaf7')     # how it is scored
USE = ('#1b7a6b', '#e4f2ef')      # what it answers

fig = plt.figure(figsize=(10, 11.8)); ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100); ax.set_ylim(0, 118); ax.axis('off')
TOP_PAD, LINE = 2.2, 2.3


def box(x, y, w, c, title, lines=(), ts=13.8, bs=12.5, score=None, ls=LINE):
    h = TOP_PAD + LINE + ls * (len(lines) + (1 if score else 0)) + 1.2
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.3,rounding_size=1.2',
                                lw=2.0, edgecolor=c[0], facecolor=c[1]))
    ax.text(x + w / 2, y + h - TOP_PAD, title, ha='center', va='top', fontsize=ts, fontweight='bold', color=INK)
    if lines:
        ax.text(x + w / 2, y + h - TOP_PAD - ls - 0.3, '\n'.join(lines), ha='center', va='top',
                fontsize=bs, color=INK, linespacing=ls * 7.2 / bs)
    if score:
        ax.text(x + w / 2, y + 1.5, score, ha='center', va='bottom', fontsize=15.5,
                fontweight='bold', color=c[0])
    return (x, y, w, h)


def link(a, b, xa=None, xb=None):
    xa = a[0] + a[2] / 2 if xa is None else xa
    xb = b[0] + b[2] / 2 if xb is None else xb
    ya, yb = a[1], b[1] + b[3]; ym = (ya + yb) / 2
    ax.plot([xa, xa, xb, xb], [ya, ym, ym, yb], color='#555555', lw=1.7, solid_capstyle='round', zorder=0)


ax.text(3, 117.3, 'Figure 1', fontsize=16.5, fontweight='bold', va='top', color=INK)
ax.text(17.5, 117.3, 'HOUND', fontsize=16.5, fontweight='bold', va='top', color=INK)
ax.text(3, 113.8, 'Heterogeneous chrOmatin Unconstrained Network for Dopaminergic states',
        fontsize=14.5, va='top', color=INK)
for i, (c, t) in enumerate([(LAB, 'lab data'), (PRE, 'pretrained'), (OURS, 'trained here'),
                            (EVAL, 'how it is scored'), (USE, 'what it answers')]):
    x = 3 + i * 19.4
    ax.add_patch(FancyBboxPatch((x, 107.6), 3.4, 2.0, boxstyle='round,pad=0,rounding_size=0.4',
                                lw=1.6, edgecolor=c[0], facecolor=c[1]))
    ax.text(x + 4.4, 108.6, t, ha='left', va='center', fontsize=12.6, color=INK)

data = box(3, 93.0, 94, LAB, 'Paired single-nucleus RNA + ATAC, mouse midbrain dopamine neurons',
           ['2 pooled libraries, 8 animals each  ->  3,114 nuclei, 18 subtypes, 3 families',
            '2,560 fitting nuclei;  554 never used to fit any parameter'])
rna = box(3, 80.0, 45, LAB, 'RNA counts per nucleus',
          ['permitted genes only: nothing', 'overlapping a held-out region'])
dna = box(52, 80.0, 45, LAB, 'mm10 sequence',
          ['a 524 kb window around', 'each 501 bp peak'])
schpf = box(3, 63.8, 45, OURS, 'scHPF, 40 gene programs',
            ['fitted without the held-out nuclei;', 'every other nucleus projected',
             r'$\rightarrow$  cell state  $h$ :  41 values'], ls=2.6)
borzoi = box(52, 63.8, 45, PRE, 'Borzoi mouse trunk',
             ['pretrained; 32 bp bins pooled', 'over the peak: 1,536 features',
              r'$\rightarrow$  $z$ :  256 whitened components'], ls=2.6)
head = box(13, 49.2, 74, OURS, 'Bilinear conditioning head',
           [r'$\eta_{c,s} = b + h_c\!\cdot\! u + z_s\!\cdot\! v + h_c^{\top} W z_s / \sqrt{41}$',
            r'$\lambda_{c,s} = \exp[\,\mathrm{clip}(\eta_{c,s},\, -18,\, 12)\,]$'], bs=14, ls=3.3)
p0 = box(2, 32.0, 30.5, OURS, 'Starting fit',
         ['trunk frozen; the readout', 'alone is fitted', 'to its optimum'], ts=13.2, bs=12.2, score=f"{phase['rung0_k40']:.1%}")
p1 = box(34.7, 32.0, 30.5, OURS, 'Phase 1: genome tuning',
         ['adapters in the trunk:', '48 transformer linears', '+ 11 tower convs, 2 passes'], ts=13.2, bs=12.2, score=f"{phase['stage2_pass2']:.1%}")
p2 = box(67.4, 32.0, 30.5, OURS, 'Phase 2: cell-specific',
         ['per-nucleus counts;', 'adapters + readout;', '40 + 2 passes, 3 seeds'], ts=13.2, bs=12.2, score=f"{best:.1%}")
ev = box(3, 18.0, 94, EVAL, 'Scored on held-out genome fold 4, in the 554 held-out nuclei',
         [r"predicted rate $\lambda$ against observed counts $y$: remove each peak's mean openness and each",
          "nucleus's depth, correlate, divide by the data's own ceiling.  0 = no cell signal, 1 = that limit",
          'The best training pass was chosen on these same nuclei, so the score carries that optimism.',
          'Genome fold 3 is sealed: no stage above has ever read it.'], bs=12.3)
box(2, 3.2, 30.5, USE, 'Benchmark',
    ['development score and', 'training compute compared', 'with Scooby'], ts=13.2, bs=12.2)
box(34.7, 3.2, 30.5, USE, 'Enhancer candidates',
    ['per family, per subtype,', 'and along variation within', 'one subtype'], ts=13.2, bs=12.2)
box(67.4, 3.2, 30.5, USE, 'Sequence design',
    ['edits and built-from-scratch', 'elements scored by the model', '(predicted, not yet tested)'],
    ts=13.2, bs=12.2)

link(data, rna); link(data, dna); link(rna, schpf); link(dna, borzoi)
link(schpf, head, xb=28); link(borzoi, head, xb=72)
link(head, p0, xa=28, xb=17); link(head, p1, xa=50); link(head, p2, xa=72, xb=83)
link(p0, ev, xa=17, xb=17); link(p2, ev, xa=83, xb=83)
for x in (17, 50, 83):
    ax.plot([x, x], [18.0, 15.8], color='#555555', lw=1.7, solid_capstyle='round', zorder=0)
save(fig, 'Figure1_overview')

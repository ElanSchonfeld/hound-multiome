"""ALT5 picks in the ALT3 per-subtype layout, one folder per arm, for manual review."""
from pathlib import Path
import contextlib, hashlib, json, shutil, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import alt3_candidates as A3
import alt3_views as AV

SRC = ROOT / 'runs/ALT5_candidates/all_arms.csv'
DEST = ROOT / 'runs/ALT5_candidates'
FOOTER = {
 'alt5_jeffreys': "SELECTION: Moran z >= 2 gate on half A (Hotspot, local autocorrelation on the kNN graph of the 27 scHPF factors), then rank(Jeffreys 95% lower bound on the target-vs-POOLED-REST log odds of detection, half A) + rank(HOUND per-nucleus Poisson score). The pooled rest is used here because precision, the enhancer-AAV field's 'specificity', has every off-target nucleus in its denominator; the strongest-single-rival question is reported separately as 'vs'.",
 'wilcoxon': "SELECTION: Wilcoxon rank-sum on CP10k-normalised half A, target vs rest, min.pct 0.01. The Seurat/Signac FindMarkers default. No gate, no model.",
 'alt4_margin_term': "SELECTION: Moran gate, then rank(half-A margin over the strongest single rival) + rank(HOUND per-nucleus Poisson score).",
 'alt3_published': "SELECTION: Moran gate, then rank(ALT2 observed residual) + rank(HOUND scalar predicted enrichment vs the pooled mean). The published ALT3 rule.",
}


@contextlib.contextmanager
def footer(text):
    orig = AV.F341._footer
    AV.F341._footer = lambda fig, _ig, **kw: orig(fig, text, **kw)
    try:
        yield
    finally:
        AV.F341._footer = orig


def main():
    assert Path('/HOUND_DATA/mouse').is_dir(), 'external volume not mounted'
    arms = (sys.argv[1] if len(sys.argv) > 1 else 'alt5_jeffreys,wilcoxon').split(',')
    want = sys.argv[2].split(',') if len(sys.argv) > 2 and sys.argv[2] != 'all' else None
    p3 = json.loads((ROOT / 'configs/alt3_candidates.json').read_text())
    A = pd.read_csv(SRC)
    A3_od = A3.out_dir(p3)

    plans = []
    for arm in arms:
        t = A[A.arm.eq(arm)].copy()
        if want is not None:
            t = t[t.target.isin(want)]
        if not len(t):
            print(f'{arm}: no picks'); continue
        t = t.drop(columns=['arm']).reset_index(drop=True)
        t['list'] = 'subtype'
        tag = hashlib.sha256(t[['target', 'region']].to_csv(index=False).encode()).hexdigest()[:10]
        pa = dict(p3, output=str(DEST / 'gallery_cache' / f'{arm}_{tag}'))
        od = A3.out_dir(pa); od.mkdir(parents=True, exist_ok=True)
        t.to_csv(od / 'candidates.csv', index=False)
        shutil.copy(A3_od / 'cells.csv', od / 'cells.csv')
        plans.append((arm, pa, od, sorted(t.target.unique())))
        print(f'{arm}: {len(t)} picks across {t.target.nunique()} subtypes -> {od}', flush=True)

    for arm, pa, od, targets in plans:
        AV.export(pa); AV.gene_rna(pa)
        data = AV.load(od)
        out = DEST / 'gallery' / arm
        for name in targets:
            with footer(f"BENCHMARK ARM: {arm}.  {FOOTER.get(arm, '')}\n"
                        "Every arm selects on the same thinning half A, from the same 2,560 nuclei and the same per-subtype universe (Seurat min.pct 0.01), and is "
                        "scored by one shared function on half B, which selection never saw. Figure code is ALT3's, unchanged.\n"
                        "HELD OUT. 'held-out log2' is target enrichment on half B; 'vs' is the strongest single other subtype on half B; animals: the 16 "
                        "demultiplexed mice, per animal on half B, against regions matched on total fragments.\n"
                        "'model' columns and 'HOUND log2' are HOUND v3.2 factor spatial pooling, shown for every arm as a reference even where the arm did not "
                        "rank on it. Moran z is reported for every arm; only the gated arms filtered on it.\n"
                        "Nearest protein-coding gene is an annotation, not a regulatory link; its RNA is measured (log1p CP10k, grey = 0) and ALRA-imputed "
                        "(display only) on one colour scale."):
                AV.subtype_figure(od, pa, name, data, fig_dir=out, show=False)
            src = out / f"alt3_subtype_{name.replace(':', '_')}.png"
            src.replace(out / f"{arm}__{name.replace(':', '_')}.png")
            print('wrote', out / f"{arm}__{name.replace(':', '_')}.png", flush=True)


if __name__ == '__main__':
    main()

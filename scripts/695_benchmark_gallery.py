"""Benchmark picks drawn in the ALT3 per-subtype layout, one folder per arm, so the arms can be compared."""
from pathlib import Path
import contextlib, hashlib, json, shutil, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import alt3_candidates as A3
import alt_benchmark as BM
import alt3_views as AV

BENCH = ROOT / 'runs/ALT_BENCHMARK'
FOOTER = {
    'logfc': "SELECTION: pooled half-A log2 enrichment of the target subtype against all other nuclei (plain fold change). No gate, no model.",
    'wilcoxon': "SELECTION: Wilcoxon rank-sum on CP10k-normalised half A, target vs rest. This is what Seurat/Signac FindMarkers runs by default.",
    'lr_depth': "SELECTION: binomial score test for the target indicator with log ATAC depth as a covariate, on binarised half-A accessibility (Signac's depth-aware LR test).",
    'alt2': "SELECTION: Moran z >= 2 gate on half A (kNN on the 27 scHPF factors), then the mean half-A Pearson residual among target nuclei.",
    'alt3': "SELECTION: Moran z >= 2 gate on half A, then rank(ALT2 observed score) + rank(HOUND predicted enrichment vs the POOLED mean).",
    'alt3_competitor': "SELECTION: Moran z >= 2 gate on half A, then rank(ALT2 observed score) + rank(HOUND predicted enrichment vs the STRONGEST SINGLE competing subtype).",
    'hound_only': "SELECTION: HOUND's predicted target enrichment alone, no gate and no observed data.",
    'pseudobulk_animal': "SELECTION: per-animal pseudobulk log2 CPM, target vs the other subtypes in the same animal, t statistic across the demultiplexed mice.",
}


@contextlib.contextmanager
def footer(text):
    """ALT3's footer is hard-coded for ALT3's rule; swap in this arm's rule, then restore."""
    orig = AV.F341._footer
    AV.F341._footer = lambda fig, _ignored, **kw: orig(fig, text, **kw)
    try:
        yield
    finally:
        AV.F341._footer = orig


def arm_candidates(D, picks, gate_z, hp, groups, p):
    """The arm's picks in ALT3's candidates.csv schema. Held-out numbers are the benchmark's; moran_z_A
    and hound_pred_log2 are recomputed here so the label means the same thing it does on an ALT3 figure
    (for an ungated arm the Moran z is simply reported, not a filter it passed)."""
    sub = D['sub']; rows = []
    for _, r in picks.iterrows():
        g, reg = r.target, int(r.region)
        m = sub == g
        rows.append(dict(list='subtype', target=g, region=reg, nuclei=int(m.sum()),
                         moran_z_A=float(gate_z[reg]), hound_pred_log2=float(hp[g][reg]),
                         obs_log2_B=float(r.obs_log2), strongest_competitor=r.strongest_competitor,
                         competitor_log2_B=float(r.competitor_log2), margin_log2_B=float(r.margin_log2),
                         penetrance_target=float(r.penetrance_target),
                         penetrance_rest=float((D['Y'][~m, reg] > 0).mean()),
                         n_animals=int(r.get('n_animals', 0) or 0),
                         animals_enriched=r.get('animals_enriched', np.nan),
                         null_animals_enriched=r.get('null_animals_enriched', np.nan)))
    return A3.annotate(pd.DataFrame(rows), D['peaks'], p['flank_kb'] * 1000)


def main():
    assert Path('/HOUND_DATA').is_dir(), 'external volume not mounted'
    arms = (sys.argv[1] if len(sys.argv) > 1 else 'logfc,wilcoxon,alt3_competitor,alt3').split(',')
    want = sys.argv[2].split(',') if len(sys.argv) > 2 and sys.argv[2] != 'all' else None   # None = every subtype
    pb = json.loads((ROOT / 'configs/alt_benchmark.json').read_text())
    p3 = json.loads((ROOT / 'configs/alt3_candidates.json').read_text())
    picks = pd.read_csv(BENCH / 'picks_scored_on_B.csv')
    n_an = picks.groupby(['arm', 'target']).animals_enriched.transform(lambda s: s.notna().sum())

    D = A3.load(pb)
    sub = D['sub']
    groups = [g for g in np.unique(sub) if (sub == g).sum() >= pb['min_subtype_nuclei']]
    gate_z, _ = A3.moran_gate(D, pb['knn_k'])
    MUm, pooled = BM.hound_group_means(D, groups, pb['chunk'])
    hp = {g: np.log2(MUm[g] / pooled) for g in groups}
    del D['LH']
    # how many animals the benchmark scored this subtype in: the same rule animal_matrix applies
    animals = sorted(pd.unique(D['animal'][pd.notna(D['animal'])]))
    nan = {g: sum(1 for a in animals if ((D['animal'] == a) & (sub == g)).sum() >= pb['min_animal_target'])
           for g in groups}

    plans = []
    for arm in arms:
        t = picks[picks.arm.eq(arm)].copy()
        if want is not None:
            t = t[t.target.isin(want)]
        if not len(t):
            print(f'{arm}: no picks for {want}', flush=True); continue
        t['n_animals'] = [nan[g] for g in t.target]
        cand = arm_candidates(D, t, gate_z, hp, groups, p3)
        # alt3_views.export caches on A3.identity(p), which does NOT see the candidate list, so the arm's
        # directory must carry the pick set itself. Without this a rerun over more subtypes silently
        # returns the previous run's views for the previous run's regions.
        tag = hashlib.sha256(cand[['target', 'region']].to_csv(index=False).encode()).hexdigest()[:10]
        pa = dict(p3, output=str(BENCH / 'gallery_cache' / f'{arm}_{tag}'))
        od = A3.out_dir(pa); od.mkdir(parents=True, exist_ok=True)
        cand.to_csv(od / 'candidates.csv', index=False)
        shutil.copy(A3.out_dir(p3) / 'cells.csv', od / 'cells.csv')
        plans.append((arm, pa, od, sorted(t.target.unique())))
        print(f'{arm}: {len(cand)} picks across {t.target.nunique()} subtype(s) -> {od}', flush=True)

    del D                                        # free the dense count matrices before the view export
    for arm, pa, od, targets in plans:
        AV.export(pa); AV.gene_rna(pa)
        data = AV.load(od)
        out = BENCH / 'gallery' / arm
        for name in targets:
            with footer(f"BENCHMARK ARM: {arm}.  {FOOTER.get(arm, '')}\n"
                        "All arms select on the same thinning half A, from the same nuclei and the same per-subtype universe, and are scored by one "
                        "shared function on half B, which selection never saw. Figure code is ALT3's, unchanged.\n"
                        "HELD OUT. 'held-out log2' is target enrichment on half B; 'vs' is the strongest single other subtype on half B; animals: the "
                        "16 demultiplexed mice, per animal on half B, against regions matched on total fragments.\n"
                        "'model' columns and 'HOUND log2' are HOUND v3.2 factor spatial pooling, shown for every arm as a reference even where the arm "
                        "did not use it. Moran z is reported for every arm; only the gated arms filtered on it.\n"
                        "Nearest protein-coding gene is an annotation, not a regulatory link; its RNA is shown measured (log1p CP10k, grey = 0) and "
                        "ALRA-imputed (display only) on one colour scale."):
                AV.subtype_figure(od, pa, name, data, fig_dir=out, show=False)
            src = out / f"alt3_subtype_{name.replace(':', '_')}.png"
            dst = out / f"{arm}__{name.replace(':', '_')}.png"
            src.replace(dst)
            print('wrote', dst, flush=True)


if __name__ == '__main__':
    main()

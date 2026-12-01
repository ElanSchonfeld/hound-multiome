"""ALT4 subtype candidates (config: configs/alt4_candidates.json, which holds the pre-registration)."""
from pathlib import Path
import hashlib, json, sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon as _signed_rank

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import alt3_candidates as A3
import alt_benchmark as BM

PRIMARY = 'alt4'
ARMS = ['alt4', 'alt4_alt2_term', 'alt4_plain_term', 'alt3_published', 'logfc', 'wilcoxon']


def identity(p):
    import inspect
    code = ''.join(inspect.getsource(f) for f in (
        hound_terms, margins, rank_scores, score_picks, adoption, run))
    return hashlib.sha256(json.dumps(p, sort_keys=True).encode() + code.encode()).hexdigest()[:12]


def out_dir(p):
    return Path(p['output']) / identity(p)


# --------------------------------------------------------------------------- HOUND, both forms
def hound_terms(D, groups, p):
    """One chunked pass over HOUND's log rates giving BOTH forms: the per-subtype means behind ALT3's
    scalar, and the per-nucleus Poisson score z that ALT4 uses. Chunked because LH is 0.5 GB."""
    LH = D['LH']; R = LH.shape[1]
    masks = {g: D['sub'] == g for g in groups}
    MUm = {g: np.empty(R) for g in groups}; pooled = np.empty(R); hscore = np.empty(R)
    one = np.zeros(len(D['sub']), dtype=int)          # a single group: depth and animal removed globally
    for s in range(0, R, p['chunk']):
        e = min(s + p['chunk'], R)
        blk = LH[:, s:e]
        MU = np.exp(blk)
        pooled[s:e] = MU.mean(0)
        for g in groups:
            MUm[g][s:e] = MU[masks[g]].mean(0)
        P = A3.drop_depth(blk, D['h'][:, 27], one, D['batch']).astype(np.float32)
        hscore[s:e] = A3.score_z(D['A'][:, s:e], P, D['L'])
    return MUm, pooled, hscore


def hound_predicted(D, groups, p):
    """Everything HOUND can say about a region, from its PER-NUCLEUS rates rather than a scalar summary.

    HOUND emits, per region, an intercept plus a 28-vector beta (27 scHPF factors + log RNA depth) from
    one-hot DNA through the Borzoi tower, and log rate for nucleus i is intercept_r + beta_r . h_i
    (src/hound_local.py LocalSequence.coefficients). Every ALT3/ALT4 arm used only scalar summaries of
    the rates. This returns three things built from the full per-nucleus prediction:

      precision   predicted detection probability p_ri = 1 - exp(-mu_ri * s_i), summed over target
                  nuclei over summed over ALL nuclei. The same quantity observed precision estimates,
                  but from 2,560 nuclei instead of the 5-20 that carry a fragment.
      recall      mean predicted detection probability among target nuclei.
      beta_align  cosine alignment of beta_r with (mean h in target - mean h in the rest): does the
                  region's SEQUENCE encode a response to what makes this subtype different? Uses no
                  fragment count in the target at all.

    s_i is each nucleus's ATAC exposure relative to the mean, so a deep nucleus is expected to be
    detected more often at the same rate. Chunked: LH is 0.5 GB.
    """
    LH = D['LH']; R = LH.shape[1]; sub = D['sub']
    masks = {g: sub == g for g in groups}
    s = D['lib'] / D['lib'].mean()
    prec = {g: np.empty(R) for g in groups}
    rec = {g: np.empty(R) for g in groups}
    for a in range(0, R, p['chunk']):
        e = min(a + p['chunk'], R)
        pr = -np.expm1(-np.exp(LH[:, a:e]) * s[:, None])      # 1 - exp(-mu*s), per nucleus
        tot = pr.sum(0)
        for g in groups:
            prec[g][a:e] = pr[masks[g]].sum(0) / np.maximum(tot, 1e-12)
            rec[g][a:e] = pr[masks[g]].mean(0)
    # beta by exact linear recovery: LH is linear in h by construction, so lstsq returns the coefficients
    Xd = np.c_[np.ones(len(sub)), D['h']]
    beta, *_ = np.linalg.lstsq(Xd, D['LH'], rcond=None)
    fit = float(1 - ((D['LH'] - Xd @ beta) ** 2).sum() / max(((D['LH'] - D['LH'].mean(0)) ** 2).sum(), 1e-12))
    B = beta[1:]                                              # (28, regions), the sequence coefficients
    nb = np.linalg.norm(B, axis=0)
    align = {}
    for g in groups:
        d = D['h'][masks[g]].mean(0) - D['h'][~masks[g]].mean(0)
        align[g] = (d @ B) / np.maximum(nb * np.linalg.norm(d), 1e-12)
    f1 = {g: 2 * prec[g] * rec[g] / np.maximum(prec[g] + rec[g], 1e-12) for g in groups}
    return dict(precision=prec, recall=rec, f1=f1, beta_align=align, beta_r2=fit)


def jeffreys_lb(D, groups, which='A', z=1.96):
    """95% LOWER bound on the log odds ratio of target detection against POOLED-REST detection, with a."""
    det = D[which] > 0
    pos = det.sum(0).astype(np.float64)
    out = {}
    for g in groups:
        m = D['sub'] == g
        a = det[m].sum(0).astype(np.float64); b = m.sum() - a
        c = pos - a; d = (~m).sum() - c
        lo = np.log((a + .5) * (d + .5) / ((b + .5) * (c + .5)))
        se = np.sqrt(1 / (a + .5) + 1 / (b + .5) + 1 / (c + .5) + 1 / (d + .5))
        out[g] = lo - z * se
    return out


def margins(eX, groups):
    """Per subtype: enrichment of the target minus that of the strongest SINGLE rival, never a pooled
    remainder (candidate_ranking_v2 amendments 1 and 4)."""
    out = {}
    for g in groups:
        rival = np.max([eX[h] for h in groups if h != g], axis=0)
        out[g] = eX[g] - rival
    return out


# --------------------------------------------------------------------------- the arms
def rank_scores(name, C, g, u):
    """Score over this arm's universe; higher is better. One place, so no arm gets a private tweak."""
    rk = lambda v: pd.Series(v).rank().to_numpy()
    if name == 'alt4':            return rk(C['margin_A'][g][u]) + rk(C['hscore'][u])
    if name == 'alt4_alt2_term':  return rk(C['resid'][g][u]) + rk(C['hscore'][u])
    if name == 'alt4_plain_term': return rk(C['eA'][g][u]) + rk(C['hscore'][u])
    if name == 'alt3_published':  return rk(C['resid'][g][u]) + rk(C['hp'][g][u])
    if name == 'logfc':           return C['eA'][g][u]
    if name == 'wilcoxon':        return C['wil'][g][u]
    raise KeyError(name)


GATED = {'alt4', 'alt4_alt2_term', 'alt4_plain_term', 'alt3_published'}


def arm_universe(name, C, g):
    u = C['univ'][g]
    return u[C['gate'][u]] if name in GATED else u


# --------------------------------------------------------------------------- scoring
def score_picks(D, g, picks, C, p, rng):
    """The one scoring function every arm goes through. precision/recall on FULL counts (the field's
    specificity and completeness); enrichment and the rival margin on held-out half B."""
    m = D['sub'] == g
    groups = list(C['eB'])
    rows = []
    for r in picks:
        r = int(r)
        # Precision and recall on HALF B ONLY. Scoring them on full counts leaks: half A is inside Y and
        # every arm selected on half A, so a region picked for its half-A fragments is guaranteed to
        # carry them in Y. Measured that way the arms that rank hardest on raw counts gain most, and
        # they lose most when the selection half is removed (recall retention: logfc 0.38, wilcoxon
        # 0.32, ALT3 0.43, matched random 0.42 - the standard arms fall BELOW random, the winner's-curse
        # signature). The full-count figures are kept as clearly labelled in-sample descriptives.
        npos = int((D['B'][:, r] > 0).sum()); ntar = int((D['B'][m, r] > 0).sum())
        prec = ntar / max(npos, 1); rec = ntar / m.sum()
        npos_Y = int((D['Y'][:, r] > 0).sum()); ntar_Y = int((D['Y'][m, r] > 0).sum())
        comp = {h: C['eB'][h][r] for h in groups if h != g}
        ch = max(comp, key=comp.get)
        row = dict(list='subtype', target=g, region=r, nuclei=int(m.sum()),
                   precision=prec, recall=rec, f1=2 * prec * rec / max(prec + rec, 1e-9),
                   precision_chance=m.sum() / len(D['sub']),
                   precision_insample=ntar_Y / max(npos_Y, 1),      # full counts, LEAKY, descriptive only
                   recall_insample=ntar_Y / m.sum(),
                   moran_z_A=float(C['gate_z'][r]), moran_z_B=float(C['moran_B'][r]),
                   hound_score=float(C['hscore'][r]), hound_pred_log2=float(C['hp'][g][r]),
                   margin_A=float(C['margin_A'][g][r]),
                   obs_log2_A=float(C['eA'][g][r]), obs_log2_B=float(C['eB'][g][r]),
                   strongest_competitor=ch, competitor_log2_B=float(comp[ch]),
                   margin_log2_B=float(C['eB'][g][r] - comp[ch]),
                   penetrance_target=float((D['Y'][m, r] > 0).mean()),
                   penetrance_rest=float((D['Y'][~m, r] > 0).mean()))
        AM, names = C['AM'][g]
        if len(names) >= p['min_animals']:
            lo = max(C['rank_of'][r] - p['null_window'], 0)
            pool = C['order'][lo:C['rank_of'][r] + p['null_window']]
            nulls = rng.choice(pool, min(p['null_draws'], len(pool)), replace=False)
            s = AM[:, r]; ns = AM[:, nulls]
            row.update(n_animals=len(names), animals_enriched=float((s > 0).mean()),
                       null_animals_enriched=float((ns > 0).mean()),
                       animal_pct_vs_null=float((ns.mean(0) < s.mean()).mean()))
        else:
            row.update(n_animals=len(names), animals_enriched=np.nan,
                       null_animals_enriched=np.nan, animal_pct_vs_null=np.nan)
        rows.append(row)
    return rows


def summarise(T, arm):
    t = T[T.arm.eq(arm)]
    per = t.groupby('target')
    return dict(arm=arm, picks=len(t), subtypes=t.target.nunique(),
                f1_median=float(per.f1.median().median()),
                precision_median=float(per.precision.median().median()),
                recall_median=float(per.recall.median().median()),
                moran_z_B_median=float(per.moran_z_B.median().median()),
                moran_z_B_q25=float(t.moran_z_B.quantile(.25)),
                frac_incoherent=float((t.moran_z_B < 1).mean()),
                above_competitor=float((t.margin_log2_B > 0).mean()),
                animals_enriched=float(t.animals_enriched.mean(skipna=True)))


def paired(T, arm, ref, metric):
    """Paired by subtype on the within-subtype MEDIAN, as registered."""
    a = T[T.arm.eq(arm)].groupby('target')[metric].median()
    b = T[T.arm.eq(ref)].groupby('target')[metric].median()
    d = (a - b).dropna(); nz = d[d != 0]
    pv = float(_signed_rank(nz)[1]) if len(nz) >= 3 else float('nan')
    return dict(metric=metric, mean_diff=float(d.mean()), better=int((d > 0).sum()),
                compared=int(len(d)), nonzero=int(len(nz)), p=pv)


def adoption(T, p):
    """The registered rule, evaluated in code so it is not a judgement call.
    Adopt ALT4 over ALT3 only if it beats ALT3 on f1_median in >= 12 of 17 subtypes AND does not lose
    moran_z_B_median by more than 0.25 on the paired mean."""
    f1 = paired(T, PRIMARY, 'alt3_published', 'f1')
    mz = paired(T, PRIMARY, 'alt3_published', 'moran_z_B')
    passed = (f1['better'] >= 12) and (mz['mean_diff'] >= -0.25)
    return dict(rule='f1 better in >= 12 of 17 subtypes AND moran_z_B paired mean diff >= -0.25',
                f1=f1, moran_z_B=mz, adopted=bool(passed),
                verdict=('ADOPT ALT4 over ALT3' if passed else
                         'DO NOT ADOPT: the registered rule was not met'))


# --------------------------------------------------------------------------- run
def run(p):
    od = out_dir(p)
    if (od / 'complete.json').exists():
        return od
    od.mkdir(parents=True, exist_ok=True)
    (od / 'parameters.json').write_text(json.dumps(p, indent=1))
    assert p['_primary_metric'] == 'f1_median', 'the deciding metric was registered before this run'

    D = A3.load(p)
    sub = D['sub']
    groups = [g for g in np.unique(sub) if (sub == g).sum() >= p['min_subtype_nuclei']]
    print(f"nuclei {len(D['cid'])}, regions {D['Y'].shape[1]}, subtypes {len(groups)}", flush=True)

    MUm, pooled, hscore = hound_terms(D, groups, p)
    hp = {g: np.log2(MUm[g] / pooled) for g in groups}
    del D['LH']

    gate_z, resid_A = A3.moran_gate(D, p['knn_k'])
    gate = gate_z >= p['gate_z']
    print(f'gate: {int(gate.sum())} regions with Moran z >= {p["gate_z"]}', flush=True)

    eA = {g: A3.enrichment(D['A'], sub == g) for g in groups}
    eB = {g: A3.enrichment(D['B'], sub == g) for g in groups}
    wil, _ = BM.standard_scores(D, groups, p)

    L = D['L376']; Bf = D['B'].astype(np.float64)
    dep = Bf.sum(1); rate = Bf.sum(0) / dep.sum()
    Rr = L.residuals(Bf, dep, rate); Rr -= Rr.mean(0, keepdims=True)
    W = L.knn_weights(D['Zh'], p['knn_k'])
    moran_B = L.moran_z(Rr, W, *L.moran_constants(W))[1]
    del Bf, Rr

    tot = D['Y'].sum(0); order = np.argsort(tot)
    rank_of = np.empty_like(order); rank_of[order] = np.arange(len(order))
    C = dict(gate=gate, gate_z=gate_z, eA=eA, eB=eB, wil=wil, hp=hp, hscore=hscore,
             margin_A=margins(eA, groups), resid={g: resid_A[sub == g].mean(0) for g in groups},
             univ={g: BM.universe(D, g, p) for g in groups}, moran_B=moran_B,
             order=order, rank_of=rank_of,
             AM={g: BM.animal_matrix(D, g, D['B'], p) for g in groups})

    rows, sel = [], []
    for name in ARMS:
        for g in groups:
            u = arm_universe(name, C, g)
            if len(u) == 0:
                continue
            s = rank_scores(name, C, g, u)
            picks = u[np.argsort(-s)[:p['n_subtype']]]
            sel.append(dict(arm=name, target=g, universe=len(u), picks=len(picks)))
            rng = np.random.default_rng(p['seed'])
            rows += [dict(arm=name, **r) for r in score_picks(D, g, picks, C, p, rng)]

    T = pd.DataFrame(rows)
    T = A3.annotate(T, D['peaks'], p['flank_kb'] * 1000)
    T.to_csv(od / 'all_arms.csv', index=False)
    pd.DataFrame(sel).to_csv(od / 'selection.csv', index=False)

    # the primary arm, in ALT3's candidates.csv schema so the existing gallery code can draw it
    prim = T[T.arm.eq(PRIMARY)].drop(columns=['arm']).reset_index(drop=True)
    prim.to_csv(od / 'candidates.csv', index=False)
    prim.assign(name='subtype|' + prim.target + '|' + prim.nearest_gene)[
        ['chrom', 'start', 'end', 'name']].to_csv(od / 'candidates.bed', sep='\t', header=False, index=False)
    pd.DataFrame({'subtype': sub, 'lib': D['lib']}, index=D['cid']).to_csv(od / 'cells.csv')

    table = pd.DataFrame([summarise(T, a) for a in ARMS if a in set(T.arm)])
    table.to_csv(od / 'summary_table.csv', index=False)
    dec = adoption(T, p)
    summary = dict(primary=PRIMARY, primary_metric=p['_primary_metric'],
                   nuclei=len(D['cid']), regions=int(D['Y'].shape[1]), subtypes=len(groups),
                   gated=int(gate.sum()), fold='4 (development); fold 3 not touched',
                   table=table.set_index('arm').to_dict('index'), decision=dec,
                   paired_vs_alt3={a: {m: paired(T, a, 'alt3_published', m)
                                       for m in ('f1', 'precision', 'recall', 'moran_z_B')}
                                   for a in ARMS if a != 'alt3_published' and a in set(T.arm)})
    (od / 'summary.json').write_text(json.dumps(summary, indent=1, default=float))
    print(table.to_string(index=False), flush=True)
    print('\n' + dec['verdict'], flush=True)
    print(f"  f1       {dec['f1']['better']}/{dec['f1']['compared']} subtypes, "
          f"mean diff {dec['f1']['mean_diff']:+.4f}, p={dec['f1']['p']:.3f}", flush=True)
    print(f"  moran_zB {dec['moran_z_B']['better']}/{dec['moran_z_B']['compared']} subtypes, "
          f"mean diff {dec['moran_z_B']['mean_diff']:+.3f}, p={dec['moran_z_B']['p']:.3f}", flush=True)
    (od / 'complete.json').write_text(json.dumps({'identity': identity(p)}))
    return od

"""Candidate-ranking benchmark (config: configs/alt_benchmark.json)."""
from pathlib import Path
import hashlib, json, sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import alt3_candidates as A3

GATED = {'alt2', 'alt3', 'alt3_competitor'}          # arms whose method includes the Moran gate
ARMS = ['random', 'logfc', 'wilcoxon', 'lr_depth', 'pseudobulk_animal',
        'alt2', 'alt3', 'alt3_competitor', 'hound_only', 'oracle']


def identity(p):
    """Parameters AND the computing code, matching ALT3's convention."""
    import inspect
    code = ''.join(inspect.getsource(f) for f in (
        thin, hound_group_means, fit_binom_depth, binom_score, standard_scores, pseudobulk_scores,
        universe, animal_matrix, arm_universe, arm_score, score_picks, run))
    return hashlib.sha256(json.dumps(p, sort_keys=True).encode() + code.encode()).hexdigest()[:12]


def out_dir(p):
    return Path(p['output']) / identity(p)


# --------------------------------------------------------------------------- data helpers
def thin(X, seed, chunk):
    """Binomial halving of an integer-valued dense count block, chunked over regions to cap memory."""
    rng = np.random.default_rng(seed)
    out = np.empty_like(X)
    for s in range(0, X.shape[1], chunk):
        e = min(s + chunk, X.shape[1])
        out[:, s:e] = rng.binomial(X[:, s:e].astype(np.int32), .5)
    return out


def hound_group_means(D, groups, chunk):
    """Mean HOUND predicted rate per subtype and over all nuclei. Chunked so exp(LH) is never
    materialised whole (2,560 x 24,146 float64 is 0.5 GB)."""
    LH = D['LH']; R = LH.shape[1]
    masks = {g: D['sub'] == g for g in groups}
    MUm = {g: np.empty(R) for g in groups}; pooled = np.empty(R)
    for s in range(0, R, chunk):
        e = min(s + chunk, R)
        MU = np.exp(LH[:, s:e])
        pooled[s:e] = MU.mean(0)
        for g in groups:
            MUm[g][s:e] = MU[masks[g]].mean(0)
    return MUm, pooled


# --------------------------------------------------------------------------- standard count tests
def fit_binom_depth(Y, l, it=12, ridge=1.0):
    """Per column: binomial y ~ sigmoid(a + b l), Newton. The null model for the lr_depth arm; it does
    not depend on the subtype, so it is fitted once per chunk and reused for every group."""
    pbar = np.clip(Y.mean(0), 1e-4, 1 - 1e-4)
    a = np.log(pbar / (1 - pbar)); b = np.zeros(Y.shape[1])
    for _ in range(it):
        mu = 1 / (1 + np.exp(-(a[None] + l[:, None] * b[None])))
        w = mu * (1 - mu)
        g0 = (Y - mu).sum(0); g1 = (l[:, None] * (Y - mu)).sum(0) - ridge * b
        s0 = w.sum(0); s1 = (l[:, None] * w).sum(0); s2 = (l[:, None] ** 2 * w).sum(0) + ridge
        det = np.maximum(s0 * s2 - s1 ** 2, 1e-12)
        a = a + (s2 * g0 - s1 * g1) / det; b = b + (s0 * g1 - s1 * g0) / det
    return a, b


def binom_score(Y, x, l, a, b):
    """Efficient score z for adding the target indicator x beyond (1, log depth). Asymptotically the
    likelihood-ratio test Signac runs with test.use='LR', latent.vars=depth, but vectorised over regions.
    Signed, so the sign is the direction of the effect."""
    mu = 1 / (1 + np.exp(-(a[None] + l[:, None] * b[None])))
    w = mu * (1 - mu)
    s0 = w.sum(0); s1 = (l[:, None] * w).sum(0); s2 = (l[:, None] ** 2 * w).sum(0)
    t0 = (x[:, None] * w).sum(0); t1 = ((l * x)[:, None] * w).sum(0)
    det = np.maximum(s0 * s2 - s1 ** 2, 1e-12)
    xt = x[:, None] - ((s2 * t0 - s1 * t1) / det)[None] - l[:, None] * ((s0 * t1 - s1 * t0) / det)[None]
    return (xt * (Y - mu)).sum(0) / np.sqrt(np.maximum((xt ** 2 * w).sum(0), 1e-12))


def standard_scores(D, groups, p):
    """One chunked pass over regions giving the wilcoxon and lr_depth arms for every subtype.

    wilcoxon  rank-sum on CP10k-normalised half A, target vs rest, normal approximation with tie
              correction. This is what Seurat/Signac FindMarkers runs by default (presto). After
              per-nucleus depth normalisation the only large tie group is the zeros, so the correction
              uses that group; tests/check_alt_benchmark.py checks the z against scipy.mannwhitneyu.
    lr_depth  binomial score test for the target indicator with log ATAC depth as a covariate.
    """
    A = D['A']; n, R = A.shape
    dep = A.sum(1); med = float(np.median(dep[dep > 0]))
    l = D['L'] - D['L'].mean()
    masks = {g: (D['sub'] == g) for g in groups}
    wil = {g: np.zeros(R) for g in groups}
    lrd = {g: np.zeros(R) for g in groups}
    for s in range(0, R, p['chunk']):
        e = min(s + p['chunk'], R)
        Ac = A[:, s:e].astype(np.float64)
        Rk = rankdata(Ac / np.maximum(dep, 1)[:, None] * med, axis=0)
        nz = (Ac == 0).sum(0).astype(np.float64)
        tie = nz ** 3 - nz
        Yb = (Ac > 0).astype(np.float64)
        a, b = fit_binom_depth(Yb, l)
        for g in groups:
            m = masks[g]; n1 = int(m.sum()); n2 = n - n1
            U = Rk[m].sum(0) - n1 * (n1 + 1) / 2
            sd = np.sqrt(n1 * n2 / 12 * ((n + 1) - tie / (n * (n - 1))))
            wil[g][s:e] = (U - n1 * n2 / 2) / np.maximum(sd, 1e-12)
            lrd[g][s:e] = binom_score(Yb, m.astype(np.float64), l, a, b)
    return wil, lrd


def pseudobulk_scores(D, groups, p):
    """Per-animal pseudobulk log2 CPM, target vs the mean of the other subtypes in the SAME animal,
    then a one-sample t statistic across animals. The replicate is the demultiplexed mouse; the pool
    (DA2/DA3) is a batch, so it is never the replicate. Subtypes present in fewer than min_animals
    animals get NaN and are recorded as unrankable by this arm."""
    A = D['A']; R = A.shape[1]
    animals = sorted(pd.unique(D['animal'][pd.notna(D['animal'])]))
    PB = {}
    for a in animals:
        ma = D['animal'] == a
        for g in groups:
            m = ma & (D['sub'] == g)
            if m.sum() >= p['min_animal_target']:
                PB[(a, g)] = A[m].sum(0)
    out = {}
    for g in groups:
        deltas = []
        for a in animals:
            if (a, g) not in PB:
                continue
            rest = [PB[(a, h)] for h in groups if h != g and (a, h) in PB]
            if len(rest) < 2:
                continue
            t = PB[(a, g)]; o = np.mean(rest, 0)
            deltas.append(np.log2(t / max(t.sum(), 1) * 1e6 + 1) - np.log2(o / max(o.sum(), 1) * 1e6 + 1))
        if len(deltas) < p['min_animals']:
            out[g] = np.full(R, np.nan); continue
        Dl = np.array(deltas)
        out[g] = Dl.mean(0) / np.maximum(Dl.std(0, ddof=1) / np.sqrt(len(Dl)), 1e-9)
    return out


# --------------------------------------------------------------------------- universe and scoring
def universe(D, g, p):
    """Shared per-subtype candidate set on half A: Seurat's min.pct rule (detected in at least min_pct
    of either group) plus enough fragments for the count tests to be defined. Every arm ranks inside
    this same set, so no arm is helped or hurt by a different filter."""
    m = D['sub'] == g; A = D['A']
    pt = (A[m] > 0).mean(0); pr = (A[~m] > 0).mean(0)
    ok = ((pt >= p['min_pct']) | (pr >= p['min_pct'])) & (A.sum(0) >= p['min_fragments'])
    return np.where(ok)[0]


def animal_matrix(D, g, X, p):
    """animals x ALL regions: log2 enrichment of this subtype's nuclei inside each animal, against that
    animal's own expectation. Same formula as A3.animal_enrichment (asserted in the test); computing it
    for every region once makes each arm's picks and its matched nulls a lookup."""
    m = D['sub'] == g; rows, names = [], []
    for a in sorted(pd.unique(D['animal'][pd.notna(D['animal'])])):
        ma = D['animal'] == a; mt = ma & m
        if mt.sum() < p['min_animal_target']:
            continue
        dep = X[ma].sum(1); rate = X[ma].sum(0) / max(dep.sum(), 1e-9)
        rows.append(np.log2((X[mt].sum(0) + .5) / (dep[mt[ma]].sum() * rate + .5))); names.append(a)
    return np.array(rows).reshape(len(names), X.shape[1]), names


def arm_universe(name, C, g):
    u = C['univ'][g]
    return u[C['gate'][u]] if name in GATED else u


def arm_score(name, C, g, u):
    """Score over the arm's universe; higher is better. One place, so no arm gets a private tweak."""
    rk = lambda v: pd.Series(v).rank().to_numpy()
    if name == 'random':            return C['rng'].random(len(u))
    if name == 'logfc':             return C['eA'][g][u]
    if name == 'wilcoxon':          return C['wil'][g][u]
    if name == 'lr_depth':          return C['lrd'][g][u]
    if name == 'pseudobulk_animal': return C['pb'][g][u]
    if name == 'alt2':              return C['resid'][g][u]
    if name == 'alt3':              return rk(C['resid'][g][u]) + rk(C['hp'][g][u])
    if name == 'alt3_competitor':   return rk(C['resid'][g][u]) + rk(C['hc'][g][u])
    if name == 'hound_only':        return C['hp'][g][u]
    if name == 'oracle':            return C['eB1'][g][u]
    raise KeyError(name)


def score_picks(D, g, picks, eX_all, AM, names, C, p, rng):
    """The one scoring function every arm goes through, on whichever held-out matrix eX_all/AM describe.
    Competitor comparisons are against the strongest SINGLE other subtype, never a pooled remainder."""
    m = D['sub'] == g
    others = [h for h in eX_all if h != g]
    rows = []
    for r in picks:
        comp = {h: eX_all[h][r] for h in others}; ch = max(comp, key=comp.get)
        mc = D['sub'] == ch
        pen_t = float((D['Y'][m, r] > 0).mean()); pen_c = float((D['Y'][mc, r] > 0).mean())
        row = dict(target=g, region=int(r), obs_log2=float(eX_all[g][r]),
                   strongest_competitor=ch, competitor_log2=float(comp[ch]),
                   margin_log2=float(eX_all[g][r] - comp[ch]),
                   penetrance_target=pen_t, penetrance_competitor=pen_c,
                   penetrance_ratio=pen_t / max(pen_c, 1e-6))
        if len(names) >= p['min_animals']:
            lo = max(C['rank_of'][r] - p['null_window'], 0)
            pool = C['order'][lo:C['rank_of'][r] + p['null_window']]
            nulls = rng.choice(pool, min(p['null_draws'], len(pool)), replace=False)
            s = AM[:, r]; ns = AM[:, nulls]
            row.update(animals_enriched=float((s > 0).mean()),
                       null_animals_enriched=float((ns > 0).mean()),
                       beat_95pct_of_matched=float((ns.mean(0) < s.mean()).mean()) >= .95)
        rows.append(row)
    return rows


def aggregate(picks, arms):
    """Arm-level table. above_competitor is the pre-registered decider."""
    rows = []
    for a in arms:
        t = picks[picks.arm.eq(a)]
        if not len(t):
            continue
        s = t.dropna(subset=['animals_enriched'])
        rows.append(dict(arm=a, picks=len(t), subtypes=t.target.nunique(),
                         above_competitor=float((t.margin_log2 > 0).mean()),
                         heldout_log2=float(t.obs_log2.mean()),
                         margin_log2=float(t.margin_log2.mean()),
                         penetrance_target=float(t.penetrance_target.mean()),
                         penetrance_ratio=float(t.penetrance_ratio.median()),
                         animals_enriched=float(s.animals_enriched.mean()) if len(s) else np.nan,
                         null_animals_enriched=float(s.null_animals_enriched.mean()) if len(s) else np.nan,
                         beat_95pct_of_matched=float(s.beat_95pct_of_matched.mean()) if len(s) else np.nan))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- run
def run(p):
    od = out_dir(p)
    if (od / 'complete.json').exists():
        return od
    od.mkdir(parents=True, exist_ok=True)
    (od / 'parameters.json').write_text(json.dumps(p, indent=1))
    assert p['_primary_metric'] == 'above_competitor', 'deciding metric was registered before the run'

    D = A3.load(p)
    sub = D['sub']
    groups = [g for g in np.unique(sub) if (sub == g).sum() >= p['min_subtype_nuclei']]
    print(f"nuclei {len(D['cid'])}, regions {D['Y'].shape[1]}, subtypes {len(groups)}", flush=True)

    MUm, pooled = hound_group_means(D, groups, p['chunk'])
    del D['LH']
    hp = {g: np.log2(MUm[g] / pooled) for g in groups}
    hc = {g: np.log2(MUm[g] / np.max([MUm[h] for h in groups if h != g], 0)) for g in groups}

    gate_z, resid_A = A3.moran_gate(D, p['knn_k'])
    gate = gate_z >= p['gate_z']
    print(f'gate: {int(gate.sum())} regions with Moran z >= {p["gate_z"]}', flush=True)

    B1 = thin(D['B'], p['seed'] + 1, p['chunk'])
    eB1 = {g: A3.enrichment(B1, sub == g) for g in groups}
    B2 = D['B'] - B1
    del B1

    wil, lrd = standard_scores(D, groups, p)
    pb = pseudobulk_scores(D, groups, p)

    tot = D['Y'].sum(0); order = np.argsort(tot)
    rank_of = np.empty_like(order); rank_of[order] = np.arange(len(order))
    C = dict(R=D['Y'].shape[1], rng=np.random.default_rng(p['seed']), gate=gate,
             eA={g: A3.enrichment(D['A'], sub == g) for g in groups},
             resid={g: resid_A[sub == g].mean(0) for g in groups},
             wil=wil, lrd=lrd, pb=pb, hp=hp, hc=hc, eB1=eB1,
             univ={g: universe(D, g, p) for g in groups}, order=order, rank_of=rank_of)

    eB = {g: A3.enrichment(D['B'], sub == g) for g in groups}
    eB2 = {g: A3.enrichment(B2, sub == g) for g in groups}
    AM_B = {g: animal_matrix(D, g, D['B'], p) for g in groups}
    AM_B2 = {g: animal_matrix(D, g, B2, p) for g in groups}

    sel, rows_B, rows_B2 = [], [], []
    for name in ARMS:
        for g in groups:
            u = arm_universe(name, C, g)
            if len(u) == 0:
                continue
            s = arm_score(name, C, g, u)
            if np.all(~np.isfinite(s)):
                continue                                   # arm cannot rank this subtype (pseudobulk)
            s = np.where(np.isfinite(s), s, -np.inf)
            picks = u[np.argsort(-s)[:p['n_picks']]]
            sel.append(dict(arm=name, target=g, universe=len(u), picks=len(picks)))
            rng = np.random.default_rng(p['seed'])
            if name != 'oracle':                           # oracle selected on B1, which is inside B
                rows_B += [dict(arm=name, **r) for r in
                           score_picks(D, g, picks, eB, *AM_B[g], C, p, rng)]
            rng = np.random.default_rng(p['seed'])
            rows_B2 += [dict(arm=name, **r) for r in
                        score_picks(D, g, picks, eB2, *AM_B2[g], C, p, rng)]

    pB = pd.DataFrame(rows_B); pB2 = pd.DataFrame(rows_B2)
    pB.to_csv(od / 'picks_scored_on_B.csv', index=False)
    pB2.to_csv(od / 'picks_scored_on_B2.csv', index=False)
    pd.DataFrame(sel).to_csv(od / 'selection.csv', index=False)
    t1 = aggregate(pB, [a for a in ARMS if a != 'oracle'])
    t2 = aggregate(pB2, ARMS)
    t1.to_csv(od / 'table1_select_A_score_B.csv', index=False)
    t2.to_csv(od / 'table2_score_B2_with_ceiling.csv', index=False)

    (od / 'summary.json').write_text(json.dumps(dict(
        primary_metric=p['_primary_metric'], nuclei=len(D['cid']), regions=int(C['R']),
        subtypes=len(groups), gated=int(gate.sum()),
        table1=t1.set_index('arm').to_dict('index'), table2=t2.set_index('arm').to_dict('index')),
        indent=1, default=float))
    print(t1.to_string(index=False), flush=True)
    print(t2.to_string(index=False), flush=True)
    (od / 'complete.json').write_text(json.dumps({'identity': identity(p)}))
    return od

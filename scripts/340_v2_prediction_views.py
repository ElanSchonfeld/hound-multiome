"""Prediction views for Step 3 (config: prediction_views). Display only, never a decision metric."""
from pathlib import Path
from types import SimpleNamespace
import importlib.util, json, os, sys
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('readouts', ROOT / 'scripts/322_v2_readouts.py')
X = importlib.util.module_from_spec(spec); spec.loader.exec_module(X)
R, H, V2 = X.R, X.H, X.V2
CFG = json.loads((ROOT / 'configs/accessibility_genomic_v2.json').read_text())['prediction_views']
ARM = sys.argv[1] if len(sys.argv) > 1 else 'tower_9373'
TOP, TYPICAL, MISS, NEIGHBOURS, SEED = 2, 500, 50, 20, 42
TOPS_ONLY = len(sys.argv) > 2            # 340 ARM N: the N highest predicted picks only, no typical pick and no miss
if TOPS_ONLY:
    TOP = int(sys.argv[2])
PRIOR = 5   # fragments of Gamma prior at the region's pooled rate (amendment 2026-10-20b); sensitivity 2 and 10 in run.json
AUDIT = ROOT / 'reports/step1/atac_v1/specificity_audit'
UMAP, ATAC = AUDIT / 'joint_depth/display_umap.csv', AUDIT / 'atac.harmony_coordinates.csv'
ATAC_DROP = ['atacharmony_2']   # original LSI 3, dropped by the display recipe (133); LSI 1 was never included
# PRED_METRIC picks the statistic that RANKS regions. 'max_competitor' is the adopted one (367 kept it);
# 'auroc_fc' is the Fischer and Gillis (iScience 2021) pairing, the rank-average of per-region AUROC and
# fold change over the pooled rest. The two write to separate directories so both versions coexist.
METRIC = os.environ.get('PRED_METRIC', 'max_competitor')
assert METRIC in ('max_competitor', 'auroc_fc', 'mh', 'feasible', 'local', 'model'), METRIC
# (floor on the target's penetrance, ceiling on the strongest competitor's). Strictest rung first;
# the first rung leaving at least FEASIBLE_NEED regions is used, and which rung that was is reported.
GATE_QUANTILE, FEASIBLE_NEED = 0.01, 50      # top 1% by predicted penetrance, at least 50 regions
STRATA, DET_FLOOR = 5, 0.05      # depth quintiles, and the gate-then-rank floor adopted from 371
OUT = V2 / 'prediction_views' / (ARM if METRIC == 'max_competitor' else f'{ARM}__{METRIC}')


def mh_score(mu, G, groups, depth, n_strata=STRATA, floor=DET_FLOOR):
    """Per group, the depth-stratified MH log2 odds ratio against the strongest individual competitor,
    gated to regions whose predicted detection in the target clears `floor` (gate then rank, per 371)."""
    q = np.quantile(depth, np.linspace(0, 1, n_strata + 1)[1:-1])
    st = np.searchsorted(q, depth)
    GS = np.vstack([G[g] * (st == s) for g in range(len(groups)) for s in range(n_strata)])
    N = GS.sum(1).reshape(len(groups), n_strata)
    M = detection_tables(mu, GS, n_strata, len(groups))
    det = M.sum(1) / np.maximum(N.sum(1)[:, None], 1e-12)
    rate = M.sum(1) / np.maximum(M.sum(1).sum(1, keepdims=True), 1e-12)
    out = np.empty((len(groups), mu.shape[1]))
    for gi in range(len(groups)):
        others = [h for h in range(len(groups)) if h != gi]
        who = np.asarray(others)[rate[others].argmax(0)]
        mh, _ = mh_log2or(M, N, gi, who)
        mh[det[gi] < floor] = -np.inf
        out[gi] = mh
    return out


def predict(d, ids, which='fit'):
    """Predicted means, nuclei x fold-4 regions, rescaled to each nucleus's observed fold-4 total.
    An arm saved as a prediction file (Scooby) keeps fit and validation in separate files."""
    entry = X.RUNGS['step3_trunk'][0][ARM]
    if str(entry[0]).endswith('.npy'):
        mu = np.load(str(entry[0]).replace('mu_fit_x_fold4.npy', f'mu_{which}_x_fold4.npy')).astype(np.float64)
        assert len(mu) == len(ids), f'{which}: saved prediction has {len(mu)} rows, expected {len(ids)}'
    else:
        mu = X.predicted_mu(SimpleNamespace(d=d, ids=ids), *entry)
    total = np.asarray(d['y']['validation'][ids].sum(1), dtype=np.float64)
    return mu / np.maximum(mu.sum(1, keepdims=True), 1e-300) * total


def onehot(labels, groups):
    return np.vstack([(labels == g).astype(np.float64) for g in groups])


def specificity(P, prior=PRIOR):
    """Shrunk specificity: per region, each group's rate is the Gamma-Poisson posterior mean (count + a) / (T_g + a / p),
    with p the region's pooled rate and T_g the group's fold-4 total; log2 of each group over its strongest other group.
    P: groups x regions (counts or predicted means). Returns the specificity and the index of that competitor."""
    T = P.sum(1, keepdims=True); p = np.maximum(P.sum(0, keepdims=True) / T.sum(), 1e-12)
    rate = (P + prior) / (T + prior / p)
    spec, comp = np.empty_like(rate), np.zeros(rate.shape, int)
    for g in range(len(rate)):
        other = np.delete(np.arange(len(rate)), g)
        comp[g] = other[np.argmax(rate[other], 0)]
        spec[g] = np.log2(rate[g] / rate[comp[g], np.arange(rate.shape[1])])
    return spec, comp


def group_auc(M, G, sizes, chunk=1500):
    """Tie-corrected Mann-Whitney AUC, groups x regions, from per-nucleus values. Ranks are taken per
    region with ties averaged, so the same function serves continuous predictions and integer counts.
    Chunked over regions because the rank matrix is as large as M and M is nuclei x 24,146."""
    N = M.shape[0]
    ng = np.asarray(sizes, dtype=np.float64)[:, None]
    out = np.empty((len(sizes), M.shape[1]))
    for a in range(0, M.shape[1], chunk):
        rk = rankdata(M[:, a:a + chunk], axis=0)
        out[:, a:a + chunk] = (G @ rk - ng * (ng + 1) / 2) / np.maximum(ng * (N - ng), 1e-12)
    return out


def fold_change(P, prior=PRIOR):
    """log2 of each group's shrunk rate over the POOLED rest. This is the effect-size half of the
    Fischer and Gillis pairing, which contrasts against the rest rather than one strongest competitor."""
    T = P.sum(1, keepdims=True); p = np.maximum(P.sum(0, keepdims=True) / T.sum(), 1e-12)
    rate = (P + prior) / (T + prior / p)
    rest = (P.sum(0, keepdims=True) - P + prior) / ((T.sum() - T) + prior / p)
    return np.log2(rate / rest)


def auroc_fc_score(auc, fc):
    """Rank-average of AUROC and fold change within each group, negated so that higher is better.
    A rank average is used rather than a product because the two are on incomparable scales."""
    rk = lambda x: np.argsort(np.argsort(-x, axis=1, kind='stable'), axis=1)
    return -(rk(auc) + rk(fc)).astype(np.float64)


def detection_tables(mu, GS, n_strata, n_groups, chunk=3000):
    """Expected DETECTIONS per (group, depth stratum, region) from predicted means.
    Under Poisson a nucleus is detected with probability 1 - exp(-mu), so the expected 2x2 table is
    exact in expectation. Chunked over regions so the full probability matrix is never materialised."""
    R = mu.shape[1]
    M = np.empty((n_groups, n_strata, R))
    for a_ in range(0, R, chunk):
        P = 1.0 - np.exp(-mu[:, a_:a_ + chunk])
        M[:, :, a_:a_ + chunk] = (GS @ P).reshape(n_groups, n_strata, -1)
    return M


def mh_log2or(M, N, gi, who, prior=0.5):
    """Depth-stratified Mantel-Haenszel log2 odds ratio of detection, target against ONE competitor."""
    R = M.shape[2]
    idx = np.arange(R)
    a = M[gi] + prior                                    # (strata, regions) detected, target
    b = (N[gi][:, None] - M[gi]) + prior                 # not detected, target
    c = M[who, :, idx].T + prior                         # detected, competitor (per region)
    dd = (N[who].T - M[who, :, idx].T) + prior           # not detected, competitor
    n = a + b + c + dd
    mh = np.log2(np.maximum((a * dd / n).sum(0), 1e-300) / np.maximum((b * c / n).sum(0), 1e-300))
    w = 1.0 / (1.0 / a + 1.0 / b + 1.0 / c + 1.0 / dd)   # Woolf per-stratum precision
    lor = np.log(a * dd / (b * c))
    sw = np.maximum(w.sum(0), 1e-300)
    return mh, (w * lor).sum(0) / sw * np.sqrt(sw)


def group_detection(mu, G, sizes, chunk=3000):
    """Predicted penetrance per group and region: the mean over a group's nuclei of 1 - exp(-mu),
    which is the Poisson probability that a nucleus carries at least one fragment there."""
    out = np.empty((G.shape[0], mu.shape[1]))
    for a_ in range(0, mu.shape[1], chunk):
        out[:, a_:a_ + chunk] = G @ (1.0 - np.exp(-mu[:, a_:a_ + chunk]))
    return out / np.asarray(sizes, dtype=np.float64)[:, None]


def feasible_score(sp_pred, det, eligible, gi, quantile=GATE_QUANTILE, need=FEASIBLE_NEED):
    """Gate on ABSOLUTE predicted openness, then rank by the contrast. Constraints first."""
    others = [h for h in range(len(det)) if h != gi and eligible[h]]
    comp = det[others].max(0) if others else np.zeros(det.shape[1])
    k = max(int(round(det.shape[1] * quantile)), need)
    thresh = float(np.partition(det[gi], -k)[-k])
    ok = det[gi] >= thresh
    return np.where(ok, sp_pred[gi], -np.inf), comp, thresh, int(ok.sum())


def within_group_z(sp):
    """Standardise each group's specificity against ALL regions in that same group. The random-region
    baseline tracks group depth at +0.75, so an absolute specificity is not comparable between a
    10-nucleus and a 321-nucleus subtype, while a z computed inside the group is."""
    return (sp - sp.mean(1, keepdims=True)) / np.maximum(sp.std(1, keepdims=True), 1e-12)


def association(scores, Y, total):
    """Per program (columns of scores) and region: r across the 10 program-score deciles between the decile's mean score and
    its pooled accessibility (fragments, or predicted means, over the decile's fold-4 total). Y sparse or dense, nuclei x regions."""
    out = np.empty((scores.shape[1], Y.shape[1]))
    for k in range(scores.shape[1]):
        q = np.digitize(scores[:, k], np.quantile(scores[:, k], np.linspace(0, 1, 11)[1:-1]))
        G = sparse.csr_matrix((np.ones(len(q)), (q, np.arange(len(q)))), shape=(10, len(q)))
        P = np.asarray((G @ Y).todense()) if sparse.issparse(Y) else G @ Y
        rate = P / (G @ total)[:, None]; m = np.asarray(G @ scores[:, k]).ravel() / np.asarray(G.sum(1)).ravel()
        rc = rate - rate.mean(0); mc = m - m.mean()
        out[k] = (mc @ rc) / np.sqrt((mc ** 2).sum() * np.maximum((rc ** 2).sum(0), 1e-30))
    return out


def programs(d, fit, val, y, mu, meta, A, is_val, rng):
    """Program views: per scHPF program, the registered four regions and everything 341 draws for them."""
    scores = np.asarray(V_rep(d), dtype=np.float64); K = scores.shape[1]
    ids = np.concatenate([fit, val]); T = {k: np.asarray(y[i].sum(1), dtype=np.float64).ravel() for k, i in [('fit', fit), ('validation', val)]}
    a_pred = association(scores[fit], mu['fit'], T['fit']); a_obs = association(scores[fit], y[fit], T['fit'])
    a_pred_val = association(scores[val], mu['validation'], T['validation']); a_obs_val = association(scores[val], y[val], T['validation'])
    allT = np.concatenate([T['fit'], T['validation']])
    rows = []
    for k in range(K):
        order = np.argsort(-a_pred[k], kind='stable')
        miss = order[:MISS][np.argmin(a_obs[k, order[:MISS]])]
        pool = [r for r in order[:TYPICAL] if r not in set(order[:TOP]) | {miss}]
        for r, role in [(r, f'top pick {i + 1}') for i, r in enumerate(order[:TOP])] + [(rng.choice(pool), 'typical pick'), (miss, 'miss')]:
            rows.append(dict(program=k, role=role, region=int(r), rank=int(np.flatnonzero(order == r)[0]) + 1,
                             predicted_association=a_pred[k, r], observed_association=a_obs[k, r],
                             predicted_association_validation=a_pred_val[k, r], observed_association_validation=a_obs_val[k, r]))
    sel = pd.DataFrame(rows); regions = np.unique(sel.region); sel['column'] = np.searchsorted(regions, sel.region)
    obs = y[ids][:, regions].toarray().astype(np.float64)
    pred = np.vstack([mu['fit'][:, regions], mu['validation'][:, regions]])
    sm_all = smooth(A, obs); sm_val = np.full_like(obs, np.nan); sm_val[is_val] = smooth(A[is_val], obs[is_val])
    sc = scores[ids]; bins = []
    for k in range(K):
        q = np.digitize(sc[:, k], np.quantile(sc[:, k], np.linspace(0, 1, 11)[1:-1]))
        for _, r in sel[sel.program == k].iterrows():
            j = int(r.column)
            for b in range(10):
                m = q == b
                bins.append(dict(program=k, region=int(r.region), bin=b, score=sc[m, k].mean(), n_nuclei=int(m.sum()),
                                 observed_rate=obs[m, j].sum() / allT[m].sum() * 1e6, predicted_rate=pred[m, j].sum() / allT[m].sum() * 1e6))
    sel.to_csv(OUT / 'program_regions.csv', index=False); pd.DataFrame(bins).to_csv(OUT / 'program_bins.csv', index=False)
    np.savez_compressed(OUT / 'program_values.npz', regions=regions, observed=obs, predicted=pred, smoothed_all=sm_all,
                        smoothed_validation=sm_val, scores=sc)
    print(sel.groupby('role')[['predicted_association', 'observed_association', 'observed_association_validation']].median().round(3).to_string(), flush=True)


def V_rep(d):
    return H.representation('schpf', d)[0]


def gsum(G, Y):
    """Group sums of a sparse nuclei x regions count matrix, without densifying it."""
    return np.asarray((sparse.csr_matrix(G) @ Y).todense(), dtype=np.float64)


def smooth(coords, values):
    """Mean of each nucleus's NEIGHBOURS nearest neighbours (itself included), cosine, within the given nuclei."""
    idx = NearestNeighbors(n_neighbors=NEIGHBOURS, metric='cosine').fit(coords).kneighbors(coords, return_distance=False)
    return values[idx].mean(1)


def log_cpm(P, totals):
    return np.log2(P / totals[:, None] * 1e6 + 1)


def main():
    assert Path('/HOUND_DATA').is_dir()
    OUT.mkdir(parents=True, exist_ok=True)
    d = R.restrict(H.load(), 'primary')
    cells = d['cells']; fit, val = np.asarray(d['ids']['fit']), np.asarray(d['ids']['validation'])
    y = d['y']['validation'].tocsr()
    mu = {'fit': predict(d, fit, 'fit'), 'validation': predict(d, val, 'validation')}
    print('predicted', {k: v.shape for k, v in mu.items()}, flush=True)
    meta = cells.iloc[np.concatenate([fit, val])].copy()
    meta['split'] = ['fit'] * len(fit) + ['validation'] * len(val)

    # registered selection, from the model's fit-nuclei pseudobulk (observed data only for the 'miss')
    rng = np.random.default_rng(SEED); rows = []; sens = {}
    fm = cells.iloc[fit]
    for level, col in [('family', 'primary_family'), ('subtype', 'primary_subtype')]:
        groups = sorted(fm[col].unique()); G = onehot(fm[col].to_numpy(), groups); n = G.sum(1)
        sp_pred, _ = specificity(G @ mu['fit'])
        Yg = gsum(G, y[fit]); sp_obs, comp = specificity(Yg)
        z_obs = within_group_z(sp_obs)          # the cross-group fix, reported for both metrics
        extra, gextra = {}, {}
        if METRIC == 'auroc_fc':
            # both halves of the pairing, predicted for the ranking and observed for the readout
            auc_p = group_auc(mu['fit'], G, n); fc_p = fold_change(G @ mu['fit'])
            auc_o = group_auc(np.asarray(y[fit].todense(), dtype=np.float64), G, n); fc_o = fold_change(Yg)
            score = auroc_fc_score(auc_p, fc_p)
            extra = dict(predicted_auroc=auc_p, observed_auroc=auc_o,
                         predicted_fold_change=fc_p, observed_fold_change=fc_o)
        elif METRIC == 'model':
            # THE MODEL SELECTS. Ranked by its predicted contrast for this group against the rest,
            # ((h_g - h_rest) @ W) @ z_r, the one model statistic that is region-specific because it
            # runs through each region's own sequence embedding. 398 wrote these.
            Lm = np.load(V2 / 'model_driven/model_scores.npz')
            score = np.asarray(Lm[level], dtype=np.float64)
            assert score.shape[0] == len(groups), f'{level}: saved scores have {score.shape[0]} groups'
            det_l = group_detection(mu['fit'], G, n)
            obs_pen_l = gsum(G, (y[fit] > 0).astype(np.float64)) / n[:, None]
            extra = dict(moran_z_A=np.tile(Lm['moran_z_A'], (len(groups), 1)),
                         moran_z_B=np.tile(Lm['moran_z_B'], (len(groups), 1)),
                         predicted_penetrance=det_l, competitor_penetrance=obs_pen_l)
        elif METRIC == 'local':
            # 376 selected these WITHOUT labels: Moran's I on the scHPF kNN graph picks regions whose
            # accessibility is localised in cell-state space; the label only says which locality we want.
            L = np.load(V2 / 'local_autocorrelation/local_scores.npz')
            score = np.asarray(L[level], dtype=np.float64)
            assert score.shape[0] == len(groups), f'{level}: saved scores have {score.shape[0]} groups'
            det_l = group_detection(mu['fit'], G, n)
            obs_pen_l = gsum(G, (y[fit] > 0).astype(np.float64)) / n[:, None]
            extra = dict(moran_z_A=np.tile(L['moran_z_A'], (len(groups), 1)),
                         moran_z_B=np.tile(L['moran_z_B'], (len(groups), 1)),
                         observed_penetrance=obs_pen_l, predicted_penetrance=det_l)
        elif METRIC == 'feasible':
            det = group_detection(mu['fit'], G, n)
            obs_pen = gsum(G, (y[fit] > 0).astype(np.float64)) / n[:, None]
            elig = n >= 50
            score = np.empty_like(sp_pred); comp_pen = np.empty_like(sp_pred)
            for gj in range(len(groups)):
                score[gj], comp_pen[gj], th, nf = feasible_score(sp_pred, det, elig, gj)
                gextra[gj] = dict(gate_threshold=th, gate_quantile=GATE_QUANTILE, n_feasible=nf)
            extra = dict(predicted_penetrance=det, competitor_penetrance=comp_pen,
                         observed_penetrance=obs_pen)
        elif METRIC == 'mh':
            score = mh_score(mu['fit'], G, groups,
                             np.asarray(y[fit].sum(1), dtype=np.float64).ravel())
        else:
            score = sp_pred
        for a in (2, 10):   # sensitivity of the 'miss' choice to the prior strength
            sens.setdefault(a, []).extend(specificity(Yg, a)[0][gi][np.argsort(-score[gi], kind='stable')[:MISS]].argmin() for gi in range(len(groups)))
        for gi, g in enumerate(groups):
            order = np.argsort(-score[gi], kind='stable')
            miss = order[:MISS][np.argmin(sp_obs[gi, order[:MISS]])]
            pool = [r for r in order[:TYPICAL] if r not in set(order[:TOP]) | {miss}]
            chosen = [(r, f'top pick {i + 1}') for i, r in enumerate(order[:TOP])]
            if not TOPS_ONLY:
                chosen += [(rng.choice(pool), 'typical pick'), (miss, 'miss')]
            for r, role in chosen:
                rows.append(dict(level=level, group=g, role=role, region=int(r), rank=int(np.flatnonzero(order == r)[0]) + 1,
                                 predicted_specificity=sp_pred[gi, r], observed_specificity=sp_obs[gi, r], group_nuclei=int(n[gi]),
                                 strongest_competitor=groups[comp[gi, r]], competitor_nuclei=int(n[comp[gi, r]]),
                                 observed_specificity_z=z_obs[gi, r], ranked_by=METRIC,
                                 **{k: v[gi, r] for k, v in extra.items()}, **gextra.get(gi, {})))
    sel = pd.DataFrame(rows)
    if TOPS_ONLY:
        agree = {}
    else:
        base = sel[sel.role == 'miss']['rank'].to_numpy() - 1
        agree = {a: float(np.mean(np.asarray(v) == base)) for a, v in sens.items()}
        print('miss unchanged under prior 2 / 10:', agree, flush=True)
    manifest = pd.read_csv(H.GEN / 'peak_manifest.csv.gz').query("cache_run == 'da2_42' and eligible").set_index('cache_row')
    sel['peak'] = manifest.loc[np.asarray(d['regions']['validation'])[sel.region], 'peak'].to_numpy()
    regions = np.unique(sel.region)
    sel['column'] = np.searchsorted(regions, sel.region)

    # per-nucleus values for the selected regions
    ids = np.concatenate([fit, val])
    obs = y[ids][:, regions].toarray().astype(np.float64)
    pred = np.vstack([mu['fit'][:, regions], mu['validation'][:, regions]])
    umap = pd.read_csv(UMAP, index_col=0); atac = pd.read_csv(ATAC, index_col=0).drop(columns=ATAC_DROP)
    names = meta.index if meta.index.isin(umap.index).all() else meta['barcode']
    assert pd.Index(names).isin(umap.index).all() and pd.Index(names).isin(atac.index).all(), 'nuclei missing from the display coordinates'
    meta[['UMAP1', 'UMAP2']] = umap.loc[names].to_numpy()
    A = atac.loc[names].to_numpy()
    is_val = meta.split.eq('validation').to_numpy()
    smooth_all = smooth(A, obs)
    smooth_val = np.full_like(obs, np.nan); smooth_val[is_val] = smooth(A[is_val], obs[is_val])

    # subtype pseudobulks (CPM over each subtype's fold-4 total) and r across subtypes, raw counts only
    subtypes = sorted(cells.iloc[fit].primary_subtype.unique()); pb = []
    full_obs = {'fit + validation': y[ids], 'validation': y[val]}
    full_pred = {'fit + validation': np.vstack([mu['fit'], mu['validation']]), 'validation': mu['validation']}
    for name, mask in [('fit + validation', np.ones(len(ids), bool)), ('validation', is_val)]:
        lab = meta.primary_subtype.to_numpy()[mask]; present = [s for s in subtypes if (lab == s).any()]
        G = onehot(lab, present)
        Po, Pp = gsum(G, full_obs[name]), G @ full_pred[name]
        Lo, Lp = log_cpm(Po[:, regions], Po.sum(1)), log_cpm(Pp[:, regions], Pp.sum(1))
        tot = np.asarray(Po.sum(1)).ravel()
        for si, s in enumerate(present):
            for j, r in enumerate(regions):
                pb.append(dict(nuclei=name, subtype=s, n_nuclei=int(G[si].sum()), region=int(r), observed_log2cpm=Lo[si, j], predicted_log2cpm=Lp[si, j],
                               observed_fragments=float(Po[si, r]), subtype_total_fragments=float(tot[si])))   # how much data is behind the bar (341 draws its interval)
        rr = [np.corrcoef(Lo[:, j], Lp[:, j])[0, 1] if Lo[:, j].std() > 0 else np.nan for j in range(len(regions))]
        sel[f'r_subtypes_{"all" if name.startswith("fit") else "validation"}'] = np.asarray(rr)[sel.column]

    sel.to_csv(OUT / 'regions.csv', index=False)
    meta[['split', 'primary_family', 'primary_subtype', 'UMAP1', 'UMAP2']].assign(nucleus=list(names)).to_csv(OUT / 'nuclei.csv', index=False)
    np.savez_compressed(OUT / 'values.npz', regions=regions, observed=obs, predicted=pred, smoothed_all=smooth_all, smoothed_validation=smooth_val)
    pd.DataFrame(pb).to_csv(OUT / 'pseudobulk.csv', index=False)
    arm_dir = X.RUNGS['step3_trunk'][0][ARM][0]
    theta_sha = H.sha(arm_dir / 'theta.npy') if not str(arm_dir).endswith('.npy') else H.sha(arm_dir)
    (OUT / 'run.json').write_text(json.dumps(dict(arm=ARM, theta_sha256=theta_sha, config_registered=CFG['registered'],
                                                  fit_nuclei=len(fit), validation_nuclei=len(val), regions=len(regions), neighbours=NEIGHBOURS,
                                                  atac_coordinates=str(ATAC.relative_to(ROOT)), dropped=ATAC_DROP, seed=SEED, prior=PRIOR, miss_agreement_prior_2_10=agree), indent=2) + '\n')
    print(sel.groupby('role')[['observed_specificity', 'r_subtypes_all', 'r_subtypes_validation']].median().round(3).to_string(), flush=True)
    programs(d, fit, val, y, mu, meta, A, is_val, np.random.default_rng(SEED + 1))
    print('wrote', OUT, flush=True)


if __name__ == '__main__':
    main()

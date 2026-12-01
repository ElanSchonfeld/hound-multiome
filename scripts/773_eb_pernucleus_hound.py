"""HOUND in its per-nucleus form, combined with the empirical-Bayes precision ranker, on held-out animals."""
from pathlib import Path
import importlib.util, json, sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
import alt3_candidates as A3
import core_data, heldout_animals as HA, eb_specificity as EB

_s = importlib.util.spec_from_file_location('s772', ROOT / 'scripts/772_eb_specificity.py')
S772 = importlib.util.module_from_spec(_s); _s.loader.exec_module(S772)
_p = json.loads((ROOT / 'configs/alt5_candidates.json').read_text())
L376 = A3._import(ROOT / 'scripts/376_v2_local_autocorrelation.py', ['376', _p['arm'], str(_p['knn_k'])])
RATES = core_data.DATA / 'cross_species/hound_conditioning/stage_b_evaluation/rates'
OUT = ROOT / 'runs/EB_PERNUCLEUS_HOUND'; OUT.mkdir(parents=True, exist_ok=True)
CHUNK, K_NN = 2048, 30
rk = lambda v: pd.Series(v).rank().to_numpy()


def pernucleus(LH, Yt, t, rdep, batch, L, roll=0, shuffle=None):
    """699's per-nucleus score on the training nuclei t: drop depth and animal globally, then the Poisson score z."""
    n4 = LH.shape[1]; z = np.zeros(n4); one = np.zeros(int(t.sum()), int); LHt = LH[t]
    for a in range(0, n4, CHUNK):
        cols = (np.arange(a, min(a + CHUNK, n4)) + roll) % n4
        P = A3.drop_depth(LHt[:, cols], rdep[t], one, batch[t]).astype(np.float32)
        if shuffle is not None: P = P[shuffle]          # null: the same predictor values on the wrong nuclei
        z[a:a + CHUNK] = A3.score_z(Yt[:, a:a + CHUNK].toarray(), P, L[t])
    return z


def main():
    C = core_data.load(); S = HA.setup(C); groups, gm, fold = S['groups'], S['gm'], S['fold']
    n4 = int(C['peaks'].fold4.sum()); Y = C['counts'][:, :n4].tocsr()
    cells = C['cells']; rdep = C['design'][:, 27]; Zh = C['design'][:, :27]
    batch = cells.batch.to_numpy().astype(str); L = np.log(np.maximum(cells.atac_fragments.to_numpy(float), 1))
    LH = {m: np.log(np.maximum(np.load(RATES / f'{f}.npy').astype(np.float64), 1e-30))
          for m, f in [('HOUND', 'control_s42_e7'), ('frozen', 'frozen_borzoi_rung0')]}
    assert LH['HOUND'].shape == (len(cells), n4)

    picks, pre = [], None
    for f in range(4):
        t = fold != f; Yt = Y[t].tocsc()
        hs = {m: pernucleus(LH[m], Yt, t, rdep, batch, L) for m in LH}
        if pre is None:
            mis = pernucleus(LH['HOUND'], Yt, t, rdep, batch, L, roll=1000)
            shf = pernucleus(LH['HOUND'], Yt, t, rdep, batch, L, shuffle=np.random.default_rng(42).permutation(int(t.sum())))
            pre = dict(median_real=float(np.median(hs['HOUND'])), median_mismatched=float(np.median(mis)),
                       median_shuffled_nuclei=float(np.median(shf)), sd_shuffled_nuclei=float(shf[np.asarray(Yt.sum(0)).ravel() >= 3].std()))
            print('preflight:', pre, flush=True)
            assert abs(pre['median_shuffled_nuclei']) < .1 and pre['median_real'] > pre['median_mismatched'], pre   # amendment 1
        Rt = np.exp(LH['HOUND'][t]); pooled = Rt.mean(0)
        kG, K, tot, nG = S772.counts_by_group(Y[t], [m[t] for m in gm]); nt = int(t.sum())
        for i, g in enumerate(groups):
            k = kG[i]; rest = (K - k) / (nt - nG[i])
            u = np.flatnonzero(((k / nG[i] >= .01) | (rest >= .01)) & (tot >= 3))
            k, Ku, n = k[u], K[u], np.full(len(u), nG[i])
            prec = EB.posterior(k, Ku, EB.npmle(k, Ku)); rec = EB.posterior(k, n, EB.npmle(k, n))
            q = rec >= S772.MIN_REC

            def by_quintile(x):
                b = np.searchsorted(np.nanquantile(x, [.2, .4, .6, .8]), x); out = np.empty(len(u))
                for j in range(5):
                    s_ = b == j; out[s_] = EB.posterior(k[s_], Ku[s_], EB.npmle(k[s_], Ku[s_]))
                return out

            def ranksum(x):
                sc = np.full(len(u), -np.inf); sc[q] = rk(prec[q]) + rk(x[q]); return sc

            scalar = np.log2(np.maximum(Rt[gm[i][t]][:, u].mean(0), 1e-30) / np.maximum(pooled[u], 1e-30))
            arms = {'EB': prec,
                    'EB + scalar HOUND prior': by_quintile(scalar),
                    'EB + per-nucleus HOUND prior': by_quintile(hs['HOUND'][u]),
                    'EB x per-nucleus HOUND': ranksum(hs['HOUND'][u]),
                    'EB x per-nucleus frozen Borzoi': ranksum(hs['frozen'][u]),
                    'per-nucleus HOUND alone': hs['HOUND'][u]}
            for arm, sc in arms.items():
                picks += [dict(fold=f, arm=arm, target=g, gi=i, region=int(r)) for r in S772.take(sc, rec, u)]
        print('fold', f, 'done', flush=True)

    T = HA.score_table(S, pd.DataFrame(picks))
    # held-out spatial coherence: Moran z on the held-out nuclei's own factor graph
    T['moran_heldout'] = np.nan
    for f in range(4):
        hm = fold == f; W = L376.knn_weights(Zh[hm], K_NN); cst = L376.moran_constants(W)
        dep = np.asarray(Y[hm].sum(1)).ravel().astype(float)
        sel = T.index[T.fold == f]; regs = T.loc[sel, 'region'].to_numpy()
        X = Y[hm].tocsc()[:, regs].toarray().astype(np.float64)
        Rz = L376.residuals(X, dep, X.sum(0) / dep.sum()); Rz -= Rz.mean(0, keepdims=True)
        z = L376.moran_z(Rz, W, *cst)[1]; z[X.sum(0) < 3] = np.nan
        T.loc[sel, 'moran_heldout'] = z
    T.to_csv(OUT / 'picks.csv', index=False)

    t_ = T[T.testable == True].copy()
    for c in ['good', 'precision', 'recall']: t_[c] = t_[c].astype(float)
    t_['f1'] = 2 * t_.precision * t_.recall / np.maximum(t_.precision + t_.recall, 1e-9)
    key = ['fold', 'target', 'arm']
    U = {m: t_.groupby(key)[m].mean().unstack('arm') for m in ['precision', 'recall', 'f1', 'good']}
    U['moran_heldout'] = t_.groupby(key).moran_heldout.median().unstack('arm')
    CT = {'per-nucleus rank sum': ('EB x per-nucleus HOUND', 'EB'), 'per-nucleus prior': ('EB + per-nucleus HOUND prior', 'EB'),
          'scalar prior': ('EB + scalar HOUND prior', 'EB'), 'form': ('EB x per-nucleus HOUND', 'EB + scalar HOUND prior'),
          'training': ('EB x per-nucleus HOUND', 'EB x per-nucleus frozen Borzoi')}
    Cn = pd.DataFrame([dict(contrast=c, measure=m, **S772.paired(U[m], a_, b_)) for c, (a_, b_) in CT.items() for m in U])
    Cn.to_csv(OUT / 'contrasts.csv', index=False)
    summ = t_.groupby('arm').agg(picks=('good', 'size'), composite_pass=('good', 'sum'), precision=('precision', 'mean'),
                                 recall=('recall', 'mean'), f1=('f1', 'mean'), moran_median=('moran_heldout', 'median'),
                                 moran_q25=('moran_heldout', lambda v: v.quantile(.25)),
                                 incoherent=('moran_heldout', lambda v: (v < 1).mean()))
    g_ = lambda c, m: Cn[(Cn.contrast == c) & (Cn.measure == m)].iloc[0]
    claims = dict(carries_information=bool(g_('per-nucleus rank sum', 'moran_heldout').lo > 0 or g_('per-nucleus rank sum', 'recall').lo > 0),
                  adopt=bool(g_('per-nucleus rank sum', 'good').lo > 0))
    pd.set_option('display.width', 250)
    print('\n', summ.round(3).to_string()); print('\n', Cn.round(4).to_string()); print('\nCLAIMS:', claims)
    (OUT / 'summary.json').write_text(json.dumps(dict(preflight=pre, summary=summ.reset_index().to_dict('records'),
        contrasts=Cn.to_dict('records'), claims=claims), indent=2, default=float) + '\n')


if __name__ == '__main__':
    main()

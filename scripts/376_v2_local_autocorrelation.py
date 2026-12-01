"""Label-free candidate selection: is a region LOCALISED in cell-state space? (config: local_autocorrelation)."""
from pathlib import Path
import importlib.util, sys
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
ARM = sys.argv[1] if len(sys.argv) > 1 else 'tower_18746'
K = int(sys.argv[2]) if len(sys.argv) > 2 else 30
SEED, GATE_Z, CHUNK = 42, 2.0, 2000


def _import(path, argv):
    keep = sys.argv; sys.argv = argv
    try:
        sp = importlib.util.spec_from_file_location(path.stem, path)
        m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    finally:
        sys.argv = keep
    return m


V = _import(ROOT / 'scripts/340_v2_prediction_views.py', ['340', ARM])
OUT = V.V2 / 'local_autocorrelation'


def knn_weights(Zh, k):
    """Row-normalised symmetric kNN adjacency on the cell-state embedding."""
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Zh)
    idx = nn.kneighbors(Zh, return_distance=False)[:, 1:]
    n = len(Zh)
    rows = np.repeat(np.arange(n), k)
    W = sparse.csr_matrix((np.ones(n * k), (rows, idx.ravel())), shape=(n, n))
    W = ((W + W.T) > 0).astype(np.float64)                 # symmetric, binary
    return W.multiply(1.0 / np.maximum(W.sum(1), 1)).tocsr()


def moran_constants(W):
    """S0, S1, S2 of the weight matrix, for the randomisation variance of Moran's I."""
    S0 = float(W.sum())
    Wd = W + W.T
    S1 = 0.5 * float(Wd.multiply(Wd).sum())
    rs = np.asarray(W.sum(1)).ravel(); cs = np.asarray(W.sum(0)).ravel()
    S2 = float(((rs + cs) ** 2).sum())
    return S0, S1, S2


def moran_z(Xc, W, S0, S1, S2, chunk=CHUNK):
    """Moran's I and its randomisation z, per column of an ALREADY CENTRED matrix."""
    n = Xc.shape[0]
    I = np.empty(Xc.shape[1]); b2 = np.empty(Xc.shape[1])
    for a in range(0, Xc.shape[1], chunk):
        x = Xc[:, a:a + chunk]
        den = np.maximum((x ** 2).sum(0), 1e-12)
        I[a:a + chunk] = (n / S0) * (x * (W @ x)).sum(0) / den
        b2[a:a + chunk] = n * (x ** 4).sum(0) / den ** 2
    EI = -1.0 / (n - 1)
    A = n * ((n ** 2 - 3 * n + 3) * S1 - n * S2 + 3 * S0 ** 2)
    B = b2 * ((n ** 2 - n) * S1 - 2 * n * S2 + 6 * S0 ** 2)
    VI = (A - B) / ((n - 1) * (n - 2) * (n - 3) * S0 ** 2) - EI ** 2
    return I, (I - EI) / np.sqrt(np.maximum(VI, 1e-12))


def residuals(Y, depth, rate):
    """Poisson Pearson residuals: depth removed from the EXPECTED value, not stratified away."""
    E = np.outer(depth, rate)
    return (Y - E) / np.sqrt(np.maximum(E, 1e-9))


def main():
    assert Path('/HOUND_DATA').is_dir(), 'external volume not mounted'
    OUT.mkdir(parents=True, exist_ok=True)
    d = V.R.restrict(V.H.load(), 'primary'); fit = np.asarray(d['ids']['fit'])
    y = d['y']['validation'].tocsr()[fit]
    sub = d['cells'].iloc[fit].primary_subtype.to_numpy()
    fam = np.array([s.split(':')[0] for s in sub])
    Zh = np.asarray(V.R.design('schpf', 'intact', d)['h'], dtype=np.float64)[fit][:, :27]
    mu = np.asarray(V.predict(d, fit, 'fit'), dtype=np.float64)

    rng = np.random.default_rng(SEED)
    half = y.copy(); half.data = rng.binomial(half.data, .5)
    A = np.asarray(half.todense(), dtype=np.float64)
    B = np.asarray((y - half).todense(), dtype=np.float64); del half

    W = knn_weights(Zh, K); S0, S1, S2 = moran_constants(W)
    print(f'kNN graph on 27 scHPF factors, k={K}: {int(W.nnz)} edges', flush=True)

    out = {}
    for tag, M in [('A', A), ('B', B), ('pred', mu)]:
        dep = M.sum(1); rate = M.sum(0) / max(dep.sum(), 1e-9)
        Rz = residuals(M, dep, rate)
        Rc = Rz - Rz.mean(0, keepdims=True)
        I, z = moran_z(Rc, W, S0, S1, S2)
        out[f'moran_I_{tag}'] = I; out[f'moran_z_{tag}'] = z; out[f'resid_{tag}'] = Rc
        print(f'{tag}: Moran z  median {np.median(z):+.2f}  p99 {np.quantile(z,.99):+.2f}  '
              f'fraction >= {GATE_Z}: {(z>=GATE_Z).mean():.1%}', flush=True)

    rows, scores = [], {}
    for level, lab in [('family', fam), ('subtype', sub)]:
        groups = sorted(set(lab))
        S = np.full((len(groups), A.shape[1]), -np.inf)
        for gi, g in enumerate(groups):
            m = lab == g
            meanA = out['resid_A'][m].mean(0)
            gate = out['moran_z_A'] >= GATE_Z
            S[gi] = np.where(gate, meanA, -np.inf)
            top = np.argsort(-S[gi])[:6]
            top = top[np.isfinite(S[gi][top])]
            hit = (np.asarray(y.todense()) > 0)
            for r_ in top:
                comp = pd.Series(lab[np.argsort(-out['resid_A'][:, r_])[:int(m.sum())]]).value_counts(normalize=True)
                rows.append(dict(level=level, group=g, region=int(r_), nuclei=int(m.sum()),
                                 moran_z_A=out['moran_z_A'][r_], moran_z_B=out['moran_z_B'][r_],
                                 moran_z_pred=out['moran_z_pred'][r_],
                                 mean_resid_A=meanA[r_], mean_resid_B=out['resid_B'][m, r_].mean(),
                                 penetrance=float(hit[m, r_].mean()),
                                 top_nuclei_in_target=float(comp.get(g, 0.0)),
                                 dominant_label=comp.index[0], dominant_frac=float(comp.iloc[0])))
        scores[level] = S
        print(f'{level}: gated regions {int((out["moran_z_A"]>=GATE_Z).sum())}', flush=True)

    np.savez_compressed(OUT / 'local_scores.npz', family=scores['family'], subtype=scores['subtype'],
                        moran_z_A=out['moran_z_A'], moran_z_B=out['moran_z_B'], moran_z_pred=out['moran_z_pred'])
    t = pd.DataFrame(rows); t.to_csv(OUT / 'regions.csv', index=False)
    pd.set_option('display.width', 240)
    print('\n=== does localisation REPLICATE on half B? ===')
    gated = out['moran_z_A'] >= GATE_Z
    print(f'  gated on A: {gated.sum()} regions; of those, {(out["moran_z_B"][gated]>=GATE_Z).mean():.1%} also clear z>=2 on B')
    print(f'  correlation of Moran z between halves: {np.corrcoef(out["moran_z_A"],out["moran_z_B"])[0,1]:+.3f}')
    print(f'  correlation of MODEL Moran z with observed half B: {np.corrcoef(out["moran_z_pred"],out["moran_z_B"])[0,1]:+.3f}')
    print('\n=== per subtype: the top pick ===')
    s = t[t.level == 'subtype'].sort_values(['group', 'mean_resid_A'], ascending=[True, False]).groupby('group').head(1)
    print(s[['group', 'nuclei', 'region', 'moran_z_A', 'moran_z_B', 'mean_resid_A', 'mean_resid_B',
             'penetrance', 'top_nuclei_in_target', 'dominant_label']].round(3).to_string(index=False))
    t.groupby('level').size().to_frame('rows').to_csv(OUT / 'summary.csv')


if __name__ == '__main__':
    main()

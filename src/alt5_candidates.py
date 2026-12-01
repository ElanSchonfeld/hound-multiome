"""ALT5: rank with everything HOUND can say, not a scalar summary of it."""
from pathlib import Path
import hashlib, json, sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import alt3_candidates as A3
import alt_benchmark as BM
import alt4_candidates as A4

PRIMARY = 'alt5'
ARMS = ['alt5', 'alt5_hound_only', 'alt5_beta_geometry', 'alt5_hound_f1', 'alt5_jeffreys',
        'alt4_margin_term', 'alt4_alt2_term', 'alt3_published', 'logfc', 'wilcoxon']
GATED = {'alt5', 'alt5_hound_only', 'alt5_beta_geometry', 'alt5_hound_f1', 'alt5_jeffreys',
         'alt4_margin_term', 'alt4_alt2_term', 'alt3_published'}
METRICS = ['precision', 'recall', 'f1', 'moran_z_B']


def identity(p):
    import inspect
    code = ''.join(inspect.getsource(f) for f in (rank_scores, adoption, run)) + \
           ''.join(inspect.getsource(f) for f in (A4.hound_predicted, A4.jeffreys_lb, A4.score_picks))
    return hashlib.sha256(json.dumps(p, sort_keys=True).encode() + code.encode()).hexdigest()[:12]


def out_dir(p):
    return Path(p['output']) / identity(p)


def rank_scores(name, C, g, u):
    """Score over this arm's universe; higher is better. One place, so no arm gets a private tweak."""
    rk = lambda v: pd.Series(v).rank().to_numpy()
    H = C['H']
    if name == 'alt5':              return rk(H['precision'][g][u]) + rk(C['hscore'][u])
    if name == 'alt5_hound_only':   return H['precision'][g][u]
    if name == 'alt5_beta_geometry': return rk(H['beta_align'][g][u]) + rk(C['hscore'][u])
    if name == 'alt5_hound_f1':     return rk(H['f1'][g][u]) + rk(C['hscore'][u])
    if name == 'alt5_jeffreys':     return rk(C['jlb'][g][u]) + rk(C['hscore'][u])
    if name == 'alt4_margin_term':  return rk(C['margin_A'][g][u]) + rk(C['hscore'][u])
    if name == 'alt4_alt2_term':    return rk(C['resid'][g][u]) + rk(C['hscore'][u])
    if name == 'alt3_published':    return rk(C['resid'][g][u]) + rk(C['hp'][g][u])
    if name == 'logfc':             return C['eA'][g][u]
    if name == 'wilcoxon':          return C['wil'][g][u]
    raise KeyError(name)


def adoption(T, arm='alt5', ref='alt3_published', need=12):
    """Registered rule: wins on ALL FOUR metrics, each in at least `need` of the compared subtypes.
    Evaluated in code so it is not a judgement call."""
    res = {m: A4.paired(T, arm, ref, m) for m in METRICS}
    failed = [m for m in METRICS if res[m]['better'] < need]
    return dict(rule=f'better than {ref} in >= {need} subtypes on ALL of ' + ', '.join(METRICS),
                per_metric=res, failed=failed, adopted=not failed,
                verdict=(f'ADOPT {arm}: wins on all four'
                         if not failed else
                         f'DO NOT ADOPT {arm}: failed on ' + ', '.join(failed)))


def run(p):
    od = out_dir(p)
    if (od / 'complete.json').exists():
        return od
    od.mkdir(parents=True, exist_ok=True)
    (od / 'parameters.json').write_text(json.dumps(p, indent=1))
    assert p['_primary_metric'] == 'all_four', 'the deciding rule was registered before this run'

    D = A3.load(p)
    sub = D['sub']
    groups = [g for g in np.unique(sub) if (sub == g).sum() >= p['min_subtype_nuclei']]
    print(f"nuclei {len(D['cid'])}, regions {D['Y'].shape[1]}, subtypes {len(groups)}", flush=True)

    H = A4.hound_predicted(D, groups, p)
    print(f"beta recovered from the rates, R2 = {H['beta_r2']:.6f} "
          f"(1.0 means the rates are exactly linear in h, as the model defines them)", flush=True)
    MUm, pooled, hscore = A4.hound_terms(D, groups, p)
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
    C = dict(gate=gate, gate_z=gate_z, eA=eA, eB=eB, wil=wil, hp=hp, hscore=hscore, H=H,
             jlb=A4.jeffreys_lb(D, groups, 'A', p['jeffreys_z']),
             margin_A=A4.margins(eA, groups),
             resid={g: resid_A[sub == g].mean(0) for g in groups},
             univ={g: BM.universe(D, g, p) for g in groups}, moran_B=moran_B,
             order=order, rank_of=rank_of,
             AM={g: BM.animal_matrix(D, g, D['B'], p) for g in groups})

    rows, sel = [], []
    for name in ARMS:
        for g in groups:
            u = C['univ'][g]
            if name in GATED:
                u = u[gate[u]]
            if len(u) == 0:
                continue
            s = rank_scores(name, C, g, u)
            picks = u[np.argsort(-s)[:p['n_subtype']]]
            sel.append(dict(arm=name, target=g, universe=len(u), picks=len(picks)))
            rng = np.random.default_rng(p['seed'])
            rows += [dict(arm=name, **r) for r in A4.score_picks(D, g, picks, C, p, rng)]

    T = pd.DataFrame(rows)
    T = A3.annotate(T, D['peaks'], p['flank_kb'] * 1000)
    # pre-specified secondary readout: hit rate on the 434 known-specific peaks
    inv = pd.read_csv(ROOT / 'runs/ALT_BENCHMARK/specific_peaks_inventory.csv')
    spec = set(zip(inv.target, inv.region))
    T['is_known_specific'] = [(g, r) in spec for g, r in zip(T.target, T.region)]
    T.to_csv(od / 'all_arms.csv', index=False)
    pd.DataFrame(sel).to_csv(od / 'selection.csv', index=False)

    prim = T[T.arm.eq(PRIMARY)].drop(columns=['arm']).reset_index(drop=True)
    prim.to_csv(od / 'candidates.csv', index=False)
    pd.DataFrame({'subtype': sub, 'lib': D['lib']}, index=D['cid']).to_csv(od / 'cells.csv')

    table = pd.DataFrame([{**A4.summarise(T, a),
                           'known_specific_rate': float(T[T.arm.eq(a)].is_known_specific.mean())}
                          for a in ARMS if a in set(T.arm)])
    table.to_csv(od / 'summary_table.csv', index=False)
    dec = adoption(T)
    (od / 'summary.json').write_text(json.dumps(dict(
        primary=PRIMARY, rule=p['_primary_metric'], beta_r2=H['beta_r2'],
        nuclei=len(D['cid']), subtypes=len(groups), gated=int(gate.sum()),
        fold='4 (development); fold 3 not touched',
        table=table.set_index('arm').to_dict('index'), decision=dec,
        paired_vs_alt3={a: {m: A4.paired(T, a, 'alt3_published', m) for m in METRICS}
                        for a in ARMS if a != 'alt3_published' and a in set(T.arm)}),
        indent=1, default=float))
    print(table.round(4).to_string(index=False), flush=True)
    print('\n' + dec['verdict'], flush=True)
    for m, d in dec['per_metric'].items():
        print(f"  {m:12s} {d['mean_diff']:+8.4f}  better in {d['better']:2d}/{d['compared']:2d}  "
              f"p={d['p']:.4f}", flush=True)
    (od / 'complete.json').write_text(json.dumps({'identity': identity(p)}))
    return od

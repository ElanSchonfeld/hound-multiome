"""V2 readouts."""
from pathlib import Path
import importlib.util, json, sys
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('rung0', ROOT / 'scripts/320_v2_rung0.py')
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
H = R.H
CFG = R.CFG
V2 = R.OUT.parent
NEIGHBOURHOOD, MIN_SUBTYPE_FOR_NEIGHBOURHOODS = 20, 40
NOMINATION_MIN_CELLS, SPEC_THRESHOLD, MIN_TARGET_FRAGMENTS, CPM_PSEUDO = 100, 1.0, 10, 1.0
MIN_SELECTIVE = 20   # a group needs this many half-A selective regions to be scored
DRAWS, BLOCK_SEED = 1000, 42
# rung: {arm label: (arm directory, representation, DNA rows)}, plus paired comparisons (model, reference)
_REF = None
def ref_design(name):
    global _REF
    if _REF is None:
        spec = importlib.util.spec_from_file_location('refs', ROOT / 'scripts/328_v2_baseline_references.py')
        _REF = importlib.util.module_from_spec(spec); spec.loader.exec_module(_REF)
    return lambda d: _REF.design(name, d)
std = lambda a: (lambda d: R.design(R.ARMS[a][0], R.ARMS[a][1], d))
RUNGS = {'rung0': ({**{a: (V2 / 'rung0' / a, std(a)) for a in ['schpf', 'depth', 'subtype', 'schpf_permuted']},
                    **{a: (V2 / 'rung0' / a, ref_design(a)) for a in ['family', 'technical_depth', 'no_cell']}},
                   [('schpf', 'depth'), ('schpf', 'schpf_permuted'), ('schpf', 'subtype'), ('schpf', 'family'),
                    ('schpf', 'technical_depth'), ('depth', 'technical_depth')]),
         'rung1': ({'schpf': (V2 / 'rung0' / 'schpf', std('schpf')),
                    **{f'schpf_lam{l}': (V2 / 'rung1' / f'schpf_lam{l}', std('schpf')) for l in (3, 10, 30)}},
                   [(f'schpf_lam{l}', 'schpf') for l in (3, 10, 30)])}
_WHITEN = None
def adapted_z(run):
    """Fold-4 features re-extracted by an adapted trunk, through the baseline's whitening (as 325's score)."""
    def z(d):
        global _WHITEN
        if _WHITEN is None:
            feats = np.load(H.GEN.parent / 'features/da2_42.npy', mmap_mode='r')
            ztr = np.asarray(feats[d['regions']['train']], dtype=np.float64)
            mean, std = ztr.mean(0), ztr.std(0); std[std < 1e-8] = np.inf
            w, V = np.linalg.eigh(np.cov((ztr - mean) / std, rowvar=False, bias=True)); del ztr
            w, V = w[::-1], V[:, ::-1]; keep = w >= H.CFG['dna_projection']['min_eigenvalue_fraction'] * w[0]
            _WHITEN = (mean, std, V[:, keep] / np.sqrt(w[keep]))
            check = ((np.asarray(feats[d['regions']['validation']], dtype=np.float64) - mean) / std) @ _WHITEN[2]
            assert np.allclose(check, d['z']['validation'], atol=1e-4), 'whitening does not reproduce the frozen fold-4 features'
        mean, std, P = _WHITEN
        return ((np.load(V2 / run / 'fold4_features.npy').astype(np.float64) - mean) / std) @ P
    return z
PILOT = 'trunk_pilot_w2000_lr0.0003_acc4_clip1.0_wu50'
RUNGS['step3_trunk'] = ({'schpf': (V2 / 'rung0' / 'schpf', std('schpf')),
                         'trunk_2000': (V2 / PILOT / 'adapted', std('schpf'), adapted_z(PILOT)),
                         'trunk_4000': (V2 / f'{PILOT}_ext2000' / 'adapted', std('schpf'), adapted_z(f'{PILOT}_ext2000')),
                         'trunk_8000': (V2 / f'{PILOT}_ext2000_ext4000' / 'adapted', std('schpf'), adapted_z(f'{PILOT}_ext2000_ext4000')),
                         'trunk_9373': (V2 / f'{PILOT}_ext2000_ext4000_ext1373' / 'adapted', std('schpf'), adapted_z(f'{PILOT}_ext2000_ext4000_ext1373')),
                         'trunk_18746': (V2 / f'{PILOT}_ext2000_ext4000_ext1373_rep9373' / 'adapted', std('schpf'), adapted_z(f'{PILOT}_ext2000_ext4000_ext1373_rep9373')),
                         'trunk_28119': (V2 / f'{PILOT}_ext2000_ext4000_ext1373_rep9373_rep9373' / 'adapted', std('schpf'), adapted_z(f'{PILOT}_ext2000_ext4000_ext1373_rep9373_rep9373')),
                         'scooby': (V2 / 'scooby_package_cellsall_passes1' / 'mu_fit_x_fold4.npy', None),
                         # the 10-pass run (2026-10-22): the 1-pass arm above is an UNTRAINED decoder at

                         'scooby_pass10': (V2 / 'scooby_package_cellsall_passes10' / 'mu_fit_x_fold4.npy', None)},
                        [('trunk_2000', 'schpf'), ('trunk_4000', 'schpf'), ('trunk_8000', 'schpf'), ('trunk_9373', 'schpf'), ('trunk_18746', 'schpf'), ('trunk_28119', 'schpf'),
                         ('trunk_4000', 'trunk_2000'), ('trunk_8000', 'trunk_4000'), ('trunk_9373', 'trunk_8000'), ('trunk_18746', 'trunk_9373'), ('trunk_28119', 'trunk_18746'),
                         ('scooby', 'schpf'), ('scooby', 'trunk_9373'),
                         ('scooby_pass10', 'schpf'), ('scooby_pass10', 'trunk_18746')])
TOWER = 'trunk_tower_lr0.0003_acc4_clip1.0_wu50_ordered'   # 325 --tower: pass 1 replayed with convolution-tower adapters too
if (V2 / TOWER / 'adapted' / 'complete.json').exists():
    RUNGS['step3_trunk'][0]['tower_9373'] = (V2 / TOWER / 'adapted', std('schpf'), adapted_z(TOWER))
    RUNGS['step3_trunk'][1].extend([('tower_9373', 'schpf'), ('tower_9373', 'trunk_9373'), ('tower_9373', 'trunk_28119'), ('trunk_28119', 'trunk_9373')])
TOWER2 = TOWER + '_rep9373'   # 325 --tower --extend 9373 --repeat: a second pass with tower adapters (2026-10-20)
if (V2 / TOWER2 / 'adapted' / 'complete.json').exists():
    RUNGS['step3_trunk'][0]['tower_18746'] = (V2 / TOWER2 / 'adapted', std('schpf'), adapted_z(TOWER2))
    RUNGS['step3_trunk'][1].extend([('tower_18746', 'schpf'), ('tower_18746', 'tower_9373'), ('tower_18746', 'trunk_18746'), ('tower_18746', 'trunk_28119')])
TOWER3 = TOWER2 + '_rep9373'   # a third pass with tower adapters (2026-10-20; stopping rule in the config)
if (V2 / TOWER3 / 'adapted' / 'complete.json').exists():
    RUNGS['step3_trunk'][0]['tower_28119'] = (V2 / TOWER3 / 'adapted', std('schpf'), adapted_z(TOWER3))
    RUNGS['step3_trunk'][1].extend([('tower_28119', 'schpf'), ('tower_28119', 'tower_18746'), ('tower_28119', 'trunk_28119')])


def membership(labels, sel):
    """Group-by-cell summing matrix over the selected cells; columns index all evaluated cells."""
    u, inv = np.unique(labels[sel], return_inverse=True)
    return u, sparse.csr_matrix((np.ones(len(inv)), (inv, np.flatnonzero(sel))), shape=(len(u), len(labels)))


def neighbourhoods(d, ids, sub):
    pcs = np.load(H.GEN / 'pooled/pca.npy')[ids]
    lab = np.full(len(ids), '', object)
    for s in np.unique(sub):
        m = np.flatnonzero(sub == s)
        if len(m) < MIN_SUBTYPE_FOR_NEIGHBOURHOODS:
            continue
        k = len(m) // NEIGHBOURHOOD
        km = KMeans(k, n_init=10, random_state=42).fit_predict(pcs[m])
        lab[m] = [f'{s}|{j}' for j in km]
    return lab


def within_center(a, group_subtype):
    a = a.copy()
    for s in np.unique(group_subtype):
        m = group_subtype == s
        a[m] -= a[m].mean(0, keepdims=True)
    return a


def log_cpm(v):
    v = np.asarray(v, np.float64).ravel()
    return np.log1p(v / v.sum() * 1e6)[None, :]


class Evaluation:
    """Everything that does not depend on the arm: groupings, observed transforms, thinning halves."""

    def __init__(self):
        d = R.restrict(H.load(), 'primary'); self.d = d
        ids = d['ids']['fit']; self.ids = ids
        meta = d['cells'].iloc[ids]; sub = meta.primary_subtype.to_numpy(); fam = meta.primary_family.to_numpy()
        manifest = pd.read_csv(H.GEN / 'peak_manifest.csv.gz').query("cache_run == 'da2_42' and eligible").set_index('cache_row')
        _, self.block = np.unique(manifest.loc[d['regions']['validation'], 'window_id'].to_numpy(), return_inverse=True)
        self.rpb = np.bincount(self.block).astype(float)
        y = d['y']['validation'][ids].tocsr().astype(np.int64)
        nb = neighbourhoods(d, ids, sub); keep_nb = nb != ''
        self.levels = {}
        for level, labels, rows in [('between_family', fam, None), ('between_subtype', sub, None), ('within_subtype', nb, keep_nb)]:
            u, G = membership(labels, np.ones(len(ids), bool) if rows is None else rows)
            gsub = np.array([x.split('|')[0] for x in u]) if level == 'within_subtype' else None
            self.levels[level] = dict(G=G, groups=u, group_subtype=gsub)
        self.y = y
        self.halves = []
        for seed in R.THIN_SEEDS:
            h = y.copy(); h.data = np.random.default_rng(seed).binomial(h.data, 0.5); self.halves.append(h)
        for level, L in self.levels.items():
            Y = np.asarray((L['G'] @ y).todense()); L['T'], L['p'] = R.margins(Y)
            L['O'] = self.transform(level, R.residuals(Y, L['T'], L['p']))
            hb = []
            for h in self.halves:
                A = np.asarray((L['G'] @ h).todense()); B = Y - A
                hb.append(R.sums(self.transform(level, R.residuals(A, *R.margins(A))), self.transform(level, R.residuals(B, *R.margins(B))), self.block)[0])
            L['half_block'] = np.stack(hb); L['n_block'] = self.rpb * Y.shape[0]
        tot = np.asarray(y.sum(0)).ravel()
        seq = dict(O=log_cpm(tot), n_block=self.rpb)
        seq['half_block'] = np.stack([R.sums(log_cpm(np.asarray(h.sum(0)).ravel()), log_cpm(tot - np.asarray(h.sum(0)).ravel()), self.block)[0] for h in self.halves])
        self.seq = seq
        # nomination groups and half-A truth / half-B oracle
        counts = pd.Series(sub).value_counts()
        nom = {'family': (fam, sorted(set(fam))), 'subtype': (sub, sorted(counts[counts >= NOMINATION_MIN_CELLS].index))}
        self.nom = {}
        A, B = self.halves[0], y - self.halves[0]
        for level, (labels, groups) in nom.items():
            G = sparse.csr_matrix(np.vstack([(labels == g).astype(float) for g in groups]))
            PA, PB = np.asarray((G @ A).todense()), np.asarray((G @ B).todense())
            sA, sB = self.specificity(PA), self.specificity(PB)
            truth = (sA >= SPEC_THRESHOLD) & (PA >= MIN_TARGET_FRAGMENTS)
            self.nom[level] = dict(G=G, groups=groups, truth=truth, oracle=sB)

    def transform(self, level, a):
        return within_center(a, self.levels[level]['group_subtype']) if level == 'within_subtype' else a

    @staticmethod
    def specificity(P):
        cpm = P / P.sum(1, keepdims=True) * 1e6
        out = np.empty_like(cpm)
        for g in range(len(cpm)):
            out[g] = np.log2((cpm[g] + CPM_PSEUDO) / (np.delete(cpm, g, 0).max(0) + CPM_PSEUDO))
        return out


def predicted_mu(E, arm_dir, design_fn, z_fn=None):
    """Predicted means, fit cells x fold-4 regions, for a head arm (or a saved prediction file, e.g. Scooby 334)."""
    if arm_dir.suffix == '.npy':
        return np.load(arm_dir).astype(np.float64)
    done = json.loads((arm_dir / 'complete.json').read_text())
    theta = np.load(arm_dir / 'theta.npy'); assert H.sha(arm_dir / 'theta.npy') == done['theta_sha256']
    x = design_fn(E.d); z = (z_fn(E.d) if z_fn else E.d['z']['validation'])[x['perm']['validation']].astype(np.float64)
    return R.predict(theta, done['k'], z.shape[1], x['h'][E.ids], x['offset'][E.ids], z)


def arm_stats(E, arm_dir, design_fn, z_fn=None):
    mu = predicted_mu(E, arm_dir, design_fn, z_fn)
    out = {'sequence_only': R.sums(E.seq['O'], log_cpm(mu.sum(0)), E.block)[0]}
    for level, L in E.levels.items():
        P = L['G'] @ mu
        out[level] = R.sums(L['O'], E.transform(level, R.residuals(P, L['T'], L['p'], prediction=True)), E.block)[0]
    nom = {level: E.specificity(np.asarray(N['G'] @ mu)) for level, N in E.nom.items()}
    return out, nom


def profile(E, stats, comparisons):
    rng = np.random.default_rng(BLOCK_SEED); nb = len(E.rpb)
    wb = np.stack([np.bincount(rng.integers(0, nb, nb), minlength=nb) for _ in range(DRAWS)]).astype(float)
    rows, comps = [], []
    for level in ['sequence_only', 'between_family', 'between_subtype', 'within_subtype']:
        L = E.seq if level == 'sequence_only' else E.levels[level]
        n = L['n_block']
        ceil = float(R.ceiling_of(R.r_from(L['half_block'].sum(1), n.sum()).mean()))
        cb = R.ceiling_of(np.mean([R.r_from(wb @ h, wb @ n) for h in L['half_block']], 0))
        draws = {}
        for arm, s in stats.items():
            r = float(R.r_from(s[level].sum(0), n.sum())); rb = R.r_from(wb @ s[level], wb @ n); draws[arm] = rb / cb
            rows.append(dict(level=level, arm=arm, groups=1 if level == 'sequence_only' else len(L['groups']), r=r, ceiling=ceil,
                             fraction=r / ceil, ci_low=float(np.quantile(rb / cb, .025)), ci_high=float(np.quantile(rb / cb, .975))))
        for a, b in comparisons:
            dd = draws[a] - draws[b]; point = rows[[i for i, r in enumerate(rows) if r['level'] == level and r['arm'] == a][0]]['fraction'] - \
                rows[[i for i, r in enumerate(rows) if r['level'] == level and r['arm'] == b][0]]['fraction']
            comps.append(dict(level=level, model=a, reference=b, difference=point, ci_low=float(np.quantile(dd, .025)), ci_high=float(np.quantile(dd, .975))))
    return pd.DataFrame(rows), pd.DataFrame(comps)


def nomination(E, noms, comparisons):
    rng = np.random.default_rng(BLOCK_SEED); nb = len(E.rpb)
    wbs = [np.bincount(rng.integers(0, nb, nb), minlength=nb)[E.block].astype(float) for _ in range(DRAWS)]
    rows, comps = [], []
    for level, N in E.nom.items():
        lifts = {arm: [] for arm in noms}
        for gi, g in enumerate(N['groups']):
            t = N['truth'][gi]
            if t.sum() < MIN_SELECTIVE:
                continue
            apo = average_precision_score(t, N['oracle'][gi]); prev = t.mean()
            boot_prev = [np.average(t, weights=w) for w in wbs]
            boot_apo = [average_precision_score(t, N['oracle'][gi], sample_weight=w) for w in wbs]
            for arm, s in noms.items():
                ap = average_precision_score(t, s[level][gi]); lf = (ap - prev) / (apo - prev)
                lifts[arm].append([(average_precision_score(t, s[level][gi], sample_weight=w) - bp) / (bo - bp)
                                   for w, bp, bo in zip(wbs, boot_prev, boot_apo)])
                rows.append(dict(level=level, group=g, arm=arm, selective_regions=int(t.sum()), prevalence=float(t.mean()),
                                 ap=ap, oracle_ap=apo, lift_fraction_of_oracle=lf))
        med = {arm: np.nanmedian(np.array(v), 0) for arm, v in lifts.items()}
        for a, b in comparisons:
            dd = med[a] - med[b]
            comps.append(dict(level=level, model=a, reference=b, median_lift_difference=float(np.median(dd)),
                              ci_low=float(np.nanquantile(dd, .025)), ci_high=float(np.nanquantile(dd, .975))))
    g = pd.DataFrame(rows)
    summary = g.groupby(['level', 'arm']).agg(groups=('group', 'size'), median_lift=('lift_fraction_of_oracle', 'median'),
                                              median_ap=('ap', 'median'), median_oracle_ap=('oracle_ap', 'median'),
                                              median_prevalence=('prevalence', 'median')).reset_index()
    return g, summary, pd.DataFrame(comps)


def main(rung):
    assert Path('/HOUND_DATA').is_dir()
    arms, comparisons = RUNGS[rung]
    E = Evaluation()
    stats, noms = {}, {}
    for arm, (path, design_fn, *z_fn) in arms.items():
        stats[arm], noms[arm] = arm_stats(E, path, design_fn, *z_fn); print(arm, 'predicted', flush=True)
    out = V2 / rung / 'readouts'; out.mkdir(parents=True, exist_ok=True)
    prof, pcomp = profile(E, stats, comparisons)
    groups, summ, ncomp = nomination(E, noms, comparisons)
    prof.to_csv(out / 'profile.csv', index=False); pcomp.to_csv(out / 'profile_comparisons.csv', index=False)
    groups.to_csv(out / 'nomination_groups.csv', index=False); summ.to_csv(out / 'nomination_summary.csv', index=False)
    ncomp.to_csv(out / 'nomination_comparisons.csv', index=False)
    meta = {'neighbourhoods': {s: int((E.levels['within_subtype']['group_subtype'] == s).sum()) for s in np.unique(E.levels['within_subtype']['group_subtype'])},
            'nomination_groups': {k: list(v['groups']) for k, v in E.nom.items()},
            'arms': {a: str(p[0]) for a, p in arms.items()}, 'draws': DRAWS}
    H.save(meta, out / 'meta.json')
    pd.set_option('display.width', 250)
    print(prof.round(3).to_string(index=False)); print(pcomp.round(4).to_string(index=False))
    print(summ.round(3).to_string(index=False)); print(ncomp.round(3).to_string(index=False))


if __name__ == '__main__':
    main(sys.argv[1])

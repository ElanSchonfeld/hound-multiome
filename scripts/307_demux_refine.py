"""Eighth DA3 demultiplexing step (POST HOC, after 522's results): two fixes for the two checks 522 failed."""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')
from pathlib import Path
import importlib.util
import json
import time
import numpy as np

_spec = importlib.util.spec_from_file_location(
    's522', Path(__file__).resolve().parent / '306_demux_validation.py')
s522 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s522)
s521, s243 = s522.s521, s522.s243
WORK = s521.WORK

DESIGN = {
    'fixed': '2026-10-27, after 522 results, before any 523 result',
    'n_strata': 3,
    # variant: DEMUX_MIXES env (comma list). Default = uneven mixes; '0.5' = 243's equal-mix model.
    'mixes': [float(x) for x in os.environ.get('DEMUX_MIXES', '0.5,0.35,0.65,0.2,0.8').split(',')], 'thin_seeds': [1, 2, 3], 'sim_seeds': [1, 2, 3],
    'doublet_call': 0.9, 'prior_em_iters': 300,
    # BUG FIX after run 1: 1.0 per component gave 140 pseudo-doublets (~9 points of prior mass on
    # 1,612 nuclei). Keep 243's total pseudocount mass (1.0 x 36 components) spread over all 148.
    'prior_pseudocount_total': 36.0,
    'pass': s522.D['pass'],
}
D = DESIGN
TAG = os.environ.get('DEMUX_TAG', '')
PAIRS = s243.PAIRS
COMPS = [(j, k, m) for (j, k) in PAIRS for m in D['mixes']]     # doublet components
NC = 8 + len(COMPS)


def loglik_mix(ent, gamma, theta, chunk=200_000):
    nc = ent['n_cells']
    out = np.zeros((nc, NC))
    th = theta[:ent['k'].shape[1]]
    lt, l1 = np.log(th), np.log1p(-th)
    thp = {m: m * th[:, :, None] + (1 - m) * th[:, None, :] for m in set(D['mixes'])}
    lp = {m: (np.log(v), np.log1p(-v)) for m, v in thp.items()}
    for s in range(0, ent['cell'].size, chunk):
        sl = slice(s, s + chunk)
        k, n, cl, b = ent['k'][sl], ent['n'][sl], ent['cell'][sl], ent['bin'][sl]
        le = k @ lt + (n - k) @ l1
        m1 = le.max(1, keepdims=True)
        x1 = np.exp(le - m1)
        G = gamma[:, b, :]
        for j in range(8):
            v = np.log(np.maximum((G[j] * x1).sum(1), 1e-300)) + m1[:, 0]
            out[:, j] += np.bincount(cl, weights=v, minlength=nc)
        X2 = {}
        for m, (a_, b_) in lp.items():
            le2 = np.einsum('ec,cgh->egh', k, a_) + np.einsum('ec,cgh->egh', n - k, b_)
            m2 = le2.max((1, 2), keepdims=True)
            X2[m] = (np.exp(le2 - m2), m2[:, 0, 0])
        for q, (j, kk, m) in enumerate(COMPS):
            x2, m2 = X2[m]
            v = np.log(np.maximum(np.einsum('eg,eh,egh->e', G[j], G[kk], x2), 1e-300)) + m2
            out[:, 8 + q] += np.bincount(cl, weights=v, minlength=nc)
    return out


def fit_prior(LL):
    pi = np.concatenate([np.full(8, 0.9 / 8), np.full(len(COMPS), 0.1 / len(COMPS))])
    for _ in range(D['prior_em_iters']):
        R = s243.posterior(LL, np.log(pi))
        pc = D['prior_pseudocount_total'] / NC
        pi = (R.sum(0) + pc) / (R.shape[0] + NC * pc)
    return np.log(pi)


def comb(pd, lr):
    o = pd / np.maximum(1 - pd, 1e-12) * lr
    return o / (1 + o)


def rna_lr_fn(pd_geno, depth, det):
    """243 stage 6: P(both sexes detected | doublet) / P(... | singlet), singlets reweighted to the
    doublets' ATAC depth quartiles."""
    dbl_g, sgl_g = pd_geno >= 0.99, pd_geno <= 0.01
    q = np.quantile(depth[dbl_g], [.25, .5, .75]) if dbl_g.sum() >= 8 else np.quantile(depth, [.25, .5, .75])
    qb = np.searchsorted(q, depth)
    both = det == 'both'
    p_d = float(both[dbl_g].mean())
    w_ = np.array([(qb[dbl_g] == k).mean() for k in range(4)])
    ps = np.array([both[sgl_g & (qb == k)].mean() if (sgl_g & (qb == k)).any() else np.nan for k in range(4)])
    p_s = float(np.nansum(w_ * ps) / w_[~np.isnan(ps)].sum())
    return p_d / max(p_s, 1e-3), (1 - p_d) / (1 - p_s), {'p_both_doublet': p_d, 'p_both_singlet': p_s}


def main(c=None, out=None, tag=None):
    """c: a context like 306.setup() (default: DA3). out/tag: where outputs go (default WORK, TAG)."""
    t_all = time.time()
    c = s522.setup() if c is None else c
    out = WORK if out is None else out
    tag = TAG if tag is None else tag
    R = {'design': DESIGN}
    a_idx, animal, half = c['a_idx'], c['ref']['animal'], c['ref']['half']
    names, animal_sex = c['ref']['names'], c['ref']['sex']
    na, nonref = a_idx.size, animal < 0
    meta = c['meta']
    asex, det = meta['sex'][a_idx], meta['sex_detail'][a_idx]
    depth = meta['atac_fragments'][a_idx].astype(float)

    mats, th = s522.mats_theta(c, 'J1')
    tot_a = sum((np.asarray(mats[i][1].sum(0)).ravel()[a_idx] for i in (0, 1)), np.zeros(na))
    tot_r = np.asarray(mats[2][1].sum(0)).ravel()[a_idx]
    edges = np.quantile(tot_a[nonref], [1 / 3, 2 / 3])
    stratum = np.searchsorted(edges, tot_a, side='right')
    R['strata'] = {'edges_atac_informative_obs': edges.tolist(),
                   'n_nonref_per_stratum': np.bincount(stratum[nonref], minlength=3).tolist(),
                   'n_all_per_stratum': np.bincount(stratum, minlength=3).tolist()}

    # full-model posteriors per half, and stratum calibration
    post_h, ents, logpis = {}, {}, {}
    cal = {s: {} for s in range(3)}
    for hn, other in (('A', 1), ('B', 0)):
        gam = c['G'][hn]['gamma']
        ent = s521.entries_from(mats, a_idx, c['G'][hn]['informative'])
        LL = loglik_mix(ent, gam, th[hn])
        logpi = fit_prior(LL)
        post_h[hn], ents[hn], logpis[hn] = s243.posterior(LL, logpi), ent, logpi
        m = half == other
        for st in range(3):
            donors_pool = np.flatnonzero(nonref & (stratum == st))
            for sd in D['thin_seeds']:
                r_ = np.random.default_rng(1000 * st + sd)
                donor = r_.choice(donors_pool, na)
                frac = np.zeros((na, 3))
                frac[:, 0] = frac[:, 1] = np.clip(tot_a[donor] / np.maximum(tot_a, 1), 0, 1)
                frac[:, 2] = np.clip(tot_r[donor] / np.maximum(tot_r, 1), 0, 1)
                frac[~m] = 0
                keep = m[ent['cell']]
                e2 = s522.thin_ch({k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in ent.items()}, frac, r_)
                pt = s243.posterior(loglik_mix(e2, gam, th[hn]), logpi)[m]
                cal[st][f'{hn}_s{sd}'] = s243.calib(pt[:, :8].max(1), pt[:, :8].argmax(1) == animal[m])
        print(f'half {hn} done', flush=True)
    t99 = {st: s243.pick_threshold(list(cal[st].values()), 0.99) for st in range(3)}
    R['F1_thresholds'] = {str(k): v for k, v in t99.items()}
    print(f'F1: per-stratum t99 {t99}', flush=True)
    pf = (post_h['A'] + post_h['B']) / 2
    pf[half == 0] = post_h['B'][half == 0]
    pf[half == 1] = post_h['A'][half == 1]

    # F2: combined doublet probability
    pd_geno = pf[:, 8:].sum(1)
    lr_b, lr_n, rr = rna_lr_fn(pd_geno, depth, det)
    rng = np.random.default_rng(42)
    lr_rna = np.where(det == 'both', lr_b, lr_n)
    lr_depth = s243.kde_lr(depth, depth, rng)
    pd_comb = comb(pd_geno, lr_rna * lr_depth)
    dbl = pd_comb >= D['doublet_call']
    R['F2_doublets'] = {'rna_lr': rr, 'n_doublet': int(dbl.sum()), 'n_genotype_only_ge_0.9': int((pd_geno >= 0.9).sum())}

    # dispositions with per-stratum thresholds; conflict from 522's single-modality arms
    sA, sR = s522.score(c, 'J0'), s522.score(c, 'R0')
    pA, pR = sA['pf'], sR['pf']
    cA, cR = pA[:, :8].argmax(1), pR[:, :8].argmax(1)
    conflict = (pA[:, :8].max(1) >= 0.9) & (pR[:, :8].max(1) >= 0.9) & (cA != cR)
    thr = np.array([t99[s] if t99[s] is not None else np.inf for s in stratum])
    call, pmax = pf[:, :8].argmax(1), pf[:, :8].max(1)
    final_animal = (pmax >= thr) & ~dbl & ~conflict
    disp = np.where(dbl, 'DOUBLET', np.where(conflict, 'CONFLICT', np.where(final_animal, 'ANIMAL',
                    np.where(np.isin(asex, ['F', 'M']), 'SEX_ONLY', 'UNASSIGNABLE'))))
    j0_t99 = (pA[:, :8].max(1) >= sA['t99']) & ~dbl
    rescued = final_animal & ~j0_t99
    sc, scn = final_animal & np.isin(asex, ['F', 'M']), rescued & np.isin(asex, ['F', 'M'])
    R['final_set'] = {'counts': {k: int((disp == k).sum()) for k in ('ANIMAL', 'DOUBLET', 'CONFLICT', 'SEX_ONLY', 'UNASSIGNABLE')},
                      'n_rescued': int(rescued.sum()), 'frac_of_singlets': float(final_animal.sum() / (~dbl).sum()),
                      'animal_by_stratum': np.bincount(stratum[final_animal], minlength=3).tolist(),
                      'sex_all': s521.implied(int((animal_sex[call[sc]] == asex[sc]).sum()), int(sc.sum())),
                      'sex_rescued': s521.implied(int((animal_sex[call[scn]] == asex[scn]).sum()), int(scn.sum()))}
    print(f"final {R['final_set']['counts']} rescued {int(rescued.sum())}", flush=True)

    # V2 planted with the new model
    Gf = c['G']['full']['gamma'].astype(np.float64)
    th_true = np.vstack([c['G']['full']['theta'], np.mean([c['theta'][h] for h in 'AB'], 0)[None]])
    pis = np.exp(np.mean([logpis[h] for h in 'AB'], 0))
    v2 = []
    for sd in D['sim_seeds']:
        r_ = np.random.default_rng(sd)
        ent = ents['A']
        b, cl = ent['bin'], ent['cell']
        w = pis[:8] / pis[:8].sum()
        truth = r_.choice(8, na, p=w)
        is_d = r_.random(na) < pis[8:].sum()
        partner = (truth + r_.integers(1, 8, na)) % 8
        d2 = depth[r_.choice(na, na)]
        mixf = np.where(is_d, depth / (depth + d2), 1.0)          # share of the true animal
        def draw_g(an):
            P = Gf[an, b]
            return (r_.random(b.size)[:, None] > np.cumsum(P, 1)).sum(1).clip(0, 2)
        g1, g2 = draw_g(truth[cl]), draw_g(partner[cl])
        pool_r = (Gf[:, b] @ th_true[2]).mean(0)
        e_rna = 0.002
        alpha = float(np.clip((th_true[2][0] - e_rna) / max(pool_r[g1 == 0].mean() - e_rna, 1e-6), 0, 0.5))
        n = ent['n'].astype(np.int64)
        k = np.zeros_like(n)
        for ch in range(3):
            th_c = th_true[ch].copy()
            if ch == 2:
                th_c[0], th_c[2] = e_rna, 1 - e_rna
            amb = alpha if ch == 2 else s522.D['atac_ambient']
            mf = mixf[cl]
            p_own = mf * th_c[g1] + (1 - mf) * th_c[g2]
            p = (1 - amb) * p_own + amb * (Gf[:, b] @ th_c).mean(0)
            k[:, ch] = r_.binomial(n[:, ch], p)
        sim = {'cell': cl, 'bin': b, 'k': k.astype(float), 'n': n.astype(float), 'n_cells': na}
        ps = []
        for h in 'AB':
            inf = c['G'][h]['informative'][b]
            e2 = {kk: (v[inf] if isinstance(v, np.ndarray) else v) for kk, v in sim.items()}
            ps.append(s243.posterior(loglik_mix(e2, c['G'][h]['gamma'], th[h]), logpis[h]))
        psim = (ps[0] + ps[1]) / 2
        sim_depth = np.where(is_d, depth + d2, depth)
        sim_det = det.copy()                      # sex evidence: doublet of opposite sexes -> 'both'
        opp = is_d & (animal_sex[truth] != animal_sex[partner])
        sim_det = np.where(opp, 'both', np.where(is_d, det, np.where(np.isin(det, ['both']), 'neither', det)))
        lr2 = np.where(sim_det == 'both', lr_b, lr_n) * s243.kde_lr(depth, sim_depth, r_)
        sdbl = comb(psim[:, 8:].sum(1), lr2) >= D['doublet_call']
        sa = (psim[:, :8].max(1) >= thr) & ~sdbl
        wrong = sa & (is_d | (psim[:, :8].argmax(1) != truth))
        # POST HOC decomposition (strict 'error' above is unchanged): which animal a slipped doublet was
        # given, and the share of its reads from the other animal
        sc_ = psim[:, :8].argmax(1)
        slip = sa & is_d
        major = np.where(mixf >= 0.5, truth, partner)
        foreign = np.where(sc_ == truth, 1 - mixf, np.where(sc_ == partner, mixf, 1.0))
        foreign = np.where(is_d, foreign, np.where(sc_ == truth, 0.0, 1.0))
        v2_extra = {'singlet_wrong_animal': int((sa & ~is_d & (sc_ != truth)).sum()),
                    'slipped_doublets': int(slip.sum()),
                    'slipped_labelled_majority_animal': int((slip & (sc_ == major)).sum()),
                    'slipped_minority_share_median': float(np.median(np.minimum(mixf, 1 - mixf)[slip])) if slip.any() else None,
                    'foreign_read_fraction_in_animal_calls': float(foreign[sa].mean()) if sa.any() else None,
                    'sim_doublet_share': float(is_d.mean())}
        v2.append({'alpha_rna': alpha, 'n_animal': int(sa.sum()), 'error': float(wrong.sum() / max(sa.sum(), 1)),
                   'decomposition_post_hoc': v2_extra,
                   'error_doublet_part': float((sa & is_d).sum() / max(sa.sum(), 1)),
                   'rescued_patterns': {'n_animal': int((sa & rescued).sum()),
                                        'error': float((wrong & rescued).sum() / max((sa & rescued).sum(), 1))},
                   'by_stratum_error': [float((wrong & (stratum == s)).sum() / max((sa & (stratum == s)).sum(), 1)) for s in range(3)]})
    R['V2_planted'] = v2
    print(f"V2: {[(round(x['error'], 4), round(x['rescued_patterns']['error'], 4), x['decomposition_post_hoc']) for x in v2]}", flush=True)

    # V3 latent class
    single = ~dbl
    P, fit = s522.dawid_skene(cA[single], pA[single, :8].max(1), cR[single], pR[single, :8].max(1), asex[single], animal_sex)
    exp_err = np.full(na, np.nan)
    exp_err[single] = 1 - P[np.arange(P.shape[0]), call[single]]
    R['V3_latent_class'] = {'fit': fit, 'expected_error_final': float(np.nanmean(exp_err[final_animal])),
                            'expected_error_rescued': float(np.nanmean(exp_err[rescued])),
                            'by_stratum': [float(np.nanmean(exp_err[final_animal & (stratum == s)])) for s in range(3)]}
    print(f"V3: {R['V3_latent_class']['expected_error_final']:.4f} all, {R['V3_latent_class']['expected_error_rescued']:.4f} rescued", flush=True)

    # V4 vireo
    R['V4_vireo'], vcall, vok = s522.vireo_check(c, call, final_animal)
    print(f"V4: {R['V4_vireo']}", flush=True)

    # V5 synthetic doublets with the full detector
    r_ = np.random.default_rng(s522.D['doublet_seed'])
    idx = np.flatnonzero(final_animal)
    pairs = []
    while len(pairs) < s522.D['n_synthetic_doublets']:
        i, j = r_.choice(idx, 2, replace=False)
        if call[i] != call[j]:
            pairs.append((i, j))
    pairs = np.array(pairs)
    ps = []
    for h in 'AB':
        e = ents[h]
        parts = [(q, e['cell'] == x) for q, (i, j) in enumerate(pairs) for x in (i, j)]
        e2 = {'cell': np.concatenate([np.full(mk.sum(), q) for q, mk in parts]),
              'bin': np.concatenate([e['bin'][mk] for _, mk in parts]),
              'k': np.vstack([e['k'][mk] for _, mk in parts]), 'n': np.vstack([e['n'][mk] for _, mk in parts]),
              'n_cells': len(pairs)}
        ps.append(s243.posterior(loglik_mix(e2, c['G'][h]['gamma'], th[h]), logpis[h]))
    pdd = (ps[0] + ps[1]) / 2
    dsum = depth[pairs[:, 0]] + depth[pairs[:, 1]]
    dd = np.array(['both' if 'both' in (det[i], det[j]) or {det[i], det[j]} == {'F', 'M'} else
                   (det[i] if det[i] != 'neither' else det[j]) for i, j in pairs])
    lr5 = np.where(dd == 'both', lr_b, lr_n) * s243.kde_lr(depth, dsum, r_)
    flagged = comb(pdd[:, 8:].sum(1), lr5) >= D['doublet_call']
    ta = tot_a[pairs[:, 0]] + tot_a[pairs[:, 1]]
    thr5 = np.array([t99[s] if t99[s] is not None else np.inf for s in np.searchsorted(edges, ta, side='right')])
    slipped = (pdd[:, :8].max(1) >= thr5) & ~flagged
    R['V5_synthetic_doublets'] = {'n': len(pairs), 'flagged_full_detector': float(flagged.mean()),
                                  'flagged_genotype_only': float((pdd[:, 8:].sum(1) >= 0.9).mean()),
                                  'slipped_as_animal': float(slipped.mean())}
    print(f"V5: {R['V5_synthetic_doublets']}", flush=True)

    p = D['pass']
    R['pass'] = {'V2_planted_all': bool(max(x['error'] for x in v2) <= p['planted_error']),
                 'V2_planted_rescued': bool(max(x['rescued_patterns']['error'] for x in v2) <= p['planted_error']),
                 'V3_latent_all': bool(R['V3_latent_class']['expected_error_final'] <= p['latent_error']),
                 'V3_latent_rescued': bool(R['V3_latent_class']['expected_error_rescued'] <= p['latent_error']),
                 'V4_vireo': bool((R['V4_vireo']['agreement_with_final'] or 0) >= p['vireo_agreement']),
                 'V5_doublets': bool(R['V5_synthetic_doublets']['slipped_as_animal'] <= p['doublet_slip'])}
    R['pass']['overall'] = all(R['pass'].values())
    R['wall_seconds'] = time.time() - t_all
    (out / f'refine{tag}.json').write_text(json.dumps(R, indent=2, default=float))
    bc = c['bcs'][a_idx]
    with open(out / f'final_dispositions_v2{tag}.tsv', 'w') as fh:
        fh.write('barcode\tdisposition\tanimal\tanimal_sex\tposterior\tthreshold\tatac_stratum\tdoublet_prob\t'
                 'rescued_by_rna\texpected_error_latent\tatac_only_animal\tatac_only_posterior\trna_only_animal\t'
                 'rna_only_posterior\tvireo_animal\trna_sex\tatac_informative_obs\trna_informative_obs\n')
        for i in range(na):
            fa = disp[i] == 'ANIMAL'
            fh.write('\t'.join([bc[i], disp[i], names[call[i]] if fa else 'NA', animal_sex[call[i]] if fa else 'NA',
                                f'{pmax[i]:.4f}', f'{thr[i]:.3f}', str(stratum[i]), f'{pd_comb[i]:.4f}', str(int(rescued[i])),
                                f'{exp_err[i]:.5f}' if not np.isnan(exp_err[i]) else 'NA',
                                names[cA[i]], f'{pA[i, :8].max():.4f}', names[cR[i]], f'{pR[i, :8].max():.4f}',
                                names[vcall[i]] if vok[i] else 'NA', det[i], str(int(tot_a[i])), str(int(tot_r[i]))]) + '\n')
    print(json.dumps(R['pass'], indent=1), flush=True)


if __name__ == '__main__':
    main()

"""Demux validation."""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')
from pathlib import Path
import importlib.util
import json
import time
import numpy as np
from scipy import sparse
from scipy.io import mmread

_spec = importlib.util.spec_from_file_location(
    's521', Path(__file__).resolve().parent / '305_demux_joint_atac_rna.py')
s521 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s521)
s243, s242 = s521.s243, s521.s242
WORK = s521.WORK

DESIGN = {
    'fixed': '2026-10-27, before any result of 522 existed',
    'thin_seeds': [1, 2, 3], 'sim_seeds': [1, 2, 3], 'atac_ambient': 0.01,
    'tiers': [0.5, 0.9, 0.99], 'ds_iters': 500,
    'vireo': {'gt_conf': 0.9, 'gt_prior_mass': 0.98, 'call': 0.9, 'doublet_below': 0.9},
    'n_synthetic_doublets': 300, 'doublet_seed': 7,
    'pass': {'planted_error': 0.01, 'latent_error': 0.01, 'vireo_agreement': 0.98, 'doublet_slip': 0.05},
}
D = DESIGN
PAIRS = s243.PAIRS


def setup():
    meta = s242.load_meta()
    bcs = meta['barcode']
    a_idx = np.flatnonzero(meta['analysis'])
    ref, _ = s243.stage_reference(meta)
    ind, _ = s243.stage_indels()
    z = np.load(s243.W242 / 'snps129.npz')
    fr, _, _ = s243.stage_fragments({k: z[k] for k in z.files}, ind)
    off, chrom_of_bin, _ = s243.bin_table()
    obs, _ = s243.observations(fr, off, bcs.size, chrom_of_bin.size)
    del fr
    Kr, Nr = s521.rna_observations(bcs, off, chrom_of_bin.size)
    G = {h: np.load(s243.WORK / f'genotypes_snpindel_{h}.npz') for h in ('A', 'B', 'full')}
    theta = {}
    for h, hv in (('A', 0), ('B', 1)):
        cells = [a_idx[(ref['animal'] == a) & (ref['half'] == hv)] for a in range(8)]
        theta[h], _ = s521.fit_theta_rna(Kr, Nr, G[h]['gamma'], cells, G[h]['informative'])
    j = json.loads((WORK / 'joint.json').read_text())
    for h in 'AB':
        assert np.allclose(theta[h], j['theta_rna'][h]['theta']), 'theta_rna differs from 521'
    return dict(meta=meta, bcs=bcs, a_idx=a_idx, ref=ref, obs=obs, Kr=Kr, Nr=Nr, G=G, theta=theta,
                chrom_of_bin=chrom_of_bin, j521=j)


def mats_theta(c, arm):
    atac = s243.channel_mats(c['obs'], 'snpindel')
    G, th = c['G'], c['theta']
    if arm == 'J0':
        return atac, {h: G[h]['theta'] for h in 'AB'}
    if arm == 'R0':
        return [(c['Kr'], c['Nr'])], {h: th[h][None] for h in 'AB'}
    return atac + [(c['Kr'], c['Nr'])], {h: np.vstack([G[h]['theta'], th[h][None]]) for h in 'AB'}


def thin_ch(ent, frac, rng):
    """Binomial thinning with a per-nucleus, per-channel keep fraction (frac: n_cells x C)."""
    f = frac[ent['cell']]
    n = ent['n'].astype(np.int64)
    n2 = rng.binomial(n, f)
    k = ent['k'].astype(np.int64)
    k2 = np.zeros_like(n2)
    m = n2 > 0
    k2[m] = rng.hypergeometric(k[m], n[m] - k[m], n2[m])
    keep = n2.sum(1) > 0
    return {'cell': ent['cell'][keep], 'bin': ent['bin'][keep], 'k': k2[keep].astype(float),
            'n': n2[keep].astype(float), 'n_cells': ent['n_cells']}


def score(c, arm, allow=None, matched=False):
    """521's evaluate(), optionally with per-channel depth-matched thinning (V1)."""
    mats, th = mats_theta(c, arm)
    a_idx, animal, half = c['a_idx'], c['ref']['animal'], c['ref']['half']
    na, nonref = a_idx.size, animal < 0
    ch_atac = [i for i in range(len(mats)) if not (arm != 'J0' and i == len(mats) - 1)] if arm != 'R0' else []
    ch_rna = [len(mats) - 1] if arm != 'J0' else []
    tot_a = sum((np.asarray(mats[i][1].sum(0)).ravel()[a_idx] for i in ch_atac), np.zeros(na))
    tot_r = sum((np.asarray(mats[i][1].sum(0)).ravel()[a_idx] for i in ch_rna), np.zeros(na))
    cal, post_h, ents, logpis = {}, {}, {}, {}
    for hn, other in (('A', 1), ('B', 0)):
        gam = c['G'][hn]['gamma']
        ent = s521.entries_from(mats, a_idx, c['G'][hn]['informative'])
        LL = s243.loglik(ent, gam, th[hn])
        logpi = s243.fit_prior(LL, allow)
        post = s243.posterior(LL, logpi, allow)
        post_h[hn], ents[hn], logpis[hn] = post, ent, logpi
        m = half == other
        cal[f'{hn}_full'] = s243.calib(post[m, :8].max(1), post[m, :8].argmax(1) == animal[m])
        pm_, pc_ = [], []
        for sd in D['thin_seeds']:
            r_ = np.random.default_rng(sd)
            frac = np.zeros((na, len(mats)))
            if matched:
                donor = r_.choice(np.flatnonzero(nonref), na)
                fa = np.clip(tot_a[donor] / np.maximum(tot_a, 1), 0, 1)
                fr_ = np.clip(tot_r[donor] / np.maximum(tot_r, 1), 0, 1)
                for i in ch_atac:
                    frac[:, i] = fa
                for i in ch_rna:
                    frac[:, i] = fr_
            else:
                tot = tot_a + tot_r
                f1 = np.clip(r_.choice(tot[nonref], na) / np.maximum(tot, 1), 0, 1)
                frac[:] = f1[:, None]
            frac[~m] = 0
            keep = m[ent['cell']]
            e2 = thin_ch({k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in ent.items()}, frac, r_)
            pt = s243.posterior(s243.loglik(e2, gam, th[hn]), logpi, allow)[m]
            pm_.append(pt[:, :8].max(1)); pc_.append(pt[:, :8].argmax(1) == animal[m])
        cal[f'{hn}_thinned'] = s243.calib(np.concatenate(pm_), np.concatenate(pc_))
    pf = (post_h['A'] + post_h['B']) / 2
    pf[half == 0] = post_h['B'][half == 0]
    pf[half == 1] = post_h['A'][half == 1]
    t99 = s243.pick_threshold(list(cal.values()), 0.99)
    return {'pf': pf, 't99': t99, 't95': s243.pick_threshold(list(cal.values()), 0.95), 'cal': cal,
            'ents': ents, 'logpi': logpis, 'th': th}


def dispositions(c, pJ, pA, pR, t99):
    a_idx, bcs = c['a_idx'], c['bcs']
    asex = c['meta']['sex'][a_idx]
    d243 = {l.split('\t')[0]: l.split('\t')[1] for l in (s243.WORK / 'dispositions.tsv').read_text().splitlines()[1:]}
    dbl = np.array([d243[b] == 'DOUBLET' for b in bcs[a_idx]]) | (pJ[:, 8:].sum(1) >= s521.D['pair_doublet_call'])
    cA, cR = pA[:, :8].argmax(1), pR[:, :8].argmax(1)
    conf = (pA[:, :8].max(1) >= 0.9) & (pR[:, :8].max(1) >= 0.9)
    conflict = conf & (cA != cR)
    animal_ok = (pJ[:, :8].max(1) >= t99) & ~dbl & ~conflict
    disp = np.where(dbl, 'DOUBLET', np.where(conflict, 'CONFLICT', np.where(animal_ok, 'ANIMAL',
                    np.where(np.isin(asex, ['F', 'M']), 'SEX_ONLY', 'UNASSIGNABLE'))))
    return disp, dbl


# ---------------------------------------------------------------- V2 planted
def planted(c, sJ, rescued_mask, seed):
    rng = np.random.default_rng(seed)
    Gf = c['G']['full']['gamma'].astype(np.float64)
    nA = c['a_idx'].size
    ent = sJ['ents']['A']                              # coverage pattern (bins, n per channel)
    th_true = np.vstack([c['G']['full']['theta'], np.mean([c['theta'][h] for h in 'AB'], 0)[None]])
    pis = np.exp(np.mean([sJ['logpi'][h] for h in 'AB'], 0))
    p_dbl = pis[8:].sum()
    w = pis[:8] / pis[:8].sum()
    truth = rng.choice(8, nA, p=w)
    is_d = rng.random(nA) < p_dbl
    partner = (truth + rng.integers(1, 8, nA)) % 8
    # genotype class per (cell, bin) entry for the true animal(s)
    b, cl = ent['bin'], ent['cell']
    def draw_g(an):
        P = Gf[an, b]                                   # (e, 3)
        u = rng.random(b.size)[:, None]
        return (u > np.cumsum(P, 1)).sum(1).clip(0, 2)
    g1, g2 = draw_g(truth[cl]), draw_g(partner[cl])
    # ambient: RNA alpha matched so the 0-copy RNA alt rate equals the fitted one
    pa_rand = Gf[:, b] @ th_true[2]                     # (8, e): alt prob if from each animal (RNA)
    pool = pa_rand.mean(0)
    zero = g1 == 0
    target = th_true[2][0]
    e_rna = 0.002
    alpha = float(np.clip((target - e_rna) / max(pool[zero].mean() - e_rna, 1e-6), 0, 0.5))
    n = ent['n'].astype(np.int64)
    k = np.zeros_like(n)
    for ch in range(n.shape[1]):
        is_rna = ch == n.shape[1] - 1
        th_c = th_true[ch].copy()
        if is_rna:
            th_c[0], th_c[2] = e_rna, 1 - e_rna
        amb = alpha if is_rna else D['atac_ambient']
        p_own = np.where(is_d[cl], 0.5 * th_c[g1] + 0.5 * th_c[g2], th_c[g1])
        pool_c = (Gf[:, b] @ th_c).mean(0)
        p = (1 - amb) * p_own + amb * pool_c
        k[:, ch] = rng.binomial(n[:, ch], p)
    simA = {'cell': cl, 'bin': b, 'k': k.astype(float), 'n': n.astype(float), 'n_cells': nA}
    # score with A and B genotypes on the same simulated entries (bins outside a half's informative set dropped)
    posts = []
    for h in 'AB':
        inf = c['G'][h]['informative'][b]
        e2 = {kk: (v[inf] if isinstance(v, np.ndarray) else v) for kk, v in simA.items()}
        posts.append(s243.posterior(s243.loglik(e2, c['G'][h]['gamma'], sJ['th'][h]), sJ['logpi'][h]))
    pf = (posts[0] + posts[1]) / 2
    call, pm, pair = pf[:, :8].argmax(1), pf[:, :8].max(1), pf[:, 8:].sum(1)
    animal = (pm >= sJ['t99']) & (pair < s521.D['pair_doublet_call'])
    wrong = animal & (is_d | (call != truth))
    out = {'alpha_rna': alpha, 'n_sim': int(nA), 'sim_doublet_share': float(is_d.mean()),
           'n_animal': int(animal.sum()), 'frac_animal_of_singlets': float((animal & ~is_d).sum() / max((~is_d).sum(), 1)),
           'error': float(wrong.sum() / max(animal.sum(), 1)),
           'error_doublet_part': float((animal & is_d).sum() / max(animal.sum(), 1))}
    r = animal & rescued_mask
    out['rescued_patterns'] = {'n_animal': int(r.sum()), 'error': float((wrong & r).sum() / max(r.sum(), 1))}
    return out


# ---------------------------------------------------------------- V3 latent class
def dawid_skene(cA, pA, cR, pR, sex, animal_sex):
    tiers = np.array(D['tiers'])
    tA, tR = np.searchsorted(tiers, pA, side='right'), np.searchsorted(tiers, pR, side='right')
    n = cA.size
    pi = np.full(8, 1 / 8)
    accA, accR, accS = np.full(4, 0.8), np.full(4, 0.7), 0.95
    has_s = np.isin(sex, ['F', 'M'])
    trace = []
    for it in range(D['ds_iters']):
        L = np.log(pi)[None].repeat(n, 0)
        for cc, tt, acc in ((cA, tA, accA), (cR, tR, accR)):
            a_ = acc[tt]
            L += np.where(np.arange(8)[None] == cc[:, None], np.log(a_)[:, None], np.log((1 - a_) / 7)[:, None])
        ms = (animal_sex[None] == sex[:, None])
        L += np.where(has_s[:, None], np.where(ms, np.log(accS), np.log(1 - accS)), 0)
        Lm = L.max(1, keepdims=True)
        P = np.exp(L - Lm)
        ll = float((np.log(P.sum(1)) + Lm[:, 0]).sum())
        P /= P.sum(1, keepdims=True)
        trace.append(ll)
        pi = P.mean(0)
        for cc, tt, acc in ((cA, tA, accA), (cR, tR, accR)):
            hit = P[np.arange(n), cc]
            for t in range(4):
                m = tt == t
                acc[t] = np.clip(hit[m].sum() / max(m.sum(), 1e-9), 1e-3, 1 - 1e-6) if m.any() else acc[t]
        hs = (P * (animal_sex[None] == sex[:, None])).sum(1)
        accS = float(np.clip(hs[has_s].mean(), 1e-3, 1 - 1e-6))
        if it > 2 and abs(trace[-1] - trace[-2]) < 1e-6:
            break
    return P, {'acc_atac_by_tier': accA.tolist(), 'acc_rna_by_tier': accR.tolist(), 'acc_sex': accS,
               'tiers': D['tiers'], 'pi': pi.tolist(), 'iterations': len(trace),
               'n_by_tier_atac': np.bincount(tA, minlength=4).tolist(), 'n_by_tier_rna': np.bincount(tR, minlength=4).tolist()}


# ---------------------------------------------------------------- V4 vireo
def vireo_check(c, final_call, final_animal):
    from vireoSNP import vireo_wrap
    W242 = s243.W242
    def load(cs, gz=False):
        v = np.loadtxt(cs / ('cellSNP.base.vcf.gz' if gz else 'cellSNP.base.vcf'), dtype=str, comments='#', usecols=(0, 1))
        bc_ = (cs / 'cellSNP.samples.tsv').read_text().split()
        assert bc_ == list(c['bcs'])
        return v[:, 0], v[:, 1].astype(np.int64), mmread(cs / 'cellSNP.tag.AD.mtx').tocsr(), mmread(cs / 'cellSNP.tag.DP.mtx').tocsr()
    acs, rcs = c.get('atac_cs', W242 / 'cellsnp'), c.get('rna_cs', s521.RNA_CS)
    ca, pa, ADa, DPa = load(acs, gz=(acs / 'cellSNP.base.vcf.gz').exists())
    cr, pr, ADr, DPr = load(rcs, gz=(rcs / 'cellSNP.base.vcf.gz').exists())
    off, _, _ = s243.bin_table()
    offs = {cname: off[cname] for cname in s243.AUTOS}
    Gf = c['G']['full']
    gam, inf = Gf['gamma'], Gf['informative']
    def site_rows(ch, ps):
        b = np.array([offs.get(x, -1) for x in ch]) + (ps - 1) // s243.BIN_BP
        b[np.array([x not in offs for x in ch])] = -1
        ok = (b >= 0) & inf[np.maximum(b, 0)] & (gam[:, np.maximum(b, 0)].max(2) >= D['vireo']['gt_conf']).all(0)
        return b, ok
    ba, oka = site_rows(ca, pa)
    br, okr = site_rows(cr, pr)
    keys = {}
    for ch, ps, b, ok in ((ca, pa, ba, oka), (cr, pr, br, okr)):
        for x, p_, bb in zip(ch[ok], ps[ok], b[ok]):
            keys.setdefault((x, int(p_)), bb)
    klist = sorted(keys)
    kidx = {k_: i for i, k_ in enumerate(klist)}
    a_idx = c['a_idx']
    nv, ncell = len(klist), a_idx.size
    AD, DP = sparse.lil_matrix((nv, ncell)), sparse.lil_matrix((nv, ncell))
    def add(ch, ps, ok, ADm, DPm):
        rows = np.array([kidx[(x, int(p_))] for x, p_ in zip(ch[ok], ps[ok])])
        sub_a, sub_d = ADm[np.flatnonzero(ok)][:, a_idx], DPm[np.flatnonzero(ok)][:, a_idx]
        R = sparse.csr_matrix((np.ones(rows.size), (rows, np.arange(rows.size))), shape=(nv, rows.size))
        return R @ sub_a, R @ sub_d
    A1, D1 = add(ca, pa, oka, ADa, DPa)
    A2, D2 = add(cr, pr, okr, ADr, DPr)
    AD, DP = (A1 + A2).tocsc(), (D1 + D2).tocsc()
    bsite = np.array([keys[k_] for k_ in klist])
    g = gam[:, bsite].argmax(2).T                                   # (nv, 8)
    m_ = D['vireo']['gt_prior_mass']
    GT = np.full((nv, 8, 3), (1 - m_) / 2)
    np.put_along_axis(GT, g[:, :, None], m_, 2)
    res = vireo_wrap(AD, DP, GT_prior=GT, n_donor=8, learn_GT=False, random_seed=1, check_doublet=True, nproc=1)
    idp, dbp = res['ID_prob'], res['doublet_prob'].sum(1)
    vcall = idp.argmax(1)
    vok = (idp.max(1) >= D['vireo']['call']) & (dbp < D['vireo']['doublet_below'])
    both = vok & final_animal
    return {'n_sites': int(nv), 'site_umis_or_reads': int(DP.sum()), 'n_vireo_called': int(vok.sum()),
            'n_both': int(both.sum()), 'agreement_with_final': float((vcall[both] == final_call[both]).mean()) if both.any() else None,
            'final_animal_not_called_by_vireo': int((final_animal & ~vok).sum()),
            'vireo_called_not_final_animal': int((vok & ~final_animal).sum())}, vcall, vok


# ---------------------------------------------------------------- V5 synthetic doublets
def synthetic_doublets(c, sJ, final_animal, final_call):
    rng = np.random.default_rng(D['doublet_seed'])
    idx = np.flatnonzero(final_animal)
    pairs = []
    while len(pairs) < D['n_synthetic_doublets']:
        i, j = rng.choice(idx, 2, replace=False)
        if final_call[i] != final_call[j]:
            pairs.append((i, j))
    pairs = np.array(pairs)
    posts = []
    for h in 'AB':
        e = sJ['ents'][h]
        cells, bins, ks, ns = [], [], [], []
        for q, (i, j) in enumerate(pairs):
            for x in (i, j):
                m = e['cell'] == x
                cells.append(np.full(m.sum(), q)); bins.append(e['bin'][m]); ks.append(e['k'][m]); ns.append(e['n'][m])
        e2 = {'cell': np.concatenate(cells), 'bin': np.concatenate(bins), 'k': np.vstack(ks), 'n': np.vstack(ns), 'n_cells': len(pairs)}
        posts.append(s243.posterior(s243.loglik(e2, c['G'][h]['gamma'], sJ['th'][h]), sJ['logpi'][h]))
    pf = (posts[0] + posts[1]) / 2
    pair_mass, pm = pf[:, 8:].sum(1), pf[:, :8].max(1)
    flagged = pair_mass >= s521.D['pair_doublet_call']
    slipped = (pm >= sJ['t99']) & ~flagged
    best_pair = np.array(PAIRS)[pf[:, 8:].argmax(1)]
    right_pair = np.array([set(bp) == {final_call[i], final_call[j]} for bp, (i, j) in zip(best_pair, pairs)])
    return {'n': len(pairs), 'flagged': float(flagged.mean()), 'slipped_as_animal': float(slipped.mean()),
            'flagged_with_correct_pair': float((flagged & right_pair).sum() / max(flagged.sum(), 1))}


def main():
    t_all = time.time()
    c = setup()
    R = {'design': DESIGN}
    a_idx, animal_sex, names = c['a_idx'], c['ref']['sex'], c['ref']['names']
    asex = c['meta']['sex'][a_idx]

    # V1: reproduce 521 unmatched, then matched calibration
    sJ0 = score(c, 'J1')
    assert sJ0['t99'] == c['j521']['arms']['J1']['t99'], 'unmatched J1 does not reproduce 521'
    sJ = score(c, 'J1', matched=True)
    sA, sR = score(c, 'J0'), score(c, 'R0')
    R['V1_matched_calibration'] = {'t99_unmatched_521': sJ0['t99'], 't99_matched': sJ['t99'], 't95_matched': sJ['t95'],
                                   'acc_at_0.8_matched': {k: v['cumulative']['0.8'] for k, v in sJ['cal'].items()}}
    print(f"V1: t99 unmatched {sJ0['t99']} -> matched {sJ['t99']}", flush=True)
    assert sJ['t99'] is not None, 'no 99% threshold under matched calibration'
    pJ, pA, pR = sJ['pf'], sA['pf'], sR['pf']
    disp, dbl = dispositions(c, pJ, pA, pR, sJ['t99'])
    final_animal = disp == 'ANIMAL'
    final_call = pJ[:, :8].argmax(1)
    j0_t99 = (pA[:, :8].max(1) >= sA['t99']) & ~dbl
    rescued = final_animal & ~j0_t99
    sc = final_animal & np.isin(asex, ['F', 'M'])
    agree = int((animal_sex[final_call[sc]] == asex[sc]).sum())
    scn = rescued & np.isin(asex, ['F', 'M'])
    agn = int((animal_sex[final_call[scn]] == asex[scn]).sum())
    R['final_set'] = {'counts': {k: int((disp == k).sum()) for k in ('ANIMAL', 'DOUBLET', 'CONFLICT', 'SEX_ONLY', 'UNASSIGNABLE')},
                      'n_rescued_vs_atac_only': int(rescued.sum()), 'frac_of_singlets': float(final_animal.sum() / (~dbl).sum()),
                      'sex_all': s521.implied(agree, int(sc.sum())), 'sex_rescued': s521.implied(agn, int(scn.sum()))}
    print(f"final set {R['final_set']['counts']}", flush=True)

    # V2
    rescued_pattern = rescued.copy()
    R['V2_planted'] = [planted(c, sJ, rescued_pattern, sd) for sd in D['sim_seeds']]
    print(f"V2: {[(round(x['error'], 4), round(x['rescued_patterns']['error'], 4)) for x in R['V2_planted']]}", flush=True)

    # V3
    single = ~dbl
    P, fit = dawid_skene(pA[single, :8].argmax(1), pA[single, :8].max(1), pR[single, :8].argmax(1),
                         pR[single, :8].max(1), asex[single], animal_sex)
    exp_err = np.full(a_idx.size, np.nan)
    exp_err[single] = 1 - P[np.arange(P.shape[0]), final_call[single]]
    R['V3_latent_class'] = {'fit': fit, 'caveat': 'ATAC and RNA calls share the genotype estimates',
                            'expected_error_final': float(np.nanmean(exp_err[final_animal])),
                            'expected_error_rescued': float(np.nanmean(exp_err[rescued])),
                            'expected_error_atac_only_set': float(np.nanmean(exp_err[j0_t99 & final_animal])),
                            'n_final_with_expected_error_gt_0.05': int((exp_err[final_animal] > 0.05).sum())}
    print(f"V3: {R['V3_latent_class']['expected_error_final']:.4f} all, {R['V3_latent_class']['expected_error_rescued']:.4f} rescued", flush=True)

    # V4
    R['V4_vireo'], vcall, vok = vireo_check(c, final_call, final_animal)
    print(f"V4: {R['V4_vireo']}", flush=True)

    # V5
    R['V5_synthetic_doublets'] = synthetic_doublets(c, sJ, final_animal, final_call)
    print(f"V5: {R['V5_synthetic_doublets']}", flush=True)

    p = D['pass']
    v2 = R['V2_planted']
    R['pass'] = {'V2_planted_all': bool(max(x['error'] for x in v2) <= p['planted_error']),
                 'V2_planted_rescued': bool(max(x['rescued_patterns']['error'] for x in v2) <= p['planted_error']),
                 'V3_latent_all': bool(R['V3_latent_class']['expected_error_final'] <= p['latent_error']),
                 'V3_latent_rescued': bool(R['V3_latent_class']['expected_error_rescued'] <= p['latent_error']),
                 'V4_vireo': bool((R['V4_vireo']['agreement_with_final'] or 0) >= p['vireo_agreement']),
                 'V5_doublets': bool(R['V5_synthetic_doublets']['slipped_as_animal'] <= p['doublet_slip'])}
    R['pass']['overall'] = all(R['pass'].values())
    R['wall_seconds'] = time.time() - t_all
    (WORK / 'validation.json').write_text(json.dumps(R, indent=2, default=float))
    bc = c['bcs'][a_idx]
    with open(WORK / 'final_dispositions.tsv', 'w') as fh:
        fh.write('barcode\tdisposition\tanimal\tanimal_sex\tposterior\tpair_mass\trescued_by_rna\texpected_error_latent\t'
                 'atac_only_animal\tatac_only_posterior\trna_only_animal\trna_only_posterior\tvireo_animal\trna_sex\n')
        for i in range(a_idx.size):
            fa = disp[i] == 'ANIMAL'
            fh.write('\t'.join([bc[i], disp[i], names[final_call[i]] if fa else 'NA', animal_sex[final_call[i]] if fa else 'NA',
                                f'{pJ[i, :8].max():.4f}', f'{pJ[i, 8:].sum():.4f}', str(int(rescued[i])),
                                f'{exp_err[i]:.5f}' if not np.isnan(exp_err[i]) else 'NA',
                                names[pA[i, :8].argmax()], f'{pA[i, :8].max():.4f}', names[pR[i, :8].argmax()], f'{pR[i, :8].max():.4f}',
                                names[vcall[i]] if vok[i] else 'NA', c['meta']['sex_detail'][a_idx][i]]) + '\n')
    print(json.dumps(R['pass'], indent=1), flush=True)


if __name__ == '__main__':
    main()

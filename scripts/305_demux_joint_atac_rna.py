"""Sixth DA3 demultiplexing step: ATAC + RNA reads in one animal likelihood, for the largest set of."""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')
from pathlib import Path
import importlib.util
import json
import time
import numpy as np
from scipy import sparse, stats
from scipy.io import mmread

_spec = importlib.util.spec_from_file_location(
    's243', Path(__file__).resolve().parent / '243_demux_max_assignment.py')
s243 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s243)
s242 = s243.s242

DATA = s243.DRIVE / 'Awatramani Lab/data'
GEX_BAM = DATA / 'mouse/adult/mcgill_multiome/2mo8Da-3/2mo8Da-3/gex_possorted_bam.bam'
RNA_CS = DATA / '_caches/demux_rna/cellsnp'
W243 = s243.WORK
WORK = DATA / '_caches/demux_joint'

DESIGN = {
    'fixed': '2026-10-27, before any result of 521 existed',
    'rna': {'bam': str(GEX_BAM), 'bam_bytes': 15232169720, 'cellsnp_dir': str(RNA_CS),
            'collapse_bp': 300, 'ties': 'dropped'},
    'theta_rna_clip': {'e_max': s243.E_MAX, 'het': list(s243.HET_BOUNDS)},
    'reproduce_243_L2': {'t95': 0.6, 'n_t95': 917, 't99': 0.9, 'n_t99': 638},
    'pair_doublet_call': 0.9, 'conflict_posterior': 0.9,
    'pass': {'min_animal_gt': 638, 'sex_implied_accuracy': 0.995, 'modality_concordance': 0.99},
}
D = DESIGN


def rna_observations(barcodes, off, nbin, cs=RNA_CS):
    """K, N (nbin x n_called): collapsed allele observations per 100 kb bin and nucleus from a cellsnp-lite
    directory (RNA by default; also used for ATAC in 309, where it merges a fragment's mates)."""
    assert (cs / 'cellSNP.samples.tsv').read_text().split() == list(barcodes), 'barcode order'
    vcf = cs / 'cellSNP.base.vcf.gz' if (cs / 'cellSNP.base.vcf.gz').exists() else cs / 'cellSNP.base.vcf'
    v = np.loadtxt(vcf, dtype=str, comments='#', usecols=(0, 1))
    chrom, pos = v[:, 0], v[:, 1].astype(np.int64)
    ci = np.array([s243.AUTOS.index(c) if c in s243.AUTOS else -1 for c in chrom])
    AD, DP = mmread(cs / 'cellSNP.tag.AD.mtx').tocsc(), mmread(cs / 'cellSNP.tag.DP.mtx').tocsc()
    offs = np.array([off[c] for c in s243.AUTOS])
    b_all = np.where(ci >= 0, offs[np.maximum(ci, 0)] + (pos - 1) // s243.BIN_BP, -1)
    rows, cols, alts = [], [], []
    for j in range(DP.shape[1]):
        si = DP.indices[DP.indptr[j]:DP.indptr[j + 1]]
        d = DP.data[DP.indptr[j]:DP.indptr[j + 1]]
        ad = dict(zip(AD.indices[AD.indptr[j]:AD.indptr[j + 1]], AD.data[AD.indptr[j]:AD.indptr[j + 1]]))
        keep = ci[si] >= 0
        si, d = si[keep], d[keep]
        if si.size == 0:
            continue
        a = np.array([ad.get(x, 0) for x in si])
        o = np.lexsort((pos[si], ci[si]))
        si, d, a = si[o], d[o], a[o]
        k = 0
        while k < si.size:
            m = k
            while m + 1 < si.size and ci[si[m + 1]] == ci[si[k]] and pos[si[m + 1]] - pos[si[k]] <= D['rna']['collapse_bp']:
                m += 1
            at, tt = a[k:m + 1].sum(), d[k:m + 1].sum()
            if 2 * at != tt:
                rows.append(b_all[si[k]]); cols.append(j); alts.append(1.0 if 2 * at > tt else 0.0)
            k = m + 1
    rows, cols, alts = np.array(rows), np.array(cols), np.array(alts)
    Nr = sparse.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(nbin, len(barcodes)))
    Kr = sparse.csr_matrix((alts, (rows, cols)), shape=(nbin, len(barcodes)))
    return Kr, Nr


def entries_from(mats, cells, bmask):
    """243's entries() for an arbitrary list of (K, N) channel matrices."""
    ms = [(K[bmask][:, cells].tocsr(), N[bmask][:, cells].tocsr()) for K, N in mats]
    tot = sum(N for _, N in ms).tocoo()
    r, c = tot.row, tot.col
    k = np.stack([np.asarray(K[r, c]).ravel() for K, _ in ms], 1)
    n = np.stack([np.asarray(N[r, c]).ravel() for _, N in ms], 1)
    return {'cell': c, 'bin': np.flatnonzero(bmask)[r], 'k': k, 'n': n, 'n_cells': len(cells)}


def fit_theta_rna(Kr, Nr, gamma, cells_by_animal, info):
    """One M-step: RNA alt rate per genotype class with the genotypes fixed."""
    num, den = np.zeros(3), np.zeros(3)
    for a, cells in enumerate(cells_by_animal):
        k = np.asarray(Kr[:, cells].sum(1)).ravel()[info]
        n = np.asarray(Nr[:, cells].sum(1)).ravel()[info]
        g = gamma[a, info]
        num += g.T @ k
        den += g.T @ n
    th = num / np.maximum(den, 1e-9)
    th[0] = np.clip(th[0], 1e-4, s243.E_MAX)
    th[1] = np.clip(th[1], *s243.HET_BOUNDS)
    th[2] = np.clip(th[2] if den[2] > 0 else 1 - th[0], 1 - s243.E_MAX, 1 - 1e-4)
    return th, den


def implied(agree_n, n):
    """Sex-implied accuracy: a wrong animal is the other sex 4 times in 7."""
    if n == 0:
        return None
    mis = n - agree_n
    hi = stats.beta.ppf(0.975, mis + 1, n - mis + 1) if n else 1.0
    return {'n_sex_called': int(n), 'sex_agreement': agree_n / n,
            'implied_accuracy': 1 - (mis / n) * 7 / 4, 'implied_accuracy_lower95': 1 - hi * 7 / 4}


def main():
    t_all = time.time()
    WORK.mkdir(parents=True, exist_ok=True)
    R = {'design': DESIGN, 'post_hoc': []}
    meta = s242.load_meta()
    bcs = meta['barcode']
    a_idx = np.flatnonzero(meta['analysis'])
    na = a_idx.size
    asex = meta['sex'][a_idx]

    ref, _ = s243.stage_reference(meta)
    animal, half, animal_sex, names = ref['animal'], ref['half'], ref['sex'], ref['names']
    is_ref, nonref = animal >= 0, animal < 0

    # ATAC observations from 243's caches; refuse to recompute anything
    assert s243.manifest_path('indels').exists() and s243.manifest_path('fragments').exists()
    ind, _ = s243.stage_indels()
    z = np.load(s243.W242 / 'snps129.npz')
    snp = {k: z[k] for k in z.files}
    t0 = time.time()
    fr, _, _ = s243.stage_fragments(snp, ind)
    assert time.time() - t0 < 1800, 'fragments were recomputed, not read from cache'
    off, chrom_of_bin, _ = s243.bin_table()
    nbin = chrom_of_bin.size
    obs, _ = s243.observations(fr, off, bcs.size, nbin)
    del fr

    Kr, Nr = rna_observations(bcs, off, nbin)
    R['rna_observations'] = {'total': int(Nr.sum()), 'analysis_median': float(np.median(np.asarray(Nr[:, a_idx].sum(0)).ravel()))}
    print(f'RNA observations {R["rna_observations"]}', flush=True)

    G = {h: np.load(W243 / f'genotypes_snpindel_{h}.npz') for h in ('A', 'B', 'full')}
    for h in ('A', 'B'):
        assert list(G[h]['animals']) == names
    atac_mats = s243.channel_mats(obs, 'snpindel')
    rna_mats = [(Kr, Nr)]

    # RNA rates per half from that half's reference nuclei
    theta = {}
    for h, hv in (('A', 0), ('B', 1)):
        cells = [a_idx[(animal == a) & (half == hv)] for a in range(8)]
        th, den = fit_theta_rna(Kr, Nr, G[h]['gamma'], cells, G[h]['informative'])
        theta[h] = th
        R.setdefault('theta_rna', {})[h] = {'theta': th.tolist(), 'weighted_obs_by_class': den.tolist(),
                                            'theta_atac_snp_indel': G[h]['theta'].tolist()}
    print(f'theta_rna {R["theta_rna"]}', flush=True)

    def arm_mats(arm):
        if arm == 'J0':
            return atac_mats, {h: G[h]['theta'] for h in 'AB'}
        if arm == 'R0':
            return rna_mats, {h: theta[h][None] for h in 'AB'}
        return atac_mats + rna_mats, {h: np.vstack([G[h]['theta'], theta[h][None]]) for h in 'AB'}

    def evaluate(arm, use_sex):
        mats, th = arm_mats(arm)
        allow = s243.allowed_mask(asex, animal_sex) if use_sex else None
        tot = np.asarray(sum(N for _, N in mats).sum(0)).ravel()[a_idx]
        cal, post_h = {}, {}
        for hn, other in (('A', 1), ('B', 0)):
            gam = G[hn]['gamma']
            ent = entries_from(mats, a_idx, G[hn]['informative'])
            LL = s243.loglik(ent, gam, th[hn])
            logpi = s243.fit_prior(LL, allow)
            post = s243.posterior(LL, logpi, allow)
            post_h[hn] = post
            m = half == other
            cal[f'{hn}_full'] = s243.calib(post[m, :8].max(1), post[m, :8].argmax(1) == animal[m])
            pm_, pc_ = [], []
            for sd in s243.D['thin_seeds']:
                r_ = np.random.default_rng(sd)
                target = r_.choice(tot[nonref], na)
                frac = np.clip(target / np.maximum(tot, 1), 0, 1)
                frac[~m] = 0
                keep = m[ent['cell']]
                e2 = s243.thin({k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in ent.items()}, frac, r_)
                pt = s243.posterior(s243.loglik(e2, gam, th[hn]), logpi, allow)[m]
                pm_.append(pt[:, :8].max(1)); pc_.append(pt[:, :8].argmax(1) == animal[m])
            cal[f'{hn}_thinned'] = s243.calib(np.concatenate(pm_), np.concatenate(pc_))
        pf = (post_h['A'] + post_h['B']) / 2
        pf[half == 0] = post_h['B'][half == 0]
        pf[half == 1] = post_h['A'][half == 1]
        t95 = s243.pick_threshold(list(cal.values()), 0.95)
        t99 = s243.pick_threshold(list(cal.values()), 0.99)
        pm = pf[:, :8].max(1)
        summ = {'arm': arm, 'sex_input': use_sex, 't95': t95, 't99': t99,
                'n_t95': int((pm >= t95).sum()) if t95 else None,
                'n_t99': int((pm >= t99).sum()) if t99 else None,
                'acc_at_0.99_by_set': {k: v['cumulative']['0.99'] for k, v in cal.items()}}
        print(f'arm {arm}{" +sex" if use_sex else ""}: t95 {t95} n {summ["n_t95"]}, t99 {t99} n {summ["n_t99"]}', flush=True)
        return summ, pf

    arms = {}
    for name, sex_in in (('J0', False), ('R0', False), ('J1', False), ('J1s', True)):
        arms[name] = evaluate(name.rstrip('s'), sex_in) if name != 'J1s' else evaluate('J1', True)
    R['arms'] = {k: v[0] for k, v in arms.items()}
    rp = D['reproduce_243_L2']
    j0 = arms['J0'][0]
    # same thresholds, counts within 5 (243 scored with float64 genotypes in memory; the saved ones are float32)
    R['reproduces_243'] = bool(j0['t95'] == rp['t95'] and j0['t99'] == rp['t99'] and
                               abs(j0['n_t95'] - rp['n_t95']) <= 5 and abs(j0['n_t99'] - rp['n_t99']) <= 5)
    assert R['reproduces_243'], f'J0 does not reproduce 243 L2: {j0}'

    # dispositions
    pJ, pA, pR = arms['J1'][1], arms['J0'][1], arms['R0'][1]
    t99 = arms['J1'][0]['t99']
    assert t99 is not None, 'J1 has no 99% threshold'
    d243 = {l.split('\t')[0]: l.split('\t')[1] for l in (W243 / 'dispositions.tsv').read_text().splitlines()[1:]}
    dbl = np.array([d243[b] == 'DOUBLET' for b in bcs[a_idx]]) | (pJ[:, 8:].sum(1) >= D['pair_doublet_call'])
    cA, cR = pA[:, :8].argmax(1), pR[:, :8].argmax(1)
    conf = (pA[:, :8].max(1) >= D['conflict_posterior']) & (pR[:, :8].max(1) >= D['conflict_posterior'])
    conflict = conf & (cA != cR)
    call, pmax = pJ[:, :8].argmax(1), pJ[:, :8].max(1)
    is_animal = (pmax >= t99) & ~dbl & ~conflict
    disp = np.where(dbl, 'DOUBLET', np.where(conflict, 'CONFLICT', np.where(is_animal, 'ANIMAL',
                    np.where(np.isin(asex, ['F', 'M']), 'SEX_ONLY', 'UNASSIGNABLE'))))
    counts = {k: int((disp == k).sum()) for k in ('ANIMAL', 'DOUBLET', 'CONFLICT', 'SEX_ONLY', 'UNASSIGNABLE')}
    j0_t99 = (pA[:, :8].max(1) >= arms['J0'][0]['t99'])
    new = is_animal & ~j0_t99

    def purity(mask):
        sc = mask & np.isin(asex, ['F', 'M'])
        agree = int((animal_sex[call[sc]] == asex[sc]).sum())
        both = mask & conf
        return {'n': int(mask.sum()), 'sex': implied(agree, int(sc.sum())),
                'modality_both_ge_0.9': int(both.sum()),
                'modality_concordance': float((cA[both] == cR[both]).mean()) if both.any() else None,
                'modality_same_sex_disagreements': int(((cA != cR) & both & (animal_sex[cA] == animal_sex[cR])).sum())}
    singlets = ~dbl
    R['dispositions'] = {'counts': counts, 't99': t99,
                         'animal_frac_of_analysis': counts['ANIMAL'] / na,
                         'animal_frac_of_singlets': counts['ANIMAL'] / int(singlets.sum()),
                         'purity_all_animal': purity(is_animal), 'purity_new_vs_J0_t99': purity(new),
                         'purity_J0_t99_baseline': purity(j0_t99 & ~dbl)}
    q = lambda x: [float(v) for v in np.quantile(x, [.25, .5, .75])] if x.size else None
    atac_d = meta['atac_fragments'][a_idx]
    rna_n = np.asarray(Nr[:, a_idx].sum(0)).ravel()
    R['nuisance'] = {'new_atac_depth_q': q(atac_d[new]), 'j0_atac_depth_q': q(atac_d[j0_t99 & ~dbl]),
                     'new_rna_obs_q': q(rna_n[new]), 'j0_rna_obs_q': q(rna_n[j0_t99 & ~dbl]),
                     'unassigned_singlet_atac_depth_q': q(atac_d[singlets & ~is_animal & ~conflict])}
    p = D['pass']
    pa, pn = R['dispositions']['purity_all_animal'], R['dispositions']['purity_new_vs_J0_t99']
    R['pass'] = {'reproduces_243': R['reproduces_243'], 'j1_t99_exists': True,
                 'animal_gt_638': counts['ANIMAL'] > p['min_animal_gt'],
                 'sex_all': pa['sex']['implied_accuracy'] >= p['sex_implied_accuracy'],
                 'modality_all': (pa['modality_concordance'] or 0) >= p['modality_concordance'],
                 'sex_new': pn['sex'] is not None and pn['sex']['implied_accuracy'] >= p['sex_implied_accuracy'],
                 'modality_new': pn['modality_concordance'] is not None and pn['modality_concordance'] >= p['modality_concordance']}
    R['pass'] = {k: bool(v) for k, v in R['pass'].items()}
    R['pass']['overall'] = all(R['pass'].values())
    R['wall_seconds'] = time.time() - t_all
    (WORK / 'joint.json').write_text(json.dumps(R, indent=2, default=float))
    with open(WORK / 'dispositions.tsv', 'w') as fh:
        fh.write('barcode\tdisposition\tanimal\tposterior_J1\tanimal_J0\tposterior_J0\tanimal_R0\tposterior_R0\t'
                 'pair_mass_J1\trna_sex\tatac_fragments\trna_obs\treference_animal\n')
        for i, b in enumerate(bcs[a_idx]):
            fh.write('\t'.join([b, disp[i], names[call[i]] if disp[i] == 'ANIMAL' else 'NA', f'{pmax[i]:.4f}',
                                names[cA[i]], f'{pA[i, :8].max():.4f}', names[cR[i]], f'{pR[i, :8].max():.4f}',
                                f'{pJ[i, 8:].sum():.4f}', meta['sex_detail'][a_idx][i], str(atac_d[i]), str(int(rna_n[i])),
                                names[animal[i]] if animal[i] >= 0 else 'NA']) + '\n')
    print(json.dumps({k: R[k] for k in ('dispositions', 'nuisance', 'pass')}, indent=1, default=float), flush=True)


if __name__ == '__main__':
    main()

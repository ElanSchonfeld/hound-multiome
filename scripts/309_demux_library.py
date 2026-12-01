"""Animal demultiplexing of one pooled library from scratch, with the final DA3 method (307 equal-mix)."""
import os
os.environ['DEMUX_MIXES'] = '0.5'                     # 307's final model; read when 307 is imported
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')
from pathlib import Path
import argparse
import importlib.util
import json
import subprocess
import time
import numpy as np
from scipy import sparse

_spec = importlib.util.spec_from_file_location('s307', Path(__file__).resolve().parent / '307_demux_refine.py')
s307 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s307)
s306, s305, s243, s242 = s307.s522, s307.s521, s307.s243, s307.s243.s242
_spec = importlib.util.spec_from_file_location('s241', Path(__file__).resolve().parent / '241_demux_strain_blocks.py')
s241 = importlib.util.module_from_spec(_spec)
import sys as _sys
_argv, _sys.argv = _sys.argv, _sys.argv[:1]           # 241 parses sys.argv at import
_spec.loader.exec_module(s241)
_sys.argv = _argv

DATA = Path('/HOUND_DATA')
MM = DATA / 'mouse/adult/mcgill_multiome'
LIBS = {'da2': {'dir': MM / '2mo8Da-2', 'atac_cs': DATA / '_caches/demux_da2/cellsnp_atac',
                'rna_cs': DATA / '_caches/demux_da2/cellsnp_rna'},
        'da3': {'dir': MM / '2mo8Da-3/2mo8Da-3', 'atac_cs': DATA / '_caches/demux_129/cellsnp',
                'rna_cs': DATA / '_caches/demux_rna/cellsnp'}}
UMAP = MM / 'cleanstart/reports/step1/atac_v1/specificity_audit/joint_depth/display_umap.csv'
DESIGN = {'fixed': '2026-10-27, before any result of 309', 'window_bp': 1_000_000, 'seg_af': [0.04, 0.42],
          'seg_min_obs': 200, 'n_donor': 9, 'n_donor_fallback': [10, 11, 12], 'n_init': 50, 'max_iter_init': 30,
          'seed': 42, 'conf': 0.9, 'doublet_below': 0.9, 'min_sex_called': 10, 'sex_purity': 0.9,
          'da3_check': {'agreement': 0.98, 'animal_count_tolerance': 0.15, 'reference_animal_count': 941}}
D = DESIGN


def build_meta(lib):
    import csv
    L = LIBS[lib]
    called, frags = [], {}
    for r in csv.DictReader(open(L['dir'] / 'per_barcode_metrics.csv')):
        if r['is_cell'] == '1':
            called.append(r['barcode']); frags[r['barcode']] = int(r['atac_fragments'])
    work = DATA / f'_caches/demux_{lib}_full'
    work.mkdir(parents=True, exist_ok=True)
    bcf, tmp = work / 'called_barcodes.txt', work / 'sex.tsv'
    bcf.write_text('\n'.join(called) + '\n')
    if not tmp.exists():
        subprocess.run([str(s241.H5_PY), '-c', s241.SEX_CODE, str(L['dir'] / 'filtered_feature_bc_matrix.h5'), str(bcf),
                        str(tmp), ','.join(s241.SEX_GENES_Y)], check=True)
    sx = {l.split('\t')[0]: l.split('\t')[1:] for l in tmp.read_text().splitlines()[1:]}
    ana = {l.split(',')[0].split(':', 1)[1] for l in UMAP.read_text().splitlines()[1:] if l.startswith(lib + ':')}
    assert ana <= set(called), 'analysis nuclei must be called barcodes'
    xist = np.array([int(sx[b][0]) for b in called]); y = np.array([int(sx[b][1]) for b in called])
    sex = np.where((xist > 0) & (y == 0), 'F', np.where((y > 0) & (xist == 0), 'M', 'unknown'))
    det = np.where((xist > 0) & (y > 0), 'both', np.where(sex == 'unknown', 'neither', sex))
    meta = {'barcode': np.array(called), 'analysis': np.array([b in ana for b in called]),
            'atac_fragments': np.array([frags[b] for b in called]), 'sex': sex.astype(str), 'sex_detail': det.astype(str)}
    return meta, work


def windows_of_bins(chrom_of_bin, start):
    w = chrom_of_bin.astype(np.int64) * 1000 + start // D['window_bp']
    uw, inv = np.unique(w, return_inverse=True)
    return inv, uw


def vireo_fit(Kw, Nw, cells, seg, n_donor):
    from vireoSNP import vireo_wrap
    AD = sparse.csc_matrix(Kw[seg][:, cells]); DP = sparse.csc_matrix(Nw[seg][:, cells])
    return vireo_wrap(AD, DP, n_donor=n_donor, learn_GT=True, n_init=D['n_init'], max_iter_init=D['max_iter_init'],
                      random_seed=D['seed'], check_doublet=True, nproc=1)


def reference_from(res, sex):
    p, dbl = res['ID_prob'], res['doublet_prob'].sum(1)
    lab, ok = p.argmax(1), (p.max(1) >= D['conf']) & (dbl < D['doublet_below'])
    clusters, csex = [], []
    for k in range(p.shape[1]):
        f, m = int(((lab == k) & ok & (sex == 'F')).sum()), int(((lab == k) & ok & (sex == 'M')).sum())
        if f + m >= D['min_sex_called'] and max(f, m) / (f + m) >= D['sex_purity']:
            clusters.append(k); csex.append('F' if f > m else 'M')
    return lab, ok, clusters, csex


def main(lib):
    t0 = time.time()
    R = {'design': DESIGN, 'lib': lib}
    meta, work = build_meta(lib)
    bcs, a_idx = meta['barcode'], np.flatnonzero(meta['analysis'])
    R['n_called'], R['n_analysis'] = int(bcs.size), int(a_idx.size)
    print(f'{lib}: {bcs.size} called, {a_idx.size} analysis', flush=True)
    off, chrom_of_bin, bin_start = s243.bin_table()
    nbin = chrom_of_bin.size
    Ka, Na = s305.rna_observations(bcs, off, nbin, cs=LIBS[lib]['atac_cs'])
    Kr, Nr = s305.rna_observations(bcs, off, nbin, cs=LIBS[lib]['rna_cs'])
    R['obs_median_analysis'] = {'atac': float(np.median(np.asarray(Na[:, a_idx].sum(0)).ravel())),
                                'rna': float(np.median(np.asarray(Nr[:, a_idx].sum(0)).ravel()))}
    print(f"observations {R['obs_median_analysis']}", flush=True)

    # segments
    winv, wid = windows_of_bins(chrom_of_bin, bin_start)
    Wm = sparse.csr_matrix((np.ones(nbin), (winv, np.arange(nbin))), shape=(wid.size, nbin))
    Kw, Nw = (Wm @ Ka).tocsr(), (Wm @ Na).tocsr()
    pk, pn = np.asarray(Kw.sum(1)).ravel(), np.asarray(Nw.sum(1)).ravel()
    af = pk / np.maximum(pn, 1)
    seg = (af >= D['seg_af'][0]) & (af <= D['seg_af'][1]) & (pn >= D['seg_min_obs'])
    names = [f'{s243.AUTOS[w // 1000]}:{w % 1000}-{w % 1000 + 1}Mb' for w in wid]
    R['segregating_windows'] = int(seg.sum())
    if lib == 'da3':
        w242 = {l.split('\t')[0] for l in (s243.W242 / 'windows.tsv').read_text().splitlines()[1:] if l.split('\t')[4] == 'segregating'}
        mine = {n for n, s in zip(names, seg) if s}
        R['da3_overlap_with_242'] = {'mine': len(mine), '242': len(w242), 'both': len(mine & w242)}
    print(f"segregating 1 Mb windows: {int(seg.sum())} {R.get('da3_overlap_with_242', '')}", flush=True)

    # clustering
    asex = meta['sex'][a_idx]
    tried = {}
    for n_d in [D['n_donor']] + D['n_donor_fallback']:
        res = vireo_fit(Kw, Nw, a_idx, seg, n_d)
        lab, ok, clusters, csex = reference_from(res, asex)
        tried[n_d] = {'sex_pure_clusters': len(clusters), 'frac_confident': float(ok.mean()), 'n_F': csex.count('F'), 'n_M': csex.count('M')}
        print(f'vireo N={n_d}: {tried[n_d]}', flush=True)
        if len(clusters) == 8:
            break
    R['vireo'] = {'tried': tried, 'used_N': n_d, 'post_hoc': n_d != D['n_donor']}
    assert len(clusters) == 8, f'no N gave exactly 8 sex-pure clusters: {tried}'
    np.savez(work / 'vireo.npz', ID_prob=res['ID_prob'], doublet_prob=res['doublet_prob'], seg=seg)
    animal = np.full(a_idx.size, -1)
    for a, k in enumerate(clusters):
        animal[ok & (lab == k)] = a
    rng = np.random.default_rng(D['seed'])
    half = np.full(a_idx.size, -1)
    for a in range(8):
        idx = rng.permutation(np.flatnonzero(animal == a))
        half[idx[:idx.size // 2]] = 0; half[idx[idx.size // 2:]] = 1
    anames = [f'{lib}_a{k}_{s}' for k, s in zip(clusters, csex)]
    ref = {'animal': animal, 'half': half, 'sex': np.array(csex), 'names': anames}
    R['reference'] = {'per_animal': [int((animal == a).sum()) for a in range(8)], 'names': anames}

    # genotypes (ATAC only); indel slot left empty
    starts = np.r_[True, chrom_of_bin[1:] != chrom_of_bin[:-1]]
    zero = sparse.csr_matrix(Ka.shape)
    obs = {'Ks': Ka, 'Ns': Na, 'Ki': zero, 'Ni': zero}
    G = {}
    for name, sel in (('A', half == 0), ('B', half == 1), ('full', half >= 0)):
        cells = [a_idx[(animal == a) & sel] for a in range(8)]
        K = np.stack([np.asarray(Ka[:, c_].sum(1)).ravel() for c_ in cells])[..., None]
        N = np.stack([np.asarray(Na[:, c_].sum(1)).ravel() for c_ in cells])[..., None]
        f = s243.hmm_fit(K, N, starts)
        info = s243.informative_mask(f)
        G[name] = {'gamma': f['gamma'].astype(np.float32), 'theta': np.vstack([f['theta'], f['theta']]),
                   'informative': info, 'animals': np.array(anames)}
        np.savez(work / f'genotypes_{name}.npz', **G[name])
        print(f"HMM {name}: theta {np.round(f['theta'], 4).tolist()}, informative bins {int(info.sum())}", flush=True)
    R['genotypes'] = {k: {'informative_bins': int(v['informative'].sum()), 'theta_atac': v['theta'][0].tolist()} for k, v in G.items()}
    theta = {}
    for h, hv in (('A', 0), ('B', 1)):
        cells = [a_idx[(animal == a) & (half == hv)] for a in range(8)]
        theta[h], _ = s305.fit_theta_rna(Kr, Nr, G[h]['gamma'], cells, G[h]['informative'])
    R['theta_rna'] = {h: v.tolist() for h, v in theta.items()}

    c = dict(meta=meta, bcs=bcs, a_idx=a_idx, ref=ref, obs=obs, Kr=Kr, Nr=Nr, G=G, theta=theta,
             chrom_of_bin=chrom_of_bin, atac_cs=LIBS[lib]['atac_cs'], rna_cs=LIBS[lib]['rna_cs'])
    (work / 'pipeline.json').write_text(json.dumps(R, indent=2, default=float))
    s307.main(c, out=work, tag='')

    if lib == 'da3':                                  # known answer against 307's validated calls
        import csv
        mine = {r['barcode']: r for r in csv.DictReader(open(work / 'final_dispositions_v2.tsv'), delimiter='\t')}
        old = {r['barcode']: r for r in csv.DictReader(open(s307.WORK / 'final_dispositions_v2_equalmix.tsv'), delimiter='\t')}
        both = [b for b in old if old[b]['disposition'] == 'ANIMAL' and mine.get(b, {}).get('disposition') == 'ANIMAL']
        pairs = {}
        for b in both:
            pairs.setdefault(mine[b]['animal'], {}).setdefault(old[b]['animal'], 0)
            pairs[mine[b]['animal']][old[b]['animal']] += 1
        match = {m: max(v, key=v.get) for m, v in pairs.items()}
        agree = sum(match[mine[b]['animal']] == old[b]['animal'] for b in both) / max(len(both), 1)
        n_mine = sum(r['disposition'] == 'ANIMAL' for r in mine.values())
        chk = D['da3_check']
        R['da3_check'] = {'n_both_animal': len(both), 'agreement': agree, 'n_animal_309': n_mine,
                          'cluster_match': match, 'one_to_one': len(set(match.values())) == len(match),
                          'pass': bool(agree >= chk['agreement'] and len(set(match.values())) == 8 and
                                       abs(n_mine - chk['reference_animal_count']) <= chk['animal_count_tolerance'] * chk['reference_animal_count'])}
        print(f"DA3 known answer: {R['da3_check']}", flush=True)
    R['wall_seconds'] = time.time() - t0
    (work / 'pipeline.json').write_text(json.dumps(R, indent=2, default=float))


def final_context(lib):
    """The context the FINAL calls were made with: DA3 = 306/307 on 243's genotypes; DA2 = this script's run, rebuilt
    from its saved vireo fit and genotypes (no re-clustering)."""
    if lib == 'da3':
        return s306.setup(), s307.WORK / 'final_dispositions_v2_equalmix.tsv'
    meta, work = build_meta(lib)
    bcs, a_idx = meta['barcode'], np.flatnonzero(meta['analysis'])
    off, chrom_of_bin, _ = s243.bin_table()
    Ka, Na = s305.rna_observations(bcs, off, chrom_of_bin.size, cs=LIBS[lib]['atac_cs'])
    Kr, Nr = s305.rna_observations(bcs, off, chrom_of_bin.size, cs=LIBS[lib]['rna_cs'])
    v = np.load(work / 'vireo.npz')
    lab, ok, clusters, csex = reference_from({'ID_prob': v['ID_prob'], 'doublet_prob': v['doublet_prob']}, meta['sex'][a_idx])
    assert len(clusters) == 8
    animal = np.full(a_idx.size, -1)
    for a, k in enumerate(clusters):
        animal[ok & (lab == k)] = a
    rng = np.random.default_rng(D['seed'])
    half = np.full(a_idx.size, -1)
    for a in range(8):
        idx = rng.permutation(np.flatnonzero(animal == a))
        half[idx[:idx.size // 2]] = 0; half[idx[idx.size // 2:]] = 1
    names = [f'{lib}_a{k}_{s}' for k, s in zip(clusters, csex)]
    G = {h: dict(np.load(work / f'genotypes_{h}.npz')) for h in ('A', 'B', 'full')}
    assert [str(x) for x in G['full']['animals']] == names, 'saved genotypes do not match the rebuilt reference'
    theta = {}
    for h, hv in (('A', 0), ('B', 1)):
        cells = [a_idx[(animal == a) & (half == hv)] for a in range(8)]
        theta[h], _ = s305.fit_theta_rna(Kr, Nr, G[h]['gamma'], cells, G[h]['informative'])
    zero = sparse.csr_matrix(Ka.shape)
    c = dict(meta=meta, bcs=bcs, a_idx=a_idx, ref={'animal': animal, 'half': half, 'sex': np.array(csex), 'names': names},
             obs={'Ks': Ka, 'Ns': Na, 'Ki': zero, 'Ni': zero}, Kr=Kr, Nr=Nr, G=G, theta=theta, chrom_of_bin=chrom_of_bin)
    return c, work / 'final_dispositions_v2.tsv'


def _crossfit(c, mats, th, extra=None, logpis=None, thin_to=None, seed=0):
    """307's equal-mix posterior with cross-fitted genotypes; optional bin mask, fixed priors, or thinning of every
    nucleus to `thin_to` informative observations."""
    a_idx, half = c['a_idx'], c['ref']['half']
    post, lp, tot = {}, {}, {}
    for hn in 'AB':
        bm = c['G'][hn]['informative'] & (True if extra is None else extra)
        ent = s305.entries_from(mats, a_idx, bm)
        t = np.bincount(ent['cell'], weights=ent['n'].sum(1), minlength=a_idx.size)
        if thin_to is not None:
            frac = np.clip(thin_to / np.maximum(t, 1), 0, 1)[:, None].repeat(ent['n'].shape[1], 1)
            ent = s306.thin_ch(ent, frac, np.random.default_rng(seed))
        LL = s307.loglik_mix(ent, c['G'][hn]['gamma'], th[hn])
        lp[hn] = s307.fit_prior(LL) if logpis is None else logpis[hn]
        post[hn], tot[hn] = s243.posterior(LL, lp[hn]), t
    pf = (post['A'] + post['B']) / 2
    pf[half == 0] = post['B'][half == 0]; pf[half == 1] = post['A'][half == 1]
    tt = (tot['A'] + tot['B']) / 2
    tt[half == 0] = tot['B'][half == 0]; tt[half == 1] = tot['A'][half == 1]
    return pf, lp, tt


def extra_checks(lib):
    """Odd vs even chromosomes, evidence thinning curve, and the animal pair behind each doublet (for 308)."""
    import csv
    c, disp_path = final_context(lib)
    names = list(c['ref']['names'])
    rows = list(csv.DictReader(open(disp_path), delimiter='\t'))
    assert [r['barcode'] for r in rows] == list(c['bcs'][c['a_idx']]), 'disposition order'
    disp = np.array([r['disposition'] for r in rows])
    call = np.array([names.index(r['animal']) if r['disposition'] == 'ANIMAL' else -1 for r in rows])
    mats, th = s306.mats_theta(c, 'J1')
    pf, lp, tot = _crossfit(c, mats, th)
    isa = disp == 'ANIMAL'
    assert (pf[isa, :8].argmax(1) == call[isa]).mean() > 0.99, 'rebuilt model does not reproduce the final calls'
    out = {'lib': lib, 'names': names}
    odd = (c['chrom_of_bin'] % 2) == 0                     # chrom index 0 = chr1
    po, _, _ = _crossfit(c, mats, th, extra=odd, logpis=lp)
    pe, _, _ = _crossfit(c, mats, th, extra=~odd, logpis=lp)
    both = isa & (po[:, :8].max(1) >= 0.9) & (pe[:, :8].max(1) >= 0.9)
    M = np.zeros((8, 8), int)
    np.add.at(M, (po[both, :8].argmax(1), pe[both, :8].argmax(1)), 1)
    out['odd_even'] = {'matrix_odd_rows_even_cols': M.tolist(), 'n_both_confident': int(both.sum()),
                       'n_animal': int(isa.sum()), 'odd_matches_final': float((po[both, :8].argmax(1) == call[both]).mean())}
    print(f"odd/even: {int(np.trace(M))} of {int(M.sum())} agree", flush=True)
    ks = [2, 4, 8, 16, 32, 64, 128, 256]
    curve = []
    for k in ks:
        acc, conf, n = [], [], []
        for sd in (1, 2, 3):
            pt, _, _ = _crossfit(c, mats, th, logpis=lp, thin_to=k, seed=sd)
            m = isa & (tot >= k)
            acc.append(float((pt[m, :8].argmax(1) == call[m]).mean())); n.append(int(m.sum()))
            conf.append(float(((pt[m, :8].argmax(1) == call[m]) & (pt[m, :8].max(1) >= 0.9)).mean()))
        curve.append({'k': k, 'same_animal': float(np.mean(acc)), 'same_animal_confident': float(np.mean(conf)), 'n': int(np.mean(n))})
        print(f"thin to {k}: same animal {np.mean(acc):.3f}, confident {np.mean(conf):.3f}", flush=True)
    out['thinning'] = curve
    out['informative_obs_assigned'] = tot[isa].astype(int).tolist()
    dbl = disp == 'DOUBLET'
    pairs = [(j, k) for (j, k, m) in s307.COMPS]
    best = pf[dbl, 8:].argmax(1)
    sx = c['ref']['sex']
    out['doublet_pairs'] = [{'barcode': b, 'a': names[pairs[q][0]], 'b': names[pairs[q][1]],
                             'pair_sexes': ''.join(sorted(sx[pairs[q][0]] + sx[pairs[q][1]])),
                             'genotype_pair_mass': float(pf[i, 8:].sum())}
                            for i, b, q in zip(np.flatnonzero(dbl), c['bcs'][c['a_idx']][dbl], best)]
    work = DATA / f'_caches/demux_{lib}_full'
    (work / 'extra_checks.json').write_text(json.dumps(out, indent=1))
    print(work / 'extra_checks.json', flush=True)


def prep_windows(lib):
    """Per-nucleus 1 Mb window allele counts (ATAC and RNA) for the analysis nuclei, for the summary figure (308)."""
    meta, work = build_meta(lib)
    bcs, a_idx = meta['barcode'], np.flatnonzero(meta['analysis'])
    off, chrom_of_bin, bin_start = s243.bin_table()
    winv, wid = windows_of_bins(chrom_of_bin, bin_start)
    Wm = sparse.csr_matrix((np.ones(chrom_of_bin.size), (winv, np.arange(chrom_of_bin.size))), shape=(wid.size, chrom_of_bin.size))
    out = {}
    for ch in ('atac', 'rna'):
        K, N = s305.rna_observations(bcs, off, chrom_of_bin.size, cs=LIBS[lib][f'{ch}_cs'])
        out[f'K_{ch}'], out[f'N_{ch}'] = (Wm @ K)[:, a_idx].toarray(), (Wm @ N)[:, a_idx].toarray()
    np.savez_compressed(work / 'windows_analysis.npz', **out, barcodes=bcs[a_idx],
                        windows=np.array([f'{s243.AUTOS[w // 1000]}:{w % 1000}' for w in wid]))
    print(work / 'windows_analysis.npz', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--lib', required=True, choices=sorted(LIBS))
    ap.add_argument('--prep-windows', action='store_true', help='only write window counts for the figure')
    ap.add_argument('--extra-checks', action='store_true', help='odd/even chromosomes, thinning curve, doublet pairs')
    a = ap.parse_args()
    prep_windows(a.lib) if a.prep_windows else extra_checks(a.lib) if a.extra_checks else main(a.lib)

"""Fifth DA3 demultiplexing step: the most analysis nuclei with a calibrated animal label, and a."""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import combinations
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import time
import numpy as np
from scipy import sparse, stats

# 241/242 code reused by import (CIGAR walking, meta, ARI, Cramer's V, window grid, caching)
_spec = importlib.util.spec_from_file_location(
    's242', Path(__file__).resolve().parent / '242_demux_129_genomewide.py')
s242 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s242)

# ---------------------------------------------------------------- paths
DRIVE = s242.DRIVE
BAM, FASTA, BCF = s242.BAM, s242.FASTA, s242.BCF
W242 = s242.WORK
REF_FIT = W242 / 'vireo' / 'real_N9_s42.npz'
G242 = W242 / 'genomewide.json'
WORK = DRIVE / 'Awatramani Lab/data/_caches/demux_max'
MGP_DIR = WORK / 'mgp_download'
ENV_BIN = s242.ENV_BIN
MGP_INDEL = ('https://ftp.ebi.ac.uk/pub/databases/mousegenomes/REL-1505-SNPs_Indels/'
             'strain_specific_vcfs/{}.mgp.v5.indels.dbSNP142.normed.vcf.gz')

# ---------------------------------------------------------------- design (see header)
DESIGN = {
    'fixed': '2026-10-15, before any result of 243 existed',
    'reference': {'fit': 'vireo N=9 seed 42 from 242', 'conf': 0.9, 'doublet_below': 0.9,
                  'animal_rule': '>= 10 sex-called confident nuclei, >= 90% one sex; exactly 8',
                  **json.loads((Path(__file__).resolve().parents[1] / 'configs/demux_reference_checks.json').read_text())},
    'split_seed': 42, 'bin_bp': 100_000, 'chromosomes': 'chr1-chr19',
    'indels': {'max_len': 30, 'max_repeat_region_bp': 30, 'pad_bp': 2, 'flank_bp': 10,
               'drop_overlapping_regions': True},
    'hmm': {'states': [0, 1, 2], 'het_bounds': [0.3, 0.6], 'e_max': 0.1, 'max_iter': 60,
            'tol': 0.01, 'init': {'e': 0.005, 'h': 0.45, 'hom': 0.99, 'rho': 0.01}},
    'informative_min_range': 0.2,
    'doublet_mixing': 0.5, 'prior_em_iters': 300, 'prior_pseudocount': 1.0,
    'posterior_grid': [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99, 0.995, 0.999],
    'accuracy_targets': [0.95, 0.99], 'min_above_threshold': 30, 'thin_seeds': [1, 2, 3],
    'arms': {'L1a': ['snp', 'w96', False], 'L1': ['snp', 'all', False],
             'L2': ['snpindel', 'all', False], 'L1s': ['snp', 'all', True],
             'L3': ['snpindel', 'all', True]},
    'final_arm_rule': 'L3 if t95 exists, odd/even consistency above every permutation in both '
                      'directions, and planted control with sex at 1x >= 0.95 accurate at L3 t95; '
                      'else L2',
    'doublet_call': 0.9, 'n_perm': 2000, 'sim_seeds': [1, 2, 3], 'sim_scales': [1.0, 2.7],
}
D = DESIGN
SPLIT_SEED = D['split_seed']
BIN_BP = D['bin_bp']
AUTOS = tuple(f'chr{i}' for i in range(1, 20))
MAX_INDEL_LEN = D['indels']['max_len']
MAX_REPEAT = D['indels']['max_repeat_region_bp']
INDEL_PAD = D['indels']['pad_bp']
INDEL_FLANK = D['indels']['flank_bp']
HET_BOUNDS = tuple(D['hmm']['het_bounds'])
E_MAX = D['hmm']['e_max']
INFO_RANGE = D['informative_min_range']
GRID = tuple(D['posterior_grid'])
MIN_ABOVE = D['min_above_threshold']
N_PERM = D['n_perm']
STRAINS_129 = s242.STRAINS_129
MIN_MAPQ, MIN_ALIGNED = s242.MIN_MAPQ, s242.MIN_ALIGNED
CHUNK_BP, CHUNK_MARGIN_BP = s242.CHUNK_BP, s242.CHUNK_MARGIN_BP
RECOUNT_WORKERS = 3              # each runs samtools plus a parser, so about 6 cores
KNOWN_ANSWER_N = 20_000
PAIRS = list(combinations(range(8), 2))
# POST HOC arms (added after results; see header): informative bins restricted to bins where at
# least two animals have confident (>= 0.9) and different genotype calls
POST_HOC_ARMS = {'L2c': ['snpindel', 'conf', False], 'L3c': ['snpindel', 'conf', True]}
ARMS_ALL = {**DESIGN['arms'], **POST_HOC_ARMS}
NCOMP = 8 + len(PAIRS)

STAGES = {
    'indels': ['STRAINS_129', 'MGP_INDEL', 'FASTA', 'MAX_INDEL_LEN', 'MAX_REPEAT', 'INDEL_PAD',
               'INDEL_FLANK', 'KNOWN_ANSWER_N'],
    'fragments': ['BAM', 'BCF', 'MIN_MAPQ', 'MIN_ALIGNED', 'CHUNK_BP', 'CHUNK_MARGIN_BP'],
}
UPSTREAM = {'fragments': ['indels']}


def params_for(stage):
    g = globals()
    p = {k: str(g[k]) for k in STAGES[stage]}
    for up in UPSTREAM.get(stage, []):
        p.update({f'{up}.{k}': v for k, v in params_for(up).items()})
    if stage == 'fragments':      # the SNP set is 242's; a changed set must invalidate this stage
        p['snps129.npz.size'] = str((W242 / 'snps129.npz').stat().st_size)
    return p


def manifest_path(stage):
    return WORK / f'_{stage}.manifest.json'


def cached(stage, *outputs):
    mp = manifest_path(stage)
    if not mp.exists() or not all(Path(o).exists() for o in outputs):
        return False
    return json.loads(mp.read_text()) == params_for(stage)


def seal(stage):
    manifest_path(stage).write_text(json.dumps(params_for(stage), indent=2))
    (WORK / f'_{stage}.inprogress.json').unlink(missing_ok=True)


def reset_if_stale(stage, d):
    prog = WORK / f'_{stage}.inprogress.json'
    for mp in (manifest_path(stage), prog):
        if mp.exists() and json.loads(mp.read_text()) != params_for(stage) and d.exists():
            shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)
    manifest_path(stage).unlink(missing_ok=True)
    prog.write_text(json.dumps(params_for(stage), indent=2))


def run(cmd, **kw):
    cmd = ['nice', '-n', '10', str(ENV_BIN / cmd[0])] + [str(c) for c in cmd[1:]]
    return subprocess.run(cmd, check=True, cwd=WORK, **kw)   # cwd: no index lands in the repo


WALL = {}


def tick(name, t0):
    WALL[name] = round(WALL.get(name, 0.0) + time.time() - t0, 1)


qtiles = s242.qtiles


# ---------------------------------------------------------------- stage 1: reference partition
def stage_reference(meta):
    """242's N = 9 fit, its 8 sex-pure animals, and the seed-42 A/B halves of each animal."""
    z = np.load(REF_FIT)
    p, dbl = z['ID_prob'], z['doublet_prob'].sum(1)
    assert p.shape[0] == int(meta['analysis'].sum()), 'N = 9 fit does not match the analysis set'
    lab = p.argmax(1)
    ok = (p.max(1) >= D['reference']['conf']) & (dbl < D['reference']['doublet_below'])
    sex = meta['sex'][meta['analysis']]
    g = json.loads(G242.read_text())['post_hoc']['grid_by_n']['9']
    frac, pur = float(ok.mean()), s242.sex_purity(lab[ok], sex[ok])
    assert abs(frac - D['reference']['check_242_frac_assigned']) < 1e-9, frac
    assert abs(pur - D['reference']['check_242_sex_purity']) < 1e-9, pur
    assert abs(frac - g['frac_assigned_0.9']) < 1e-9
    clusters, csex, per = [], [], {}
    for c in range(p.shape[1]):
        f, m = int(((lab == c) & ok & (sex == 'F')).sum()), int(((lab == c) & ok & (sex == 'M')).sum())
        per[c] = {'F': f, 'M': m, 'unknown': int(((lab == c) & ok & (sex == 'unknown')).sum())}
        if f + m >= 10 and max(f, m) / (f + m) >= 0.9:
            clusters.append(c)
            csex.append('F' if f > m else 'M')
    assert len(clusters) == 8, f'expected 8 sex-pure clusters, got {clusters}'
    animal = np.full(p.shape[0], -1)
    for a, c in enumerate(clusters):
        animal[ok & (lab == c)] = a
    rng = np.random.default_rng(SPLIT_SEED)
    half = np.full(p.shape[0], -1)
    for a in range(8):
        idx = rng.permutation(np.flatnonzero(animal == a))
        half[idx[:idx.size // 2]] = 0
        half[idx[idx.size // 2:]] = 1
    names = [f'v{c}_{s}' for c, s in zip(clusters, csex)]
    rec = {'clusters_used_as_animals': clusters, 'animal_names': names, 'animal_sex': csex,
           'excluded_components': [c for c in range(p.shape[1]) if c not in clusters],
           'per_cluster_sex_confident': per, 'frac_confident': frac, 'sex_purity': pur,
           'n_reference_per_animal': [int((animal == a).sum()) for a in range(8)],
           'n_half_A': [int(((animal == a) & (half == 0)).sum()) for a in range(8)],
           'n_half_B': [int(((animal == a) & (half == 1)).sum()) for a in range(8)],
           'n_confident_in_excluded_components': int((ok & (animal < 0)).sum())}
    return {'animal': animal, 'half': half, 'sex': np.array(csex), 'names': names,
            'vireo_lab': lab, 'vireo_ok': ok, 'vireo_pmax': p.max(1)}, rec


# ---------------------------------------------------------------- stage: indels
def mgp_indel_file(strain):
    return MGP_DIR / Path(MGP_INDEL.format(strain)).name


def strain_indels(strain):
    view = subprocess.Popen([str(ENV_BIN / 'bcftools'), 'view', '-f', 'PASS', '-m2', '-M2',
                             '-v', 'indels', '-i', 'GT="AA" && FMT/FI=1', str(mgp_indel_file(strain))],
                            stdout=subprocess.PIPE, cwd=WORK)
    q = subprocess.Popen([str(ENV_BIN / 'bcftools'), 'query', '-f', '%CHROM\t%POS\t%REF\t%ALT\n'],
                         stdin=view.stdout, stdout=subprocess.PIPE, text=True, bufsize=1 << 20, cwd=WORK)
    view.stdout.close()
    keep = {c[3:] for c in AUTOS}
    out = set(line.rstrip('\n') for line in q.stdout if line.split('\t', 1)[0] in keep)
    assert q.wait() == 0 and view.wait() == 0, f'bcftools failed on {strain}'
    return out


def chrom_seq(chrom):
    r = run(['samtools', 'faidx', FASTA, chrom], capture_output=True, text=True)
    return ''.join(r.stdout.split('\n')[1:]).upper()


def stage_indels():
    npz, summ = WORK / 'indels129.npz', WORK / 'indels129_summary.json'
    if cached('indels', npz, summ):
        z = np.load(npz)
        return {k: z[k] for k in z.files}, json.loads(summ.read_text())
    names, md5 = {}, {}
    for s in STRAINS_129:
        f = mgp_indel_file(s)
        names[s] = run(['bcftools', 'query', '-l', f], capture_output=True, text=True).stdout.split()
        want = Path(str(f) + '.md5').read_text().split()[0]
        got = hashlib.md5()
        with open(f, 'rb') as fh:
            while chunk := fh.read(1 << 24):
                got.update(chunk)
        assert got.hexdigest() == want, f'{f.name} md5 mismatch'
        md5[s] = want
    assert all(names[s] == [s] for s in STRAINS_129), f'MGP sample names differ: {names}'
    with ThreadPoolExecutor(3) as ex:
        sets = dict(zip(STRAINS_129, ex.map(strain_indels, STRAINS_129)))
    shared = set.intersection(*sets.values())
    recs = {}
    drop = {'not_simple_normalized': 0, 'too_long': 0}
    for line in shared:
        c, p, r, a = line.split('\t')
        if not (set(r) <= set('ACGT') and set(a) <= set('ACGT') and r[0] == a[0]
                and (len(r) == 1) != (len(a) == 1)):
            drop['not_simple_normalized'] += 1
            continue
        L = abs(len(r) - len(a))
        if L > MAX_INDEL_LEN:
            drop['too_long'] += 1
            continue
        recs.setdefault('chr' + c, []).append((int(p), r, a))
    ka = {'n': 0, 'agree': 0, 'shift_plus1': 0, 'shift_minus1': 0}
    rng = np.random.default_rng(SPLIT_SEED)
    cols = {k: [] for k in ('chrom', 'pos', 'kind', 'L', 'r0', 'r1')}
    drop.update({'ref_mismatch': 0, 'repeat_region_too_long': 0, 'overlapping_regions': 0})
    n_total = sum(len(v) for v in recs.values())
    ka_p = min(1.0, KNOWN_ANSWER_N / max(n_total, 1))
    for ci, c in enumerate(AUTOS):
        v = sorted(recs.get(c, []))
        if not v:
            continue
        seq = chrom_seq(c)
        rows = []
        for p, r, a in v:
            p0 = p - 1                                  # 0-based anchor
            ok = seq[p0:p0 + len(r)] == r
            if rng.random() < ka_p:
                ka['n'] += 1
                ka['agree'] += ok
                ka['shift_plus1'] += seq[p0 + 1:p0 + 1 + len(r)] == r
                ka['shift_minus1'] += seq[p0 - 1:p0 - 1 + len(r)] == r
            if not ok:
                drop['ref_mismatch'] += 1
                continue
            if len(r) > 1:                              # deletion of seq[p0+1 : p0+1+L]
                L, kind = len(r) - 1, 0
                d = seq[p0 + 1:p0 + 1 + L]
                sr = 0
                while p0 + 1 + L + sr < len(seq) and seq[p0 + 1 + L + sr] == d[sr % L] and sr <= MAX_REPEAT:
                    sr += 1
                sl = 0
                while p0 - sl >= 0 and seq[p0 - sl] == d[(L - 1 - sl) % L] and sl <= MAX_REPEAT:
                    sl += 1
                lo, hi = p - sl - INDEL_PAD, p + sr + L + INDEL_PAD
            else:                                       # insertion of a[1:] after the anchor
                L, kind = len(a) - 1, 1
                ins = a[1:]
                sr = 0
                while p0 + 1 + sr < len(seq) and seq[p0 + 1 + sr] == ins[sr % L] and sr <= MAX_REPEAT:
                    sr += 1
                sl = 0
                while p0 - sl >= 0 and seq[p0 - sl] == ins[(L - 1 - sl) % L] and sl <= MAX_REPEAT:
                    sl += 1
                lo, hi = p - sl - INDEL_PAD, p + sr + INDEL_PAD
            if sr + sl > MAX_REPEAT:
                drop['repeat_region_too_long'] += 1
                continue
            rows.append((p, kind, L, lo, hi))
        del seq
        rows.sort()
        keep = np.ones(len(rows), bool)
        for i in range(1, len(rows)):
            if rows[i][3] - INDEL_FLANK <= rows[i - 1][4] + INDEL_FLANK:
                keep[i] = keep[i - 1] = False
        drop['overlapping_regions'] += int((~keep).sum())
        for (p, kind, L, lo, hi), k in zip(rows, keep):
            if k:
                for key, val in zip(('chrom', 'pos', 'kind', 'L', 'r0', 'r1'), (ci, p, kind, L, lo, hi)):
                    cols[key].append(val)
        print(f'indels: {c} kept {int(keep.sum())}', flush=True)
    ind = {k: np.array(v, dtype=np.int64) for k, v in cols.items()}
    agree = ka['agree'] / max(ka['n'], 1)
    shifted = {'+1': ka['shift_plus1'] / max(ka['n'], 1), '-1': ka['shift_minus1'] / max(ka['n'], 1)}
    kac = {'n_sampled': ka['n'], 'mm10_equals_vcf_ref': agree, 'same_check_shifted_one_base': shifted,
           'passed': bool(agree >= s242.KNOWN_ANSWER_MIN and
                          all(v <= s242.KNOWN_ANSWER_SHIFTED_MAX for v in shifted.values()))}
    print(f'indels: known-answer {kac}', flush=True)
    assert kac['passed'], 'MGP indel coordinates do not line up with mm10; refusing to go on'
    summary = {'md5_verified': md5, 'strain_header_names': names,
               'per_strain_hom_nonref_pass_indels': {s: len(v) for s, v in sets.items()},
               'shared_all_three': len(shared), 'dropped': drop, 'kept': int(ind['pos'].size),
               'kept_deletions': int((ind['kind'] == 0).sum()),
               'kept_insertions': int((ind['kind'] == 1).sum()),
               'length_quantiles': qtiles(ind['L'], (.5, .9, .99)),
               'region_bp_quantiles': qtiles(ind['r1'] - ind['r0'], (.5, .9, .99)),
               'known_answer_check': kac}
    np.savez(npz, **ind)
    summ.write_text(json.dumps(summary, indent=2))
    seal('indels')
    return ind, summary


# ---------------------------------------------------------------- stage: fragments
def read_events(p0, cigar):
    """Indel events of one read: (kind 0 del / 1 ins, first ref base of the event interval,
    last ref base, length). Insertion after ref base a: interval (a, a); deletion of a+1..a+n
    after anchor a: (a, a + n)."""
    ev, r = [], p0
    for n, op in s242.CIGAR_RE.findall(cigar):
        n = int(n)
        if op in 'M=X':
            r += n
        elif op == 'I':
            ev.append((1, r - 1, r - 1, n))
        elif op == 'D':
            ev.append((0, r - 1, r - 1 + n, n))
            r += n
        elif op == 'N':
            r += n
    return ev


def indel_call(ev, kind, L, lo, hi):
    """0 ref, 1 alt, 2 uncallable, for a read that covers [lo - FLANK, hi + FLANK]."""
    inside = [e for e in ev if e[2] >= lo and e[1] <= hi]
    if not inside:
        return 0
    if len(inside) == 1 and inside[0][0] == kind and inside[0][3] == L:
        return 1
    return 2


def merge(state, code):
    return code if state == -2 or state == code else -1


def fragment_chunk(chrom, start, end, spos, sref, salt, ipos, ikind, ilen, ilo, ihi, bcf, bed, out):
    """One record per fragment of a called barcode: SNP call collapsed over its SNPs, indel call
    collapsed over its indels (mates that disagree make -1), first site position, site counts.
    Reads are scored by the chunk holding their start (242's rule)."""
    t0 = time.time()
    barcodes = Path(bcf).read_text().split()
    bi = {b: i for i, b in enumerate(barcodes)}
    clo, chi = ilo - INDEL_FLANK, ihi + INDEL_FLANK
    iread = np.zeros((ipos.size, 3), np.int64)
    frag = {}
    st = {'anomalous_pair': 0, 'short_aligned': 0, 'reads_with_call': 0}
    proc = subprocess.Popen(['nice', '-n', '10', str(ENV_BIN / 'samtools'), 'view', '-L', str(bed),
                             '-q', str(MIN_MAPQ), '-F', '0x704', '-D', f'CB:{bcf}', str(BAM),
                             f'{chrom}:{start + 1}-{end}'],
                            stdout=subprocess.PIPE, text=True, bufsize=1 << 20)
    for line in proc.stdout:
        f = line.split('\t', 11)
        p0 = int(f[3])
        if p0 <= start or p0 > end:
            continue
        flag = int(f[1])
        if flag & 1 and not flag & 2:
            st['anomalous_pair'] += 1
            continue
        cig = f[5]
        ops = s242.CIGAR_RE.findall(cig)
        if sum(int(x) for x, op in ops if op in 'M=X') < MIN_ALIGNED:
            st['short_aligned'] += 1
            continue
        last = p0 + sum(int(x) for x, op in ops if op in 'MDN=X') - 1
        cell = bi.get(s242.CB_RE.search(f[11]).group(1))
        if cell is None:
            continue
        calls = []
        lo, hi = np.searchsorted(spos, p0), np.searchsorted(spos, last, side='right')
        if lo < hi:
            qmap = s242.ref_to_query(p0, cig, spos[lo:hi].tolist())
            for k in range(lo, hi):
                qo = qmap.get(int(spos[k]))
                if qo is None:
                    continue
                b = f[9][qo]
                if b == salt[k]:
                    calls.append((0, int(spos[k]), 1))
                elif b == sref[k]:
                    calls.append((0, int(spos[k]), 0))
        a = np.searchsorted(clo, p0)
        b_ = np.searchsorted(clo, last - 2 * INDEL_FLANK, side='right')
        if a < b_:
            ev = None
            for t in range(a, b_):
                if clo[t] < p0 or chi[t] > last:
                    continue
                if ev is None:
                    ev = read_events(p0, cig)
                code = indel_call(ev, ikind[t], ilen[t], ilo[t], ihi[t])
                iread[t, code] += 1
                if code < 2:
                    calls.append((1, int(ipos[t]), code))
        if not calls:
            continue
        st['reads_with_call'] += 1
        r = frag.get(f[0])
        if r is None:
            r = frag[f[0]] = [cell, 1 << 40, -2, 0, -2, 0]
        for ch, pos, code in calls:
            r[1] = min(r[1], pos)
            r[2 + 2 * ch] = merge(r[2 + 2 * ch], code)
            r[3 + 2 * ch] += 1
    assert proc.wait() == 0, f'samtools failed on {chrom}:{start}'
    arr = np.array(list(frag.values()), dtype=np.int64).reshape(-1, 6)
    tmp = Path(str(out)[:-4] + '.tmp.npz')
    np.savez(tmp, cell=arr[:, 0].astype(np.int32), pos=arr[:, 1].astype(np.int64),
             snp=arr[:, 2].astype(np.int8), nsnp=arr[:, 3].astype(np.int32),
             ind=arr[:, 4].astype(np.int8), nind=arr[:, 5].astype(np.int32), iread=iread,
             stats=json.dumps(st))
    tmp.rename(out)
    Path(bed).unlink()
    return f'{chrom}:{start // 1_000_000}-{end // 1_000_000}Mb', len(frag), round(time.time() - t0, 1)


def stage_fragments(snp, ind):
    d = WORK / 'fragments'
    lens = {c: l for c, l in (ln.split('\t')[:2] for ln in open(str(FASTA) + '.fai'))}
    lens = {c: int(l) for c, l in lens.items()}
    jobs = []
    for ci, c in enumerate(AUTOS):
        sidx = np.flatnonzero(snp['chrom'] == s242.CHROMS.index(c))
        sp = snp['pos'][sidx]
        iidx = np.flatnonzero(ind['chrom'] == ci)
        ip = ind['pos'][iidx]
        for s in range(0, lens[c], CHUNK_BP):
            e = min(s + CHUNK_BP, lens[c])
            sl, sh = np.searchsorted(sp, s + 1), np.searchsorted(sp, e + CHUNK_MARGIN_BP, side='right')
            il, ih = np.searchsorted(ip, s + 1), np.searchsorted(ip, e + CHUNK_MARGIN_BP, side='right')
            if sh == sl and ih == il:
                continue
            jobs.append((c, s, e, sidx[sl:sh], iidx[il:ih]))
    parts = [d / f'{c}_{s}.npz' for c, s, e, _, _ in jobs]
    t0 = time.time()
    if not cached('fragments', *parts):
        reset_if_stale('fragments', d)
        todo = [i for i, f in enumerate(parts) if not f.exists()]
        print(f'fragments: {len(todo)} of {len(jobs)} 10 Mb chunks, {RECOUNT_WORKERS} at a time',
              flush=True)
        with ProcessPoolExecutor(RECOUNT_WORKERS) as ex:
            futs = []
            for i in todo:
                c, s, e, si, ii = jobs[i]
                bed = d / f'{c}_{s}.bed'
                lines = [(p - 1, p) for p in snp['pos'][si]] + \
                        [(lo - INDEL_FLANK - 1, hi + INDEL_FLANK) for lo, hi in zip(ind['r0'][ii], ind['r1'][ii])]
                lines.sort()
                bed.write_text(''.join(f'{c}\t{max(a, 0)}\t{b}\n' for a, b in lines))
                o = np.argsort(ind['r0'][ii] - INDEL_FLANK, kind='stable')
                ii = ii[o]
                futs.append(ex.submit(fragment_chunk, c, s, e, snp['pos'][si],
                                      np.array([s242.BASES[x] for x in snp['ref'][si]]),
                                      np.array([s242.BASES[x] for x in snp['alt'][si]]),
                                      ind['pos'][ii], ind['kind'][ii], ind['L'][ii], ind['r0'][ii],
                                      ind['r1'][ii], str(BCF), str(bed), parts[i]))
            for j, f in enumerate(futs):
                print(f'  {j + 1}/{len(todo)} {f.result()} elapsed {time.time() - t0:.0f}s', flush=True)
        seal('fragments')
        tick('fragments', t0)
    out = {k: [] for k in ('chrom', 'cell', 'pos', 'snp', 'nsnp', 'ind', 'nind')}
    iread = np.zeros((ind['pos'].size, 3), np.int64)
    st = {}
    for (c, s, e, si, ii), f in zip(jobs, parts):
        z = np.load(f)
        for k in ('cell', 'pos', 'snp', 'nsnp', 'ind', 'nind'):
            out[k].append(z[k])
        out['chrom'].append(np.full(z['cell'].size, AUTOS.index(c), np.int8))
        o = np.argsort(ind['r0'][ii] - INDEL_FLANK, kind='stable')
        iread[ii[o]] += z['iread']
        for k, v in json.loads(str(z['stats'])).items():
            st[k] = st.get(k, 0) + v
    out = {k: np.concatenate(v) for k, v in out.items()}
    return out, iread, st


# ---------------------------------------------------------------- observations
def bin_table():
    lens = {ln.split('\t')[0]: int(ln.split('\t')[1]) for ln in open(str(FASTA) + '.fai')}
    off, chrom_of_bin, start = {}, [], []
    for ci, c in enumerate(AUTOS):
        off[c] = len(chrom_of_bin)
        nb = -(-lens[c] // BIN_BP)
        chrom_of_bin += [ci] * nb
        start += [k * BIN_BP for k in range(nb)]
    return off, np.array(chrom_of_bin), np.array(start)


def observations(fr, off, n_cell, n_bin):
    """Per (bin, called cell) fragment counts in two channels: SNP fragments, and indel-only
    fragments (no SNP call). A fragment whose SNP and indel calls disagree is dropped."""
    offs = np.array([off[c] for c in AUTOS])
    b = offs[fr['chrom']] + (fr['pos'] - 1) // BIN_BP
    has_s = fr['snp'] >= 0
    has_i = fr['ind'] >= 0
    clash = has_s & has_i & (fr['snp'] != fr['ind'])
    s = has_s & ~clash
    i = has_i & ~has_s & (fr['snp'] != -1)
    mk = lambda m, v: sparse.csr_matrix((v[m].astype(np.float64), (b[m], fr['cell'][m])),
                                        shape=(n_bin, n_cell))
    one = np.ones(fr['cell'].size)
    obs = {'Ks': mk(s, fr['snp'].astype(float)), 'Ns': mk(s, one),
           'Ki': mk(i, fr['ind'].astype(float)), 'Ni': mk(i, one)}
    stats_ = {'fragments_snp_call': int(s.sum()), 'fragments_indel_only_call': int(i.sum()),
              'fragments_snp_and_indel_agree': int((has_s & has_i & ~clash).sum()),
              'fragments_snp_indel_disagree_dropped': int(clash.sum()),
              'fragments_snp_mate_conflict': int((fr['snp'] == -1).sum()),
              'fragments_indel_mate_conflict': int((fr['ind'] == -1).sum())}
    return obs, stats_


def channel_mats(obs, chan):
    if chan == 'snp':
        return [(obs['Ks'], obs['Ns'])]
    return [(obs['Ks'], obs['Ns']), (obs['Ki'], obs['Ni'])]


# ---------------------------------------------------------------- per-animal genotype HMM
def trans(rho):
    T = np.array([[1 - rho - rho ** 2, rho, rho ** 2],
                  [rho / 2, 1 - rho, rho / 2],
                  [rho ** 2, rho, 1 - rho - rho ** 2]])
    return T / T.sum(1, keepdims=True)


def log_emis(K, N, theta):
    """K, N (A, B, C); theta (C, 3) -> (A, B, 3)."""
    lt, l1 = np.log(theta), np.log1p(-theta)
    return np.einsum('abc,cg->abg', K, lt) + np.einsum('abc,cg->abg', N - K, l1)


def hmm_fit(K, N, starts, init_theta=None):
    """Baum-Welch on all animals at once, shared theta (per channel) and rho. Scaled forward-
    backward. Returns genotype posteriors (A, B, 3), theta, rho, log likelihood trace."""
    A, B, C = K.shape
    h = D['hmm']['init']
    theta = np.array([[h['e'], h['h'], h['hom']]] * C) if init_theta is None else init_theta.copy()
    rho = h['rho']
    pi = np.array([0.8, 0.15, 0.05])
    trace = []
    for it in range(D['hmm']['max_iter']):
        T = trans(rho)
        E = log_emis(K, N, theta)
        Em = E.max(2, keepdims=True)
        e = np.exp(E - Em)
        alpha = np.empty((A, B, 3))
        c = np.empty((A, B))
        for b in range(B):
            a_ = pi * e[:, b] if starts[b] else (alpha[:, b - 1] @ T) * e[:, b]
            c[:, b] = a_.sum(1)
            alpha[:, b] = a_ / c[:, b, None]
        beta = np.ones((A, B, 3))
        for b in range(B - 2, -1, -1):
            if starts[b + 1]:
                beta[:, b] = 1.0
            else:
                beta[:, b] = ((e[:, b + 1] * beta[:, b + 1]) @ T.T) / c[:, b + 1, None]
        ll = float(np.log(c).sum() + Em.sum())
        trace.append(ll)
        gam = alpha * beta
        gam /= gam.sum(2, keepdims=True)
        nxt = ~starts[1:]
        xi = (alpha[:, :-1, :, None] * T[None, None] * (e[:, 1:] * beta[:, 1:])[:, :, None, :]
              / c[:, 1:, None, None])[:, nxt].sum((0, 1))
        rho = float(np.clip((xi.sum() - np.trace(xi)) / xi.sum(), 1e-6, 0.2))
        pi = gam[:, starts].mean((0, 1)).clip(1e-3)
        pi /= pi.sum()
        for ch in range(C):
            k, n = K[..., ch], N[..., ch]
            g0, g1, g2 = gam[..., 0], gam[..., 1], gam[..., 2]
            theta[ch, 0] = np.clip((g0 * k).sum() / max((g0 * n).sum(), 1e-9), 1e-4, E_MAX)
            theta[ch, 1] = np.clip((g1 * k).sum() / max((g1 * n).sum(), 1e-9), *HET_BOUNDS)
            theta[ch, 2] = np.clip((g2 * k).sum() / max((g2 * n).sum(), 1e-9), 1 - E_MAX, 1 - 1e-4)
        if it > 0 and abs(trace[-1] - trace[-2]) < D['hmm']['tol']:
            break
    return {'gamma': gam, 'theta': theta, 'rho': rho, 'pi': pi, 'loglik_trace': trace,
            'iterations': len(trace)}


def pooled_counts(obs, chan, cells_by_animal):
    mats = channel_mats(obs, chan)
    nb = mats[0][0].shape[0]
    K = np.zeros((8, nb, len(mats)))
    N = np.zeros((8, nb, len(mats)))
    for a, cells in enumerate(cells_by_animal):
        for ch, (Km, Nm) in enumerate(mats):
            K[a, :, ch] = np.asarray(Km[:, cells].sum(1)).ravel()
            N[a, :, ch] = np.asarray(Nm[:, cells].sum(1)).ravel()
    return K, N


def conf_segregating(fit):
    call, conf = fit['gamma'].argmax(2), fit['gamma'].max(2) >= 0.9
    lo = np.where(conf, call, 9).min(0)
    hi = np.where(conf, call, -9).max(0)
    return (conf.sum(0) >= 2) & (hi > lo)


def informative_mask(fit):
    """Bins at which the expected alt-fragment probability differs across animals by >= 0.2."""
    p = fit['gamma'] @ fit['theta'][0]          # (A, B), SNP channel
    return (p.max(0) - p.min(0)) >= INFO_RANGE


# ---------------------------------------------------------------- assignment
def entries(obs, chan, cells, bmask):
    """Nonzero (cell, bin) entries for the given cells (indices into called barcodes) and bins;
    'cell' is the position in `cells`."""
    mats = [(Km[bmask][:, cells].tocsr(), Nm[bmask][:, cells].tocsr()) for Km, Nm in channel_mats(obs, chan)]
    tot = sum(Nm for _, Nm in mats).tocoo()
    r, c = tot.row, tot.col
    k = np.stack([np.asarray(Km[r, c]).ravel() for Km, _ in mats], 1)
    n = np.stack([np.asarray(Nm[r, c]).ravel() for _, Nm in mats], 1)
    return {'cell': c, 'bin': np.flatnonzero(bmask)[r], 'k': k, 'n': n, 'n_cells': len(cells)}


def loglik(ent, gamma, theta, chunk=400_000):
    """(n_cells, 36): 8 singlets then the 28 pairs, genotype uncertainty integrated out."""
    nc = ent['n_cells']
    out = np.zeros((nc, NCOMP))
    th = theta[:ent['k'].shape[1]]
    thp = (th[:, :, None] + th[:, None, :]) / 2
    lt, l1, lp, lp1 = np.log(th), np.log1p(-th), np.log(thp), np.log1p(-thp)
    for s in range(0, ent['cell'].size, chunk):
        sl = slice(s, s + chunk)
        k, n, cl, b = ent['k'][sl], ent['n'][sl], ent['cell'][sl], ent['bin'][sl]
        le = k @ lt + (n - k) @ l1                                   # (e, 3)
        le2 = np.einsum('ec,cgh->egh', k, lp) + np.einsum('ec,cgh->egh', n - k, lp1)
        m1 = le.max(1, keepdims=True)
        x1 = np.exp(le - m1)
        m2 = le2.max((1, 2), keepdims=True)
        x2 = np.exp(le2 - m2)
        G = gamma[:, b, :]                                           # (8, e, 3)
        for j in range(8):
            v = np.log(np.maximum((G[j] * x1).sum(1), 1e-300)) + m1[:, 0]
            out[:, j] += np.bincount(cl, weights=v, minlength=nc)
        for q, (j, kk) in enumerate(PAIRS):
            v = np.log(np.maximum(np.einsum('eg,eh,egh->e', G[j], G[kk], x2), 1e-300)) + m2[:, 0, 0]
            out[:, 8 + q] += np.bincount(cl, weights=v, minlength=nc)
    return out


def allowed_mask(sexes, animal_sex):
    """Sex arm: an RNA-F (M) nucleus may be one of the same-sex animals or a pair with at least
    one same-sex animal; nuclei without a single-sex call are unrestricted."""
    m = np.ones((sexes.size, NCOMP), bool)
    for s in ('F', 'M'):
        r = sexes == s
        same = animal_sex == s
        comp = np.concatenate([same, [same[j] or same[k] for j, k in PAIRS]])
        m[r] = comp
    return m


def posterior(LL, logpi, allowed=None):
    x = LL + logpi
    if allowed is not None:
        x = np.where(allowed, x, -np.inf)
    x = x - x.max(1, keepdims=True)
    p = np.exp(x)
    return p / p.sum(1, keepdims=True)


def fit_prior(LL, allowed=None):
    pi = np.concatenate([np.full(8, 0.9 / 8), np.full(len(PAIRS), 0.1 / len(PAIRS))])
    for _ in range(D['prior_em_iters']):
        R = posterior(LL, np.log(pi), allowed)
        pi = (R.sum(0) + D['prior_pseudocount']) / (R.shape[0] + NCOMP * D['prior_pseudocount'])
    return np.log(pi)


def thin(ent, frac, rng):
    """Binomial thinning per nucleus: each fragment kept with the nucleus's probability."""
    f = frac[ent['cell']][:, None]
    n2 = rng.binomial(ent['n'].astype(np.int64), np.broadcast_to(f, ent['n'].shape))
    k = ent['k'].astype(np.int64)
    k2 = np.zeros_like(n2)
    m = n2 > 0
    k2[m] = rng.hypergeometric(k[m], ent['n'].astype(np.int64)[m] - k[m], n2[m])
    keep = n2.sum(1) > 0
    return {'cell': ent['cell'][keep], 'bin': ent['bin'][keep], 'k': k2[keep].astype(float),
            'n': n2[keep].astype(float), 'n_cells': ent['n_cells']}


def calib(pmax, correct):
    edges = [0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999, 1.0000001]
    by_bin = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (pmax >= lo) & (pmax < hi)
        by_bin.append({'bin': [lo, min(hi, 1.0)], 'n': int(m.sum()),
                       'mean_posterior': float(pmax[m].mean()) if m.any() else None,
                       'accuracy': float(correct[m].mean()) if m.any() else None})
    cum = {str(t): {'n_above': int((pmax >= t).sum()), 'frac_above': float((pmax >= t).mean()),
                    'accuracy_above': float(correct[pmax >= t].mean()) if (pmax >= t).any() else None}
           for t in GRID}
    return {'n': int(pmax.size), 'by_posterior_bin': by_bin, 'cumulative': cum}


def pick_threshold(cals, target):
    for t in GRID:
        if all(c['cumulative'][str(t)]['n_above'] >= MIN_ABOVE and
               c['cumulative'][str(t)]['accuracy_above'] >= target for c in cals):
            return t
    return None


# ---------------------------------------------------------------- helpers for reports
def cramers_null(lab, sub, rng):
    v = s242.cramers_v(s242.label_table(lab, sub)[2])
    perm = np.array([s242.cramers_v(s242.label_table(lab, rng.permutation(sub))[2]) for _ in range(N_PERM)])
    return {'n': int(lab.size), 'cramers_v': v, 'perm_mean': float(perm.mean()),
            'perm_p99': float(np.quantile(perm, .99)),
            'perm_p': float(((perm >= v).sum() + 1) / (N_PERM + 1)),
            'excess_over_perm_mean': float(v - perm.mean())}


def kde_lr(depth_pop, x, rng, n_mc=200_000):
    """Depth likelihood ratio doublet/singlet: singlet density f = KDE of log10 depth of the
    population; doublet density = KDE of log10 of the sum of two independent draws."""
    ld = np.log10(depth_pop)
    f = stats.gaussian_kde(ld)
    pair = np.log10(rng.choice(depth_pop, n_mc) + rng.choice(depth_pop, n_mc))
    g = stats.gaussian_kde(pair[:20_000])
    lx = np.log10(np.maximum(x, 1))
    return g(lx) / np.maximum(f(lx), 1e-300)


# ---------------------------------------------------------------- main
def main():
    t_all = time.time()
    WORK.mkdir(parents=True, exist_ok=True)
    R = {'question': ('largest fraction of DA3 analysis nuclei with a calibrated animal label, '
                      'and a disposition for every nucleus'),
         'design': DESIGN, 'post_hoc': {'label': 'POST HOC: decided after results of 243 were seen',
                                         'items': []}}
    rng = np.random.default_rng(SPLIT_SEED)
    meta = s242.load_meta()
    n_called = meta['barcode'].size
    a_idx = np.flatnonzero(meta['analysis'])
    na = a_idx.size
    asex = meta['sex'][a_idx]
    adet = meta['sex_detail'][a_idx]

    # 1. reference
    ref, R['stage1_reference'] = stage_reference(meta)
    print(f'1: reference {R["stage1_reference"]["animal_names"]}, per animal '
          f'{R["stage1_reference"]["n_reference_per_animal"]}', flush=True)
    animal, half, animal_sex = ref['animal'], ref['half'], ref['sex']
    is_ref = animal >= 0

    # 3. indels (stage numbering follows the task; indels are needed before the BAM pass)
    t0 = time.time()
    ind, R['stage3_indels'] = stage_indels()
    tick('indels', t0)
    print(f'3: {R["stage3_indels"]["kept"]:,} shared 129 indels kept', flush=True)
    z = np.load(W242 / 'snps129.npz')
    snp = {k: z[k] for k in z.files}
    fr, iread, fstats = stage_fragments(snp, ind)
    R['fragments_read_stats'] = fstats

    # reproduction of 242's per-nucleus 1 Mb SNP counts
    wins, woff, _ = s242.window_table()
    s = fr['snp'] >= 0
    w = np.array([woff[c] for c in AUTOS])[fr['chrom'][s]] + (fr['pos'][s] - 1) // 1_000_000
    mine_dp = sparse.csr_matrix((np.ones(s.sum()), (w, fr['cell'][s])), shape=(len(wins), n_called))
    mine_ad = sparse.csr_matrix((fr['snp'][s].astype(float), (w, fr['cell'][s])), shape=(len(wins), n_called))
    uc = np.vstack([np.load(f)['unit_cell'] for f in sorted((W242 / 'recount').glob('*.npz'))])
    old_dp = sparse.csr_matrix((uc[:, 3], (uc[:, 0], uc[:, 1])), shape=(len(wins), n_called))
    old_ad = sparse.csr_matrix((uc[:, 2], (uc[:, 0], uc[:, 1])), shape=(len(wins), n_called))
    auto_w = np.array([wn['chrom'] in AUTOS for wn in wins])
    dd = abs(mine_dp[auto_w][:, a_idx] - old_dp[auto_w][:, a_idx]).sum()
    dA = abs(mine_ad[auto_w][:, a_idx] - old_ad[auto_w][:, a_idx]).sum()
    tot = old_dp[auto_w][:, a_idx].sum()
    R['reproduces_242'] = {'analysis_fragments_242': int(tot), 'analysis_fragments_243': int(mine_dp[auto_w][:, a_idx].sum()),
                           'abs_diff_dp': int(dd), 'abs_diff_ad': int(dA),
                           'agreement_dp': float(1 - dd / tot), 'agreement_ad': float(1 - dA / max(old_ad[auto_w][:, a_idx].sum(), 1))}
    print(f'reproduction of 242 1 Mb counts {R["reproduces_242"]}', flush=True)
    assert R['reproduces_242']['agreement_dp'] >= 0.97, 'fragment pass does not reproduce 242'
    del mine_dp, mine_ad, old_dp, old_ad, uc

    off, chrom_of_bin, bin_start = bin_table()
    nbin = chrom_of_bin.size
    starts = np.r_[True, chrom_of_bin[1:] != chrom_of_bin[:-1]]
    obs, R['observation_channels'] = observations(fr, off, n_called, nbin)
    # 242 window class of every 100 kb bin
    wrows = [l.rstrip('\n').split('\t') for l in open(W242 / 'windows.tsv')][1:]
    wclass = {r[0]: r[4] for r in wrows}
    bin_class = np.array([wclass[f'{AUTOS[c]}:{st // 1_000_000}-{st // 1_000_000 + 1}Mb']
                          for c, st in zip(chrom_of_bin, bin_start)])
    w96 = bin_class == 'segregating'

    # indel diagnostics: per-indel pooled AF against the SNP AF of its 1 Mb window (242 classes)
    icls = np.array([wclass.get(f'{AUTOS[c]}:{(p - 1) // 1_000_000}-{(p - 1) // 1_000_000 + 1}Mb', 'NA')
                     for c, p in zip(ind['chrom'], ind['pos'])])
    wpaf = {r[0]: (float(r[8]) if r[8] != 'NA' else np.nan) for r in wrows}
    iw = np.array([wpaf.get(f'{AUTOS[c]}:{(p - 1) // 1_000_000}-{(p - 1) // 1_000_000 + 1}Mb', np.nan)
                   for c, p in zip(ind['chrom'], ind['pos'])])
    diag = {}
    for c in ('B6', 'uniform_het', 'segregating', 'hom', 'in_between'):
        m = icls == c
        rr, aa, oo = iread[m, 0].sum(), iread[m, 1].sum(), iread[m, 2].sum()
        diag[c] = {'n_indels': int(m.sum()), 'reads_ref': int(rr), 'reads_alt': int(aa),
                   'reads_uncallable': int(oo), 'indel_read_af': float(aa / max(rr + aa, 1)),
                   'snp_pooled_af_median_of_windows': float(np.nanmedian(iw[m])) if m.any() else None}
    R['stage3_indel_read_diagnostics_by_242_window_class'] = diag
    print(f'3: indel reads by window class {json.dumps(diag)}', flush=True)

    # 2. cross-fitted per-animal genotypes
    t0 = time.time()
    sets = {'A': [a_idx[(animal == a) & (half == 0)] for a in range(8)],
            'B': [a_idx[(animal == a) & (half == 1)] for a in range(8)],
            'full': [a_idx[animal == a] for a in range(8)]}
    fits = {}
    for chan in ('snp', 'snpindel'):
        for sn, cells in sets.items():
            K, N = pooled_counts(obs, chan, cells)
            fits[(chan, sn)] = f = hmm_fit(K, N, starts)
            f['K'], f['N'] = K, N
            f['info'] = informative_mask(f)
            np.savez(WORK / f'genotypes_{chan}_{sn}.npz', gamma=f['gamma'].astype(np.float32),
                     theta=f['theta'], rho=f['rho'], chrom=chrom_of_bin, start=bin_start,
                     informative=f['info'], animals=np.array(ref['names']))
            print(f'2: HMM {chan} {sn}: {f["iterations"]} iterations, theta {np.round(f["theta"], 4).tolist()}, '
                  f'rho {f["rho"]:.4g}, informative bins {int(f["info"].sum())}', flush=True)
    tick('2_genotypes', t0)

    def geno_report(f):
        g = f['gamma']
        call = g.argmax(2)
        conf = g.max(2) >= 0.9
        info = f['info']
        # confidently segregating: two animals with confident, different calls
        seg_conf = np.zeros(nbin, bool)
        for b_ in np.flatnonzero(info):
            c_ = call[conf[:, b_], b_]
            seg_conf[b_] = c_.size >= 2 and c_.min() != c_.max()
        cls_counts = {}
        for cname in np.unique(bin_class):
            m = bin_class == cname
            wnames = {f'{AUTOS[c]}:{st // 1_000_000}' for c, st in zip(chrom_of_bin[m], bin_start[m])}
            wseg = {f'{AUTOS[c]}:{st // 1_000_000}' for c, st in zip(chrom_of_bin[m & seg_conf], bin_start[m & seg_conf])}
            winf = {f'{AUTOS[c]}:{st // 1_000_000}' for c, st in zip(chrom_of_bin[m & info], bin_start[m & info])}
            cls_counts[cname] = {'windows': len(wnames), 'windows_with_informative_bin': len(winf),
                                 'windows_with_confidently_segregating_bin': len(wseg),
                                 'bins': int(m.sum()), 'informative_bins': int((m & info).sum()),
                                 'confidently_segregating_bins': int((m & seg_conf).sum())}
        # informative segments: maximal runs of informative bins
        segs, cur = [], None
        for b_ in range(nbin):
            if info[b_] and cur is not None and not starts[b_] and cur[1] == b_ - 1:
                cur[1] = b_
            elif info[b_]:
                cur = [b_, b_]
                segs.append(cur)
            else:
                cur = None
        sizes = [(e_ - s_ + 1) * BIN_BP / 1e6 for s_, e_ in segs]
        # SNPs and indels inside informative bins
        sb = np.array([off[c] if c in AUTOS else -1 for c in s242.CHROMS])
        sm = np.isin(snp['chrom'], [s242.CHROMS.index(c) for c in AUTOS])
        snp_bin = sb[snp['chrom'][sm]] + (snp['pos'][sm] - 1) // BIN_BP
        ind_bin = np.array([off[c] for c in AUTOS])[ind['chrom']] + (ind['pos'] - 1) // BIN_BP
        per_animal_segments = [int(1 + (np.diff(call[a][info]) != 0).sum()) for a in range(8)]
        return {'informative_bins': int(info.sum()), 'informative_mb': float(info.sum() * BIN_BP / 1e6),
                'confidently_segregating_bins': int(seg_conf.sum()),
                'informative_segments': len(segs),
                'informative_segment_mb_quantiles': qtiles(sizes, (.1, .5, .9)) if sizes else None,
                'snps_in_informative_bins': int(info[snp_bin].sum()),
                'snps_in_242_96_windows': int(w96[snp_bin].sum()),
                'indels_in_informative_bins': int(info[ind_bin].sum()),
                'by_242_window_class': cls_counts,
                'genotype_runs_within_informative_bins_per_animal': per_animal_segments,
                'theta_channels_e_h_hom': f['theta'].tolist(), 'rho_per_100kb': f['rho'],
                'iterations': f['iterations'],
                'mean_genotype_confidence_informative': float(g.max(2)[:, info].mean()) if info.any() else None,
                'genotype_call_fraction_by_level_informative': [float((call[:, info] == k).mean()) for k in range(3)]}
    R['stage2_genotypes'] = {f'{c}_{s_}': geno_report(fits[(c, s_)]) for c, s_ in fits}
    gA, gB = fits[('snpindel', 'A')], fits[('snpindel', 'B')]
    both_info = gA['info'] & gB['info']
    cA, cB = gA['gamma'].argmax(2), gB['gamma'].argmax(2)
    confAB = (gA['gamma'].max(2) >= 0.9) & (gB['gamma'].max(2) >= 0.9)
    R['stage2_genotype_concordance_A_vs_B'] = {
        'bins_informative_in_both': int(both_info.sum()),
        'informative_A_only': int((gA['info'] & ~gB['info']).sum()),
        'informative_B_only': int((gB['info'] & ~gA['info']).sum()),
        'confident_calls_compared': int((confAB[:, both_info]).sum()),
        'confident_call_agreement': float((cA == cB)[:, both_info][confAB[:, both_info]].mean())}
    print(f'2: {json.dumps(R["stage2_genotypes"]["snpindel_full"]["by_242_window_class"])}', flush=True)
    print(f'2: A vs B {R["stage2_genotype_concordance_A_vs_B"]}', flush=True)

    # per-nucleus fragment totals (all autosomal bins) for thinning targets
    tot_s = np.asarray(obs['Ns'].sum(0)).ravel()
    tot_i = np.asarray(obs['Ni'].sum(0)).ravel()
    R['stage3_added_fragments_per_analysis_nucleus'] = {
        'snp_fragments_all_bins': qtiles(tot_s[a_idx]),
        'indel_only_fragments_all_bins': qtiles(tot_i[a_idx]),
        'indel_only_over_snp_ratio_median': float(np.median(tot_i[a_idx] / np.maximum(tot_s[a_idx], 1)))}
    for chan in ('snp', 'snpindel'):
        info = fits[(chan, 'full')]['info']
        n_s = np.asarray(obs['Ns'][info].sum(0)).ravel()[a_idx]
        n_i = np.asarray(obs['Ni'][info].sum(0)).ravel()[a_idx]
        R['stage3_added_fragments_per_analysis_nucleus'][f'informative_bins_{chan}_full'] = {
            'snp': qtiles(n_s), 'indel_only': qtiles(n_i), 'total_snp_plus_indel': qtiles(n_s + n_i)}
    w96_s = np.asarray(obs['Ns'][w96].sum(0)).ravel()[a_idx]
    R['stage3_added_fragments_per_analysis_nucleus']['snp_in_242_96_windows'] = qtiles(w96_s)
    print(f'3: added fragments {json.dumps(R["stage3_added_fragments_per_analysis_nucleus"])}', flush=True)

    # 4/5. assignment arms
    t0 = time.time()
    nonref = ~is_ref

    def run_arm(chan, bins, use_sex):
        """Log likelihoods of every analysis nucleus under each half's genotypes."""
        allow = allowed_mask(asex, animal_sex) if use_sex else None
        out = {}
        for hn, fit in (('A', fits[(chan, 'A')]), ('B', fits[(chan, 'B')])):
            bm = fit['info'] & (w96 if bins == 'w96' else conf_segregating(fit) if bins == 'conf' else True)
            ent = entries(obs, chan, a_idx, bm)
            LL = loglik(ent, fit['gamma'], fit['theta'])
            out[hn] = {'LL': LL, 'bm': bm, 'ent': ent}
        return out, allow

    def evaluate(name, chan, bins, use_sex):
        res, allow = run_arm(chan, bins, use_sex)
        cal, post_h = {}, {}
        for hn, other in (('A', 1), ('B', 0)):
            LL = res[hn]['LL']
            logpi = fit_prior(LL, allow)
            post = posterior(LL, logpi, allow)
            post_h[hn] = (post, logpi)
            m = half == other                      # held-out reference nuclei of the other half
            pm = post[m, :8].max(1)
            corr = post[m, :8].argmax(1) == animal[m]
            cal[f'{hn}_to_{"B" if other == 1 else "A"}_full_depth'] = calib(pm, corr)
            # thinned to the depth distribution of the non-reference nuclei
            tot = np.asarray(sum(Nm for _, Nm in channel_mats(obs, chan)).sum(0)).ravel()[a_idx]
            pool_pm, pool_c = [], []
            for sd in D['thin_seeds']:
                r_ = np.random.default_rng(sd)
                target = r_.choice(tot[nonref], na)
                frac = np.clip(target / np.maximum(tot, 1), 0, 1)
                frac[~m] = 0
                sub = res[hn]['ent']
                keep = m[sub['cell']]
                e2 = thin({k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in sub.items()}, frac, r_)
                LLt = loglik(e2, fits[(chan, hn)]['gamma'], fits[(chan, hn)]['theta'])
                pt = posterior(LLt, logpi, allow)[m]
                pool_pm.append(pt[:, :8].max(1))
                pool_c.append(pt[:, :8].argmax(1) == animal[m])
            cal[f'{hn}_to_{"B" if other == 1 else "A"}_thinned'] = calib(np.concatenate(pool_pm), np.concatenate(pool_c))
        # final per-nucleus posterior: reference nuclei from the other half, others the mean
        pf = (post_h['A'][0] + post_h['B'][0]) / 2
        pf[half == 0] = post_h['B'][0][half == 0]
        pf[half == 1] = post_h['A'][0][half == 1]
        t95 = pick_threshold(list(cal.values()), 0.95)
        t99 = pick_threshold(list(cal.values()), 0.99)
        pm = pf[:, :8].max(1)
        summ = {'arm': name, 'channels': chan, 'bins': bins, 'sex_input': use_sex,
                't95': t95, 't99': t99,
                'frac_animal_t95': float((pm >= t95).mean()) if t95 else None,
                'n_animal_t95': int((pm >= t95).sum()) if t95 else None,
                'frac_animal_t99': float((pm >= t99).mean()) if t99 else None,
                'n_animal_t99': int((pm >= t99).sum()) if t99 else None,
                'frac_posterior_ge_0.9': float((pm >= 0.9).mean()),
                'n_informative_bins_A_B': [int(res['A']['bm'].sum()), int(res['B']['bm'].sum())],
                'prior_doublet_mass_A_B': [float(np.exp(post_h[h][1][8:]).sum()) for h in 'AB'],
                'nonref_newly_animal_t95': int(((pm >= t95) & nonref).sum()) if t95 else None,
                'reference_nuclei_animal_t95_agreeing_with_reference':
                    float((pf[is_ref, :8].argmax(1) == animal[is_ref])[pm[is_ref] >= t95].mean()) if t95 else None,
                'calibration': cal}
        print(f'4: arm {name}: t95 {t95} -> {summ["frac_animal_t95"]}, t99 {t99} -> {summ["frac_animal_t99"]}; '
              + '; '.join(f'{k} acc@0.9 {v["cumulative"]["0.9"]["accuracy_above"]:.3f} n {v["cumulative"]["0.9"]["n_above"]}'
                          for k, v in cal.items()), flush=True)
        return summ, pf, res, allow, post_h

    arms = {}
    for name, (chan, bins, use_sex) in ARMS_ALL.items():
        arms[name] = evaluate(name, chan, bins, use_sex)
    R['stage4_5_arms'] = {k: v[0] for k, v in arms.items() if k in D['arms']}
    R['post_hoc']['arms_confidently_segregating_bins_only'] = {k: arms[k][0] for k in POST_HOC_ARMS}
    tick('4_5_arms', t0)

    # 5b. held-out windows (odd / even chromosomes)
    t0 = time.time()
    odd = (chrom_of_bin + 1) % 2 == 1

    def heldout_windows(name, t=None):
        summ, pf, res, allow, post_h = arms[name]
        chan, bins, use_sex = ARMS_ALL[name]
        t = summ['t95'] if t is None else t
        pm = pf[:, :8].max(1)
        new = (pm >= t) & nonref if t else np.zeros(na, bool)
        out = {'n_newly_assigned': int(new.sum())}
        if new.sum() < 10:
            return out
        cells = a_idx[new]
        sx = asex[new]
        al = allowed_mask(sx, animal_sex) if use_sex else None
        lab_full = pf[new, :8].argmax(1)
        part = {}
        for tag, msk in (('odd', odd), ('even', ~odd)):
            ps = []
            for hn in 'AB':
                fit = fits[(chan, hn)]
                ent = entries(obs, chan, cells, res[hn]['bm'] & msk)
                LL = loglik(ent, fit['gamma'], fit['theta'])
                ps.append(posterior(LL, post_h[hn][1], al))
            part[tag] = (ps[0] + ps[1]) / 2
        grp = np.where(use_sex & np.isin(sx, ['F', 'M']), sx, 'all')
        for src, tgt in (('odd', 'even'), ('even', 'odd')):
            ls = part[src][:, :8].argmax(1)
            lt = part[tgt][:, :8].argmax(1)
            conf = part[src][:, :8].max(1) >= t
            obs_rate = float((ls == lt).mean())
            null = np.empty(N_PERM)
            r_ = np.random.default_rng(SPLIT_SEED)
            for i in range(N_PERM):
                lp = ls.copy()
                for g_ in np.unique(grp):
                    m_ = grp == g_
                    lp[m_] = r_.permutation(ls[m_])
                null[i] = (lp == lt).mean()
            out[f'{src}_label_vs_{tgt}_argmax'] = {
                'agreement': obs_rate, 'null_mean': float(null.mean()), 'null_max': float(null.max()),
                'above_every_permutation': bool(obs_rate > null.max()),
                'perm_p': float(((null >= obs_rate).sum() + 1) / (N_PERM + 1)),
                'agreement_among_confident_in_src': float((ls == lt)[conf].mean()) if conf.any() else None,
                'n_confident_in_src': int(conf.sum()),
                'src_label_agrees_with_full_label': float((ls == lab_full).mean())}
        return out
    R['stage5b_heldout_windows'] = {n: heldout_windows(n) for n in ('L2', 'L3', 'L1s', 'L1')}
    for n, v in R['stage5b_heldout_windows'].items():
        print(f'5b: {n} {json.dumps(v)}', flush=True)
    tick('5b_heldout_windows', t0)

    # 7. planted control
    t0 = time.time()
    full = fits[('snpindel', 'full')]
    truth = full['gamma'].argmax(2)                       # (8, bins)
    theta = full['theta']
    ent_all = entries(obs, 'snpindel', a_idx, np.ones(nbin, bool))
    dbl_rate = float(np.mean(R['stage4_5_arms']['L2']['prior_doublet_mass_A_B']))

    def simulate(seed, scale):
        r_ = np.random.default_rng(seed)
        n = ent_all['n'].astype(np.int64)
        if scale > 1:
            n = n + r_.poisson(n * (scale - 1))
        is_d = r_.random(na) < dbl_rate
        a1 = r_.integers(0, 8, na)
        a2 = (a1 + r_.integers(1, 8, na)) % 8
        g1 = truth[a1[ent_all['cell']], ent_all['bin']]
        g2 = truth[a2[ent_all['cell']], ent_all['bin']]
        p = theta[np.arange(2)[None, :], g1[:, None]]
        p2 = theta[np.arange(2)[None, :], g2[:, None]]
        p = np.where(is_d[ent_all['cell']][:, None], (p + p2) / 2, p)
        k = r_.binomial(n, p)
        sim_sex = np.where(np.isin(asex, ['F', 'M']), animal_sex[np.where(is_d & (r_.random(na) < .5), a2, a1)], 'unknown')
        return {'cell': ent_all['cell'], 'bin': ent_all['bin'], 'k': k.astype(float), 'n': n.astype(float),
                'n_cells': na}, a1, is_d, sim_sex

    def sim_metrics(post, a1, is_d, scored, t_real):
        pm = post[scored, :8].max(1)
        corr = (post[scored, :8].argmax(1) == a1[scored]) & ~is_d[scored]
        c = calib(pm, corr)
        t95 = pick_threshold([c], 0.95)
        t99 = pick_threshold([c], 0.99)
        out = {'n_scored': int(scored.sum()), 'n_doublets_scored': int(is_d[scored].sum()),
               'sim_t95': t95, 'frac_animal_sim_t95': float((pm >= t95).mean()) if t95 else None,
               'sim_t99': t99, 'frac_animal_sim_t99': float((pm >= t99).mean()) if t99 else None,
               'frac_ge_0.9': float((pm >= 0.9).mean()),
               'accuracy_ge_0.9': float(corr[pm >= 0.9].mean()) if (pm >= 0.9).any() else None,
               'doublets_labelled_animal_at_0.9': int(((pm >= 0.9) & is_d[scored]).sum()),
               'cumulative': c['cumulative'],
               'cumulative_singlets_only': calib(pm[~is_d[scored]], corr[~is_d[scored]])['cumulative']}
        for tag, t in t_real.items():
            if t:
                out[f'at_real_{tag}'] = {'t': t, 'frac': float((pm >= t).mean()),
                                         'accuracy': float(corr[pm >= t].mean()) if (pm >= t).any() else None}
        return out

    planted = []
    for scale in D['sim_scales']:
        for seed in D['sim_seeds']:
            ent_s, a1, is_d, sim_sex = simulate(seed, scale)
            # oracle genotypes
            og = np.full(full['gamma'].shape, 1e-6)
            np.put_along_axis(og, truth[..., None], 1.0, axis=2)
            og /= og.sum(2, keepdims=True)
            info_o = truth.max(0) != truth.min(0)
            keep = info_o[ent_s['bin']]
            eo = {k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in ent_s.items()}
            LLo = loglik(eo, og, theta)
            # estimated genotypes: the same HMM on the simulated copies of reference half A singlets
            gset = (half == 0) & ~is_d
            Ksim = sparse.csr_matrix((ent_s['k'][:, 0], (ent_s['bin'], ent_s['cell'])), shape=(nbin, na))
            Nsim = sparse.csr_matrix((ent_s['n'][:, 0], (ent_s['bin'], ent_s['cell'])), shape=(nbin, na))
            Kisim = sparse.csr_matrix((ent_s['k'][:, 1], (ent_s['bin'], ent_s['cell'])), shape=(nbin, na))
            Nisim = sparse.csr_matrix((ent_s['n'][:, 1], (ent_s['bin'], ent_s['cell'])), shape=(nbin, na))
            sobs = {'Ks': Ksim, 'Ns': Nsim, 'Ki': Kisim, 'Ni': Nisim}
            K, N = pooled_counts(sobs, 'snpindel', [np.flatnonzero(gset & (a1 == a)) for a in range(8)])
            fe = hmm_fit(K, N, starts)
            fe['info'] = informative_mask(fe)
            keep = fe['info'][ent_s['bin']]
            ee = {k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in ent_s.items()}
            LLe = loglik(ee, fe['gamma'], fe['theta'])
            scored_all = np.ones(na, bool)
            scored_est = ~gset
            for use_sex in (False, True):
                al = allowed_mask(sim_sex, animal_sex) if use_sex else None
                t_real = {'t95': R['stage4_5_arms']['L3' if use_sex else 'L2']['t95'],
                          't99': R['stage4_5_arms']['L3' if use_sex else 'L2']['t99']}
                po = posterior(LLo, fit_prior(LLo, al), al)
                pe = posterior(LLe, fit_prior(LLe, al), al)
                for mode, post, sc in (('oracle', po, scored_all), ('estimated', pe, scored_est)):
                    r_ = {'scale': scale, 'seed': seed, 'sex': use_sex, 'genotypes': mode,
                          'informative_bins': int(info_o.sum() if mode == 'oracle' else fe['info'].sum()),
                          **sim_metrics(post, a1, is_d, sc, t_real)}
                    planted.append(r_)
                    print(f'7: x{scale} s{seed} sex={use_sex} {mode}: sim t95 {r_["sim_t95"]} -> '
                          f'{r_["frac_animal_sim_t95"]}; at real t95 {r_.get("at_real_t95")}', flush=True)
    summ = {}
    for r_ in planted:
        key = f'x{r_["scale"]}_{"sex" if r_["sex"] else "nosex"}_{r_["genotypes"]}'
        summ.setdefault(key, []).append(r_)
    mbc = {}
    for key, v in summ.items():
        d_ = {}
        for m in ('frac_animal_sim_t95', 'frac_animal_sim_t99', 'frac_ge_0.9', 'accuracy_ge_0.9',
                  'doublets_labelled_animal_at_0.9'):
            vals = [x[m] for x in v if x[m] is not None]
            d_[m] = float(np.mean(vals)) if vals else None
        for tag in ('t95', 't99'):
            rt = [x[f'at_real_{tag}'] for x in v if f'at_real_{tag}' in x]
            acc = [x['accuracy'] for x in rt if x['accuracy'] is not None]
            d_[f'at_real_{tag}_frac'] = float(np.mean([x['frac'] for x in rt])) if rt else None
            d_[f'at_real_{tag}_accuracy'] = float(np.mean(acc)) if acc else None
        mbc[key] = d_
    R['stage7_planted'] = {'runs': planted, 'doublet_rate_simulated': dbl_rate, 'mean_by_condition': mbc,
                           'v5_242_summary_for_comparison':
                               json.loads(G242.read_text())['V5_positive_control']['summary_by_depth_scale']}
    tick('7_planted', t0)

    # final arm (preregistered rule)
    L3 = R['stage4_5_arms']['L3']
    hw = R['stage5b_heldout_windows']['L3']
    pc = R['stage7_planted']['mean_by_condition'].get('x1.0_sex_estimated', {})
    l3_ok = {'t95_exists': L3['t95'] is not None,
             'heldout_windows_both_directions': all(hw.get(k, {}).get('above_every_permutation', False)
                                                    for k in ('odd_label_vs_even_argmax', 'even_label_vs_odd_argmax')),
             'planted_sex_1x_accuracy_at_t95_ge_0.95': (pc.get('at_real_t95_accuracy') or 0) >= 0.95}
    final = 'L3' if all(l3_ok.values()) else 'L2'
    R['final_arm'] = {'arm': final, 'L3_checks': l3_ok}
    print(f'final arm {final} {l3_ok}', flush=True)

    # POST HOC (added after the results above were seen). The preregistered held-out set (reference
    # nuclei of the other half, thinned or not) was selected by vireo on its own data, so it is
    # easier than the nuclei the labels are applied to: at the preregistered t95 the planted control
    # (estimated genotypes) is ~0.90 accurate. RNA sex is never an input to the no-sex arms, so for
    # them it is a held-out check on exactly the non-reference nuclei: if the label is right with
    # probability p and a wrong label is a random other animal, sex agreement = p + (1 - p) 3/7.
    # Post hoc thresholds must pass the preregistered held-out criteria AND sex-implied accuracy of
    # the non-reference nuclei above t (no-sex arms; >= 30 sex-called) AND the planted control with
    # estimated genotypes at 1x in every seed (>= 30 nuclei above t; the same-sex setting).
    def sex_implied(pf_, m):
        called = m & np.isin(asex, ['F', 'M'])
        n = int(called.sum())
        if not n:
            return {'n_sex_called': 0, 'sex_agreement': None, 'implied_accuracy': None,
                    'implied_accuracy_lower95': None}
        k = int((animal_sex[pf_[called, :8].argmax(1)] == asex[called]).sum())
        lo = float(stats.beta.ppf(0.025, k, n - k + 1)) if k else 0.0
        return {'n_sex_called': n, 'sex_agreement': k / n, 'implied_accuracy': (k / n - 3 / 7) / (4 / 7),
                'implied_accuracy_lower95': (lo - 3 / 7) / (4 / 7)}
    edges = (0.0,) + GRID + (1.0001,)
    sexcal = {}
    for name in ('L1a', 'L1', 'L2', 'L2c'):
        pf_ = arms[name][1]
        pm_ = pf_[:, :8].max(1)
        sexcal[name] = {
            'by_posterior_bin_nonref': [{'bin': [lo, min(hi, 1.0)], **sex_implied(pf_, nonref & (pm_ >= lo) & (pm_ < hi))}
                                        for lo, hi in zip(edges[:-1], edges[1:])],
            'cumulative': {str(t): {'frac_animal': float((pm_ >= t).mean()),
                                    'nonref': sex_implied(pf_, nonref & (pm_ >= t)),
                                    'reference': sex_implied(pf_, is_ref & (pm_ >= t)),
                                    'all': sex_implied(pf_, pm_ >= t)} for t in GRID}}

    def planted_ok(t, use_sex, target):
        runs = [r_ for r_ in planted if r_['scale'] == 1.0 and r_['sex'] == use_sex and r_['genotypes'] == 'estimated']
        return all(r_['cumulative'][str(t)]['n_above'] >= MIN_ABOVE and
                   r_['cumulative'][str(t)]['accuracy_above'] >= target for r_ in runs)

    ph_t = {}
    for name in ('L1a', 'L1', 'L2', 'L2c', 'L3', 'L3c'):
        use_sex = ARMS_ALL[name][2]
        cal_ = arms[name][0]['calibration']
        twin = {'L3': 'L2', 'L3c': 'L2c'}.get(name)
        out_ = {}
        for target in (0.95, 0.99):
            tsel = None
            for t in GRID:
                c1 = pick_threshold(list(cal_.values()), target) is not None and t >= pick_threshold(list(cal_.values()), target)
                if use_sex:     # no sex-held-out check exists; require the no-sex twin's threshold too
                    c2 = ph_t.get(twin, {}).get(str(target)) is not None and t >= ph_t[twin][str(target)]
                else:
                    si = sexcal[name]['cumulative'][str(t)]['nonref']
                    c2 = si['n_sex_called'] >= MIN_ABOVE and si['implied_accuracy'] >= target
                c3 = planted_ok(t, use_sex, target) if name in ('L2', 'L3', 'L2c', 'L3c') else True
                if c1 and c2 and c3:
                    tsel = t
                    break
            out_[str(target)] = tsel
        ph_t[name] = out_
    ph_arms = {}
    for name, tt in ph_t.items():
        pm_ = arms[name][1][:, :8].max(1)
        ph_arms[name] = {'t95_post_hoc': tt['0.95'], 't99_post_hoc': tt['0.99'],
                         'frac_animal_t95_post_hoc': float((pm_ >= tt['0.95']).mean()) if tt['0.95'] else None,
                         'frac_animal_t99_post_hoc': float((pm_ >= tt['0.99']).mean()) if tt['0.99'] else None,
                         'planted_rule_applied': name in ('L2', 'L3', 'L2c', 'L3c'),
                         'frac_animal_at_matched_t': {str(t): float((pm_ >= t).mean()) for t in (0.6, 0.8, 0.9, 0.95)}}
        print(f'POST HOC {name}: t95 {tt["0.95"]} -> {ph_arms[name]["frac_animal_t95_post_hoc"]}, '
              f't99 {tt["0.99"]} -> {ph_arms[name]["frac_animal_t99_post_hoc"]}; matched {ph_arms[name]["frac_animal_at_matched_t"]}', flush=True)
    for name in sexcal:
        print(f'POST HOC sex-implied {name} nonref: ' + '; '.join(
            f'{b["bin"][0]}-{b["bin"][1]:.3g} n {b["n_sex_called"]} acc {b["implied_accuracy"]}'
            for b in sexcal[name]['by_posterior_bin_nonref'] if b['n_sex_called']), flush=True)
    hw_ph = heldout_windows('L3', ph_t['L3']['0.95']) if ph_t['L3']['0.95'] else {}
    l3_ok_ph = {'t95_post_hoc_exists': ph_t['L3']['0.95'] is not None,
                'heldout_windows_both_directions_at_t95_post_hoc': all(
                    hw_ph.get(k, {}).get('above_every_permutation', False)
                    for k in ('odd_label_vs_even_argmax', 'even_label_vs_odd_argmax')),
                'planted_sex_1x_ge_0.95_every_seed': ph_t['L3']['0.95'] is not None and planted_ok(ph_t['L3']['0.95'], True, 0.95)}
    final_ph = 'L3' if all(l3_ok_ph.values()) else 'L2'
    R['post_hoc']['items'] += [
        'sex-held-out calibration of the no-sex arms on non-reference nuclei (sex_implied_calibration)',
        'post hoc thresholds: preregistered held-out criteria AND non-reference sex-implied accuracy AND planted '
        'control (estimated genotypes, 1x, every seed); sex arms take the no-sex twin threshold as a floor',
        'final arm chosen by the preregistered rule evaluated at the post hoc thresholds; dispositions use it',
        'arms L2c/L3c: informative bins restricted to confidently segregating bins (variant, never final)',
        'planted runs store cumulative calibration, with and without simulated doublets',
        'ambient check: alt rate of confident singlets where their animal is non-carrier but another carries']
    # ambient check (post hoc item 4), SNP channel, full genotypes, L2 genotype doublet probability
    gsf = fits[('snp', 'full')]['gamma']
    callf, conff = gsf.argmax(2), gsf.max(2) >= 0.95
    carrier_any = (conff & (callf >= 1)).any(0)
    allb6 = (conff & (callf == 0)).all(0)
    pdl2 = arms['L2'][1][:, 8:].sum(1)
    sing = is_ref & (pdl2 <= 0.01)
    Ksa, Nsa = obs['Ks'][:, a_idx].tocsc(), obs['Ns'][:, a_idx].tocsc()
    k0 = n0 = kb = nb_ = 0
    for i in np.flatnonzero(sing):
        own0 = conff[animal[i]] & (callf[animal[i]] == 0)
        kk, nn = Ksa[:, i].toarray().ravel(), Nsa[:, i].toarray().ravel()
        sel = own0 & carrier_any
        k0 += kk[sel].sum(); n0 += nn[sel].sum(); kb += kk[allb6].sum(); nb_ += nn[allb6].sum()
    R['post_hoc']['ambient_check'] = {
        'n_singlets': int(sing.sum()), 'alt_rate_own_noncarrier_other_carrier': float(k0 / max(n0, 1)),
        'fragments_own_noncarrier_other_carrier': int(n0), 'alt_rate_all_b6_bins': float(kb / max(nb_, 1)),
        'fragments_all_b6_bins': int(nb_), 'fitted_e_snp': float(fits[('snp', 'full')]['theta'][0, 0])}
    print(f'POST HOC ambient {R["post_hoc"]["ambient_check"]}', flush=True)
    R['post_hoc']['sex_implied_calibration'] = sexcal
    R['post_hoc']['thresholds_and_fractions'] = ph_arms
    R['post_hoc']['heldout_windows_L3_at_t95_post_hoc'] = hw_ph
    R['post_hoc']['final_arm'] = {'arm': final_ph, 'L3_checks': l3_ok_ph}
    print(f'POST HOC final arm {final_ph} {l3_ok_ph}; held-out windows {json.dumps(hw_ph)}', flush=True)

    # 6. doublets on all called barcodes (L2 model) combined with RNA and ATAC depth
    t0 = time.time()
    called_sex = meta['sex']
    pos_in_a = -np.ones(n_called, int)
    pos_in_a[a_idx] = np.arange(na)
    resA = {}
    for hn in 'AB':
        fit = fits[('snpindel', hn)]
        ent = entries(obs, 'snpindel', np.arange(n_called), fit['info'])
        LL = loglik(ent, fit['gamma'], fit['theta'])
        resA[hn] = posterior(LL, arms['L2'][4][hn][1])
    pc_all = (resA['A'] + resA['B']) / 2
    rh = pos_in_a >= 0
    hc = np.full(n_called, -1)
    hc[rh] = half[pos_in_a[rh]]
    pc_all[hc == 0] = resA['B'][hc == 0]
    pc_all[hc == 1] = resA['A'][hc == 1]
    pd_geno = pc_all[:, 8:].sum(1)
    det_all = meta['sex_detail']
    depth_all = meta['atac_fragments'].astype(float)
    # RNA likelihood ratio, singlets reweighted to the doublets' ATAC depth quartiles (analysis set)
    pdg_a = pd_geno[a_idx]
    dbl_g, sgl_g = pdg_a >= 0.99, pdg_a <= 0.01
    q = np.quantile(depth_all[a_idx][dbl_g], [.25, .5, .75]) if dbl_g.sum() >= 8 else np.quantile(depth_all[a_idx], [.25, .5, .75])
    qb = np.searchsorted(q, depth_all[a_idx])
    both_a = det_all[a_idx] == 'both'
    p_both_d = float(both_a[dbl_g].mean()) if dbl_g.any() else np.nan
    w_ = np.array([(qb[dbl_g] == k).mean() for k in range(4)])
    p_both_s_q = np.array([both_a[sgl_g & (qb == k)].mean() if (sgl_g & (qb == k)).any() else np.nan for k in range(4)])
    p_both_s = float(np.nansum(w_ * p_both_s_q) / w_[~np.isnan(p_both_s_q)].sum())
    lr_both, lr_not = p_both_d / max(p_both_s, 1e-3), (1 - p_both_d) / (1 - p_both_s)
    lr_rna = np.where(det_all == 'both', lr_both, lr_not)
    r_ = np.random.default_rng(SPLIT_SEED)
    lr_depth_a = kde_lr(depth_all[a_idx], depth_all, r_)            # population: analysis nuclei
    lr_depth_c = kde_lr(depth_all, depth_all, r_)                   # population: all called
    def comb(pd, lr):
        o = pd / np.maximum(1 - pd, 1e-12) * lr
        return o / (1 + o)
    pd_comb_a = comb(pd_geno, lr_rna * lr_depth_a)
    pd_comb_c = comb(pd_geno, lr_rna * lr_depth_c)
    call = D['doublet_call']
    ana = meta['analysis']
    v242_ok = np.zeros(n_called, bool)
    v242_ok[a_idx] = ref['vireo_ok']
    R['stage6_doublets'] = {
        'rna_lr': {'n_genotype_doublets_ge_0.99': int(dbl_g.sum()), 'n_genotype_singlets_le_0.01': int(sgl_g.sum()),
                   'p_both_given_doublet': p_both_d, 'p_both_given_singlet_depth_matched': p_both_s,
                   'p_both_singlet_by_doublet_depth_quartile': p_both_s_q.tolist(),
                   'lr_both': lr_both, 'lr_not_both': lr_not},
        'depth_lr_quantiles_analysis_population': qtiles(lr_depth_a[a_idx], (.1, .5, .9, .99)),
        'counts': {
            'analysis_n': int(na),
            'analysis_genotype_only_ge_0.9': int((pd_geno[a_idx] >= call).sum()),
            'analysis_genotype_rna_ge_0.9': int((comb(pd_geno, lr_rna)[a_idx] >= call).sum()),
            'analysis_combined_ge_0.9': int((pd_comb_a[a_idx] >= call).sum()),
            'analysis_combined_ge_0.5': int((pd_comb_a[a_idx] >= 0.5).sum()),
            'analysis_combined_ge_0.9_rna_both': int(((pd_comb_a >= call) & (det_all == 'both'))[a_idx].sum()),
            'analysis_rna_both_total': int(both_a.sum()),
            'analysis_combined_ge_0.9_among_242_assigned_0.9': int(((pd_comb_a >= call) & v242_ok)[a_idx].sum()),
            'analysis_combined_ge_0.9_among_242_reference_animals': int((pd_comb_a[a_idx] >= call)[is_ref].sum()),
            'called_n': int(n_called),
            'called_combined_ge_0.9': int((pd_comb_c >= call).sum()),
            'called_combined_ge_0.9_inside_analysis_set': int(((pd_comb_c >= call) & ana).sum()),
            'called_combined_ge_0.9_outside_analysis_set': int(((pd_comb_c >= call) & ~ana).sum()),
            'called_genotype_only_ge_0.9': int((pd_geno >= call).sum())},
        'depth': {'analysis_doublets_median_atac': float(np.median(depth_all[a_idx][pd_comb_a[a_idx] >= call]))
                  if (pd_comb_a[a_idx] >= call).any() else None,
                  'analysis_nondoublets_median_atac': float(np.median(depth_all[a_idx][pd_comb_a[a_idx] < call]))},
        'deep_unassigned_242_check': {}}
    infA = np.asarray((obs['Ns'][fits[('snpindel', 'full')]['info']] + obs['Ni'][fits[('snpindel', 'full')]['info']]).sum(0)).ravel()
    deep = (~ref['vireo_ok']) & (np.asarray(obs['Ns'][w96].sum(0)).ravel()[a_idx] > 160)
    R['stage6_doublets']['deep_unassigned_242_check'] = {
        'n_unassigned_242_with_gt160_fragments_in_96_windows': int(deep.sum()),
        'doublet_combined_ge_0.9': int((pd_comb_a[a_idx][deep] >= call).sum()),
        'rna_both': int(both_a[deep].sum())}
    print(f'6: {json.dumps(R["stage6_doublets"]["counts"])}; RNA LR {R["stage6_doublets"]["rna_lr"]}', flush=True)
    tick('6_doublets', t0)

    # 8. dispositions
    summ_f = arms[final][0]
    pm_pre = arms[final][1][:, :8].max(1)
    prereg_counts = {'arm': final, 't95': summ_f['t95'],
                     'ANIMAL': int(((pm_pre >= summ_f['t95']) & (pd_comb_a[a_idx] < D['doublet_call'])).sum())
                     if summ_f['t95'] else None,
                     'DOUBLET': int((pd_comb_a[a_idx] >= D['doublet_call']).sum())}
    final = final_ph                     # POST HOC: dispositions use the post hoc thresholds
    pf = arms[final][1]
    t95, t99 = ph_t[final]['0.95'], ph_t[final]['0.99']
    pm = pf[:, :8].max(1)
    lab8 = pf[:, :8].argmax(1)
    dprob = pd_comb_a[a_idx]
    disp = np.full(na, 'UNASSIGNABLE', dtype=object)
    sex_known = np.isin(asex, ['F', 'M'])
    disp[sex_known] = 'SEX_ONLY'
    # POST HOC item 5: the reference partition stays frozen. A reference nucleus keeps its 242 label
    # unless it is a DOUBLET or the cross-fitted model names a different animal at >= t95; the
    # cross-fitted model adds non-reference nuclei at >= t95.
    conflict = is_ref & (lab8 != animal) & (pm >= (t95 or 2))
    label = np.where(is_ref, animal, lab8)
    source = np.where(is_ref, 'reference', 'crossfit')
    if t95:
        disp[(nonref & (pm >= t95)) | (is_ref & ~conflict)] = 'ANIMAL'
    disp[dprob >= call] = 'DOUBLET'
    disp = disp.astype(str)
    counts = {k: int((disp == k).sum()) for k in ('ANIMAL', 'DOUBLET', 'SEX_ONLY', 'UNASSIGNABLE')}
    assert sum(counts.values()) == na
    animal_dp = disp == 'ANIMAL'
    def sex_acc(m):
        c_ = m & sex_known
        n_, k_ = int(c_.sum()), int((animal_sex[label[c_]] == asex[c_]).sum())
        lo_ = float(stats.beta.ppf(0.025, k_, n_ - k_ + 1)) if k_ else 0.0
        return {'n_sex_called': n_, 'sex_agreement': k_ / n_ if n_ else None,
                'implied_accuracy': (k_ / n_ - 3 / 7) / (4 / 7) if n_ else None,
                'implied_accuracy_lower95': (lo_ - 3 / 7) / (4 / 7) if n_ else None}
    l2pm = arms['L2'][1][:, :8].max(1)
    component_accuracy = {
        'reference_component_242_labels_sex_held_out': sex_acc(animal_dp & is_ref),
        'all_242_reference_animals_before_doublet_removal': sex_acc(is_ref),
        'reference_nuclei_called_doublet_now': sex_acc(is_ref & (disp == 'DOUBLET')),
        'new_component_note': ('the final arm uses sex as input, so sex cannot check its new nuclei; the no-sex '
                               'twin L2 at the same threshold on non-reference nuclei is the closest held-out check'),
        'new_component_L2_twin_sex_held_out': sexcal['L2']['cumulative'][str(t95)]['nonref'] if t95 else None,
        'n_reference_conflicts_crossfit_names_other_animal': int(conflict.sum()),
        'n_new_component': int((animal_dp & nonref).sum()),
        'n_reference_component': int((animal_dp & is_ref).sum())}
    print(f'8: components {json.dumps(component_accuracy)}', flush=True)
    # ANIMAL at the 99% threshold (same table, stricter label)
    animal99 = (pm >= t99) & (dprob < call) if t99 else np.zeros(na, bool)
    rngb = np.random.default_rng(SPLIT_SEED)
    sub = meta['subtype'][a_idx]
    dq = np.quantile(meta['atac_fragments'][a_idx], [.25, .5, .75])
    dbin = np.searchsorted(dq, meta['atac_fragments'][a_idx])
    vok, vlab = ref['vireo_ok'], ref['vireo_lab']
    R['stage8_dispositions'] = {
        'label': 'POST HOC thresholds (see post_hoc); the preregistered thresholds give preregistered_counts',
        'preregistered_counts': prereg_counts,
        'arm': final, 't95': t95, 't99': t99, 'counts': counts,
        'fractions': {k: v / na for k, v in counts.items()},
        'animal_frac_t99': float(animal99.mean()), 'animal_n_t99': int(animal99.sum()),
        'animal_component_accuracy': component_accuracy,
        'animal_by_animal': {ref['names'][a]: int((animal_dp & (label == a)).sum()) for a in range(8)},
        'animal_rna_sex_agreement': {
            'sex_called_animal': int((animal_dp & sex_known).sum()),
            'agree': int((animal_dp & sex_known & (asex == animal_sex[label])).sum())},
        'reference_nuclei_disposition': {k: int((disp[is_ref] == k).sum()) for k in counts},
        'reference_nuclei_doublet_rna_detail': {k: int(((disp == 'DOUBLET') & is_ref & (adet == k)).sum())
                                                for k in ('F', 'M', 'both', 'neither')},
        'reference_nuclei_crossfit_argmax_agrees': float((lab8 == animal)[is_ref & animal_dp].mean()),
        'bias_subtype_cramers_v_243_animal': cramers_null(label[animal_dp], sub[animal_dp], rngb),
        'bias_subtype_cramers_v_242_N9_0.9': cramers_null(vlab[vok], sub[vok], rngb),
        'depth_by_disposition': {k: {'n': int((disp == k).sum()),
                                     'median_atac_fragments': float(np.median(meta['atac_fragments'][a_idx][disp == k])) if (disp == k).any() else None,
                                     'median_informative_fragments': float(np.median(infA[a_idx][disp == k])) if (disp == k).any() else None}
                                 for k in counts},
        'animal_frac_by_atac_quartile_243': [float(animal_dp[dbin == k].mean()) for k in range(4)],
        'assigned_frac_by_atac_quartile_242_N9': [float(vok[dbin == k].mean()) for k in range(4)],
        'atac_quartile_edges': dq.tolist()}
    print(f'8: {final} t95 {t95}: {counts}; t99 {t99}: {int(animal99.sum())}', flush=True)
    print(f'8: Cramer V 243 {R["stage8_dispositions"]["bias_subtype_cramers_v_243_animal"]}; '
          f'242 {R["stage8_dispositions"]["bias_subtype_cramers_v_242_N9_0.9"]}', flush=True)

    # lever table
    lev = {'242_vireo_N9_posterior_0.9_uncalibrated': float(ref['vireo_ok'].mean())}
    for n_ in D['arms']:
        a_ = R['stage4_5_arms'][n_]
        lev[n_] = {'t95': a_['t95'], 'frac_animal_t95': a_['frac_animal_t95'],
                   't99': a_['t99'], 'frac_animal_t99': a_['frac_animal_t99']}
    lev['post_hoc'] = ph_arms
    R['lever_summary'] = lev

    # per-nucleus table
    with open(WORK / 'dispositions.tsv', 'w') as fh:
        cols = ['barcode', 'disposition', 'animal', 'posterior'] + [f'post_{n_}' for n_ in ref['names']] + \
               ['doublet_prob', 'informative_fragments', 'rna_sex', 'primary_subtype', 'atac_fragments',
                'arm', 'animal_t99', 'doublet_prob_genotype', 'rna_sex_detail', 'reference_animal',
                'reference_half', 'animal_L2_nosex', 'posterior_L2_nosex', 'snp_fragments', 'indel_only_fragments',
                'label_source', 'crossfit_max_posterior']
        fh.write('\t'.join(cols) + '\n')
        p2 = arms['L2'][1]
        for i, bc in enumerate(meta['barcode'][a_idx]):
            ci = a_idx[i]
            row = [bc, disp[i], ref['names'][label[i]] if disp[i] == 'ANIMAL' else 'NA', f'{pf[i, label[i]]:.4f}'] + \
                  [f'{x:.4f}' for x in pf[i, :8]] + \
                  [f'{dprob[i]:.4f}', str(int(infA[ci])), asex[i], sub[i], str(meta['atac_fragments'][ci]),
                   final, str(int(animal99[i])), f'{pd_geno[ci]:.4f}', adet[i],
                   ref['names'][animal[i]] if animal[i] >= 0 else 'NA',
                   'AB'[half[i]] if half[i] >= 0 else 'NA', ref['names'][p2[i, :8].argmax()],
                   f'{p2[i, :8].max():.4f}', str(int(tot_s[ci])), str(int(tot_i[ci])), source[i], f'{pm[i]:.4f}']
            fh.write('\t'.join(row) + '\n')

    R['wall_seconds_by_stage'] = WALL
    R['wall_seconds_total_this_run'] = round(time.time() - t_all, 1)
    R['outputs'] = {'json': str(WORK / 'max.json'), 'dispositions': str(WORK / 'dispositions.tsv'),
                    'genotypes': [str(WORK / f'genotypes_{c}_{s_}.npz') for c, s_ in fits]}
    (WORK / 'max.json').write_text(json.dumps(R, indent=2, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))
    print(f'written {WORK / "max.json"} and dispositions.tsv; total {time.time() - t_all:.0f}s', flush=True)
    return 0


if __name__ == '__main__':
    assert (DRIVE / 'Awatramani Lab/data/mouse').is_dir(), 'Configured private data root is missing'
    assert BAM.exists() and FASTA.exists() and REF_FIT.exists(), 'inputs missing'
    sys.exit(main())

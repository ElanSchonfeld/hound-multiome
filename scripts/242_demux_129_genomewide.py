"""Fourth DA3 demultiplexing attempt: genome-wide 129-derived segments, analysis fixed in advance."""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
import numpy as np
from scipy import sparse, stats
from scipy.special import comb, logsumexp

# ---------------------------------------------------------------- paths
DRIVE = Path('/HOUND_VOLUME')
LIB = DRIVE / 'Awatramani Lab/data/mouse/adult/mcgill_multiome/2mo8Da-3/2mo8Da-3'
BAM = LIB / 'atac_possorted_bam.bam'
FASTA = DRIVE / 'Awatramani Lab/data/_caches/demux_feasibility/mm10.fa.gz'
S241 = DRIVE / 'Awatramani Lab/data/_caches/demux_strain'
META_TSV = S241 / 'called_meta.tsv'       # 241's called barcodes, RNA sex, subtype, ATAC depth
BCF = S241 / 'called_barcodes.txt'
A241_TSV = S241 / 'strain_assignments_no_ceiling_analysis_pop.tsv'   # 241's best configuration
A241_JSON = S241 / 'strain_no_ceiling_analysis_pop.json'
WORK = DRIVE / 'Awatramani Lab/data/_caches/demux_129'
MGP_DIR = WORK / 'mgp_download'
ENV_BIN = Path('/HOUND_BIN')
MGP_BASE = ('https://ftp.ebi.ac.uk/pub/databases/mousegenomes/REL-1505-SNPs_Indels/'
            'strain_specific_vcfs/{}.mgp.v5.snps.dbSNP142.vcf.gz')

# ------------------------------------------------- preregistration (binding, see header)
PREREGISTERED = {
    'fixed': '2026-10-12, before any clustering output of 242 existed',
    'snp_rule': ('homozygous non-reference, one shared single-base ALT, per-strain FILTER PASS and '
                 'FI=1 in ALL of the MGP v5 129 substrains; biallelic single-base records; '
                 'no depth ceiling'),
    'strains_129': ['129P2_OlaHsd', '129S1_SvImJ', '129S5SvEvBrd'],
    'depth_ceiling': None,
    'clustered_chromosomes': [f'chr{i}' for i in range(1, 20)],
    'reported_not_clustered': ['chrX'],
    'excluded': ['chrY', 'chrM', 'unplaced contigs'],
    'window_bp': 1_000_000,
    'pooled_population': 'every read carrying a CB tag (all DA3 barcodes, called or not), '
                         'one call per fragment per window',
    'segregating_af': [0.04, 0.42], 'segregating_min_pooled_fragments': 200,
    'b6_af_below': 0.02, 'uniform_het_af_open': [0.42, 0.58], 'hom_af_above': 0.9,
    'clustering': {'units': '1 Mb segregating autosomal windows, one call per fragment per unit',
                   'method': 'vireo learn_GT, 3 genotype levels, check_doublet',
                   'n_init': 50, 'max_iter_init': 30, 'seed': 42,
                   'population': 'the 1,612 analysis nuclei only',
                   'n_primary': 8, 'n_reported': [6, 7, 8, 9, 10, 11, 12]},
    'assignment': {'primary_posterior': 0.9, 'secondary_posterior': 0.7,
                   'doublet_prob_below': 0.9},
    'go_bar': {'min_sex_pure_clusters': 7, 'cluster_sex_purity': 0.9,
               'cluster_min_sex_called': 10, 'min_frac_analysis_assigned_0.9': 0.6,
               'sex_purity_above_every_permutation': True, 'n_permutations': 2000,
               'split_half': 'odd vs even chromosome windows, N=8 each, nuclei assigned in both '
                             'at 0.7; ARI above every permutation draw and >= 0.5',
               'split_half_min_ari': 0.5},
    'partial_rule': 'not GO, sex purity above every permutation, >= 2 sizable clusters >= 90% '
                    'one sex',
    'no_go_rule': 'otherwise',
}
P = PREREGISTERED

# ------------------------------------------------- scientific parameters (from the preregistration)
STRAINS_129 = tuple(P['strains_129'])
CHROMS = tuple(P['clustered_chromosomes']) + tuple(P['reported_not_clustered'])
AUTOSOMES = set(P['clustered_chromosomes'])
WINDOW_BP = P['window_bp']
SEG_AF = tuple(P['segregating_af'])
SEG_MIN_FRAGS = P['segregating_min_pooled_fragments']
B6_MAX = P['b6_af_below']
HET_AF = tuple(P['uniform_het_af_open'])
HOM_MIN = P['hom_af_above']
N_ANIMALS = P['clustering']['n_primary']
N_DONOR_GRID = tuple(P['clustering']['n_reported'])
N_INIT = P['clustering']['n_init']
MAX_ITER_INIT = P['clustering']['max_iter_init']
VIREO_SEED = P['clustering']['seed']
CONF_LEVELS = (P['assignment']['primary_posterior'], P['assignment']['secondary_posterior'])
DOUBLET_CALL = P['assignment']['doublet_prob_below']
N_PERM = P['go_bar']['n_permutations']
GO_MIN_PURE_CLUSTERS = P['go_bar']['min_sex_pure_clusters']
GO_CLUSTER_PURITY = P['go_bar']['cluster_sex_purity']
GO_CLUSTER_MIN_CALLED = P['go_bar']['cluster_min_sex_called']
GO_MIN_ASSIGNED = P['go_bar']['min_frac_analysis_assigned_0.9']
GO_MIN_SPLIT_ARI = P['go_bar']['split_half_min_ari']
# unchanged from 241
MIN_MAPQ = 30                    # cellsnp-lite filters: MAPQ, flags 0x704, anomalous pairs, >= 30
MIN_ALIGNED = 30                 # aligned bases, no base-quality floor (241's recount matched these)
CARRIER_HET_BOUNDS = (0.3, 0.6)
CARRIER_ERR_MAX = 0.1
WELL_POPULATED_FRAC = 0.02
SIM_SEEDS = (1, 2, 3)
SIM_DEPTH_SCALES = (0.5, 1.0, 2.7)   # 2.7x is DA2's in-block fragment depth relative to DA3 (241)
LINK_GAP_BP = 5_000_000          # V5 linkage: 241's rule, consecutive units within 5 Mb share
                                 # haplotypes and change only as many as the AF step requires
MERGED_241_CLUSTER = 5           # 241's 101 F / 144 M cluster (asserted against 241's table)
# operational
CHUNK_BP = 10_000_000            # recount chunk; a read belongs to the chunk holding its start
CHUNK_MARGIN_BP = 1_000          # SNPs this far past a chunk end are scored by its reads too
RECOUNT_WORKERS = 3              # each runs samtools plus a parser, so about 6 cores
THREADS = 6
VIREO_NPROC = 6
KNOWN_ANSWER_N = 20_000
KNOWN_ANSWER_MIN = 0.99
KNOWN_ANSWER_SHIFTED_MAX = 0.40
# artifact checks on windows (diagnostic; fixed with the plan, never part of the GO bar)
ART_MIN_ALT = 20                 # strand and top-SNP checks need this many alt observations
ART_STRAND = (0.25, 0.75)        # alt-read forward fraction outside this is flagged
ART_BREADTH_MIN = 0.5            # SNPs with an alt fragment, observed over expected at uniform AF
ART_TOP3_MAX = 0.5               # share of alt fragments at the window's top 3 SNPs
ART_QUARTER_P = 1e-3             # chi-square heterogeneity of alt fraction across 250 kb quarters
ARTIFACT_FLAGS = ('strand', 'narrow', 'top3')   # removed in the labelled sensitivity fit
BASES = 'ACGT'

STAGES = {
    'snps': ['STRAINS_129', 'CHROMS', 'MGP_BASE', 'FASTA', 'KNOWN_ANSWER_N'],
    'cellsnp': ['BAM', 'BCF', 'MIN_MAPQ'],
    'recount': ['BAM', 'BCF', 'MIN_MAPQ', 'MIN_ALIGNED', 'CHUNK_BP', 'CHUNK_MARGIN_BP', 'WINDOW_BP'],
}
UPSTREAM = {'cellsnp': ['snps'], 'recount': ['snps']}


def params_for(stage):
    g = globals()
    p = {k: str(g[k]) for k in STAGES[stage]}
    for up in UPSTREAM.get(stage, []):   # a stage is stale when anything upstream changed
        p.update({f'{up}.{k}': v for k, v in params_for(up).items()})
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
    """Resume support for multi-part stages: finished parts in d are reused only if they were made
    under the current parameters, which the in-progress marker written here records."""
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


def timed(name):
    def deco(fn):
        def wrap(*a, **k):
            t0 = time.time()
            out = fn(*a, **k)
            WALL[name] = WALL.get(name, 0.0) + round(time.time() - t0, 1)
            return out
        return wrap
    return deco


def qtiles(x, qs=(.1, .2, .3, .4, .5, .6, .7, .8, .9)):
    x = np.asarray(x, dtype=float)
    return {f'p{int(round(q * 100))}': float(np.quantile(x, q)) for q in qs} if x.size else None


def check_preregistration():
    """The preregistered block is frozen at the first run; a different block later is refused."""
    f = WORK / 'preregistration.json'
    sha = hashlib.sha1(json.dumps(P, sort_keys=True).encode()).hexdigest()
    if not f.exists():
        f.write_text(json.dumps({'written_at': time.strftime('%Y-%m-%d %H:%M:%S %Z'),
                                 'sha1': sha, 'preregistered': P}, indent=2))
    rec = json.loads(f.read_text())
    assert rec['sha1'] == sha, ('the preregistered block changed after it was frozen; report the '
                                'change as a labelled deviation instead of editing it')
    return rec


# ---------------------------------------------------------------- meta (241's, reused)
def load_meta():
    """241's called barcodes with RNA sex (Xist versus chrY genes, 240's rule) and 240's
    analysis-nucleus subtype and ATAC depth. RNA sex never enters clustering."""
    rows = [l.split('\t') for l in META_TSV.read_text().splitlines()[1:]]
    meta = {'barcode': np.array([r[0] for r in rows]),
            'analysis': np.array([r[1] == '1' for r in rows]),
            'subtype': np.array([r[2] for r in rows]),
            'atac_fragments': np.array([int(r[3]) for r in rows]),
            'xist': np.array([int(r[4]) for r in rows]),
            'y_genes': np.array([int(r[5]) for r in rows])}
    assert meta['barcode'].tolist() == BCF.read_text().split(), 'meta and barcode list disagree'
    sex = np.full(len(rows), 'unknown', dtype=object)
    sex[(meta['xist'] > 0) & (meta['y_genes'] == 0)] = 'F'
    sex[(meta['y_genes'] > 0) & (meta['xist'] == 0)] = 'M'
    meta['sex'] = sex.astype(str)
    meta['sex_detail'] = np.where((meta['xist'] > 0) & (meta['y_genes'] > 0), 'both',
                                  np.where(sex == 'unknown', 'neither', sex)).astype(str)
    return meta


# ---------------------------------------------------------------- stage: snps
def mgp_file(strain):
    return MGP_DIR / Path(MGP_BASE.format(strain)).name


def strain_snps(strain):
    """One strain's homozygous non-reference, PASS, FI=1, biallelic single-base SNPs."""
    view = subprocess.Popen([str(ENV_BIN / 'bcftools'), 'view', '-f', 'PASS', '-m2', '-M2',
                             '-v', 'snps', '-i', 'GT="AA" && FMT/FI=1', str(mgp_file(strain))],
                            stdout=subprocess.PIPE, cwd=WORK)
    q = subprocess.Popen([str(ENV_BIN / 'bcftools'), 'query', '-f', '%CHROM\t%POS\t%REF\t%ALT\n'],
                         stdin=view.stdout, stdout=subprocess.PIPE, text=True, bufsize=1 << 20,
                         cwd=WORK)
    view.stdout.close()
    cidx = {c[3:]: i for i, c in enumerate(CHROMS)}
    key, dropped = [], {}
    for line in q.stdout:
        c, p, r, a = line.rstrip('\n').split('\t')
        i = cidx.get(c)
        if i is None:
            dropped[c] = dropped.get(c, 0) + 1
            continue
        if r not in BASES or a not in BASES:
            continue
        key.append(((i * 1_000_000_000 + int(p)) * 4 + BASES.index(r)) * 4 + BASES.index(a))
    assert q.wait() == 0 and view.wait() == 0, f'bcftools failed on {strain}'
    return np.unique(np.array(key, dtype=np.int64)), dropped


def known_answer(chrom, pos, ref):
    """238's known-answer pair: the mm10 base at an MGP position must be the VCF REF (>= 0.99),
    and the same comparison one base off must fail (near the 0.25 a random base gives)."""
    rng = np.random.default_rng(VIREO_SEED)
    idx = np.sort(rng.choice(pos.size, min(KNOWN_ANSWER_N, pos.size), replace=False))
    reg = WORK / 'known_answer_regions.txt'
    reg.write_text(''.join(f'{CHROMS[c]}:{p - 1}-{p + 1}\n' for c, p in zip(chrom[idx], pos[idx])))
    r = run(['samtools', 'faidx', FASTA, '-r', reg], capture_output=True, text=True)
    seqs, cur = [], []
    for line in r.stdout.splitlines():
        if line.startswith('>'):
            if cur:
                seqs.append(''.join(cur).upper())
            cur = []
        else:
            cur.append(line.strip())
    seqs.append(''.join(cur).upper())
    assert len(seqs) == idx.size and all(len(s) == 3 for s in seqs), 'faidx returned odd sequences'
    refs = np.array([BASES[x] for x in ref[idx]])
    mid = np.array([s[1] for s in seqs])
    agree = float((mid == refs).mean())
    shifted = {'-1': float((np.array([s[0] for s in seqs]) == refs).mean()),
               '+1': float((np.array([s[2] for s in seqs]) == refs).mean())}
    reg.unlink()
    return {'n_sampled': int(idx.size), 'mm10_base_equals_vcf_ref': agree,
            'same_check_shifted_one_base': shifted,
            'thresholds': {'agree_min': KNOWN_ANSWER_MIN, 'shifted_max': KNOWN_ANSWER_SHIFTED_MAX},
            'passed': bool(agree >= KNOWN_ANSWER_MIN and
                           all(v <= KNOWN_ANSWER_SHIFTED_MAX for v in shifted.values()))}


@timed('snps')
def stage_snps():
    npz, vcf, summ = WORK / 'snps129.npz', WORK / 'snps129.vcf.gz', WORK / 'snps129_summary.json'
    if cached('snps', npz, vcf, summ):
        z = np.load(npz)
        return {k: z[k] for k in z.files}, json.loads(summ.read_text())
    names = {s: run(['bcftools', 'query', '-l', mgp_file(s)], capture_output=True,
                    text=True).stdout.split() for s in STRAINS_129}
    assert all(names[s] == [s] for s in STRAINS_129), f'MGP sample names differ: {names}'
    md5 = {}
    for s in STRAINS_129:
        f = mgp_file(s)
        want = Path(str(f) + '.md5').read_text().split()[0]
        got = hashlib.md5()
        with open(f, 'rb') as fh:
            while chunk := fh.read(1 << 24):
                got.update(chunk)
        assert got.hexdigest() == want, f'{f.name} md5 mismatch'
        md5[s] = want
    with ThreadPoolExecutor(3) as ex:
        res = dict(zip(STRAINS_129, ex.map(strain_snps, STRAINS_129)))
    shared = res[STRAINS_129[0]][0]
    for s in STRAINS_129[1:]:
        shared = np.intersect1d(shared, res[s][0], assume_unique=True)
    alt = (shared % 4).astype(np.uint8)
    ref = ((shared // 4) % 4).astype(np.uint8)
    cp = shared // 16
    chrom = (cp // 1_000_000_000).astype(np.int8)
    pos = (cp % 1_000_000_000).astype(np.int64)
    o = np.lexsort((pos, chrom))
    chrom, pos, ref, alt = chrom[o], pos[o], ref[o], alt[o]
    assert (np.diff(pos)[np.diff(chrom) == 0] > 0).all(), 'duplicate positions in the shared set'
    ka = known_answer(chrom, pos, ref)
    print(f'snps: known-answer check {ka}', flush=True)
    assert ka['passed'], 'MGP coordinates do not line up with mm10; refusing to go on'
    plain = WORK / 'snps129.vcf'
    with open(plain, 'w') as fh:
        fh.write('##fileformat=VCFv4.2\n' + ''.join(f'##contig=<ID={c}>\n' for c in CHROMS)
                 + '#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n')
        step = 500_000
        for i in range(0, pos.size, step):
            fh.write(''.join(f'{CHROMS[c]}\t{p}\t.\t{BASES[r]}\t{BASES[a]}\t.\tPASS\t.\n'
                             for c, p, r, a in zip(chrom[i:i + step], pos[i:i + step],
                                                   ref[i:i + step], alt[i:i + step])))
    vcf.unlink(missing_ok=True)
    run(['bgzip', '-f', plain])
    run(['tabix', '-f', '-p', 'vcf', vcf])
    np.savez(npz, chrom=chrom, pos=pos, ref=ref, alt=alt)
    summary = {'strain_header_names': names, 'md5_verified': md5,
               'per_strain_hom_nonref_pass_snps': {s: int(res[s][0].size) for s in STRAINS_129},
               'per_strain_records_on_dropped_contigs': {s: res[s][1] for s in STRAINS_129},
               'shared_129_snps': int(pos.size),
               'shared_per_chrom': {c: int((chrom == i).sum()) for i, c in enumerate(CHROMS)},
               'known_answer_check': ka}
    summ.write_text(json.dumps(summary, indent=2))
    seal('snps')
    return {'chrom': chrom, 'pos': pos, 'ref': ref, 'alt': alt}, summary


# ---------------------------------------------------------------- stage: cellsnp
@timed('cellsnp')
def stage_cellsnp():
    out = WORK / 'cellsnp'
    files = [out / 'cellSNP.tag.AD.mtx', out / 'cellSNP.tag.DP.mtx', out / 'cellSNP.base.vcf',
             out / 'cellSNP.samples.tsv']
    if cached('cellsnp', *files):
        print('reusing cellsnp-lite output', flush=True)
        return out
    print('cellsnp: mode 1a on the full DA3 BAM, all called barcodes, genome-wide 129 SNPs',
          flush=True)
    if out.exists():
        shutil.rmtree(out)
    run(['cellsnp-lite', '-s', BAM, '-b', BCF, '-R', WORK / 'snps129.vcf.gz', '-O', out,
         '--cellTAG', 'CB', '--UMItag', 'None', '--minMAF', '0', '--minCOUNT', '0',
         '--minMAPQ', MIN_MAPQ, '-p', THREADS],
        stdout=open(WORK / 'cellsnp.log', 'w'), stderr=subprocess.STDOUT)
    seal('cellsnp')
    return out


def read_mtx(path):
    """Matrix Market coordinate file -> (row, col, value) with 0-based indices, parsed with numpy."""
    with open(path) as fh:
        for line in fh:
            if not line.startswith('%'):
                break
        a = np.loadtxt(fh, dtype=np.int64, ndmin=2)
    return a[:, 0] - 1, a[:, 1] - 1, a[:, 2]


def load_cellsnp(out, snp, barcodes):
    """cellsnp-lite AD/DP remapped to the shared SNP order and the called-barcode order."""
    vc, vp = [], []
    for line in open(out / 'cellSNP.base.vcf'):
        if line.startswith('#'):
            continue
        f = line.split('\t', 3)
        vc.append(CHROMS.index(f[0]))
        vp.append(int(f[1]))
    key = snp['chrom'].astype(np.int64) * 1_000_000_000 + snp['pos']
    vkey = np.array(vc, dtype=np.int64) * 1_000_000_000 + np.array(vp, dtype=np.int64)
    rmap = np.searchsorted(key, vkey)
    assert (key[rmap] == vkey).all(), 'cellsnp-lite reported a SNP outside the input set'
    cs = (out / 'cellSNP.samples.tsv').read_text().split()
    bi = {b: i for i, b in enumerate(barcodes)}
    cmap = np.array([bi[b] for b in cs])
    shape = (snp['pos'].size, len(barcodes))

    def remap(m):
        r, c, v = read_mtx(out / m)
        return sparse.csr_matrix((v, (rmap[r], cmap[c])), shape=shape)
    return remap('cellSNP.tag.AD.mtx'), remap('cellSNP.tag.DP.mtx')


# ---------------------------------------------------------------- stage: recount
CIGAR_RE = re.compile(r'(\d+)([MIDNSHP=X])')
CB_RE = re.compile(r'CB:Z:(\S+)')


def ref_to_query(pos1, cigar, targets):
    """Query offsets of the 1-based reference positions in `targets` (None if deleted/skipped)."""
    out = {}
    r, qi = pos1, 0
    ti = 0
    for n, op in CIGAR_RE.findall(cigar):
        n = int(n)
        if op in 'M=X':
            while ti < len(targets) and targets[ti] < r + n:
                if targets[ti] >= r:
                    out[targets[ti]] = qi + targets[ti] - r
                ti += 1
            r += n
            qi += n
        elif op in 'IS':
            qi += n
        elif op in 'DN':
            while ti < len(targets) and targets[ti] < r + n:
                ti += 1
            r += n
    return out


def trip(d, ncol):
    if not d:
        return np.zeros((0, ncol), np.int64)
    k = np.array(list(d.keys()), dtype=np.int64).reshape(len(d), -1)
    v = np.array(list(d.values()), dtype=np.int64).reshape(len(d), -1)
    return np.column_stack([k, v])


def recount_chunk(chrom, start, end, snp_lo, pos, ref, alt, win, bcf, bed, out):
    """241's recount on one chunk, over every barcode instead of called barcodes only.

    A read is scored by the chunk holding its start, against SNPs up to CHUNK_MARGIN_BP past the
    chunk end, so every read is scored once. Filters are cellsnp-lite's (MAPQ, flags 0x704,
    anomalous pairs skipped, aligned length >= 30, no base-quality floor; reads need a CB tag).
      read      every read at every SNP, per called nucleus: must reproduce cellsnp-lite
      pooled    per SNP over all barcodes: read counts by allele and strand, and fragment calls
                (mates that agree count once, mates that disagree count zero)
      unit      one call per (1 Mb window, fragment): a fragment over several SNPs of a window
                reads one haplotype once; per called nucleus, and pooled over all barcodes
    """
    t0 = time.time()
    barcodes = Path(bcf).read_text().split()
    bi = {b: i for i, b in enumerate(barcodes)}
    n = pos.size
    strand = np.zeros((n, 4), np.int64)       # ref_fwd, ref_rev, alt_fwd, alt_rev reads
    read_ad, read_dp, frag = {}, {}, {}
    skipped = {'anomalous_pair': 0, 'short_aligned': 0, 'span_over_margin': 0,
               'reads_scored': 0, 'reads_uncalled_barcode': 0}
    proc = subprocess.Popen(['nice', '-n', '10', str(ENV_BIN / 'samtools'), 'view',
                             '-L', str(bed), '-q', str(MIN_MAPQ), '-F', '0x704', '-d', 'CB',
                             str(BAM), f'{chrom}:{start + 1}-{end}'],
                            stdout=subprocess.PIPE, text=True, bufsize=1 << 20)
    for line in proc.stdout:
        f = line.split('\t', 11)
        p0 = int(f[3])
        if p0 <= start or p0 > end:     # scored by the chunk that holds its start
            continue
        flag = int(f[1])
        if flag & 1 and not flag & 2:
            skipped['anomalous_pair'] += 1
            continue
        cig = f[5]
        ops = CIGAR_RE.findall(cig)
        if sum(int(x) for x, op in ops if op in 'M=X') < MIN_ALIGNED:
            skipped['short_aligned'] += 1
            continue
        span = sum(int(x) for x, op in ops if op in 'MDN=X')
        if span > CHUNK_MARGIN_BP:
            skipped['span_over_margin'] += 1
        lo, hi = np.searchsorted(pos, p0), np.searchsorted(pos, p0 + span - 1, side='right')
        if lo == hi:
            continue
        cell = bi.get(CB_RE.search(f[11]).group(1), -1)
        qmap = ref_to_query(p0, cig, pos[lo:hi].tolist())
        rev = (flag >> 4) & 1
        scored = False
        for k in range(lo, hi):
            qo = qmap.get(int(pos[k]))
            if qo is None:
                continue
            b = f[9][qo]
            code = 1 if b == alt[k] else (0 if b == ref[k] else 2)
            if code == 2:
                continue
            scored = True
            strand[k, 2 * code + rev] += 1
            if cell >= 0:
                read_dp[(k, cell)] = read_dp.get((k, cell), 0) + 1
                read_ad[(k, cell)] = read_ad.get((k, cell), 0) + code
            fk = (k, f[0])
            prev = frag.get(fk)
            frag[fk] = (code, cell) if prev is None or prev[0] == code else (-1, cell)
        if scored:
            skipped['reads_scored'] += 1
            skipped['reads_uncalled_barcode'] += cell < 0
    assert proc.wait() == 0, f'samtools failed on {chrom}:{start}'
    pfrag = np.zeros((n, 2), np.int64)         # pooled ref, alt fragments per SNP
    unit, disagree = {}, 0
    for (k, qn), (code, cell) in frag.items():
        if code < 0:
            disagree += 1
            continue
        pfrag[k, code] += 1
        uk = (int(win[k]), qn)
        prev = unit.get(uk)
        unit[uk] = (code, cell) if prev is None or prev[0] == code else (-1, cell)
    u_cell, u_pool, udis = {}, {}, 0
    for (w, qn), (code, cell) in unit.items():
        if code < 0:
            udis += 1
            continue
        a, d = u_pool.get(w, (0, 0))
        u_pool[w] = (a + code, d + 1)
        if cell >= 0:
            a, d = u_cell.get((w, cell), (0, 0))
            u_cell[(w, cell)] = (a + code, d + 1)
    rd = trip({k: (read_ad.get(k, 0), v) for k, v in read_dp.items()}, 4)
    if rd.size:
        rd[:, 0] += snp_lo
    tmp = out.with_suffix('.tmp.npz')
    np.savez(tmp, snp_lo=snp_lo, n=n, strand=strand, pfrag=pfrag, read=rd,
             unit_cell=trip(u_cell, 4), unit_pool=trip(u_pool, 3),
             stats=json.dumps({**skipped, 'mate_disagreements': disagree,
                               'unit_fragment_disagreements': udis}))
    tmp.rename(out)
    Path(bed).unlink()
    return f'{chrom}:{start // 1_000_000}-{end // 1_000_000}Mb', n, round(time.time() - t0, 1)


def window_table():
    """Every 1 Mb window of the counted chromosomes, (k Mb, k+1 Mb] in 1-based coordinates."""
    lens = {}
    for line in open(str(FASTA) + '.fai'):
        f = line.split('\t')
        lens[f[0]] = int(f[1])
    wins, off = [], {}
    for c in CHROMS:
        off[c] = len(wins)
        for k in range(-(-lens[c] // WINDOW_BP)):
            wins.append({'name': f'{c}:{k}-{k + 1}Mb', 'chrom': c, 'start': k * WINDOW_BP,
                         'end': min((k + 1) * WINDOW_BP, lens[c])})
    return wins, off, lens


@timed('recount')
def stage_recount(snp, n_cell):
    d = WORK / 'recount'
    wins, off, lens = window_table()
    win_of_snp = np.array([off[CHROMS[c]] for c in snp['chrom']], dtype=np.int64) \
        + (snp['pos'] - 1) // WINDOW_BP
    jobs = []
    for ci, c in enumerate(CHROMS):
        idx = np.flatnonzero(snp['chrom'] == ci)
        p = snp['pos'][idx]
        for s in range(0, lens[c], CHUNK_BP):
            e = min(s + CHUNK_BP, lens[c])
            lo, hi = np.searchsorted(p, s + 1), np.searchsorted(p, e + CHUNK_MARGIN_BP, side='right')
            if np.searchsorted(p, e, side='right') == lo:
                continue                       # no SNP inside the chunk itself
            jobs.append((c, s, e, idx[lo:hi]))
    parts = [d / f'{c}_{s}.npz' for c, s, e, k in jobs]
    if not cached('recount', *parts):
        reset_if_stale('recount', d)
        todo = [i for i, f in enumerate(parts) if not f.exists()]
        print(f'recount: {len(todo)} of {len(jobs)} 10 Mb chunks, {RECOUNT_WORKERS} at a time',
              flush=True)
        t0 = time.time()
        with ProcessPoolExecutor(RECOUNT_WORKERS) as ex:
            futs = []
            for i in todo:
                c, s, e, k = jobs[i]
                bed = d / f'{c}_{s}.bed'
                bed.write_text(''.join(f'{c}\t{p - 1}\t{p}\n' for p in snp['pos'][k]))
                futs.append(ex.submit(recount_chunk, c, s, e, int(k[0]), snp['pos'][k],
                                      np.array([BASES[x] for x in snp['ref'][k]]),
                                      np.array([BASES[x] for x in snp['alt'][k]]),
                                      win_of_snp[k], str(BCF), str(bed), parts[i]))
            for j, f in enumerate(futs):
                print(f'  {j + 1}/{len(todo)} {f.result()} elapsed {time.time() - t0:.0f}s',
                      flush=True)
        seal('recount')
    nsnp, nw = snp['pos'].size, len(wins)
    strand = np.zeros((nsnp, 4), np.int64)
    pfrag = np.zeros((nsnp, 2), np.int64)
    rd, uc, up, st = [], [], [], {}
    for (c, s, e, k), f in zip(jobs, parts):
        z = np.load(f)
        lo = int(z['snp_lo'])
        assert lo == int(k[0]) and int(z['n']) == k.size
        strand[lo:lo + k.size] += z['strand']
        pfrag[lo:lo + k.size] += z['pfrag']
        rd.append(z['read'])
        uc.append(z['unit_cell'])
        up.append(z['unit_pool'])
        st[f'{c}:{s // 1_000_000}'] = json.loads(str(z['stats']))
    rd = np.vstack(rd)
    read_ad = sparse.csr_matrix((rd[:, 2], (rd[:, 0], rd[:, 1])), shape=(nsnp, n_cell))
    read_dp = sparse.csr_matrix((rd[:, 3], (rd[:, 0], rd[:, 1])), shape=(nsnp, n_cell))
    uc = np.vstack(uc)
    unit_ad = sparse.csr_matrix((uc[:, 2], (uc[:, 0], uc[:, 1])), shape=(nw, n_cell))
    unit_dp = sparse.csr_matrix((uc[:, 3], (uc[:, 0], uc[:, 1])), shape=(nw, n_cell))
    up = np.vstack(up)
    pool_ad = np.bincount(up[:, 0], weights=up[:, 1], minlength=nw).astype(np.int64)
    pool_dp = np.bincount(up[:, 0], weights=up[:, 2], minlength=nw).astype(np.int64)
    tot = {k: int(sum(v[k] for v in st.values())) for k in next(iter(st.values()))}
    return {'wins': wins, 'win_of_snp': win_of_snp, 'strand': strand, 'pfrag': pfrag,
            'read_ad': read_ad, 'read_dp': read_dp, 'unit_ad': unit_ad, 'unit_dp': unit_dp,
            'pool_ad': pool_ad, 'pool_dp': pool_dp, 'stats_total': tot}


# ---------------------------------------------------------------- stage: segments
def classify(af, n):
    if n == 0:
        return 'no_data'
    if af < B6_MAX:
        return 'B6'
    if SEG_AF[0] <= af <= SEG_AF[1]:
        return 'segregating' if n >= SEG_MIN_FRAGS else 'segregating_band_low_coverage'
    if HET_AF[0] < af < HET_AF[1]:
        return 'uniform_het'
    if af > HOM_MIN:
        return 'hom'
    return 'in_between'


def blocks_241():
    d = json.loads(A241_JSON.read_text())
    return d['blocks'], [u['name'] for u in d['units']]


@timed('segments')
def stage_segments(snp, rc):
    """Window classes from pooled fragment calls, artifact checks, contiguous segments."""
    wins = rc['wins']
    b241, u241 = blocks_241()
    u241 = set(u241)
    w_of = rc['win_of_snp']
    order = np.argsort(w_of, kind='stable')
    bounds = np.searchsorted(w_of[order], np.arange(len(wins) + 1))
    rows = []
    for wi, w in enumerate(wins):
        k = order[bounds[wi]:bounds[wi + 1]]
        A, D = int(rc['pool_ad'][wi]), int(rc['pool_dp'][wi])
        af = A / D if D else float('nan')
        r = {'window': w['name'], 'chrom': w['chrom'], 'start': w['start'], 'end': w['end'],
             'n_snps': int(k.size), 'pooled_fragments': D, 'pooled_alt_fragments': A,
             'pooled_af': af, 'class': classify(af, D),
             'in_241_block': any(b['chrom'] == w['chrom'] and b['start'] <= w['start'] < b['end']
                                 for b in b241),
             'in_241_units': w['name'] in u241}
        sd = rc['strand'][k]
        alt_reads = int(sd[:, 2:].sum())
        r['alt_reads'] = alt_reads
        r['alt_fwd_frac'] = float(sd[:, 2].sum() / alt_reads) if alt_reads else None
        r['ref_fwd_frac'] = float(sd[:, 0].sum() / max(sd[:, :2].sum(), 1)) if sd[:, :2].sum() else None
        pf = rc['pfrag'][k]
        nf, na = pf.sum(1), pf[:, 1]
        snp_af = na.sum() / max(nf.sum(), 1)
        exp_breadth = float((1 - (1 - snp_af) ** nf[nf > 0]).sum())
        r['snps_with_alt'] = int((na > 0).sum())
        r['alt_breadth_obs_over_exp'] = float((na > 0).sum() / exp_breadth) if exp_breadth > 0 else None
        r['top3_alt_share'] = float(np.sort(na)[::-1][:3].sum() / na.sum()) if na.sum() else None
        q = ((snp['pos'][k] - 1 - w['start']) // (WINDOW_BP // 4)).clip(0, 3)
        qa = np.array([na[q == i].sum() for i in range(4)])
        qd = np.array([nf[q == i].sum() for i in range(4)])
        r['quarter_af'] = [float(a / d) if d else None for a, d in zip(qa, qd)]
        use = qd >= 20
        if use.sum() >= 2 and qa[use].sum() > 0:
            r['quarter_chi2_p'] = float(stats.chi2_contingency(
                np.column_stack([qa[use], qd[use] - qa[use]]), correction=False)[1])
        else:
            r['quarter_chi2_p'] = None
        flags = []
        if alt_reads >= ART_MIN_ALT and not ART_STRAND[0] <= r['alt_fwd_frac'] <= ART_STRAND[1]:
            flags.append('strand')
        if na.sum() >= ART_MIN_ALT and r['alt_breadth_obs_over_exp'] is not None \
                and r['alt_breadth_obs_over_exp'] < ART_BREADTH_MIN:
            flags.append('narrow')
        if na.sum() >= ART_MIN_ALT and r['top3_alt_share'] > ART_TOP3_MAX:
            flags.append('top3')
        if r['quarter_chi2_p'] is not None and r['quarter_chi2_p'] < ART_QUARTER_P:
            flags.append('unsteady')
        r['flags'] = flags
        rows.append(r)
    # contiguous runs of segregating windows
    segs, cur = [], None
    for wi, r in enumerate(rows):
        if r['class'] == 'segregating':
            if cur and cur['chrom'] == r['chrom'] and cur['last'] == wi - 1:
                cur['last'] = wi
                cur['windows'].append(wi)
            else:
                cur = {'chrom': r['chrom'], 'first': wi, 'last': wi, 'windows': [wi]}
                segs.append(cur)
    seg_rows = []
    for s in segs:
        ws = [rows[i] for i in s['windows']]
        A = sum(w['pooled_alt_fragments'] for w in ws)
        D = sum(w['pooled_fragments'] for w in ws)
        seg_rows.append({'segment': f'{s["chrom"]}:{rows[s["first"]]["start"] // WINDOW_BP}-'
                                    f'{-(-rows[s["last"]]["end"] // WINDOW_BP)}Mb',
                         'chrom': s['chrom'], 'start': rows[s['first']]['start'],
                         'end': rows[s['last']]['end'], 'n_windows': len(ws),
                         'size_mb': len(ws), 'pooled_af': A / D, 'pooled_fragments': D,
                         'af_min': min(w['pooled_af'] for w in ws),
                         'af_max': max(w['pooled_af'] for w in ws),
                         'windows_in_241_blocks': sum(w['in_241_block'] for w in ws),
                         'flagged_windows': sum(bool(w['flags']) for w in ws)})
    return rows, seg_rows


def summarize_segments(rows, seg_rows):
    def cls_counts(sel):
        out = {}
        for r in sel:
            c = out.setdefault(r['class'], {'n_windows': 0, 'total_mb': 0.0})
            c['n_windows'] += 1
            c['total_mb'] += (r['end'] - r['start']) / 1e6
        return out
    auto = [r for r in rows if r['chrom'] in AUTOSOMES]
    segw = [r for r in auto if r['class'] == 'segregating']
    old = [r for r in segw if r['in_241_block']]
    new = [r for r in segw if not r['in_241_block']]

    def art(sel):
        if not sel:
            return None
        g = lambda k: [r[k] for r in sel if r[k] is not None]
        return {'n': len(sel),
                'alt_fwd_frac': qtiles(g('alt_fwd_frac'), (.05, .5, .95)),
                'alt_breadth_obs_over_exp': qtiles(g('alt_breadth_obs_over_exp'), (.05, .5, .95)),
                'top3_alt_share': qtiles(g('top3_alt_share'), (.05, .5, .95)),
                'frac_quarter_p_below': float(np.mean([r['quarter_chi2_p'] < ART_QUARTER_P
                                                       for r in sel if r['quarter_chi2_p'] is not None]))
                if any(r['quarter_chi2_p'] is not None for r in sel) else None,
                'flag_counts': {f: sum(f in r['flags'] for r in sel)
                                for f in ('strand', 'narrow', 'top3', 'unsteady')},
                'pooled_af': qtiles(g('pooled_af'), (.1, .5, .9)),
                'pooled_fragments': qtiles(g('pooled_fragments'), (.1, .5, .9))}
    per_chrom = {}
    for c in CHROMS:
        sel = [r for r in rows if r['chrom'] == c]
        per_chrom[c] = {'classes': {k: v['n_windows'] for k, v in cls_counts(sel).items()},
                        'segregating_windows_mb': [r['start'] // 1_000_000 for r in sel
                                                   if r['class'] == 'segregating'],
                        'af_profile_by_mb': [None if not r['pooled_fragments'] else
                                             round(r['pooled_af'], 3) for r in sel]}
    sizes = [s['size_mb'] for s in seg_rows if s['chrom'] in AUTOSOMES]
    return {'classes_autosomes': cls_counts(auto),
            'classes_chrX': cls_counts([r for r in rows if r['chrom'] == 'chrX']),
            'n_segregating_autosomal_windows': len(segw),
            'n_segregating_windows_inside_241_blocks': len(old),
            'n_segregating_windows_new': len(new),
            'n_241_block_windows_not_segregating_now': {
                c: n for c, n in cls_counts([r for r in auto if r['in_241_block']
                                             and r['class'] != 'segregating']).items()},
            'n_241_units_segregating_now': sum(r['in_241_units'] for r in segw),
            'n_241_units_total': len(blocks_241()[1]),
            'n_segments_autosomal': len(sizes),
            'segment_size_mb_quantiles': qtiles(sizes, (.1, .5, .9)) if sizes else None,
            'segment_sizes_mb': sorted(sizes, reverse=True),
            'artifact_checks_windows_inside_241_blocks': art(old),
            'artifact_checks_new_windows': art(new),
            'flagged_new_windows': [{k: r[k] for k in ('window', 'pooled_af', 'pooled_fragments',
                                                       'alt_fwd_frac', 'alt_breadth_obs_over_exp',
                                                       'top3_alt_share', 'quarter_af', 'flags')}
                                    for r in new if r['flags']],
            'chrX_segregating_windows': [r['window'] for r in rows
                                         if r['chrom'] == 'chrX' and r['class'] == 'segregating'],
            'per_chromosome': per_chrom}


def write_tables(rows, seg_rows):
    cols = ['window', 'chrom', 'start', 'end', 'class', 'n_snps', 'pooled_fragments',
            'pooled_alt_fragments', 'pooled_af', 'in_241_block', 'in_241_units', 'alt_reads',
            'alt_fwd_frac', 'ref_fwd_frac', 'snps_with_alt', 'alt_breadth_obs_over_exp',
            'top3_alt_share', 'quarter_af', 'quarter_chi2_p', 'flags']
    fmt = lambda v: ('NA' if v is None or (isinstance(v, float) and np.isnan(v)) else
                     ','.join('NA' if x is None else f'{x:.4f}' for x in v) if isinstance(v, list)
                     and v and not isinstance(v[0], str) else ','.join(v) if isinstance(v, list)
                     else f'{v:.4g}' if isinstance(v, float) else str(v))
    with open(WORK / 'windows.tsv', 'w') as fh:
        fh.write('\t'.join(cols) + '\n')
        fh.writelines('\t'.join(fmt(r[c]) for c in cols) + '\n' for r in rows)
    scols = list(seg_rows[0]) if seg_rows else []
    with open(WORK / 'segments.tsv', 'w') as fh:
        fh.write('\t'.join(scols) + '\n')
        fh.writelines('\t'.join(fmt(s[c]) for c in scols) + '\n' for s in seg_rows)


# ---------------------------------------------------------------- stage 4: carrier status (241)
def binom_ll(k, n, p):
    """Binomial log likelihood without the combinatorial term, which cancels across genotypes."""
    return k * np.log(p) + (n - k) * np.log1p(-p)


def carrier_em(k, n, iters=1000, tol=1e-9):
    """241's three-component binomial mixture for one unit across nuclei (non-carrier error plus
    ambient e, heterozygous h inside CARRIER_HET_BOUNDS, homozygous 1 - e)."""
    m = n > 0
    k, n = k[m].astype(float), n[m].astype(float)
    e, h, w = 0.01, 0.45, np.array([0.6, 0.35, 0.05])
    prev = -np.inf
    for _ in range(iters):
        ll = np.column_stack([binom_ll(k, n, e), binom_ll(k, n, h), binom_ll(k, n, 1 - e)]) \
            + np.log(w)
        tot = logsumexp(ll, 1, keepdims=True)
        r = np.exp(ll - tot)
        w = r.mean(0).clip(1e-6)
        w /= w.sum()
        e = float(np.clip(((r[:, 0] * k).sum() + (r[:, 2] * (n - k)).sum())
                          / max((r[:, 0] * n).sum() + (r[:, 2] * n).sum(), 1e-9),
                          1e-4, CARRIER_ERR_MAX))
        h = float(np.clip((r[:, 1] * k).sum() / max((r[:, 1] * n).sum(), 1e-9),
                          *CARRIER_HET_BOUNDS))
        if tot.sum() - prev < tol:
            break
        prev = tot.sum()
    return e, h, w


@timed('4_carrier')
def carrier_stage(units, AD, DP):
    res, params = [], []
    for bi, b in enumerate(units):
        k, n = AD[bi].astype(float), DP[bi].astype(float)
        e, h, w = carrier_em(k, n)
        params.append((e, h))
        res.append({'unit': b['name'], 'err_plus_ambient_e': e, 'het_rate_h': h,
                    'weights_non_het_hom': w.tolist(), 'pooled_af_all_barcodes': b['pooled_af'],
                    'analysis_fragment_af': float(k.sum() / max(n.sum(), 1)),
                    'analysis_frac_with_fragments': float((n > 0).mean())})
    return res, params


# ---------------------------------------------------------------- stage 5: vireo (241)
def data_sig(ad, dp):
    h = hashlib.sha1()
    for m in (ad, dp):
        h.update(np.ascontiguousarray(np.asarray(m, dtype=np.int64)).tobytes())
    return h.hexdigest()[:16]


def vireo_fit(tag, ad, dp, n_donor, seed):
    """One vireo fit with genotypes learned (no donor genotypes given), cached by data hash."""
    vdir = WORK / 'vireo'
    vdir.mkdir(exist_ok=True)
    par = {'n_donor': n_donor, 'n_init': N_INIT, 'max_iter_init': MAX_ITER_INIT, 'seed': seed,
           'data': data_sig(ad, dp)}
    f = vdir / f'{tag}_N{n_donor}_s{seed}.npz'
    if f.exists():
        z = np.load(f)
        if json.loads(str(z['par'])) == par:
            return {k: z[k] for k in z.files}
    from vireoSNP import vireo_wrap
    import contextlib
    import io
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        r = vireo_wrap(sparse.csc_matrix(np.asarray(ad, dtype=float)),
                       sparse.csc_matrix(np.asarray(dp, dtype=float)),
                       n_donor=n_donor, learn_GT=True, n_init=N_INIT, random_seed=seed,
                       check_doublet=True, max_iter_init=MAX_ITER_INIT, nproc=VIREO_NPROC)
    out = {'ID_prob': r['ID_prob'], 'doublet_prob': r['doublet_prob'], 'GT_prob': r['GT_prob'],
           'theta_mean': np.asarray(r['theta_mean']), 'elbo': np.array(r['LB_doublet']),
           'elbo_inits': np.array(r['LB_list']), 'seconds': np.array(time.time() - t0),
           'par': np.array(json.dumps(par))}
    tmp = vdir / f'{tag}_N{n_donor}_s{seed}.tmp.npz'
    np.savez(tmp, **out)
    tmp.rename(f)
    return out


def assign(fit, conf):
    p = fit['ID_prob']
    dbl = fit['doublet_prob'].sum(1) if fit['doublet_prob'].size else np.zeros(p.shape[0])
    lab = p.argmax(1)
    ok = (p.max(1) >= conf) & (dbl < DOUBLET_CALL)
    return lab, ok, p.max(1), dbl


def codes_of(fit, lab, ok):
    """Genotype code of each vireo donor (argmax genotype per unit); distinct codes among
    well-populated donors are the separable animals."""
    gt = fit['GT_prob'].argmax(2)
    n_d = gt.shape[1]
    size = np.array([int(((lab == d) & ok).sum()) for d in range(n_d)])
    well = size >= WELL_POPULATED_FRAC * max(ok.sum(), 1)
    cols = {}
    for d in np.flatnonzero(well):
        cols.setdefault(tuple(gt[:, d].tolist()), []).append(int(d))
    uniq = [np.array(c) for c in cols]
    ham = [int((x != y).sum()) for i, x in enumerate(uniq) for y in uniq[i + 1:]]
    return {'sizes_conf': size.tolist(), 'n_well_populated': int(well.sum()),
            'n_distinct_codes': len(cols),
            'min_pairwise_hamming_between_codes': min(ham) if ham else None,
            'median_genotype_confidence_well_populated':
                float(np.median(fit['GT_prob'].max(2)[:, well])) if well.any() else None}, gt


def ari(a, b):
    if len(a) < 2:
        return float('nan')
    _, ai = np.unique(a, return_inverse=True)
    _, bi_ = np.unique(b, return_inverse=True)
    m = np.zeros((ai.max() + 1, bi_.max() + 1))
    np.add.at(m, (ai, bi_), 1)
    sc = comb(m, 2).sum()
    sa = comb(m.sum(1), 2).sum()
    sb = comb(m.sum(0), 2).sum()
    n = comb(len(a), 2)
    exp = sa * sb / n
    mx = (sa + sb) / 2
    return float((sc - exp) / (mx - exp)) if mx != exp else 0.0


def fit_summary(fit, label):
    lab, ok9, pmax, dbl = assign(fit, 0.9)
    _, ok7, _, _ = assign(fit, 0.7)
    cs, _ = codes_of(fit, lab, ok9)
    return {'fit': label, 'elbo': float(fit['elbo']),
            'frac_assigned_0.9_analysis': float(ok9.mean()),
            'frac_assigned_0.7_analysis': float(ok7.mean()),
            'frac_doublet_called': float((dbl >= DOUBLET_CALL).mean()),
            'cluster_sizes_conf_0.9': cs['sizes_conf'],
            **{k: cs[k] for k in ('n_well_populated', 'n_distinct_codes',
                                  'min_pairwise_hamming_between_codes',
                                  'median_genotype_confidence_well_populated')},
            'seconds': float(fit['seconds'])}


# ---------------------------------------------------------------- stage 6: validation (241)
def sex_purity(lab, sex):
    m = (sex == 'F') | (sex == 'M')
    lab, sex = lab[m], sex[m]
    if lab.size == 0:
        return float('nan')
    return float(sum(max((sex[lab == c] == 'F').sum(), (sex[lab == c] == 'M').sum())
                     for c in np.unique(lab)) / lab.size)


def v1_sex(lab, ok, meta, rng, dbl):
    """Sex purity per cluster among assigned, sex-called nuclei, with a label-shuffle null."""
    sex, l = meta['sex'][ok], lab[ok]
    per = {}
    for c in np.unique(l):
        f, m_ = int(((l == c) & (sex == 'F')).sum()), int(((l == c) & (sex == 'M')).sum())
        per[int(c)] = {'F': f, 'M': m_, 'unknown': int(((l == c) & (sex == 'unknown')).sum()),
                       'male_frac': m_ / (f + m_) if f + m_ else None}
    obs = sex_purity(l, sex)
    called = (sex == 'F') | (sex == 'M')
    null = np.array([sex_purity(l[called], rng.permutation(sex[called])) for _ in range(N_PERM)])
    big = {c: v for c, v in per.items() if v['F'] + v['M'] >= GO_CLUSTER_MIN_CALLED}
    pure = [c for c, v in big.items() if max(v['male_frac'], 1 - v['male_frac']) >= GO_CLUSTER_PURITY]
    det = meta['sex_detail']
    return {'n_assigned_sex_called': int(called.sum()), 'per_cluster': per,
            'mean_purity': obs,
            'purity_if_sex_unrelated': float(max((sex[called] == 'F').mean(),
                                                 (sex[called] == 'M').mean())),
            'null_mean': float(null.mean()), 'null_p99': float(np.quantile(null, 0.99)),
            'null_max': float(null.max()), 'above_every_permutation': bool(obs > null.max()),
            'perm_p': float(((null >= obs).sum() + 1) / (N_PERM + 1)),
            'sizable_clusters': len(big), 'sizable_clusters_purity_ge_0.9': len(pure),
            'pure_clusters': pure,
            'doublet_prob_by_rna_sex': {d: {'n': int((det == d).sum()),
                                            'mean_doublet_prob': float(dbl[det == d].mean())
                                            if (det == d).any() else None,
                                            'frac_doublet_called':
                                                float((dbl[det == d] >= DOUBLET_CALL).mean())
                                                if (det == d).any() else None}
                                        for d in ('F', 'M', 'both', 'neither')}}


def v2_af_closure(lab, ok, gt, AD, DP, theta_vireo, units):
    """Each unit's AF reconstructed from the cluster genotypes with vireo's own allele rates."""
    out = []
    n_d = gt.shape[1]
    theta = np.asarray(theta_vireo, dtype=float).ravel()
    for bi, b in enumerate(units):
        k, n = AD[bi][ok], DP[bi][ok]
        l = lab[ok]
        frag_w = np.array([n[l == c].sum() for c in range(n_d)], dtype=float)
        th = theta[gt[bi]]
        if frag_w.sum() == 0:
            continue
        out.append({'unit': b['name'], 'observed_af_assigned_fragments': float(k.sum() / n.sum()),
                    'n_fragments': int(n.sum()),
                    'reconstructed_fragment_weighted': float((frag_w * th).sum() / frag_w.sum()),
                    'pooled_af_all_barcodes': b['pooled_af'], 'cluster_genotypes': gt[bi].tolist()})
    d = np.array([abs(x['observed_af_assigned_fragments'] - x['reconstructed_fragment_weighted'])
                  for x in out])
    w = np.array([x['n_fragments'] for x in out], dtype=float)
    return {'per_unit': out,
            'max_abs_diff_fragment_weighted': float(d.max()) if d.size else float('nan'),
            'median_abs_diff_fragment_weighted': float(np.median(d)) if d.size else float('nan'),
            'max_abs_diff_units_ge_200_fragments': float(d[w >= 200].max()) if (w >= 200).any()
            else float('nan'),
            'n_units_ge_200_fragments': int((w >= 200).sum()),
            'n_units_ge_200_diff_gt_0.03': int(((w >= 200) & (d > 0.03)).sum()),
            'pearson_obs_vs_reconstructed': float(np.corrcoef(
                [x['observed_af_assigned_fragments'] for x in out],
                [x['reconstructed_fragment_weighted'] for x in out])[0, 1]) if d.size > 2
            else float('nan')}


def heldout_deviance(lab, ok, AD, DP, params, test_units, n_d, min_n=20):
    """Per cluster and held-out unit, distance of the pooled alt fraction from the nearest
    genotype level (non-carrier, het, hom). Real animals sit on a level; mixtures do not."""
    dev, inter, cells = 0.0, 0, 0
    l = lab[ok]
    for bi in test_units:
        e, h = params[bi]
        theta = np.array([e, h, 1 - e])
        k_all, n_all = AD[bi][ok], DP[bi][ok]
        for c in range(n_d):
            m = l == c
            k, n = float(k_all[m].sum()), float(n_all[m].sum())
            if n < min_n:
                continue
            f = k / n
            fs = min(max(f, 1e-9), 1 - 1e-9)
            best = max(binom_ll(k, n, t) for t in theta)
            dev += 2 * (binom_ll(k, n, fs) - best)
            inter += (e + 0.1 < f < h - 0.1) or (h + 0.1 < f < 1 - e - 0.1)
            cells += 1
    return dev, inter, cells


def v3_split_half(AD, DP, params, units, rng, conf):
    """N = 8 fitted separately on odd- and even-chromosome units; ARI between the two partitions
    on nuclei assigned in both, against a label-permutation null, plus 241's held-out deviance."""
    chrom_num = np.array([int(b['chrom'][3:]) for b in units])
    halves = {'odd': np.flatnonzero(chrom_num % 2 == 1), 'even': np.flatnonzero(chrom_num % 2 == 0)}
    out = {'confidence': conf, 'n_units': {k: int(v.size) for k, v in halves.items()}}
    labs = {}
    for train, test in (('odd', 'even'), ('even', 'odd')):
        fit = vireo_fit(f'real_half_{train}', AD[halves[train]], DP[halves[train]], N_ANIMALS,
                        VIREO_SEED)
        lab, ok, _, _ = assign(fit, conf)
        labs[train] = (lab, ok)
        dev, inter, cells = heldout_deviance(lab, ok, AD, DP, params, halves[test], N_ANIMALS)
        null_dev = []
        idx = np.flatnonzero(ok)
        for _ in range(200):
            pl = lab.copy()
            pl[idx] = rng.permutation(lab[idx])
            null_dev.append(heldout_deviance(pl, ok, AD, DP, params, halves[test], N_ANIMALS)[0])
        null_dev = np.array(null_dev)
        out[f'train_{train}_test_{test}'] = {
            'frac_assigned_analysis': float(ok.mean()), 'heldout_deviance': dev,
            'null_deviance_mean': float(null_dev.mean()), 'null_deviance_min': float(null_dev.min()),
            'perm_p_lower': float(((null_dev <= dev).sum() + 1) / (null_dev.size + 1)),
            'intermediate_frac': inter / max(cells, 1), 'cluster_units_scored': cells}
    (la, oa), (lb, ob) = labs['odd'], labs['even']
    both = oa & ob
    obs = ari(la[both], lb[both])
    null = np.array([ari(la[both], rng.permutation(lb[both])) for _ in range(N_PERM)])
    out.update({'n_assigned_both': int(both.sum()), 'ari_between_halves': obs,
                'ari_null_max': float(null.max()) if null.size else float('nan'),
                'ari_null_p99': float(np.quantile(null, .99)) if null.size else float('nan'),
                'ari_above_every_permutation': bool(np.isfinite(obs) and obs > null.max()),
                'crosstab_odd_by_even': label_table(la[both], lb[both])[2].tolist()})
    return out


def cramers_v(table):
    table = table[table.sum(1) > 0][:, table.sum(0) > 0]
    if min(table.shape) < 2:
        return float('nan')
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    return float(np.sqrt(chi2 / (table.sum() * (min(table.shape) - 1))))


def label_table(a, b):
    ua, ia = np.unique(a, return_inverse=True)
    ub, ib = np.unique(b, return_inverse=True)
    t = np.zeros((ua.size, ub.size), dtype=np.int64)
    np.add.at(t, (ia, ib), 1)
    return ua, ub, t


def v4_confounds(lab, ok, pmax, meta, inf_frags, rng):
    l, sub, frag = lab[ok], meta['subtype'][ok], meta['atac_fragments'][ok]
    uc, us, tab = label_table(l, sub)
    v = cramers_v(tab)
    perm = np.array([cramers_v(label_table(l, rng.permutation(sub))[2]) for _ in range(N_PERM)])
    meds = {int(c): float(np.median(frag[l == c])) for c in uc}
    groups = [frag[l == c] for c in uc if (l == c).sum() >= 2]
    kw = stats.kruskal(*groups) if len(groups) >= 2 else None
    qs = np.quantile(meta['atac_fragments'], [0, .25, .5, .75, 1])
    bins = np.clip(np.searchsorted(qs[1:-1], meta['atac_fragments'], side='right'), 0, 3)
    return {'n_assigned': int(ok.sum()), 'cramers_v_subtype': v,
            'cramers_v_perm_mean': float(perm.mean()), 'cramers_v_perm_p99': float(np.quantile(perm, .99)),
            'cramers_v_perm_p': float(((perm >= v).sum() + 1) / (N_PERM + 1)),
            'subtype_contingency': {'clusters': uc.tolist(), 'subtypes': us.tolist(),
                                    'counts': tab.tolist()},
            'cluster_median_atac_fragments': meds,
            'depth_fold_max_over_min': max(meds.values()) / max(min(meds.values()), 1),
            'depth_kruskal_p': float(kw.pvalue) if kw is not None else None,
            'spearman_max_prob_vs_atac_fragments':
                float(stats.spearmanr(pmax, meta['atac_fragments']).statistic),
            'spearman_max_prob_vs_informative_fragments': float(stats.spearmanr(pmax, inf_frags).statistic),
            'assigned_0.9_by_atac_depth_quartile': [
                {'range': [float(qs[i]), float(qs[i + 1])], 'n': int((bins == i).sum()),
                 'median_informative_fragments': float(np.median(inf_frags[bins == i])),
                 'frac_assigned_0.9': float(ok[bins == i].mean())} for i in range(4)]}


def v5_simulate(AD, DP, params, units, seed, scale, linked=True):
    """241's planted-animal control on the real per-nucleus unit coverage: each unit carries
    round(16 a) donor haplotypes, a implied by its observed AF and fitted e and h; consecutive
    units within LINK_GAP_BP keep haplotypes and change only as many as the AF step requires."""
    rng = np.random.default_rng(seed)
    nb, nc = DP.shape
    if scale < 1:
        dp = rng.binomial(DP, scale)
    elif scale > 1:
        dp = DP + rng.poisson(DP * (scale - 1))
    else:
        dp = DP.copy()
    gt = np.zeros((nb, N_ANIMALS), dtype=int)
    hap = None
    n_segments = 0
    for i in range(nb):
        f = AD[i].sum() / max(DP[i].sum(), 1)
        e, h = params[i]
        a = np.clip((f - e) / max(2 * (h - e), 1e-9), 0, 1)
        k = int(np.clip(np.rint(a * 2 * N_ANIMALS), 1, 2 * N_ANIMALS - 1))
        new = (not linked or hap is None or units[i]['chrom'] != units[i - 1]['chrom']
               or units[i]['start'] - units[i - 1]['end'] > LINK_GAP_BP)
        if new:
            hap = np.zeros(2 * N_ANIMALS, bool)
            hap[rng.permutation(2 * N_ANIMALS)[:k]] = True
            n_segments += 1
        elif k > hap.sum():
            hap[rng.choice(np.flatnonzero(~hap), k - hap.sum(), replace=False)] = True
        elif k < hap.sum():
            hap[rng.choice(np.flatnonzero(hap), hap.sum() - k, replace=False)] = False
        gt[i] = hap.reshape(N_ANIMALS, 2).sum(1)
    animal = rng.integers(0, N_ANIMALS, nc)
    theta = np.array([[p[0], p[1], 1 - p[0]] for p in params])
    p = theta[np.arange(nb)[:, None], gt[:, animal]]
    ad = rng.binomial(dp, p)
    tag = f'sim_s{seed}_x{scale}' + ('' if linked else '_unlinked')
    fit = vireo_fit(tag, ad, dp, N_ANIMALS, VIREO_SEED)
    lab, ok9, pmax, _ = assign(fit, 0.9)
    _, ok7, _, _ = assign(fit, 0.7)
    cs, _ = codes_of(fit, lab, ok9)
    ll = np.zeros((nc, N_ANIMALS))
    for j in range(N_ANIMALS):
        pj = theta[np.arange(nb), gt[:, j]][:, None]
        ll[:, j] = (binom_ll(ad, dp, pj)).sum(0)
    post = np.exp(ll - logsumexp(ll, 1, keepdims=True))
    oc = post.max(1) >= 0.9
    return {'seed': seed, 'depth_scale': scale, 'linked_segments': linked,
            'n_independent_segments': n_segments,
            'planted_distinct_codes': int(np.unique(gt.T, axis=0).shape[0]),
            'planted_min_pairwise_hamming': int(min((gt[:, i] != gt[:, j]).sum()
                                                    for i in range(N_ANIMALS)
                                                    for j in range(i + 1, N_ANIMALS))),
            'ari_vs_truth_argmax': ari(lab, animal),
            'ari_vs_truth_conf_0.9': ari(lab[ok9], animal[ok9]),
            'frac_assigned_0.9': float(ok9.mean()), 'frac_assigned_0.7': float(ok7.mean()),
            'accuracy_assigned_0.9_best_map': best_map_accuracy(lab[ok9], animal[ok9]),
            'recovered_distinct_codes': cs['n_distinct_codes'],
            'oracle_frac_conf_0.9': float(oc.mean()),
            'oracle_accuracy_conf_0.9': float((post.argmax(1)[oc] == animal[oc]).mean())
            if oc.any() else None}


def best_map_accuracy(lab, truth):
    """Fraction of nuclei whose cluster's majority planted animal is their own."""
    if lab.size == 0:
        return None
    _, _, t = label_table(lab, truth)
    return float(t.max(1).sum() / t.sum())


# ---------------------------------------------------------------- 241 comparisons
def load_241():
    rows = [l.split('\t') for l in A241_TSV.read_text().splitlines()]
    h = rows[0]
    ix = {k: h.index(k) for k in ('barcode', 'cluster', 'assigned_0.9', 'assigned_0.7', 'rna_sex')}
    return {r[ix['barcode']]: (int(r[ix['cluster']]), r[ix['assigned_0.9']] == '1',
                               r[ix['assigned_0.7']] == '1', r[ix['rna_sex']]) for r in rows[1:]}


def compare_241(meta, lab, ok9, ok7, rng):
    old = load_241()
    bc = meta['barcode']
    o_lab = np.array([old[b][0] for b in bc])
    o_ok = np.array([old[b][1] for b in bc])
    sex = meta['sex']
    m5 = o_ok & (o_lab == MERGED_241_CLUSTER)
    f5, mm5 = int((sex[m5] == 'F').sum()), int((sex[m5] == 'M').sum())
    assert (f5, mm5) == (101, 144), f'241 cluster {MERGED_241_CLUSTER} is not the 101 F / 144 M cluster'
    q6 = {}
    for tag, ok in (('0.9', ok9), ('0.7', ok7)):
        s = m5 & ok
        called = s & ((sex == 'F') | (sex == 'M'))
        tab = {int(c): {'F': int(((lab == c) & called & (sex == 'F')).sum()),
                        'M': int(((lab == c) & called & (sex == 'M')).sum()),
                        'unknown': int(((lab == c) & s & (sex == 'unknown')).sum())}
               for c in np.unique(lab[s])}
        obs = sex_purity(lab[called], sex[called])
        null = np.array([sex_purity(lab[called], rng.permutation(sex[called]))
                         for _ in range(N_PERM)]) if called.any() else np.array([np.nan])
        q6[tag] = {'n_241_merged_assigned_now': int(s.sum()),
                   'n_241_merged_total_assigned_in_241': int(m5.sum()),
                   'crosstab_new_cluster_by_rna_sex': tab,
                   'sex_purity_of_split': obs, 'null_mean': float(np.nanmean(null)),
                   'null_max': float(np.nanmax(null)),
                   'above_every_permutation': bool(obs > np.nanmax(null))}
    both = o_ok & ok9
    uo, un, t = label_table(o_lab[both], lab[both])
    mapping = {int(o): {'modal_new_cluster': int(un[t[i].argmax()]),
                        'frac_to_modal': float(t[i].max() / t[i].sum()), 'n': int(t[i].sum())}
               for i, o in enumerate(uo)}
    return {'q6_merged_241_cluster': {'cluster_241': MERGED_241_CLUSTER, 'sex_241': [f5, mm5], **q6},
            'q7_concordance': {'n_assigned_0.9_in_both': int(both.sum()),
                               'n_assigned_0.9_241': int(o_ok[meta['analysis']].sum()),
                               'ari': ari(o_lab[both], lab[both]),
                               'crosstab_241_rows_by_242_cols': {'rows_241': uo.tolist(),
                                                                 'cols_242': un.tolist(),
                                                                 'counts': t.tolist()},
                               'mapping_241_to_242': mapping}}, o_lab, o_ok


def post_hoc(BAD, BDP, units, rows, meta, lab, ok9, o_lab, o_ok):
    """POST HOC, added after the preregistered results were seen; it never changes the verdict.
    (a) the 241 merged cluster and the GO-bar criteria at every reported N; (b) RNA doublet signal
    and depth of each primary cluster; (c) fits on windows inside 241's blocks only and on new
    windows only; (d) the units that separate the daughters of the 241 merged cluster wherever it
    splits; (e) what became of 241's 94 units under the shared-129 rule."""
    sex, det = meta['sex'], meta['sex_detail']
    m5 = o_ok & (o_lab == MERGED_241_CLUSTER)
    fm = lambda l_, sel: {int(c): {'F': int(((l_ == c) & sel & (sex == 'F')).sum()),
                                   'M': int(((l_ == c) & sel & (sex == 'M')).sum()),
                                   'unknown': int(((l_ == c) & sel & (sex == 'unknown')).sum())}
                          for c in np.unique(l_[sel])}

    def summary(fit):
        l_, o_, _, _ = assign(fit, 0.9)
        per = fm(l_, o_)
        big = [v for v in per.values() if v['F'] + v['M'] >= GO_CLUSTER_MIN_CALLED]
        out = {'frac_assigned_0.9': float(o_.mean()),
               'sex_purity': sex_purity(l_[o_], sex[o_]) if o_.any() else None,
               'n_sizable_clusters_ge_0.9_one_sex': sum(max(v['F'], v['M']) / (v['F'] + v['M'])
                                                        >= GO_CLUSTER_PURITY for v in big),
               'per_cluster_sex': per, 'merged_241_nuclei_by_cluster': fm(l_, m5 & o_)}
        daughters = [c for c, v in out['merged_241_nuclei_by_cluster'].items()
                     if v['F'] + v['M'] + v['unknown'] >= 20]
        if len(daughters) == 2:
            gt, conf = fit['GT_prob'].argmax(2), fit['GT_prob'].max(2)
            a_, b_ = daughters
            out['units_separating_daughters'] = [
                {'unit': units[i]['name'], 'in_241_block': units[i]['in_241_block'],
                 'flags': units[i]['flags'], 'levels': [int(gt[i, a_]), int(gt[i, b_])],
                 'min_genotype_confidence': float(min(conf[i, a_], conf[i, b_]))}
                for i in np.flatnonzero(gt[:, a_] != gt[:, b_])]
        return out
    by_n = {str(n): summary(vireo_fit('real', BAD, BDP, n, VIREO_SEED)) for n in N_DONOR_GRID}
    clusters = {int(c): {'n_assigned_0.9': int(((lab == c) & ok9).sum()),
                         'rna_sex_detail': {k: int(((lab == c) & ok9 & (det == k)).sum())
                                            for k in ('F', 'M', 'both', 'neither')},
                         'median_atac_fragments': float(np.median(meta['atac_fragments'][(lab == c) & ok9])),
                         'labels_241': {int(k): int(v) for k, v in zip(*np.unique(
                             o_lab[(lab == c) & ok9], return_counts=True))}}
                for c in np.unique(lab[ok9])}
    old = np.array([u['in_241_block'] for u in units])
    subsets = {}
    for tag, sel in (('windows_inside_241_blocks_only', old), ('new_windows_only', ~old)):
        for n in (N_ANIMALS, N_ANIMALS + 1):
            subsets[f'{tag}_N{n}'] = {'n_units': int(sel.sum()),
                                     **summary(vireo_fit(f'posthoc_{tag}', BAD[sel], BDP[sel], n,
                                                         VIREO_SEED))}
    d = json.loads(A241_JSON.read_text())
    ident = {r['block']: r for r in d['stage1_identification']}
    cls = {r['window']: r['class'] for r in rows}
    fate = {}
    for u in d['units']:
        r = ident[d['blocks'][u['block']]['name']]
        k129 = any(s in STRAINS_129 for s in r['strains_tied_on_a'])
        f = fate.setdefault('129_in_donor_tie' if k129 else 'no_129_in_donor_tie', {})
        f[cls[u['name']]] = f.get(cls[u['name']], 0) + 1
    return {'label': 'POST HOC, added after the preregistered results; never the verdict',
            'grid_by_n': by_n, 'primary_clusters': clusters, 'window_subsets': subsets,
            'fate_of_241_units_by_242_class': fate}


def chrx_by_cluster(rc, rows, a_idx, lab, ok, sex):
    """Descriptive: alt fraction per cluster at chrX segregating windows. A male (hemizygous)
    animal can only sit at the non-carrier or homozygous level there."""
    xw = [i for i, r in enumerate(rows) if r['chrom'] == 'chrX' and r['class'] == 'segregating']
    out = {}
    for c in np.unique(lab[ok]):
        m = ok & (lab == c)
        s = sex[m]
        cs = 'F' if (s == 'F').sum() > (s == 'M').sum() else 'M'
        per = []
        for wi in xw:
            k = int(rc['unit_ad'][wi][:, a_idx].toarray().ravel()[m].sum())
            n = int(rc['unit_dp'][wi][:, a_idx].toarray().ravel()[m].sum())
            per.append({'window': rows[wi]['window'], 'alt': k, 'fragments': n,
                        'af': k / n if n else None})
        K = sum(p['alt'] for p in per)
        N = sum(p['fragments'] for p in per)
        out[int(c)] = {'majority_rna_sex': cs, 'n_nuclei': int(m.sum()), 'chrX_af': K / N if N else None,
                       'chrX_fragments': N, 'per_window': per}
    return {'chrX_segregating_windows': [rows[i]['window'] for i in xw], 'per_cluster': out}


# ---------------------------------------------------------------- main
def main():
    t_all = time.time()
    WORK.mkdir(parents=True, exist_ok=True)
    prereg = check_preregistration()
    rng = np.random.default_rng(VIREO_SEED)
    meta_all = load_meta()
    nc = meta_all['barcode'].size
    snp, snp_summary = stage_snps()
    print(f'snps: {snp_summary["shared_129_snps"]:,} shared 129 SNPs; per strain '
          f'{snp_summary["per_strain_hom_nonref_pass_snps"]}', flush=True)
    csdir = stage_cellsnp()
    rc = stage_recount(snp, nc)
    cs_ad, cs_dp = load_cellsnp(csdir, snp, meta_all['barcode'])
    diff_dp = abs(rc['read_dp'] - cs_dp).sum()
    diff_ad = abs(rc['read_ad'] - cs_ad).sum()
    counter_check = {'cellsnp_dp_total': int(cs_dp.sum()), 'cellsnp_ad_total': int(cs_ad.sum()),
                     'recount_read_dp_total': int(rc['read_dp'].sum()),
                     'recount_read_ad_total': int(rc['read_ad'].sum()),
                     'abs_diff_dp': int(diff_dp), 'abs_diff_ad': int(diff_ad),
                     'agreement_dp': 1 - float(diff_dp) / max(int(cs_dp.sum()), 1)}
    counter_check['passed'] = counter_check['agreement_dp'] >= 0.99
    print(f'recount vs cellsnp-lite {counter_check}', flush=True)
    assert counter_check['passed'], 'the recount does not reproduce cellsnp-lite; refusing to go on'
    del cs_ad, cs_dp
    print(f'recount totals {rc["stats_total"]}', flush=True)

    rows, seg_rows = stage_segments(snp, rc)
    write_tables(rows, seg_rows)
    seg_summary = summarize_segments(rows, seg_rows)
    print(f'segments: classes autosomes {seg_summary["classes_autosomes"]}; chrX '
          f'{seg_summary["classes_chrX"]}', flush=True)
    print(f'segments: {seg_summary["n_segregating_autosomal_windows"]} segregating autosomal windows '
          f'({seg_summary["n_segregating_windows_new"]} new, '
          f'{seg_summary["n_segregating_windows_inside_241_blocks"]} inside 241 blocks), '
          f'{seg_summary["n_segments_autosomal"]} contiguous segments, sizes '
          f'{seg_summary["segment_size_mb_quantiles"]}', flush=True)
    print(f'artifact checks 241 windows {seg_summary["artifact_checks_windows_inside_241_blocks"]}',
          flush=True)
    print(f'artifact checks new windows {seg_summary["artifact_checks_new_windows"]}', flush=True)

    # ------------------------------------------------------------ clustering population and units
    a = meta_all['analysis']
    a_idx = np.flatnonzero(a)
    meta = {k: v[a] for k, v in meta_all.items()}
    uidx = [i for i, r in enumerate(rows) if r['chrom'] in AUTOSOMES and r['class'] == 'segregating']
    units = [{'name': rows[i]['window'], 'chrom': rows[i]['chrom'], 'start': rows[i]['start'],
              'end': rows[i]['end'], 'pooled_af': rows[i]['pooled_af'], 'flags': rows[i]['flags'],
              'in_241_block': rows[i]['in_241_block']} for i in uidx]
    BAD = rc['unit_ad'][uidx][:, a_idx].toarray().astype(np.int64)
    BDP = rc['unit_dp'][uidx][:, a_idx].toarray().astype(np.int64)
    inf_frags = BDP.sum(0)
    old_units = np.array([u['in_241_block'] for u in units])
    cov = {'n_units': len(units),
           'analysis_informative_fragments_total': qtiles(inf_frags),
           'analysis_informative_fragments_in_241_block_units': qtiles(BDP[old_units].sum(0)),
           'analysis_informative_fragments_new_units': qtiles(BDP[~old_units].sum(0)),
           'analysis_units_with_ge1_fragment': qtiles((BDP > 0).sum(0)),
           'analysis_zero_informative_fragments': int((inf_frags == 0).sum())}
    print(f'coverage: {len(units)} units; informative fragments per analysis nucleus '
          f'{cov["analysis_informative_fragments_total"]}', flush=True)

    carrier, params = carrier_stage(units, BAD, BDP)
    t0 = time.time()
    grid, sex_grid = {}, {}
    for n in N_DONOR_GRID:
        f = vireo_fit('real', BAD, BDP, n, VIREO_SEED)
        grid[n] = fit_summary(f, f'N={n}')
        lab_, ok_, _, _ = assign(f, 0.9)
        sex_grid[n] = {'sex_purity': sex_purity(lab_[ok_], meta['sex'][ok_])}
        print(f'5: N={n} elbo {grid[n]["elbo"]:.1f} assigned0.9 {grid[n]["frac_assigned_0.9_analysis"]:.3f}'
              f' distinct codes {grid[n]["n_distinct_codes"]} sex purity '
              f'{sex_grid[n]["sex_purity"]:.3f}', flush=True)
    WALL['5_vireo_grid'] = round(time.time() - t0, 1)
    prim = vireo_fit('real', BAD, BDP, N_ANIMALS, VIREO_SEED)
    lab, ok9, pmax, dbl = assign(prim, 0.9)
    _, ok7, _, _ = assign(prim, 0.7)
    _, gt = codes_of(prim, lab, ok9)
    seeds_check = {}
    for s in (7, 2024):
        f2 = vireo_fit('real', BAD, BDP, N_ANIMALS, s)
        l2, o2, _, _ = assign(f2, 0.9)
        both = ok9 & o2
        seeds_check[s] = {'ari_vs_primary_conf_both': ari(lab[both], l2[both]),
                          'n_conf_both': int(both.sum()), 'frac_assigned_0.9': float(o2.mean())}

    t0 = time.time()
    v1 = v1_sex(lab, ok9, meta, rng, dbl)
    v1_07 = v1_sex(lab, ok7, meta, rng, dbl)
    WALL['V1'] = round(time.time() - t0, 1)
    print(f'V1: purity {v1["mean_purity"]:.3f} null max {v1["null_max"]:.3f}; per cluster '
          f'{ {c: (v["F"], v["M"]) for c, v in v1["per_cluster"].items()} }', flush=True)
    t0 = time.time()
    v2 = v2_af_closure(lab, ok9, gt, BAD, BDP, prim['theta_mean'], units)
    WALL['V2'] = round(time.time() - t0, 1)
    print(f'V2: max |obs - reconstructed| units >= 200 fragments '
          f'{v2["max_abs_diff_units_ge_200_fragments"]:.4f}, r {v2["pearson_obs_vs_reconstructed"]:.3f}',
          flush=True)
    t0 = time.time()
    v3 = {str(c): v3_split_half(BAD, BDP, params, units, rng, c) for c in CONF_LEVELS}
    WALL['V3'] = round(time.time() - t0, 1)
    for c, vv in v3.items():
        print(f'V3@{c}: ARI {vv["ari_between_halves"]:.3f} (n={vv["n_assigned_both"]}, null max '
              f'{vv["ari_null_max"]:.3f}); deviance odd->even p '
              f'{vv["train_odd_test_even"]["perm_p_lower"]:.4f}, even->odd p '
              f'{vv["train_even_test_odd"]["perm_p_lower"]:.4f}', flush=True)
    t0 = time.time()
    v4 = v4_confounds(lab, ok9, pmax, meta, inf_frags, rng)
    WALL['V4'] = round(time.time() - t0, 1)
    print(f'V4: Cramer V {v4["cramers_v_subtype"]:.3f} (perm p99 {v4["cramers_v_perm_p99"]:.3f}), '
          f'depth fold {v4["depth_fold_max_over_min"]:.2f}', flush=True)
    t0 = time.time()
    v5 = []
    for scale in SIM_DEPTH_SCALES:
        for s in SIM_SEEDS:
            r = v5_simulate(BAD, BDP, params, units, s, scale)
            v5.append(r)
            print(f'V5 x{scale} seed {s}: ARI {r["ari_vs_truth_argmax"]:.3f} assigned0.9 '
                  f'{r["frac_assigned_0.9"]:.3f} acc {r["accuracy_assigned_0.9_best_map"]} codes '
                  f'{r["recovered_distinct_codes"]}/{r["planted_distinct_codes"]} oracle '
                  f'{r["oracle_frac_conf_0.9"]:.3f}', flush=True)
    v5_unlinked = v5_simulate(BAD, BDP, params, units, SIM_SEEDS[0], 1.0, linked=False)
    WALL['V5'] = round(time.time() - t0, 1)
    v5_summary = {str(sc): {k: float(np.mean([r[k] for r in v5 if r['depth_scale'] == sc]))
                            for k in ('ari_vs_truth_argmax', 'frac_assigned_0.9', 'frac_assigned_0.7',
                                      'accuracy_assigned_0.9_best_map', 'oracle_frac_conf_0.9',
                                      'recovered_distinct_codes', 'n_independent_segments')}
                  for sc in SIM_DEPTH_SCALES}

    cmp241, o_lab, o_ok = compare_241(meta, lab, ok9, ok7, rng)
    print(f'Q6: {json.dumps(cmp241["q6_merged_241_cluster"])}', flush=True)
    print(f'Q7: ARI vs 241 {cmp241["q7_concordance"]["ari"]:.3f} on '
          f'{cmp241["q7_concordance"]["n_assigned_0.9_in_both"]} nuclei', flush=True)
    chrx = chrx_by_cluster(rc, rows, a_idx, lab, ok9, meta['sex'])

    # labelled sensitivity: windows with an artifact flag removed (never the primary result);
    # 'unsteady' is not removed, a real segment boundary inside a window produces it
    keep = np.array([not set(u['flags']) & set(ARTIFACT_FLAGS) for u in units])
    sens = None
    if (~keep).any():
        fs = vireo_fit('sens_unflagged', BAD[keep], BDP[keep], N_ANIMALS, VIREO_SEED)
        ls, os_, _, _ = assign(fs, 0.9)
        both = ok9 & os_
        sens = {'label': f'SENSITIVITY, not preregistered: windows flagged {ARTIFACT_FLAGS} removed',
                'n_units': int(keep.sum()), 'n_removed': int((~keep).sum()),
                'frac_assigned_0.9': float(os_.mean()),
                'sex_purity': sex_purity(ls[os_], meta['sex'][os_]),
                'ari_vs_primary_conf_both': ari(lab[both], ls[both]), 'n_conf_both': int(both.sum())}
        print(f'sensitivity without flagged windows {sens}', flush=True)

    # ------------------------------------------------------------ verdict (preregistered)
    v3p = v3[str(CONF_LEVELS[1])]
    go = {'ge_7_clusters_ge_90pct_one_sex': v1['sizable_clusters_purity_ge_0.9'] >= GO_MIN_PURE_CLUSTERS,
          'ge_60pct_analysis_assigned_0.9': float(ok9.mean()) >= GO_MIN_ASSIGNED,
          'sex_purity_above_every_permutation': v1['above_every_permutation'],
          'split_half_ari_0.7_above_every_permutation_and_ge_0.5':
              bool(v3p['ari_above_every_permutation'] and v3p['ari_between_halves'] >= GO_MIN_SPLIT_ARI)}
    if all(go.values()):
        verdict = 'GO'
    elif v1['above_every_permutation'] and v1['sizable_clusters_purity_ge_0.9'] >= 2:
        verdict = 'PARTIAL'
    else:
        verdict = 'NO GO'
    print(f'GO bar {go}\nVERDICT: {verdict}', flush=True)
    ph = post_hoc(BAD, BDP, units, rows, meta, lab, ok9, o_lab, o_ok)
    for n, v in ph['grid_by_n'].items():
        print(f'post hoc N={n}: merged 241 nuclei {v["merged_241_nuclei_by_cluster"]}; sizable '
              f'clusters >= 0.9 one sex {v["n_sizable_clusters_ge_0.9_one_sex"]}, assigned '
              f'{v["frac_assigned_0.9"]:.3f}', flush=True)
    wf = WORK / 'wall_by_stage.json'    # cached reruns take ~0 s; keep each stage's uncached time
    prev = json.loads(wf.read_text()) if wf.exists() else {}
    wall_uncached = {k: max(prev.get(k, 0.0), WALL.get(k, 0.0)) for k in set(prev) | set(WALL)}
    wf.write_text(json.dumps(wall_uncached, indent=2))

    # ------------------------------------------------------------ per-nucleus table
    table = WORK / 'assignments.tsv'
    with open(table, 'w') as fh:
        fh.write('barcode\tcluster\tposterior\tdoublet_prob\tinformative_fragments\trna_sex\t'
                 'primary_subtype\tatac_fragments\tassigned_0.9\tassigned_0.7\t'
                 'informative_alt_fragments\trna_sex_detail\tcluster_241\tassigned_0.9_241\n')
        for i, bc in enumerate(meta['barcode']):
            fh.write(f'{bc}\t{lab[i]}\t{pmax[i]:.4f}\t{dbl[i]:.4f}\t{inf_frags[i]}\t{meta["sex"][i]}\t'
                     f'{meta["subtype"][i]}\t{meta["atac_fragments"][i]}\t{int(ok9[i])}\t{int(ok7[i])}\t'
                     f'{BAD[:, i].sum()}\t{meta["sex_detail"][i]}\t{o_lab[i]}\t{int(o_ok[i])}\n')

    result = {
        'question': ('can the 8 animals pooled in DA3 be assigned from genotypes at genome-wide '
                     'segregating 129-derived segments, validated against RNA sex'),
        'preregistered': P, 'preregistration_record': {k: prereg[k] for k in ('written_at', 'sha1')},
        'deviations': [],
        'verdict': verdict, 'go_bar_checks': go,
        'parameters': {k: str(globals()[k]) for k in (
            'MIN_MAPQ', 'MIN_ALIGNED', 'CARRIER_HET_BOUNDS', 'CARRIER_ERR_MAX', 'WELL_POPULATED_FRAC',
            'SIM_SEEDS', 'SIM_DEPTH_SCALES', 'LINK_GAP_BP', 'CHUNK_BP', 'CHUNK_MARGIN_BP',
            'ART_MIN_ALT', 'ART_STRAND', 'ART_BREADTH_MIN', 'ART_TOP3_MAX', 'ART_QUARTER_P')},
        'population': {'called_barcodes': int(nc), 'analysis_nuclei_clustered': int(a.sum()),
                       'rna_sex_analysis': {k: int((meta['sex_detail'] == k).sum())
                                            for k in ('F', 'M', 'both', 'neither')}},
        'stage_snps': snp_summary,
        'stage_recount_counter_check': counter_check,
        'stage_recount_totals': rc['stats_total'],
        'stage_segments': seg_summary,
        'segments': seg_rows,
        'coverage': cov,
        'stage4_carrier': carrier,
        'stage5_grid': {str(k): {**v, **sex_grid[k]} for k, v in grid.items()},
        'units': [{k: u[k] for k in ('name', 'pooled_af', 'flags', 'in_241_block')} for u in units],
        'stage5_primary_genotypes_unit_by_cluster': {units[i]['name']: gt[i].tolist()
                                                     for i in range(len(units))},
        'stage5_theta_mean': np.asarray(prim['theta_mean']).tolist(),
        'stage5_seed_stability': seeds_check,
        'stage5_frac_assigned': {'0.9': float(ok9.mean()), '0.7': float(ok7.mean()),
                                 'n_0.9': int(ok9.sum()), 'n_0.7': int(ok7.sum())},
        'V1_sex_purity': v1, 'V1_sex_purity_conf_0.7': v1_07,
        'V2_af_closure': v2, 'V3_split_half': v3, 'V4_confounds': v4,
        'V5_positive_control': {'runs': v5, 'unlinked_1x_seed1': v5_unlinked,
                                'summary_by_depth_scale': v5_summary},
        'Q6_Q7_vs_241': cmp241,
        'chrX_descriptive': chrx,
        'sensitivity_unflagged_windows': sens,
        'post_hoc': ph,
        'wall_seconds_by_stage_uncached': wall_uncached,
        'outputs': {'assignments': str(table), 'windows': str(WORK / 'windows.tsv'),
                    'segments': str(WORK / 'segments.tsv')},
        'wall_seconds_by_stage': WALL,
        'wall_seconds_total_this_run': round(time.time() - t_all, 1),
    }
    (WORK / 'genomewide.json').write_text(json.dumps(result, indent=2, default=str))
    print(f'written {WORK / "genomewide.json"} and {table}', flush=True)
    return 0


if __name__ == '__main__':
    assert (DRIVE / 'Awatramani Lab/data/mouse').is_dir(), 'Configured private data root is missing'
    assert BAM.exists() and FASTA.exists() and META_TSV.exists() and A241_TSV.exists(), 'inputs missing'
    sys.exit(main())

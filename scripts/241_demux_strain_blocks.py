"""Third DA3 demultiplexing attempt: strain-informed haplotype genotyping in segregating blocks."""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
import numpy as np
from scipy import sparse, stats
from scipy.io import mmread
from scipy.special import comb, logsumexp

# ---------------------------------------------------------------- paths
DRIVE = Path('/HOUND_VOLUME')
LIB = DRIVE / 'Awatramani Lab/data/mouse/adult/mcgill_multiome/2mo8Da-3/2mo8Da-3'
BAM = LIB / 'atac_possorted_bam.bam'
GEX_H5 = LIB / 'filtered_feature_bc_matrix.h5'
BARCODE_METRICS = LIB / 'per_barcode_metrics.csv'
FASTA = DRIVE / 'Awatramani Lab/data/_caches/demux_feasibility/mm10.fa.gz'
DENOVO = DRIVE / 'Awatramani Lab/data/_caches/demux_denovo'
CAND_TSV = DENOVO / 'candidates.tsv'
NUCLEI_META = DENOVO / 'nuclei_meta.tsv'
DENOVO_PILEUP = DENOVO / 'pileup'          # 240's whole-library pileup, reused by the fallback
WORK = DRIVE / 'Awatramani Lab/data/_caches/demux_strain'
ENV_BIN = Path('/HOUND_BIN')
REPO = Path('/HOUND_CODE')
H5_PY = REPO / 'cache/gene_program_env/bin/python'   # has h5py; the demux env does not
MGP_URL = ('https://ftp.ebi.ac.uk/pub/databases/mousegenomes/REL-1505-SNPs_Indels/'
           'mgp.v5.merged.snps_all.dbSNP142.vcf.gz')

# ------------------------------------------------- scientific parameters
N_ANIMALS = 8
BLOCK_BP = 5_000_000             # the 240 window size the segregating blocks were defined at
MIN_SNPS_PER_BLOCK = 5
SEG_AF = (0.08, 0.38)            # median candidate AF of a segregating window
MIN_MAPQ = 30
MIN_BQ = 20
MAX_PILEUP_DEPTH = 100000
MGP_CHUNK_BP = 1_000_000
MGP_WORKERS = 4
MGP_TIMEOUT_S = 600
MGP_RETRIES = 5
POOLED_WORKERS = 3               # each runs mpileup plus a parser, so about 6 cores
ID_MIN_DEPTH = 10                # stage 1(b): pooled depth floor for a SNP to be scored
ID_DEPTH_EDGES = (10, 12, 15, 20, 25, 30, 40, 60, 100, 200, 10 ** 9)
ID_MIN_SNPS = 50                 # stage 1(b): a strain needs this many scored SNPs to be ranked;
                                 # without it a B6-like strain with 2 scored SNPs scored 2/2 and won
ID_RANK = 'a_then_b'             # rank strains by (a), the blind de novo match, break ties by (b).
                                 # Ranking by (b) alone picked strains that only share the donor
                                 # haplotype locally (ST_bJ, KK_HiJ, C57L_J; margins 0.00-0.01) and
                                 # whose non-shared SNPs diluted the set (chr14 71-73 Mb trimmed at
                                 # pooled AF 0.0 under ST_bJ SNPs)
ID_MATCH_MIN = 0.5               # stage 1(a): a block is matched if its best strain carries this
                                 # fraction of the blind de novo candidates
REF_STRAINS = ('C57BL_6NJ', 'C57BL_10J')   # B6-derived, reported but never a donor
# Compare the registered depth ceiling with an untrimmed sensitivity run.
ARMS = {'primary': 3, 'no_ceiling': None}
ARM = sys.argv[1] if len(sys.argv) > 1 else 'primary'
assert ARM in ARMS, f'arm must be one of {list(ARMS)}'
SFX = '' if ARM == 'primary' else f'_{ARM}'
# Population clustered in stages 4-6. 'all_called' (registered): every cellranger-called barcode.
# 'analysis': the 1,612 analysis nuclei only. Counting is shared; every validation reruns in full.
# Run: python 241_... [arm] [population]
POPULATIONS = ('all_called', 'analysis')
POP = sys.argv[2] if len(sys.argv) > 2 else 'all_called'
assert POP in POPULATIONS, f'population must be one of {POPULATIONS}'
OUT_SFX = SFX + ('' if POP == 'all_called' else '_analysis_pop')
DEPTH_CEILING_X_MEDIAN = ARMS[ARM]   # stage 2: drop SNPs above this multiple of the median pooled
                                 # depth of the candidate informative SNPs at depth >= ID_MIN_DEPTH
SUBBIN_BP = 1_000_000            # stage 2: block extent is trimmed at this resolution
SUBBIN_MIN_AF = 0.015            # pooled donor-allele fraction below this is no donor segment
SUBBIN_MIN_DEPTH = 50            # sub-bins with less pooled depth are kept (no evidence to drop)
FALLBACK_AF_BAND = (0.04, 0.96)  # fallback de novo discovery: 240's filters minus isolation
FALLBACK_MIN_DEPTH = 15
FALLBACK_MIN_ALT = 3
FALLBACK_DEPTH_X_MEDIAN = 3
CARRIER_HET_BOUNDS = (0.3, 0.6)  # stage 4: heterozygous alt fraction, fitted inside these bounds
CARRIER_ERR_MAX = 0.1
N_DONOR_GRID = (4, 5, 6, 7, 8, 9, 10, 11, 12)
N_INIT = 50
MAX_ITER_INIT = 30
VIREO_SEED = 42
CONF_LEVELS = (0.9, 0.7)
DOUBLET_CALL = 0.9
WELL_POPULATED_FRAC = 0.02       # a genotype code needs this fraction of assigned nuclei
N_PERM = 2000
SIM_SEEDS = (1, 2, 3)
SIM_DEPTH_SCALES = (0.5, 1.0, 2.7)   # 2.7x is DA2's in-block fragment depth relative to DA3
THREADS = 6
VIREO_NPROC = 6
SEX_GENES_Y = ('Ddx3y', 'Eif2s3y', 'Kdm5d', 'Uty')
BASES = 'ACGT'

STAGES = {
    'blocks': ['CAND_TSV', 'BLOCK_BP', 'MIN_SNPS_PER_BLOCK', 'SEG_AF'],
    'meta': ['BARCODE_METRICS', 'GEX_H5', 'NUCLEI_META', 'SEX_GENES_Y'],
    'mgp': ['MGP_URL', 'MGP_CHUNK_BP'],
    'pooled': ['BAM', 'FASTA', 'MIN_MAPQ', 'MIN_BQ', 'MAX_PILEUP_DEPTH'],
    'informative': ['ID_MIN_DEPTH', 'ID_MIN_SNPS', 'ID_RANK', 'ID_DEPTH_EDGES', 'ID_MATCH_MIN', 'REF_STRAINS',
                    'DEPTH_CEILING_X_MEDIAN', 'SUBBIN_BP', 'SUBBIN_MIN_AF', 'SUBBIN_MIN_DEPTH',
                    'FALLBACK_AF_BAND', 'FALLBACK_MIN_DEPTH', 'FALLBACK_MIN_ALT',
                    'FALLBACK_DEPTH_X_MEDIAN'],
    'cellsnp': ['BAM', 'MIN_MAPQ'],
    'fragcount': ['BAM', 'MIN_MAPQ'],
}
UPSTREAM = {'mgp': ['blocks'], 'pooled': ['mgp'], 'informative': ['pooled'],
            'cellsnp': ['informative', 'meta'], 'fragcount': ['informative', 'meta']}


def params_for(stage):
    g = globals()
    p = {k: str(g[k]) for k in STAGES[stage]}
    for up in UPSTREAM.get(stage, []):   # a stage is stale when anything upstream changed
        p.update({f'{up}.{k}': v for k, v in params_for(up).items()})
    return p


ARM_STAGES = ('informative', 'cellsnp', 'fragcount')


def manifest_path(stage):
    return WORK / f'_{stage}{SFX if stage in ARM_STAGES else ""}.manifest.json'


def cached(stage, *outputs):
    mp = manifest_path(stage)
    if not mp.exists() or not all(Path(o).exists() for o in outputs):
        return False
    return json.loads(mp.read_text()) == params_for(stage)


def seal(stage):
    manifest_path(stage).write_text(json.dumps(params_for(stage), indent=2))
    (WORK / f'_{stage}.inprogress.json').unlink(missing_ok=True)


def reset_if_stale(stage, d):
    """Resume support for multi-part stages. Finished parts in d are reused only if they were
    made under the current parameters, which the in-progress marker written here records."""
    prog = WORK / f'_{stage}.inprogress.json'
    for mp in (manifest_path(stage), prog):
        if mp.exists() and json.loads(mp.read_text()) != params_for(stage) and d.exists():
            shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)
    manifest_path(stage).unlink(missing_ok=True)
    prog.write_text(json.dumps(params_for(stage), indent=2))


def run(cmd, **kw):
    cmd = ['nice', '-n', '10', str(ENV_BIN / cmd[0])] + [str(c) for c in cmd[1:]]
    return subprocess.run(cmd, check=True, **kw)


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


# ---------------------------------------------------------------- stage: blocks
def load_candidates():
    rows = [l.split('\t') for l in CAND_TSV.read_text().splitlines()[1:]]
    return {'chrom': np.array([r[0] for r in rows]), 'pos': np.array([int(r[1]) for r in rows]),
            'ref': np.array([r[2] for r in rows]), 'alt': np.array([r[3] for r in rows]),
            'depth': np.array([int(r[4]) for r in rows]),
            'alt_n': np.array([int(r[5]) for r in rows])}


@timed('blocks')
def stage_blocks():
    """Segregating 5 Mb windows: >= MIN_SNPS_PER_BLOCK of 240's candidates, median AF in SEG_AF."""
    out = WORK / 'seg_blocks.bed'
    if not cached('blocks', out):
        cand = load_candidates()
        af = cand['alt_n'] / cand['depth']
        win = {}
        for c, p, a in zip(cand['chrom'], cand['pos'], af):
            win.setdefault((c, p // BLOCK_BP), []).append(a)
        keep = [(c, w, len(v), float(np.median(v))) for (c, w), v in win.items()
                if len(v) >= MIN_SNPS_PER_BLOCK and SEG_AF[0] <= np.median(v) <= SEG_AF[1]]
        keep.sort(key=lambda r: (r[0], r[1]))
        out.write_text(''.join(f'{c}\t{w * BLOCK_BP}\t{(w + 1) * BLOCK_BP}\t{n}\t{m:.4f}\n'
                               for c, w, n, m in keep))
        seal('blocks')
    blocks = []
    for l in out.read_text().splitlines():
        c, s, e, n, m = l.split('\t')
        blocks.append({'name': f'{c}:{int(s) // 1_000_000}-{int(e) // 1_000_000}Mb', 'chrom': c,
                       'start': int(s), 'end': int(e), 'n_candidates': int(n),
                       'median_candidate_af': float(m)})
    return blocks


# ---------------------------------------------------------------- stage: meta
SEX_CODE = r'''
import sys, h5py, numpy as np, scipy.sparse as sp
gex, bcfile, out, ygenes = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(',')
want = open(bcfile).read().split()
f = h5py.File(gex, 'r'); m = f['matrix']
names = [x.decode() for x in m['features/name'][:]]
bcs = [x.decode() for x in m['barcodes'][:]]
X = sp.csc_matrix((m['data'][:], m['indices'][:], m['indptr'][:]), shape=tuple(m['shape'][:]))
bi = {b: i for i, b in enumerate(bcs)}
miss = [b for b in want if b not in bi]
assert not miss, f'{len(miss)} called barcodes absent from the GEX matrix'
Xs = X[:, [bi[b] for b in want]].tocsr()
def g(n): return np.asarray(Xs[names.index(n)].todense()).ravel()
xist = g('Xist'); ysum = sum(g(n) for n in ygenes)
with open(out, 'w') as fh:
    fh.write('barcode\txist\ty_genes\n')
    for b, x, y in zip(want, xist, ysum):
        fh.write(f'{b}\t{int(x)}\t{int(y)}\n')
'''


@timed('meta')
def stage_meta():
    """Every cellranger-called barcode, its RNA sex, and 240's analysis-nucleus annotations.

    Sex rule is 240's: Xist detected with no chrY-gene UMI is F, the reverse is M, both or neither
    stays unknown (ambient RNA can put a few reads of the other sex into a nucleus)."""
    out, bcf = WORK / 'called_meta.tsv', WORK / 'called_barcodes.txt'
    if not cached('meta', out, bcf):
        called, frags = [], {}
        with open(BARCODE_METRICS) as fh:
            for r in csv.DictReader(fh):
                if r['is_cell'] == '1':
                    called.append(r['barcode'])
                    frags[r['barcode']] = int(r['atac_fragments'])
        bcf.write_text('\n'.join(called) + '\n')
        tmp = WORK / 'sex.tmp.tsv'
        subprocess.run([str(H5_PY), '-c', SEX_CODE, str(GEX_H5), str(bcf), str(tmp),
                        ','.join(SEX_GENES_Y)], check=True)
        sexrows = {l.split('\t')[0]: l.split('\t')[1:] for l in tmp.read_text().splitlines()[1:]}
        ana = {l.split('\t')[0]: l.split('\t') for l in NUCLEI_META.read_text().splitlines()[1:]}
        assert set(ana) <= set(called), 'analysis nuclei must be cellranger-called barcodes'
        with open(out, 'w') as fh:
            fh.write('barcode\tanalysis\tprimary_subtype\tatac_fragments\txist\ty_genes\n')
            for b in called:
                x, y = sexrows[b]
                sub = ana[b][1] if b in ana else ''
                fh.write(f'{b}\t{int(b in ana)}\t{sub}\t{frags[b]}\t{x}\t{int(y)}\n')
        tmp.unlink()
        seal('meta')
    rows = [l.split('\t') for l in out.read_text().splitlines()[1:]]
    meta = {'barcode': np.array([r[0] for r in rows]),
            'analysis': np.array([r[1] == '1' for r in rows]),
            'subtype': np.array([r[2] for r in rows]),
            'atac_fragments': np.array([int(r[3]) for r in rows]),
            'xist': np.array([int(r[4]) for r in rows]),
            'y_genes': np.array([int(r[5]) for r in rows])}
    sex = np.full(len(rows), 'unknown', dtype=object)
    sex[(meta['xist'] > 0) & (meta['y_genes'] == 0)] = 'F'
    sex[(meta['y_genes'] > 0) & (meta['xist'] == 0)] = 'M'
    meta['sex'] = sex.astype(str)
    meta['sex_detail'] = np.where((meta['xist'] > 0) & (meta['y_genes'] > 0), 'both',
                                  np.where(sex == 'unknown', 'neither', sex)).astype(str)
    return meta, bcf


# ---------------------------------------------------------------- stage: mgp
def mgp_strains():
    f = WORK / 'mgp_strains.txt'
    if not f.exists():
        r = subprocess.run([str(ENV_BIN / 'bcftools'), 'query', '-l', MGP_URL], check=True,
                           capture_output=True, text=True, cwd=WORK / 'mgp', timeout=MGP_TIMEOUT_S)
        f.write_text(r.stdout)
    return f.read_text().split()


def parse_mgp(text, chrom, n_strain):
    """Single-nucleotide MGP records -> arrays. gt: 0 hom ref, 1 het, 2 hom non-ref, -1 missing.
    alt: base index of each strain's non-reference allele (255 if none); fi: per-strain pass."""
    pos, ref, ok, gt, alt, fi = [], [], [], [], [], []
    for line in text.splitlines():
        f = line.split('\t')
        if len(f[1]) != 1 or f[1] not in BASES:
            continue
        alts = f[2].split(',')
        if any(len(a) != 1 or a not in BASES for a in alts):
            continue
        g_row, a_row, f_row = [], [], []
        for s in f[4:4 + n_strain]:
            g, fv = s.split(':')
            al = re.split(r'[/|]', g)
            if '.' in al:
                g_row.append(-1)
                a_row.append(255)
            else:
                a, b = int(al[0]), int(al[1])
                if a == b == 0:
                    g_row.append(0)
                    a_row.append(255)
                else:
                    g_row.append(2 if a == b else 1)
                    a_row.append(BASES.index(alts[max(a, b) - 1]))
            f_row.append(int(fv) if fv in ('0', '1') else -1)
        pos.append(int(f[0]))
        ref.append(BASES.index(f[1]))
        ok.append(f[3] == 'PASS')
        gt.append(g_row)
        alt.append(a_row)
        fi.append(f_row)
    n = len(pos)
    return {'pos': np.array(pos, dtype=np.int64), 'ref': np.array(ref, dtype=np.uint8),
            'pass': np.array(ok, dtype=bool),
            'gt': np.array(gt, dtype=np.int8).reshape(n, n_strain),
            'alt': np.array(alt, dtype=np.uint8).reshape(n, n_strain),
            'fi': np.array(fi, dtype=np.int8).reshape(n, n_strain)}


def fetch_mgp_chunk(chrom, start, end, out, n_strain):
    """One remote 1 Mb query, timed out and retried; a part file only ever holds a finished chunk.
    cwd is the work dir so htslib's downloaded remote index never lands in the repository."""
    region = f'{chrom[3:]}:{start + 1}-{end}'
    for attempt in range(MGP_RETRIES):
        t0 = time.time()
        try:
            r = subprocess.run([str(ENV_BIN / 'bcftools'), 'query', '-r', region, '-f',
                                '%POS\t%REF\t%ALT\t%FILTER[\t%GT:%FI]\n', MGP_URL],
                               check=True, capture_output=True, text=True, cwd=WORK / 'mgp',
                               timeout=MGP_TIMEOUT_S)
            d = parse_mgp(r.stdout, chrom, n_strain)
            # records are fetched by overlap, so trim to the half-open chunk exactly
            k = (d['pos'] > start) & (d['pos'] <= end)
            tmp = out.with_suffix('.tmp.npz')
            np.savez(tmp, **{x: v[k] for x, v in d.items()})
            tmp.rename(out)
            return region, int(k.sum()), round(time.time() - t0, 1), attempt
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as e:
            print(f'  {region} attempt {attempt + 1} failed ({type(e).__name__})', flush=True)
    raise RuntimeError(f'MGP chunk {region} failed {MGP_RETRIES} times; rerun to resume')


@timed('mgp')
def stage_mgp(blocks):
    d = WORK / 'mgp'
    chunks = [(b['chrom'], s, min(s + MGP_CHUNK_BP, b['end']))
              for b in blocks for s in range(b['start'], b['end'], MGP_CHUNK_BP)]
    part = {c: d / f'{c[0]}_{c[1]}.npz' for c in chunks}
    if not cached('mgp', *part.values()):
        reset_if_stale('mgp', d)
        strains = mgp_strains()
        # first query serially so the remote index is downloaded once, not raced by workers
        todo = [c for c in chunks if not part[c].exists()]
        print(f'mgp: {len(todo)} of {len(chunks)} 1 Mb chunks to fetch, {MGP_WORKERS} at a time',
              flush=True)
        if todo:
            print('  ', fetch_mgp_chunk(*todo[0], part[todo[0]], len(strains)), flush=True)
        with ThreadPoolExecutor(MGP_WORKERS) as ex:
            futs = [ex.submit(fetch_mgp_chunk, *c, part[c], len(strains)) for c in todo[1:]]
            for i, f in enumerate(futs):
                print(f'  {i + 2}/{len(todo)}', f.result(), flush=True)
        seal('mgp')
    strains = mgp_strains()
    per_block = []
    for b in blocks:
        ps = [np.load(part[c]) for c in chunks if c[0] == b['chrom'] and b['start'] <= c[1] < b['end']]
        per_block.append({k: np.concatenate([p[k] for p in ps]) for k in ps[0].files})
    return strains, per_block


# ---------------------------------------------------------------- stage: pooled
def pooled_block(chrom, start, end, positions, out):
    """Whole-library pseudobulk A/C/G/T counts at the given positions, all barcodes pooled."""
    t0 = time.time()
    tgt = out.with_suffix('.targets.tsv')
    tgt.write_text(''.join(f'{chrom}\t{p}\n' for p in positions))
    mp = subprocess.Popen(['nice', '-n', '10', str(ENV_BIN / 'bcftools'), 'mpileup',
                           '-f', str(FASTA), '-r', f'{chrom}:{start + 1}-{end}', '-T', str(tgt),
                           '-q', str(MIN_MAPQ), '-Q', str(MIN_BQ), '-I', '-B',
                           '-d', str(MAX_PILEUP_DEPTH), '-a', 'AD',
                           '--ns', 'UNMAP,SECONDARY,QCFAIL,DUP,SUPPLEMENTARY', str(BAM)],
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    q = subprocess.Popen(['nice', '-n', '10', str(ENV_BIN / 'bcftools'), 'query', '-f',
                          '%POS\t%REF\t%ALT\t[%AD]\n'], stdin=mp.stdout, stdout=subprocess.PIPE,
                         text=True, bufsize=1 << 20)
    mp.stdout.close()
    idx = {int(p): i for i, p in enumerate(positions)}
    counts = np.zeros((len(positions), 4), dtype=np.int32)
    for line in q.stdout:
        p, ref, alt, ad = line.rstrip('\n').split('\t')
        i = idx.get(int(p))
        if i is None:
            continue
        a = ad.split(',')
        for al, n in zip([ref.upper()] + alt.split(','), a):
            if al in BASES:
                counts[i, BASES.index(al)] += int(n)
    assert q.wait() == 0 and mp.wait() == 0, f'mpileup failed on {chrom}:{start}'
    tmp = out.with_suffix('.tmp.npy')
    np.save(tmp, counts)
    tmp.rename(out)
    tgt.unlink()
    return f'{chrom}:{start}', len(positions), round(time.time() - t0, 1)


@timed('pooled')
def stage_pooled(blocks, mgp):
    d = WORK / 'pooled'
    outs = [d / f'{b["chrom"]}_{b["start"]}.npy' for b in blocks]
    if not cached('pooled', *outs):
        reset_if_stale('pooled', d)
        todo = [i for i, o in enumerate(outs) if not o.exists()]
        print(f'pooled: whole-library pileup over {len(todo)} blocks, {POOLED_WORKERS} at a time',
              flush=True)
        with ProcessPoolExecutor(POOLED_WORKERS) as ex:
            futs = [ex.submit(pooled_block, blocks[i]['chrom'], blocks[i]['start'],
                              blocks[i]['end'], mgp[i]['pos'].tolist(), outs[i]) for i in todo]
            for f in futs:
                print('  ', f.result(), flush=True)
        seal('pooled')
    return [np.load(o) for o in outs]


# ---------------------------------------------------------------- stage 1: donor identification
def record_alt(m):
    """Each MGP record's non-reference base, from the first strain that carries one."""
    has = m['alt'] != 255
    first = np.argmax(has, axis=1)
    return m['alt'][np.arange(m['alt'].shape[0]), first]


def standardized_rate(case_depth, ctrl_depth, ctrl_hit):
    """Control any-alt rate re-weighted to the case depth histogram (direct standardization), so
    the comparison is made at the depths the case SNPs were actually observed at."""
    edges = np.asarray(ID_DEPTH_EDGES)
    cb, kb = np.digitize(case_depth, edges[1:-1]), np.digitize(ctrl_depth, edges[1:-1])
    num = den = 0.0
    unmatched = 0
    for b in range(len(edges) - 1):
        nc = int((cb == b).sum())
        if nc == 0:
            continue
        if not (kb == b).any():
            unmatched += nc
            continue
        num += nc * ctrl_hit[kb == b].mean()
        den += nc
    return (num / den if den else float('nan')), unmatched


@timed('1_identify')
def identify(blocks, strains, mgp, pooled, cand):
    """Which MGP strain is the donor of each block, scored two independent ways.

    (a) of 240's de novo candidates in the block (found blind to MGP), the fraction whose exact alt
        allele the strain carries. A strain matching far better than the rest is an independent
        confirmation, because nothing in 240 knew about strains.
    (b) of the strain's homozygous non-B6 PASS SNPs with pooled depth >= ID_MIN_DEPTH, the fraction
        with any read of the strain allele, minus the same fraction at SNPs where the strain is
        homozygous reference (alleles private to other strains), depth-standardized. The control
        absorbs sequencing error at a known SNP position.
    """
    ref_idx = [strains.index(r) for r in REF_STRAINS if r in strains]
    out = []
    for b, m, cnt in zip(blocks, mgp, pooled):
        depth = cnt.sum(1)
        ralt = record_alt(m)
        row = {int(p): i for i, p in enumerate(m['pos'])}
        cm = (cand['chrom'] == b['chrom']) & (cand['pos'] > b['start']) & (cand['pos'] <= b['end'])
        cpos, calt = cand['pos'][cm], cand['alt'][cm]
        in_mgp = np.array([int(p) in row for p in cpos], dtype=bool)
        per = []
        for s, name in enumerate(strains):
            carried = 0
            for p, a in zip(cpos, calt):
                r = row.get(int(p))
                if r is not None and m['gt'][r, s] > 0 and m['alt'][r, s] == BASES.index(a):
                    carried += 1
            ok = m['pass'] & (m['fi'][:, s] == 1) & (depth >= ID_MIN_DEPTH)
            case = np.flatnonzero(ok & (m['gt'][:, s] == 2))
            ctrl = np.flatnonzero(ok & (m['gt'][:, s] == 0) & (ralt != 255))
            case_alt = cnt[case, m['alt'][case, s]] if case.size else np.zeros(0)
            ctrl_hit = cnt[ctrl, ralt[ctrl]] > 0 if ctrl.size else np.zeros(0, bool)
            rate = float((case_alt > 0).mean()) if case.size else float('nan')
            crate, unm = standardized_rate(depth[case], depth[ctrl], ctrl_hit) \
                if case.size and ctrl.size else (float('nan'), 0)
            per.append({'strain': name,
                        'a_frac_denovo_carried': carried / max(cm.sum(), 1),
                        'b_n_snps_depth_ge_min': int(case.size),
                        'b_frac_any_alt': rate, 'b_ctrl_frac_any_alt_std': crate,
                        'b_excess': rate - crate if case.size else float('nan'),
                        'b_pooled_alt_fraction': float(case_alt.sum() / depth[case].sum())
                        if case.size else float('nan'),
                        'b_case_bins_without_controls': unm,
                        'n_hom_nonref_pass': int((m['pass'] & (m['fi'][:, s] == 1)
                                                  & (m['gt'][:, s] == 2)).sum())})
        cands = [i for i in range(len(strains)) if i not in ref_idx and
                 per[i]['b_n_snps_depth_ge_min'] >= ID_MIN_SNPS]
        order_b = sorted(cands, key=lambda i: -per[i]['b_excess'])
        order_a = sorted(cands, key=lambda i: (-per[i]['a_frac_denovo_carried'],
                                               -per[i]['b_excess']))
        best, second = order_a[0], order_a[1]
        ties = [i for i in order_a if abs(per[i]['a_frac_denovo_carried']
                                          - per[best]['a_frac_denovo_carried']) < 1e-9]
        outside = next((i for i in order_a if i not in ties), None)
        rec = {'block': b['name'], 'n_denovo_candidates': int(cm.sum()),
               'n_denovo_candidates_at_mgp_positions': int(in_mgp.sum()),
               'n_mgp_records': int(m['pos'].size),
               'matched_rule': ID_RANK,
               'best_strain': strains[best], 'runner_up': strains[second],
               'best_a_value': per[best]['a_frac_denovo_carried'],
               'best_b_excess_value': per[best]['b_excess'],
               'strains_tied_on_a': [strains[i] for i in ties],
               'best_outside_tie': strains[outside] if outside is not None else None,
               'margin_a_over_best_outside_tie': per[best]['a_frac_denovo_carried']
               - per[outside]['a_frac_denovo_carried'] if outside is not None else None,
               'margin_b_over_best_outside_tie': per[best]['b_excess'] - per[outside]['b_excess']
               if outside is not None else None,
               'best_strain_b_only': strains[order_b[0]], 'runner_up_b_only': strains[order_b[1]],
               'margin_b_only': per[order_b[0]]['b_excess'] - per[order_b[1]]['b_excess'],
               'a_of_best_b_only': per[order_b[0]]['a_frac_denovo_carried'],
               'top5_b': [(strains[i], round(per[i]['b_excess'], 4),
                           round(per[i]['a_frac_denovo_carried'], 3)) for i in order_b[:5]],
               'reference_strains': {strains[i]: {k: per[i][k] for k in
                                                  ('a_frac_denovo_carried', 'b_excess')}
                                     for i in ref_idx},
               'per_strain': per}
        rec['matched'] = bool(rec['best_a_value'] >= ID_MATCH_MIN)
        rec['matched_strain'] = strains[best] if rec['matched'] else None
        out.append(rec)
        mo = rec['margin_a_over_best_outside_tie']
        mb = rec['margin_b_over_best_outside_tie']
        print(f'  {b["name"]:<16} cand {rec["n_denovo_candidates"]:>4} best {rec["best_strain"]:<13}'
              f' a={rec["best_a_value"]:.2f} b={rec["best_b_excess_value"]:.3f} tied '
              f'{len(ties)}; vs best outside tie {rec["best_outside_tie"]}: a +{mo if mo is None else round(mo, 2)}'
              f' b +{mb if mb is None else round(mb, 3)} | b-only best {rec["best_strain_b_only"]}'
              f' (a={rec["a_of_best_b_only"]:.2f})  matched {rec["matched"]}', flush=True)
    return out


# ---------------------------------------------------------------- stage 2: informative set
def fallback_denovo(b):
    """De novo discovery in one block from 240's whole-library pileup: 240's depth, alt, AF band,
    depth ceiling and both-strand filters, but no isolation rule."""
    z = np.load(DENOVO_PILEUP / f'{b["chrom"]}.npz')
    ceiling = json.loads((DENOVO / 'candidates_summary.json').read_text())['max_depth']
    af = z['alt_n'] / z['depth']
    k = ((z['pos'] > b['start']) & (z['pos'] <= b['end']) & (z['depth'] >= FALLBACK_MIN_DEPTH)
         & (z['alt_n'] >= FALLBACK_MIN_ALT) & (z['depth'] <= ceiling)
         & (af >= FALLBACK_AF_BAND[0]) & (af <= FALLBACK_AF_BAND[1])
         & (z['alt_fwd'] >= 1) & (z['alt_rev'] >= 1))
    return z['pos'][k], z['ref'][k].astype(np.uint8), z['alt'][k].astype(np.uint8), \
        z['depth'][k], z['alt_n'][k]


@timed('2_informative')
def stage_informative(blocks, strains, mgp, pooled, ident):
    tsv, vcf = WORK / f'informative{SFX}.tsv', WORK / f'informative{SFX}.vcf.gz'
    summ = WORK / f'informative{SFX}_summary.json'
    if cached('informative', tsv, vcf, summ):
        return load_informative(tsv), json.loads(summ.read_text())
    sets = []
    for bi, (b, m, cnt, idr) in enumerate(zip(blocks, mgp, pooled, ident)):
        if idr['matched']:
            s = strains.index(idr['matched_strain'])
            k = m['pass'] & (m['fi'][:, s] == 1) & (m['gt'][:, s] == 2)
            pos, ref, alt = m['pos'][k], m['ref'][k], m['alt'][k, s]
            depth = cnt[k].sum(1)
            altn = cnt[np.flatnonzero(k), alt]
            src = 'mgp:' + idr['matched_strain']
        else:
            pos, ref, alt, depth, altn = fallback_denovo(b)
            src = 'denovo_fallback'
        sets.append({'bi': bi, 'pos': pos, 'ref': ref, 'alt': alt, 'depth': depth,
                     'altn': altn, 'source': src})
    mgp_depth = np.concatenate([x['depth'] for x in sets if x['source'].startswith('mgp')])
    med = float(np.median(mgp_depth[mgp_depth >= ID_MIN_DEPTH])) if mgp_depth.size else 0.0
    ceiling = DEPTH_CEILING_X_MEDIAN * med if DEPTH_CEILING_X_MEDIAN is not None else float('inf')
    rows, per_block = [], []
    for x in sets:
        b = blocks[x['bi']]
        n0 = x['pos'].size
        k = x['depth'] <= ceiling if x['source'].startswith('mgp') else np.ones(n0, bool)
        sub = (x['pos'] - b['start'] - 1) // SUBBIN_BP
        bins = []
        keep_bin = {}
        for u in np.unique(sub):
            m_ = k & (sub == u)
            D, A = int(x['depth'][m_].sum()), int(x['altn'][m_].sum())
            kb = not (D >= SUBBIN_MIN_DEPTH and A / D < SUBBIN_MIN_AF)
            keep_bin[int(u)] = kb
            bins.append({'subbin_mb': f'{(b["start"] + u * SUBBIN_BP) // 1_000_000}-'
                                      f'{(b["start"] + (u + 1) * SUBBIN_BP) // 1_000_000}',
                         'snps': int(m_.sum()), 'pooled_depth': D, 'pooled_alt': A,
                         'pooled_af': A / D if D else None, 'kept': kb})
        k2 = k & np.array([keep_bin[int(u)] for u in sub], dtype=bool)
        kept_bp = sum(SUBBIN_BP for u, v in keep_bin.items() if v)
        D, A = int(x['depth'][k2].sum()), int(x['altn'][k2].sum())
        per_block.append({'block': b['name'], 'source': x['source'], 'snps_before_ceiling': n0,
                          'snps_after_ceiling': int(k.sum()), 'snps_final': int(k2.sum()),
                          'kept_extent_mb': kept_bp / 1e6,
                          'density_per_kb_block': k2.sum() / ((b['end'] - b['start']) / 1000),
                          'density_per_kb_kept_extent': k2.sum() / max(kept_bp / 1000, 1),
                          'pooled_depth_sum': D, 'pooled_donor_af': A / D if D else None,
                          'snps_with_depth_ge_1': int((x['depth'][k2] > 0).sum()),
                          'subbins': bins})
        for i in np.flatnonzero(k2):
            rows.append((b['chrom'], int(x['pos'][i]), BASES[x['ref'][i]], BASES[x['alt'][i]],
                         x['bi'], int(x['depth'][i]), int(x['altn'][i]),
                         int(b['start'] + sub[i] * SUBBIN_BP)))
    rows.sort(key=lambda r: (r[0], r[1]))
    with open(tsv, 'w') as fh:
        fh.write('chrom\tpos\tref\talt\tblock\tpooled_depth\tpooled_alt\tunit_start\n')
        fh.writelines('\t'.join(map(str, r)) + '\n' for r in rows)
    chroms = sorted({r[0] for r in rows}, key=lambda c: int(c[3:]) if c[3:].isdigit() else 99)
    plain = WORK / f'informative{SFX}.vcf'
    plain.write_text('##fileformat=VCFv4.2\n' + ''.join(f'##contig=<ID={c}>\n' for c in chroms)
                     + '#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n'
                     + ''.join(f'{r[0]}\t{r[1]}\t.\t{r[2]}\t{r[3]}\t.\tPASS\t.\n' for r in rows))
    vcf.unlink(missing_ok=True)
    run(['bgzip', '-f', plain])
    run(['tabix', '-f', '-p', 'vcf', vcf])
    summary = {'median_pooled_depth_mgp_snps_depth_ge_min': med, 'depth_ceiling': ceiling,
               'n_snps': len(rows), 'per_block': per_block}
    summ.write_text(json.dumps(summary, indent=2))
    seal('informative')
    return load_informative(tsv), summary


def load_informative(tsv):
    rows = [l.split('\t') for l in tsv.read_text().splitlines()[1:]]
    return {'chrom': np.array([r[0] for r in rows]), 'pos': np.array([int(r[1]) for r in rows]),
            'ref': np.array([r[2] for r in rows]), 'alt': np.array([r[3] for r in rows]),
            'block': np.array([int(r[4]) for r in rows]),
            'pooled_depth': np.array([int(r[5]) for r in rows]),
            'pooled_alt': np.array([int(r[6]) for r in rows]),
            'unit_start': np.array([int(r[7]) for r in rows])}


def make_units(inf, blocks):
    """Clustering units: the kept 1 Mb sub-bins. Pooled AF steps inside 5 Mb windows (chr12
    25-27 Mb 0.47 then 0.25; chr18 55-56 Mb 0.41 then 0.095 by 59 Mb) mean animals carry the
    donor haplotype over different extents, so a whole window is not one genotype."""
    keys = sorted({(int(b), int(u)) for b, u in zip(inf['block'], inf['unit_start'])},
                  key=lambda t: (t[0], t[1]))
    units = []
    for bi, us in keys:
        m = (inf['block'] == bi) & (inf['unit_start'] == us)
        b = blocks[bi]
        units.append({'name': f'{b["chrom"]}:{us // 1_000_000}-{us // 1_000_000 + 1}Mb',
                      'chrom': b['chrom'], 'start': us, 'end': us + SUBBIN_BP, 'block': bi,
                      'n_snps': int(m.sum()),
                      'pooled_af': float(inf['pooled_alt'][m].sum() / max(inf['pooled_depth'][m].sum(), 1))})
    uid = {(u['block'], u['start']): i for i, u in enumerate(units)}
    snp_unit = np.array([uid[(int(b), int(u))] for b, u in zip(inf['block'], inf['unit_start'])])
    return units, snp_unit


# ---------------------------------------------------------------- stage 3: counting
@timed('3_cellsnp')
def stage_cellsnp(bcf):
    out = WORK / f'cellsnp{SFX}'
    files = [out / 'cellSNP.tag.AD.mtx', out / 'cellSNP.tag.DP.mtx', out / 'cellSNP.base.vcf',
             out / 'cellSNP.samples.tsv']
    if cached('cellsnp', *files):
        print('reusing cellsnp-lite output', flush=True)
        return out
    print('3: cellsnp-lite mode 1a on the full DA3 BAM, all called barcodes', flush=True)
    if out.exists():
        shutil.rmtree(out)
    run(['cellsnp-lite', '-s', BAM, '-b', bcf, '-R', WORK / f'informative{SFX}.vcf.gz', '-O', out,
         '--cellTAG', 'CB', '--UMItag', 'None', '--minMAF', '0', '--minCOUNT', '0',
         '--minMAPQ', MIN_MAPQ, '-p', THREADS],
        stdout=open(WORK / f'cellsnp{SFX}.log', 'w'), stderr=subprocess.STDOUT)
    seal('cellsnp')
    return out


def load_cellsnp(out, inf, barcodes):
    vpos = []
    for line in open(out / 'cellSNP.base.vcf'):
        if line.startswith('#'):
            continue
        f = line.split('\t', 3)
        vpos.append((f[0], int(f[1])))
    key = {(c, p): i for i, (c, p) in enumerate(zip(inf['chrom'], inf['pos']))}
    rmap = np.array([key[v] for v in vpos], dtype=np.int64)
    cs = (out / 'cellSNP.samples.tsv').read_text().split()
    bi = {b: i for i, b in enumerate(barcodes)}
    cmap = np.array([bi[b] for b in cs])
    shape = (inf['pos'].size, len(barcodes))

    def remap(m):
        m = sparse.coo_matrix(mmread(out / m))
        return sparse.csr_matrix((m.data, (rmap[m.row], cmap[m.col])), shape=shape)
    return remap('cellSNP.tag.AD.mtx'), remap('cellSNP.tag.DP.mtx')


CIGAR_RE = re.compile(r'(\d+)([MIDNSHP=X])')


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


def recount_block(chrom, pos, ref, alt, snp_ids, units, bcf, bed):
    """Per-nucleus counts at one block's informative SNPs, three ways.

    read      every read, with cellsnp-lite's filters (MAPQ, flags 0x704, anomalous pairs skipped,
              aligned length >= 30, no base-quality floor); must reproduce cellsnp-lite exactly
    frag      one observation per (SNP, nucleus, fragment): mates that agree count once, mates
              that disagree count zero
    unitfrag  one observation per (unit, nucleus, fragment): a fragment spanning several donor
              SNPs of one unit reads one haplotype once, so it is one observation, not several
    """
    barcodes = Path(bcf).read_text().split()
    bi = {b: i for i, b in enumerate(barcodes)}
    pos = np.asarray(pos)
    order = np.argsort(pos)
    pos, ref, alt, snp_ids = pos[order], np.asarray(ref)[order], np.asarray(alt)[order], \
        np.asarray(snp_ids)[order]
    snp_unit = dict(zip(np.asarray(snp_ids).tolist(), np.asarray(units)[order].tolist()))
    ulist = sorted(set(snp_unit.values()))
    uloc = {u: i for i, u in enumerate(ulist)}
    read_ad, read_dp, frag = {}, {}, {}
    skipped = {'anomalous_pair': 0, 'short_aligned': 0}
    proc = subprocess.Popen(['nice', '-n', '10', str(ENV_BIN / 'samtools'), 'view', '-M',
                             '-L', str(bed), '-q', str(MIN_MAPQ), '-F', '0x704',
                             '-D', f'CB:{bcf}', str(BAM)],
                            stdout=subprocess.PIPE, text=True, bufsize=1 << 20)
    seen = set()
    for line in proc.stdout:
        f = line.split('\t', 11)
        flag = int(f[1])
        key_read = (f[0], flag & 0xC0, f[3])
        if key_read in seen:            # -M can emit a read once per overlapping region
            continue
        seen.add(key_read)
        if flag & 1 and not flag & 2:
            skipped['anomalous_pair'] += 1
            continue
        cig = f[5]
        if sum(int(n) for n, op in CIGAR_RE.findall(cig) if op in 'M=X') < 30:
            skipped['short_aligned'] += 1
            continue
        if f[2] != chrom:
            continue
        cell = bi[re.search(r'CB:Z:(\S+)', f[11]).group(1)]
        p0 = int(f[3])
        span = sum(int(n) for n, op in CIGAR_RE.findall(cig) if op in 'MDN=X')
        lo, hi = np.searchsorted(pos, p0), np.searchsorted(pos, p0 + span - 1, side='right')
        if lo == hi:
            continue
        qmap = ref_to_query(p0, cig, pos[lo:hi].tolist())
        for k in range(lo, hi):
            qo = qmap.get(int(pos[k]))
            if qo is None:
                continue
            b = f[9][qo]
            code = 1 if b == alt[k] else (0 if b == ref[k] else 2)
            if code == 2:
                continue
            s = int(snp_ids[k])
            read_dp[(s, cell)] = read_dp.get((s, cell), 0) + 1
            read_ad[(s, cell)] = read_ad.get((s, cell), 0) + code
            fk = (s, cell, f[0])
            prev = frag.get(fk)
            frag[fk] = code if prev is None else (code if prev == code else -1)
    assert proc.wait() == 0, f'samtools failed on {chrom}'
    frag_ad, frag_dp, block_calls = {}, {}, {}
    disagree = 0
    for (s, cell, qn), code in frag.items():
        if code < 0:
            disagree += 1
            continue
        frag_dp[(s, cell)] = frag_dp.get((s, cell), 0) + 1
        frag_ad[(s, cell)] = frag_ad.get((s, cell), 0) + code
        bk = (uloc[snp_unit[s]], cell, qn)
        prev = block_calls.get(bk)
        block_calls[bk] = code if prev is None else (code if prev == code else -1)
    bf_ad = np.zeros((len(ulist), len(barcodes)), np.int64)
    bf_dp = np.zeros((len(ulist), len(barcodes)), np.int64)
    bdis = 0
    multi = 0
    nsnp_per_frag = {}
    for (s, cell, qn), code in frag.items():
        if code >= 0:
            k_ = (uloc[snp_unit[s]], cell, qn)
            nsnp_per_frag[k_] = nsnp_per_frag.get(k_, 0) + 1
    for (u, cell, qn), code in block_calls.items():
        if code < 0:
            bdis += 1
            continue
        bf_dp[u, cell] += 1
        bf_ad[u, cell] += code
        multi += nsnp_per_frag[(u, cell, qn)] > 1

    def trip(d):
        if not d:
            return np.zeros((0, 3), np.int64)
        k = np.array(list(d.keys()), dtype=np.int64)
        return np.column_stack([k, np.array(list(d.values()), dtype=np.int64)])
    return {'read_ad': trip(read_ad), 'read_dp': trip(read_dp), 'frag_ad': trip(frag_ad),
            'frag_dp': trip(frag_dp), 'unit_ad': bf_ad, 'unit_dp': bf_dp, 'units': ulist,
            'stats': {**skipped, 'mate_disagreements': disagree,
                      'unit_fragment_disagreements': bdis,
                      'fragments_spanning_2plus_snps': multi}}


@timed('3_fragcount')
def stage_fragcount(inf, blocks, snp_unit, n_unit, bcf, n_cell):
    out = WORK / f'fragcount{SFX}.npz'
    nsnp, nblk = inf['pos'].size, len(blocks)
    if cached('fragcount', out):
        z = np.load(out)
        mk = lambda p: sparse.csr_matrix((z[p + '_data'], z[p + '_indices'], z[p + '_indptr']),
                                         shape=(nsnp, n_cell))
        return ({k: mk(k) for k in ('read_ad', 'read_dp', 'frag_ad', 'frag_dp')},
                z['unit_ad'], z['unit_dp'], json.loads(str(z['stats'])))
    print('3: per-fragment recount over the full BAM, one worker per block', flush=True)
    bdir = WORK / f'recount_beds{SFX}'
    bdir.mkdir(exist_ok=True)
    jobs = []
    for bi in range(nblk):
        k = np.flatnonzero(inf['block'] == bi)
        if not k.size:
            continue
        bed = bdir / f'block{bi}.bed'
        bed.write_text(''.join(f'{inf["chrom"][i]}\t{inf["pos"][i] - 1}\t{inf["pos"][i]}\n'
                               for i in k))
        jobs.append((bi, inf['chrom'][k[0]], inf['pos'][k], inf['ref'][k], inf['alt'][k], k,
                     snp_unit[k], str(bcf), str(bed)))
    mats = {k: [] for k in ('read_ad', 'read_dp', 'frag_ad', 'frag_dp')}
    unit_ad = np.zeros((n_unit, n_cell), np.int64)
    unit_dp = np.zeros((n_unit, n_cell), np.int64)
    stats_ = {}
    with ProcessPoolExecutor(THREADS) as ex:
        futs = {ex.submit(recount_block, *j[1:]): j[0] for j in jobs}
        for f in futs:
            bi = futs[f]
            r = f.result()
            for k in mats:
                mats[k].append(r[k])
            unit_ad[r['units']], unit_dp[r['units']] = r['unit_ad'], r['unit_dp']
            stats_[blocks[bi]['name']] = r['stats']
            print(f'  {blocks[bi]["name"]} {r["stats"]}', flush=True)

    def mat(trips):
        t = np.vstack(trips)
        return sparse.csr_matrix((t[:, 2], (t[:, 0], t[:, 1])), shape=(nsnp, n_cell))
    mats = {k: mat(v) for k, v in mats.items()}
    arrays = {}
    for k, m in mats.items():
        m.sort_indices()
        arrays.update({k + '_data': m.data, k + '_indices': m.indices, k + '_indptr': m.indptr})
    tmp = WORK / f'fragcount{SFX}.tmp.npz'
    np.savez(tmp, stats=json.dumps(stats_), unit_ad=unit_ad, unit_dp=unit_dp, **arrays)
    tmp.rename(out)
    seal('fragcount')
    return mats, unit_ad, unit_dp, stats_


# ---------------------------------------------------------------- stage 4: carrier status
def binom_ll(k, n, p):
    """Binomial log likelihood without the combinatorial term, which cancels across genotypes."""
    return k * np.log(p) + (n - k) * np.log1p(-p)


def carrier_em(k, n, iters=1000, tol=1e-9):
    """Three-component binomial mixture for one block across nuclei. Non-carrier alt rate e is
    sequencing error plus ambient DNA from carrier nuclei, estimated from the data; heterozygous
    rate h is fitted inside CARRIER_HET_BOUNDS (allelic mapping bias can pull it below 0.5);
    homozygous rate is 1 - e. Nuclei without fragments in the block carry no information."""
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


def carrier_posteriors(k, n, e, h, w):
    ll = np.column_stack([binom_ll(k, n, e), binom_ll(k, n, h), binom_ll(k, n, 1 - e)]) + np.log(w)
    post = np.exp(ll - logsumexp(ll, 1, keepdims=True))
    lr10 = (binom_ll(k, n, h) - binom_ll(k, n, e)) / np.log(10)
    return post, lr10


@timed('4_carrier')
def carrier_stage(blocks, AD, DP, meta):
    a = meta['analysis']
    res, post_all, params = [], [], []
    for bi, b in enumerate(blocks):
        k, n = AD[bi].astype(float), DP[bi].astype(float)
        e, h, w = carrier_em(k, n)
        post, lr10 = carrier_posteriors(k, n, e, h, w)
        post_all.append(post)
        params.append((e, h))
        cov = n > 0
        conf = post.max(1)
        af = b['pooled_af']
        res.append({'unit': b['name'], 'err_plus_ambient_e': e, 'het_rate_h': h,
                    'weights_non_het_hom': w.tolist(),
                    'pooled_donor_af_whole_library': af,
                    'cell_fragment_af': float(k.sum() / max(n.sum(), 1)),
                    'implied_carrier_haplotype_freq': (float(k.sum() / max(n.sum(), 1)) - e)
                    / max(2 * (h - e), 1e-9),
                    'analysis_frac_with_fragments': float(cov[a].mean()),
                    'analysis_fragments_quantiles': qtiles(n[a]),
                    'analysis_max_posterior_quantiles_covered': qtiles(conf[a & cov]),
                    'analysis_frac_conf_0.9_of_all': float((conf[a & cov] >= 0.9).sum() / a.sum()),
                    'analysis_frac_conf_0.99_of_all': float((conf[a & cov] >= 0.99).sum() / a.sum()),
                    'analysis_called_counts_conf_0.9': {
                        g: int(((post.argmax(1) == i) & (conf >= 0.9) & a & cov).sum())
                        for i, g in enumerate(('non', 'het', 'hom'))},
                    'analysis_abs_log10_LR_het_vs_non_quantiles_covered':
                        qtiles(np.abs(lr10[a & cov]))})
    return res, post_all, params


# ---------------------------------------------------------------- stage 5: vireo
def data_sig(ad, dp):
    h = hashlib.sha1()
    for m in (ad, dp):
        h.update(np.ascontiguousarray(np.asarray(m, dtype=np.int64)).tobytes())
    return h.hexdigest()[:16]


def vireo_fit(tag, ad, dp, n_donor, seed):
    """One vireo fit with genotypes learned (no donor genotypes given), cached by data hash."""
    vdir = WORK / f'vireo{OUT_SFX}'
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
    """Genotype code of each vireo donor (argmax genotype per block), and which donors are well
    populated. Distinct codes among well-populated donors are the separable animals."""
    gt = fit['GT_prob'].argmax(2)               # (n_block, n_donor)
    n_d = gt.shape[1]
    size = np.array([int(((lab == d) & ok).sum()) for d in range(n_d)])
    well = size >= WELL_POPULATED_FRAC * max(ok.sum(), 1)
    cols = {}
    for d in np.flatnonzero(well):
        cols.setdefault(tuple(gt[:, d].tolist()), []).append(int(d))
    uniq = [np.array(c) for c in cols]
    ham = [int((x != y).sum()) for i, x in enumerate(uniq) for y in uniq[i + 1:]]
    gtconf = fit['GT_prob'].max(2)
    return {'sizes_conf': size.tolist(), 'well_populated': np.flatnonzero(well).tolist(),
            'n_well_populated': int(well.sum()), 'n_distinct_codes': len(cols),
            'codes': {''.join(map(str, k)): v for k, v in cols.items()},
            'min_pairwise_hamming_between_codes': min(ham) if ham else None,
            'median_genotype_confidence_well_populated':
                float(np.median(gtconf[:, well])) if well.any() else None}, gt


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


def fit_summary(fit, meta, label):
    lab, ok9, pmax, dbl = assign(fit, 0.9)
    _, ok7, _, _ = assign(fit, 0.7)
    a = meta['analysis']
    cs, _ = codes_of(fit, lab, ok9)
    return {'fit': label, 'elbo': float(fit['elbo']),
            'frac_assigned_0.9_all': float(ok9.mean()), 'frac_assigned_0.7_all': float(ok7.mean()),
            'frac_assigned_0.9_analysis': float(ok9[a].mean()),
            'frac_assigned_0.7_analysis': float(ok7[a].mean()),
            'frac_doublet_called_all': float((dbl >= DOUBLET_CALL).mean()),
            'cluster_sizes_conf_0.9_all': cs['sizes_conf'],
            'cluster_sizes_conf_0.9_analysis': [int(((lab == d) & ok9 & a).sum())
                                                for d in range(fit['ID_prob'].shape[1])],
            **{k: cs[k] for k in ('n_well_populated', 'n_distinct_codes', 'codes',
                                  'min_pairwise_hamming_between_codes',
                                  'median_genotype_confidence_well_populated')},
            'seconds': float(fit['seconds'])}


# ---------------------------------------------------------------- stage 6: validation
def sex_purity(lab, sex):
    m = (sex == 'F') | (sex == 'M')
    lab, sex = lab[m], sex[m]
    if lab.size == 0:
        return float('nan')
    return float(sum(max((sex[lab == c] == 'F').sum(), (sex[lab == c] == 'M').sum())
                     for c in np.unique(lab)) / lab.size)


def v1_sex(lab, ok, meta, sel, rng, dbl):
    """Sex purity per cluster among assigned, sex-called nuclei, with a label-shuffle null."""
    s = sel & ok
    sex = meta['sex'][s]
    l = lab[s]
    per = {}
    for c in np.unique(l):
        f, m_ = int(((l == c) & (sex == 'F')).sum()), int(((l == c) & (sex == 'M')).sum())
        per[int(c)] = {'F': f, 'M': m_, 'unknown': int(((l == c) & (sex == 'unknown')).sum()),
                       'male_frac': m_ / (f + m_) if f + m_ else None}
    obs = sex_purity(l, sex)
    called = (sex == 'F') | (sex == 'M')
    null = np.array([sex_purity(l[called], rng.permutation(sex[called])) for _ in range(N_PERM)])
    base = float(max((sex[called] == 'F').mean(), (sex[called] == 'M').mean())) \
        if called.any() else float('nan')
    big = [v for v in per.values() if (v['F'] + v['M']) >= 10]
    det = meta['sex_detail'][sel]
    return {'n_assigned_sex_called': int(called.sum()), 'per_cluster': per,
            'mean_purity': obs, 'purity_if_sex_unrelated': base,
            'null_mean': float(null.mean()), 'null_p99': float(np.quantile(null, 0.99)),
            'null_max': float(null.max()),
            'perm_p': float(((null >= obs).sum() + 1) / (N_PERM + 1)),
            'clusters_ge10_sexcalled': len(big),
            'clusters_ge10_purity_ge_0.9': int(sum(max(v['male_frac'], 1 - v['male_frac']) >= 0.9
                                                   for v in big)),
            'doublet_prob_by_rna_sex': {d: {'n': int((det == d).sum()),
                                            'mean_doublet_prob': float(dbl[sel][det == d].mean())
                                            if (det == d).any() else None,
                                            'frac_doublet_called':
                                                float((dbl[sel][det == d] >= DOUBLET_CALL).mean())
                                                if (det == d).any() else None}
                                        for d in ('F', 'M', 'both', 'neither')}}


def v2_af_closure(lab, ok, gt, AD, DP, theta_vireo, blocks):
    """Reconstruct each unit's AF from the cluster genotypes with the model's own allele rates
    (vireo labels its levels by learned rate, so its level 2 need not mean homozygous)."""
    out = []
    n_d = gt.shape[1]
    theta = np.asarray(theta_vireo, dtype=float).ravel()
    for bi, b in enumerate(blocks):
        k, n = AD[bi][ok], DP[bi][ok]
        l = lab[ok]
        frag_w = np.array([n[l == c].sum() for c in range(n_d)], dtype=float)
        nuc_w = np.array([(l == c).sum() for c in range(n_d)], dtype=float)
        th = theta[gt[bi]]
        if not ok.any() or frag_w.sum() == 0:
            out.append({'unit': b['name'], 'note': 'no fragments among assigned nuclei'})
            continue
        out.append({'unit': b['name'],
                    'observed_af_assigned_fragments': float(k.sum() / max(n.sum(), 1)),
                    'n_fragments': int(n.sum()),
                    'reconstructed_fragment_weighted': float((frag_w * th).sum() / frag_w.sum()),
                    'reconstructed_nucleus_weighted': float((nuc_w * th).sum() / nuc_w.sum()),
                    'whole_library_pooled_af': b['pooled_af'],
                    'cluster_genotypes': gt[bi].tolist()})
    d = np.array([abs(x['observed_af_assigned_fragments'] - x['reconstructed_fragment_weighted'])
                  for x in out if 'note' not in x])
    w = np.array([x['n_fragments'] for x in out if 'note' not in x], dtype=float)
    return {'per_unit': out,
            'max_abs_diff_fragment_weighted': float(d.max()) if d.size else float('nan'),
            'median_abs_diff_fragment_weighted': float(np.median(d)) if d.size else float('nan'),
            'fragment_weighted_mean_abs_diff': float((d * w).sum() / w.sum()) if d.size else float('nan'),
            'max_abs_diff_units_ge_200_fragments': float(d[w >= 200].max()) if (w >= 200).any()
            else float('nan'),
            'pearson_obs_vs_reconstructed': float(np.corrcoef(
                [x['observed_af_assigned_fragments'] for x in out if 'note' not in x],
                [x['reconstructed_fragment_weighted'] for x in out if 'note' not in x])[0, 1])
            if d.size > 2 else float('nan')}


def heldout_deviance(lab, ok, AD, DP, params, test_blocks, n_d, min_n=20):
    """Per cluster and held-out block, how far the pooled alt fraction is from the nearest
    discrete genotype level (non-carrier, het, hom). Real animals sit on a level; mixtures do not."""
    dev, inter, cells = 0.0, 0, 0
    table = []
    l = lab[ok]
    for bi in test_blocks:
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
            mid = (e + 0.1 < f < h - 0.1) or (h + 0.1 < f < 1 - e - 0.1)
            inter += mid
            cells += 1
            table.append((int(c), int(bi), round(f, 4), int(n)))
    return dev, inter, cells, table


def v3_split_half(AD, DP, params, blocks, meta, rng, conf=0.9):
    chrom_num = np.array([int(b['chrom'][3:]) for b in blocks])
    halves = {'odd': np.flatnonzero(chrom_num % 2 == 1), 'even': np.flatnonzero(chrom_num % 2 == 0)}
    out = {'halves': {k: sorted({blocks[i]['chrom'] for i in v}) for k, v in halves.items()},
           'n_units': {k: int(v.size) for k, v in halves.items()}}
    labs = {}
    for train, test in (('odd', 'even'), ('even', 'odd')):
        fit = vireo_fit(f'real_half_{train}', AD[halves[train]], DP[halves[train]], N_ANIMALS,
                        VIREO_SEED)
        lab, ok, _, _ = assign(fit, conf)
        labs[train] = (lab, ok)
        dev, inter, cells, table = heldout_deviance(lab, ok, AD, DP, params, halves[test], N_ANIMALS)
        null_dev, null_inter = [], []
        idx = np.flatnonzero(ok)
        for _ in range(200):
            pl = lab.copy()
            pl[idx] = rng.permutation(lab[idx])
            d, i_, c_, _ = heldout_deviance(pl, ok, AD, DP, params, halves[test], N_ANIMALS)
            null_dev.append(d)
            null_inter.append(i_ / max(c_, 1))
        null_dev = np.array(null_dev)
        out[f'train_{train}_test_{test}'] = {
            'confidence': conf, 'frac_assigned_all': float(ok.mean()),
            'frac_assigned_analysis': float(ok[meta['analysis']].mean()),
            'heldout_deviance': dev, 'null_deviance_mean': float(null_dev.mean()),
            'null_deviance_min': float(null_dev.min()),
            'perm_p_lower': float(((null_dev <= dev).sum() + 1) / (null_dev.size + 1)),
            'deviance_ratio_obs_over_null_mean': dev / float(null_dev.mean())
            if null_dev.mean() > 0 else float('nan'),
            'intermediate_cluster_blocks': inter, 'cluster_blocks_scored': cells,
            'intermediate_frac': inter / max(cells, 1),
            'null_intermediate_frac_mean': float(np.mean(null_inter)),
            'cluster_block_alt_fraction_table': table}
    (la, oa), (lb, ob) = labs['odd'], labs['even']
    both = oa & ob
    out['ari_between_halves_conf_both'] = ari(la[both], lb[both])
    out['n_conf_both'] = int(both.sum())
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
    a = meta['analysis']
    s = a & ok
    l, sub, frag = lab[s], meta['subtype'][s], meta['atac_fragments'][s]
    uc, us, tab = label_table(l, sub)
    v = cramers_v(tab)
    perm = np.array([cramers_v(label_table(l, rng.permutation(sub))[2]) for _ in range(N_PERM)])
    meds = {int(c): float(np.median(frag[l == c])) for c in uc}
    groups = [frag[l == c] for c in uc if (l == c).sum() >= 2]
    kw = stats.kruskal(*groups) if len(groups) >= 2 else None
    qs = np.quantile(meta['atac_fragments'][a], [0, .25, .5, .75, 1])
    bins = np.clip(np.searchsorted(qs[1:-1], meta['atac_fragments'][a], side='right'), 0, 3)
    return {'n_assigned_analysis': int(s.sum()), 'cramers_v_subtype': v,
            'cramers_v_perm_mean': float(perm.mean()), 'cramers_v_perm_p99': float(np.quantile(perm, .99)),
            'cramers_v_perm_p': float(((perm >= v).sum() + 1) / (N_PERM + 1)),
            'subtype_contingency': {'clusters': uc.tolist(), 'subtypes': us.tolist(),
                                    'counts': tab.tolist()},
            'cluster_median_atac_fragments': meds,
            'depth_fold_max_over_min': max(meds.values()) / max(min(meds.values()), 1),
            'depth_kruskal_p': float(kw.pvalue) if kw is not None else None,
            'spearman_max_prob_vs_atac_fragments_analysis':
                float(stats.spearmanr(pmax[a], meta['atac_fragments'][a]).statistic),
            'spearman_max_prob_vs_informative_fragments_analysis':
                float(stats.spearmanr(pmax[a], inf_frags[a]).statistic),
            'assigned_0.9_by_atac_depth_quartile_analysis': [
                {'range': [float(qs[i]), float(qs[i + 1])],
                 'n': int((bins == i).sum()),
                 'median_informative_fragments': float(np.median(inf_frags[a][bins == i])),
                 'frac_assigned_0.9': float(ok[a][bins == i].mean())} for i in range(4)]}


def v5_simulate(AD, DP, params, blocks, meta, seed, scale, linked=True):
    """Plant N_ANIMALS animals on the real per-nucleus unit coverage and rerun the same vireo fit.

    Each unit carries round(16 a) donor haplotypes among the 16 haplotypes of 8 animals, where a
    is the carrier haplotype frequency implied by the unit's observed cell-fragment AF and its
    fitted error and het rates. Linkage (linked=True): walking along a chromosome, consecutive
    units within BLOCK_BP keep the previous unit's haplotypes and change only as many as the AF
    step requires, the fewest breakpoints that reproduce the observed AF profile; so planted
    animals get no more independent loci than the data show. linked=False draws every unit
    independently (an optimistic bound). Alt fragments are binomial at the fitted non-carrier
    (error plus ambient), het and hom rates of that unit. Nuclei are assigned to animals
    uniformly. No doublets are planted."""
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
        new = (not linked or hap is None or blocks[i]['chrom'] != blocks[i - 1]['chrom']
               or blocks[i]['start'] - blocks[i - 1]['end'] > BLOCK_BP)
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
    theta = np.array([[p[0], p[1], 1 - p[0]] for p in params])        # (nb, 3)
    p = theta[np.arange(nb)[:, None], gt[:, animal]]
    ad = rng.binomial(dp, p)
    tag = f'sim_s{seed}_x{scale}' + ('' if linked else '_unlinked')
    fit = vireo_fit(tag, ad, dp, N_ANIMALS, VIREO_SEED)
    lab, ok9, pmax, _ = assign(fit, 0.9)
    _, ok7, _, _ = assign(fit, 0.7)
    cs, _ = codes_of(fit, lab, ok9)
    # oracle: genotypes and rates known, so this is the information ceiling of the coverage
    ll = np.zeros((nc, N_ANIMALS))
    for j in range(N_ANIMALS):
        pj = theta[np.arange(nb), gt[:, j]][:, None]
        ll[:, j] = (binom_ll(ad, dp, pj)).sum(0)
    post = np.exp(ll - logsumexp(ll, 1, keepdims=True))
    oc = post.max(1) >= 0.9
    a_ = meta['analysis']
    return {'seed': seed, 'depth_scale': scale, 'linked_segments': linked,
            'n_independent_segments': n_segments,
            'planted_independent_unit_genotype_patterns': int(np.unique(gt, axis=0).shape[0]),
            'planted_distinct_codes': int(np.unique(gt.T, axis=0).shape[0]),
            'planted_min_pairwise_hamming': int(min((gt[:, i] != gt[:, j]).sum()
                                                    for i in range(N_ANIMALS)
                                                    for j in range(i + 1, N_ANIMALS))),
            'ari_vs_truth_all_argmax': ari(lab, animal),
            'ari_vs_truth_conf_0.9': ari(lab[ok9], animal[ok9]),
            'frac_assigned_0.9_all': float(ok9.mean()), 'frac_assigned_0.7_all': float(ok7.mean()),
            'frac_assigned_0.9_analysis': float(ok9[a_].mean()),
            'ari_vs_truth_analysis_argmax': ari(lab[a_], animal[a_]),
            'recovered_distinct_codes': cs['n_distinct_codes'],
            'oracle_frac_conf_0.9_all': float(oc.mean()),
            'oracle_frac_conf_0.9_analysis': float(oc[a_].mean()),
            'oracle_accuracy_conf_0.9': float((post.argmax(1)[oc] == animal[oc]).mean())
            if oc.any() else None}


# ---------------------------------------------------------------- verdict thresholds
# fixed before any clustering was run on real data
GO_MIN_CODES = 7                 # distinct well-populated genotype codes at N = 8
GO_MIN_ASSIGNED = 0.5            # analysis nuclei assigned at posterior >= 0.9
GO_MIN_PURITY = 0.9              # mean sex purity of assigned analysis nuclei
CLUSTER_PURE = 0.85              # a cluster with >= 10 sex-called nuclei counts as sex-pure
V1_P = 1e-3
V2_MAX_ABS = 0.03
V3_P = 0.01
V3_MIN_ARI = 0.5
V_MAX = 0.2
DEPTH_FOLD_MAX = 2.0
SIM_MIN_ARI = 0.8                # planted-animal recovery needed before a GO can be believed


# ---------------------------------------------------------------- main
def main():
    t_all = time.time()
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / 'mgp').mkdir(exist_ok=True)
    rng = np.random.default_rng(VIREO_SEED)
    blocks = stage_blocks()
    print(f'{len(blocks)} segregating windows, '
          f'{sum(b["end"] - b["start"] for b in blocks) / 1e6:.0f} Mb', flush=True)
    meta, bcf = stage_meta()
    a = meta['analysis']
    nc = meta['barcode'].size
    print(f'{nc} called barcodes, {a.sum()} analysis nuclei; RNA sex analysis '
          f'{dict(zip(*np.unique(meta["sex_detail"][a], return_counts=True)))}, all called '
          f'{dict(zip(*np.unique(meta["sex_detail"], return_counts=True)))}', flush=True)
    strains, mgp = stage_mgp(blocks)
    print(f'mgp: {sum(m["pos"].size for m in mgp):,} SNP records, {len(strains)} strains', flush=True)
    pooled = stage_pooled(blocks, mgp)
    # known-answer check on the coordinate mapping: at well-covered MGP positions the majority
    # pooled base must be MGP's REF (a minority of animals carry any donor allele); paired with
    # the same comparison against the REF of the neighbouring MGP record, which must fail
    maj = np.concatenate([c.argmax(1)[c.sum(1) >= ID_MIN_DEPTH] for c in pooled])
    refs = np.concatenate([m['ref'][c.sum(1) >= ID_MIN_DEPTH] for m, c in zip(mgp, pooled)])
    nb_ref = np.concatenate([np.roll(m['ref'], 1)[c.sum(1) >= ID_MIN_DEPTH]
                             for m, c in zip(mgp, pooled)])
    coord_check = {'n_sites_depth_ge_min': int(maj.size),
                   'majority_base_equals_mgp_ref': float((maj == refs).mean()),
                   'same_check_against_neighbouring_record_ref': float((maj == nb_ref).mean()),
                   'pooled_depth_all_mgp_sites': qtiles(np.concatenate([c.sum(1) for c in pooled]))}
    coord_check['passed'] = bool(coord_check['majority_base_equals_mgp_ref'] >= 0.95 and
                                 coord_check['same_check_against_neighbouring_record_ref'] <= 0.5)
    print(f'pooled coordinate check {coord_check}', flush=True)
    assert coord_check['passed'], 'pooled counts do not line up with MGP REF; refusing to go on'

    print('1: donor strain identification', flush=True)
    cand = load_candidates()
    ident = identify(blocks, strains, mgp, pooled, cand)
    inf, inf_summary = stage_informative(blocks, strains, mgp, pooled, ident)
    print(f'2: {inf_summary["n_snps"]:,} informative SNPs; depth ceiling '
          f'{inf_summary["depth_ceiling"]}', flush=True)
    for pb in inf_summary['per_block']:
        print(f'  {pb["block"]:<18} {pb["source"]:<22} {pb["snps_final"]:>7,} SNPs '
              f'({pb["snps_before_ceiling"]:,} before ceiling), {pb["density_per_kb_block"]:.3f}/kb, '
              f'kept {pb["kept_extent_mb"]:.0f} Mb, pooled donor AF {pb["pooled_donor_af"]}',
              flush=True)

    csdir = stage_cellsnp(bcf)
    cs_ad, cs_dp = load_cellsnp(csdir, inf, meta['barcode'])
    units, snp_unit = make_units(inf, blocks)
    print(f'2: {len(units)} clustering units (kept 1 Mb sub-bins)', flush=True)
    mats, BAD, BDP, fstats = stage_fragcount(inf, blocks, snp_unit, len(units), bcf, nc)
    unit_block = np.array([u['block'] for u in units])
    WAD = np.array([BAD[unit_block == bi].sum(0) for bi in range(len(blocks))])
    WDP = np.array([BDP[unit_block == bi].sum(0) for bi in range(len(blocks))])
    diff_dp = abs(mats['read_dp'] - cs_dp).sum()
    diff_ad = abs(mats['read_ad'] - cs_ad).sum()
    counter_check = {'cellsnp_dp_total': int(cs_dp.sum()), 'cellsnp_ad_total': int(cs_ad.sum()),
                     'recount_read_dp_total': int(mats['read_dp'].sum()),
                     'recount_read_ad_total': int(mats['read_ad'].sum()),
                     'abs_diff_dp': int(diff_dp), 'abs_diff_ad': int(diff_ad),
                     'agreement_dp': 1 - float(diff_dp) / max(int(cs_dp.sum()), 1)}
    counter_check['passed'] = counter_check['agreement_dp'] >= 0.99
    print(f'3: recount vs cellsnp-lite {counter_check}', flush=True)
    assert counter_check['passed'], 'the recount does not reproduce cellsnp-lite; refusing to go on'
    collapse = {'reads': int(mats['read_dp'].sum()), 'snp_fragments': int(mats['frag_dp'].sum()),
                'unit_fragments': int(BDP.sum()),
                'reads_per_snp_fragment': mats['read_dp'].sum() / max(mats['frag_dp'].sum(), 1),
                'snp_observations_per_unit_fragment': mats['frag_dp'].sum() / max(BDP.sum(), 1),
                'per_block_stats': fstats}

    # the number that decides everything, reported before any modelling
    inf_frags = BDP.sum(0)
    cov = {'analysis_informative_fragments_total': qtiles(inf_frags[a]),
           'analysis_informative_alt_fragments_total': qtiles(BAD.sum(0)[a]),
           'analysis_windows_with_ge1_fragment': qtiles((WDP[:, a] > 0).sum(0)),
           'analysis_units_with_ge1_fragment': qtiles((BDP[:, a] > 0).sum(0)),
           'analysis_zero_informative_fragments': int((inf_frags[a] == 0).sum()),
           'all_called_informative_fragments_total': qtiles(inf_frags),
           'per_window_analysis_fragment_quantiles': {
               b['name']: qtiles(WDP[i, a], (.1, .5, .9)) for i, b in enumerate(blocks)},
           'per_window_analysis_mean_fragments': {
               b['name']: float(WDP[i, a].mean()) for i, b in enumerate(blocks)},
           'per_window_analysis_frac_ge1': {
               b['name']: float((WDP[i, a] > 0).mean()) for i, b in enumerate(blocks)},
           'per_unit_analysis_mean_fragments': {
               u['name']: float(BDP[i, a].mean()) for i, u in enumerate(units)}}
    print(f'3: informative fragments per analysis nucleus (deciles) '
          f'{cov["analysis_informative_fragments_total"]}', flush=True)
    print(f'   windows with >= 1 fragment per analysis nucleus {cov["analysis_windows_with_ge1_fragment"]}',
          flush=True)
    print(f'   collapse: {collapse["reads_per_snp_fragment"]:.3f} reads per SNP-fragment, '
          f'{collapse["snp_observations_per_unit_fragment"]:.3f} SNP observations per unit-fragment',
          flush=True)

    if POP == 'analysis':
        BAD, BDP = BAD[:, a], BDP[:, a]
        meta = {k: v[a] for k, v in meta.items()}
        a = meta['analysis']
        nc = int(a.size)
        inf_frags = BDP.sum(0)
        print(f'population: clustering the {nc} analysis nuclei only', flush=True)
    t0 = time.time()
    carrier, carrier_post, params = carrier_stage(units, BAD, BDP, meta)
    for c in carrier:
        print(f'4: {c["unit"]:<18} e {c["err_plus_ambient_e"]:.4f} h {c["het_rate_h"]:.3f} '
              f'w {np.round(c["weights_non_het_hom"], 3).tolist()} conf>=0.9 '
              f'{c["analysis_frac_conf_0.9_of_all"]:.2f}', flush=True)

    t0 = time.time()
    grid = {}
    sex_grid = {}
    for n in N_DONOR_GRID:
        f = vireo_fit('real', BAD, BDP, n, VIREO_SEED)
        grid[n] = fit_summary(f, meta, f'N={n}')
        lab, ok, _, _ = assign(f, 0.9)
        sex_grid[n] = {'analysis_sex_purity': sex_purity(lab[ok & a], meta['sex'][ok & a]),
                       'all_sex_purity': sex_purity(lab[ok], meta['sex'][ok])}
        print(f'5: N={n} elbo {grid[n]["elbo"]:.1f} assigned0.9 analysis '
              f'{grid[n]["frac_assigned_0.9_analysis"]:.3f} all {grid[n]["frac_assigned_0.9_all"]:.3f}'
              f' distinct codes {grid[n]["n_distinct_codes"]} (well-populated '
              f'{grid[n]["n_well_populated"]}) sex purity analysis '
              f'{sex_grid[n]["analysis_sex_purity"]:.3f} all {sex_grid[n]["all_sex_purity"]:.3f}',
              flush=True)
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
                          'n_conf_both': int(both.sum()),
                          'frac_assigned_0.9_analysis': float(o2[a].mean())}
    ana_only = vireo_fit('analysis_only', BAD[:, a], BDP[:, a], N_ANIMALS, VIREO_SEED)
    la_, oa_, _, _ = assign(ana_only, 0.9)
    both = ok9[a] & oa_
    ana_check = {**fit_summary({**ana_only}, {k: v[a] for k, v in meta.items()}, 'analysis only'),
                 'ari_vs_primary_conf_both': ari(lab[a][both], la_[both]),
                 'n_conf_both': int(both.sum()),
                 'sex_purity': sex_purity(la_[oa_], meta['sex'][a][oa_])}

    t0 = time.time()
    v1 = {'analysis': v1_sex(lab, ok9, meta, a, rng, dbl),
          'all_called': v1_sex(lab, ok9, meta, np.ones(nc, bool), rng, dbl)}
    v1_07 = v1_sex(lab, ok7, meta, a, rng, dbl)
    WALL['V1'] = round(time.time() - t0, 1)
    print(f'V1 analysis: purity {v1["analysis"]["mean_purity"]:.3f} null p99 '
          f'{v1["analysis"]["null_p99"]:.3f} p {v1["analysis"]["perm_p"]:.4f}; per cluster '
          f'{ {c: (v["F"], v["M"]) for c, v in v1["analysis"]["per_cluster"].items()} }', flush=True)
    print(f'V1 all called: purity {v1["all_called"]["mean_purity"]:.3f} null p99 '
          f'{v1["all_called"]["null_p99"]:.3f}; per cluster '
          f'{ {c: (v["F"], v["M"]) for c, v in v1["all_called"]["per_cluster"].items()} }', flush=True)
    t0 = time.time()
    v2 = v2_af_closure(lab, ok9, gt, BAD, BDP, prim['theta_mean'], units)
    WALL['V2'] = round(time.time() - t0, 1)
    print(f'V2: max |obs - reconstructed| {v2["max_abs_diff_fragment_weighted"]:.4f} all units, '
          f'{v2["max_abs_diff_units_ge_200_fragments"]:.4f} units >= 200 fragments, r '
          f'{v2["pearson_obs_vs_reconstructed"]:.3f}', flush=True)
    t0 = time.time()
    v3 = v3_split_half(BAD, BDP, params, units, meta, rng, 0.9)
    v3_07 = v3_split_half(BAD, BDP, params, units, meta, rng, 0.7)
    WALL['V3'] = round(time.time() - t0, 1)
    for tag_, vv in (('0.9', v3), ('0.7', v3_07)):
        for k in ('train_odd_test_even', 'train_even_test_odd'):
            print(f'V3@{tag_} {k}: assigned {vv[k]["frac_assigned_all"]:.3f}, deviance '
                  f'{vv[k]["heldout_deviance"]:.1f} vs null mean {vv[k]["null_deviance_mean"]:.1f} '
                  f'(min {vv[k]["null_deviance_min"]:.1f}, p {vv[k]["perm_p_lower"]:.4f}), '
                  f'intermediate {vv[k]["intermediate_frac"]:.2f} vs null '
                  f'{vv[k]["null_intermediate_frac_mean"]:.2f}', flush=True)
        print(f'V3@{tag_} ARI between halves {vv["ari_between_halves_conf_both"]} '
              f'(n={vv["n_conf_both"]})', flush=True)
    t0 = time.time()
    v4 = v4_confounds(lab, ok9, pmax, meta, inf_frags, rng)
    WALL['V4'] = round(time.time() - t0, 1)
    print(f'V4: Cramer V {v4["cramers_v_subtype"]:.3f} (perm p99 {v4["cramers_v_perm_p99"]:.3f}), '
          f'depth fold {v4["depth_fold_max_over_min"]:.2f}', flush=True)
    t0 = time.time()
    v5 = []
    for scale in SIM_DEPTH_SCALES:
        for s in SIM_SEEDS:
            r = v5_simulate(BAD, BDP, params, units, meta, s, scale)
            v5.append(r)
            print(f'V5 x{scale} seed {s}: ARI {r["ari_vs_truth_all_argmax"]:.3f} assigned0.9 '
                  f'analysis {r["frac_assigned_0.9_analysis"]:.3f} codes '
                  f'{r["recovered_distinct_codes"]}/{r["planted_distinct_codes"]} oracle '
                  f'{r["oracle_frac_conf_0.9_analysis"]:.3f}', flush=True)
    v5_unlinked = v5_simulate(BAD, BDP, params, units, meta, SIM_SEEDS[0], 1.0, linked=False)
    WALL['V5'] = round(time.time() - t0, 1)

    def v5_mean(scale, key):
        return float(np.mean([r[key] for r in v5 if r['depth_scale'] == scale]))
    v5_summary = {str(sc): {k: v5_mean(sc, k) for k in (
        'ari_vs_truth_all_argmax', 'ari_vs_truth_analysis_argmax', 'frac_assigned_0.9_analysis',
        'frac_assigned_0.9_all', 'frac_assigned_0.7_all', 'oracle_frac_conf_0.9_analysis',
        'recovered_distinct_codes')} for sc in SIM_DEPTH_SCALES}

    # ------------------------------------------------------------ verdict
    pa = v1['analysis']
    big = {c: v for c, v in pa['per_cluster'].items() if v['F'] + v['M'] >= 10}
    pure = {c: v for c, v in big.items() if max(v['male_frac'], 1 - v['male_frac']) >= CLUSTER_PURE}
    v3_ok = all(v3[k]['perm_p_lower'] < V3_P for k in ('train_odd_test_even', 'train_even_test_odd')) \
        and np.isfinite(v3['ari_between_halves_conf_both']) \
        and v3['ari_between_halves_conf_both'] >= V3_MIN_ARI
    v4_fail = bool((v4['cramers_v_subtype'] > v4['cramers_v_perm_p99'] and
                    v4['cramers_v_subtype'] >= V_MAX) or
                   (v4['depth_kruskal_p'] is not None and v4['depth_kruskal_p'] < 1e-3 and
                    v4['depth_fold_max_over_min'] >= DEPTH_FOLD_MAX))
    checks = {
        'distinct_codes_ge_7': grid[N_ANIMALS]['n_distinct_codes'] >= GO_MIN_CODES,
        'analysis_assigned_0.9_ge_0.5': grid[N_ANIMALS]['frac_assigned_0.9_analysis'] >= GO_MIN_ASSIGNED,
        'V1_purity_ge_0.9': pa['mean_purity'] >= GO_MIN_PURITY,
        'V1_above_null': pa['perm_p'] < V1_P,
        'V1_every_sizable_cluster_pure': len(big) > 0 and len(pure) == len(big),
        'V2_closure': v2['max_abs_diff_units_ge_200_fragments'] <= V2_MAX_ABS,
        'V3_split_half': bool(v3_ok),
        'V4_clean': not v4_fail,
        'V5_coverage_supports_8': v5_summary['1.0']['ari_vs_truth_all_argmax'] >= SIM_MIN_ARI,
    }
    if all(checks.values()):
        verdict = 'GO'
    elif pa['perm_p'] < V1_P and len(pure) >= 2 and not v4_fail:
        verdict = 'PARTIAL'
    else:
        verdict = 'NO GO'
    print(f'checks {checks}\nVERDICT: {verdict}', flush=True)

    # ------------------------------------------------------------ per-nucleus table
    table = WORK / f'strain_assignments{OUT_SFX}.tsv'
    names = [b['name'] for b in blocks]
    unit_names = [u['name'] for u in units]
    with open(table, 'w') as fh:
        fh.write('barcode\tanalysis\tcluster\tposterior\tdoublet_prob\tassigned_0.9\tassigned_0.7\t'
                 'informative_fragments\tinformative_alt_fragments\trna_sex\trna_sex_detail\t'
                 'primary_subtype\tatac_fragments\t'
                 + '\t'.join(f'carrier_{n}' for n in names) + '\n')
        for i, bc in enumerate(meta['barcode']):
            calls = []
            for bi in range(len(blocks)):
                us = np.flatnonzero(unit_block == bi)
                cs_ = [f'{units[u]["start"] // 1_000_000}:'
                       f'{"non het hom".split()[carrier_post[u][i].argmax()]}'
                       f'{carrier_post[u][i].max():.2f}:{BAD[u, i]}/{BDP[u, i]}'
                       for u in us if BDP[u, i] > 0]
                calls.append(';'.join(cs_) if cs_ else 'NA')
            fh.write(f'{bc}\t{int(a[i])}\t{lab[i]}\t{pmax[i]:.4f}\t{dbl[i]:.4f}\t{int(ok9[i])}\t'
                     f'{int(ok7[i])}\t{inf_frags[i]}\t{BAD[:, i].sum()}\t{meta["sex"][i]}\t'
                     f'{meta["sex_detail"][i]}\t{meta["subtype"][i]}\t{meta["atac_fragments"][i]}\t'
                     + '\t'.join(calls) + '\n')

    result = {
        'arm': ARM, 'population_clustered': POP,
        'question': ('can the 8 animals pooled in DA3 be assigned from strain-informed haplotype '
                     'genotypes in segregating introgressed blocks, validated against RNA sex'),
        'verdict': verdict, 'verdict_checks': checks,
        'verdict_rule': (f'GO: >= {GO_MIN_CODES} distinct well-populated codes at N=8, >= '
                         f'{GO_MIN_ASSIGNED:.0%} analysis nuclei at posterior >= 0.9, V1 purity >= '
                         f'{GO_MIN_PURITY} with perm p < {V1_P} and every cluster with >= 10 '
                         f'sex-called nuclei >= {CLUSTER_PURE} pure, V2 max |diff| <= {V2_MAX_ABS} over units with >= 200 '
                         f'assigned fragments, '
                         f'V3 both directions p < {V3_P} and ARI between halves >= {V3_MIN_ARI}, '
                         f'V4 clean, V5 ARI at 1x >= {SIM_MIN_ARI}. PARTIAL: V1 above null with >= 2 '
                         'sex-pure sizable clusters and V4 clean. NO GO otherwise.'),
        'parameters': {k: str(globals()[k]) for k in (
            'N_ANIMALS', 'BLOCK_BP', 'MIN_SNPS_PER_BLOCK', 'SEG_AF', 'MIN_MAPQ', 'MIN_BQ',
            'ID_MIN_DEPTH', 'ID_MIN_SNPS', 'ID_RANK', 'ID_MATCH_MIN', 'DEPTH_CEILING_X_MEDIAN', 'SUBBIN_BP', 'SUBBIN_MIN_AF',
            'SUBBIN_MIN_DEPTH', 'CARRIER_HET_BOUNDS', 'N_DONOR_GRID', 'N_INIT', 'MAX_ITER_INIT',
            'VIREO_SEED', 'CONF_LEVELS', 'DOUBLET_CALL', 'WELL_POPULATED_FRAC', 'N_PERM',
            'SIM_SEEDS', 'SIM_DEPTH_SCALES')},
        'population': {'nuclei_clustered': int(nc), 'analysis_nuclei': int(a.sum()),
                       'rna_sex_analysis': {k: int((meta['sex_detail'][a] == k).sum())
                                            for k in ('F', 'M', 'both', 'neither')},
                       'rna_sex_clustered': {k: int((meta['sex_detail'] == k).sum())
                                              for k in ('F', 'M', 'both', 'neither')}},
        'blocks': blocks,
        'pooled_coordinate_check': coord_check,
        'stage1_identification': [{k: v for k, v in r.items() if k != 'per_strain'} for r in ident],
        'stage1_per_strain': {r['block']: r['per_strain'] for r in ident},
        'stage2_informative': inf_summary,
        'stage3_counter_check': counter_check, 'stage3_collapse': collapse,
        'stage3_coverage': cov,
        'stage4_carrier': carrier,
        'stage5_grid': {str(k): {**v, **sex_grid[k]} for k, v in grid.items()},
        'stage5_primary_N': N_ANIMALS,
        'units': units,
        'stage5_primary_genotypes_unit_by_cluster': {unit_names[i]: gt[i].tolist()
                                                     for i in range(len(units))},
        'stage5_theta_mean': np.asarray(prim['theta_mean']).tolist(),
        'stage5_seed_stability': seeds_check,
        'stage5_analysis_only_fit': ana_check,
        'stage5_frac_assigned': {'0.9_analysis': float(ok9[a].mean()),
                                 '0.7_analysis': float(ok7[a].mean()),
                                 '0.9_all': float(ok9.mean()), '0.7_all': float(ok7.mean())},
        'V1_sex_purity': v1, 'V1_sex_purity_analysis_conf_0.7': v1_07,
        'V2_af_closure': v2, 'V3_split_half': v3, 'V3_split_half_conf_0.7': v3_07,
        'V4_confounds': v4,
        'V5_positive_control': {'runs': v5, 'unlinked_1x_seed1': v5_unlinked,
                                'summary_by_depth_scale': v5_summary},
        'assignment_table': str(table),
        'wall_seconds_by_stage': WALL,
        'wall_seconds_total_this_run': round(time.time() - t_all, 1),
    }
    (WORK / f'strain{OUT_SFX}.json').write_text(json.dumps(result, indent=2, default=str))
    print(f'written {WORK / f"strain{OUT_SFX}.json"} and {table}', flush=True)
    return 0


if __name__ == '__main__':
    assert (DRIVE / 'Awatramani Lab/data/mouse').is_dir(), 'Configured private data root is missing'
    assert BAM.exists() and FASTA.exists() and CAND_TSV.exists(), 'DA3 inputs missing'
    sys.exit(main())

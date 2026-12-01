"""Verify independently reconstructed counts or reference sequence from private inputs."""
from pathlib import Path
import argparse, gzip, json, shutil
import numpy as np
import pysam

ap = argparse.ArgumentParser()
ap.add_argument('--ref', required=True)
ap.add_argument('--sequence', required=True)
a = ap.parse_args()
R = Path(a.ref); src = R / 'GRCm38.primary_assembly.genome.fa.gz'; plain = R / 'genome.fa'; bgzf = R / 'genome.bgzf.fa.gz'
if not bgzf.exists():
    with gzip.open(src, 'rb') as i, open(plain, 'wb') as o:
        shutil.copyfileobj(i, o, 1 << 24)
    pysam.tabix_compress(str(plain), str(bgzf) + '.pending', force=True)
    Path(str(bgzf) + '.pending').replace(bgzf); plain.unlink()
pysam.faidx(str(bgzf))
fa = pysam.FastaFile(str(bgzf))

z = np.load(a.sequence)
codes, chrom, start = z['codes'], z['chromosome'], z['start']
lut = np.full(256, 255, np.uint8)        # the original encoding stores N (and any non-ACGT) as 255
for i, b in enumerate(b'ACGT'):
    lut[b] = i
got = np.stack([lut[np.frombuffer(fa.fetch(c, s, s + codes.shape[1]).upper().encode(), np.uint8)] for c, s in zip(chrom, start)])
match = got == codes
res = dict(regions=int(len(codes)), bases=int(codes.size), bases_matching=int(match.sum()),
           regions_fully_matching=int(match.all(1).sum()), identical=bool(match.all()),
           genome=str(bgzf), contigs=len(fa.references))
(R / 'genome_check.json').write_text(json.dumps(res, indent=2) + '\n'); print(json.dumps(res, indent=2))

"""Verify independently reconstructed counts or reference sequence from private inputs."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd
import pysam
from scipy import sparse

TOL = 1          # bp: |start of next - end of previous| <= TOL is one Tn5 cut shared by two fragments
SPAN = 200       # gap histogram range, bp


def run(a):
    src, out = Path(a.inputs), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    q = np.load(src / 'prepared.npz', allow_pickle=True); cols = q['development_columns']
    ids = q['cell_ids'].astype(str); row = {c: i for i, c in enumerate(ids)}
    peaks = pd.read_csv(src / 'development_peaks.csv.gz').iloc[cols].reset_index(drop=True)
    if a.limit:
        peaks = peaks.iloc[:a.limit]
    stored = sparse.load_npz(src / 'development_counts.npz').tocsc()[:, cols[:len(peaks)]].toarray()
    n, P = stored.shape; assert n == len(ids)
    samples = sorted({c.split(':')[0] for c in ids})
    tabix = {s: pysam.TabixFile(str(Path(a.fragments) / f'{s}_primary_fragments.tsv.gz')) for s in samples}
    M = {k: np.zeros((n, P), np.int16) for k in ['overlap', 'any_end', 'ends', 'events_overlap', 'events_any_end']}
    same = np.zeros(2 * SPAN + 1, np.int64); other = np.zeros(2 * SPAN + 1, np.int64)
    for j, (chrom, ps, pe) in enumerate(zip(peaks.chrom, peaks.start, peaks.end)):
        frags = []                                                    # (start, end, nucleus row)
        for s in samples:
            for line in tabix[s].fetch(chrom, ps, pe):
                f = line.split('\t', 4); i = row.get(f'{s}:{f[3]}')
                if i is not None and int(f[1]) < pe and int(f[2]) > ps:
                    frags.append((int(f[1]), int(f[2]), i))
        frags.sort()
        for (s0, e0, i0), (s1, e1, i1) in zip(frags, frags[1:]):       # comparator: neighbours from different nuclei
            if i0 != i1 and abs(s1 - e0) <= SPAN:
                other[s1 - e0 + SPAN] += 1
        by = {}
        for fs, fe, i in frags:
            by.setdefault(i, []).append((fs, fe))
        for i, fr in by.items():
            inside = [(ps <= fs < pe, ps <= fe - 1 < pe) for fs, fe in fr]
            M['overlap'][i, j] = len(fr); M['any_end'][i, j] = sum(x or y for x, y in inside); M['ends'][i, j] = sum(x + y for x, y in inside)
            ev_o = ev_a = 0; counted = False; prev = None
            for (fs, fe), (x, y) in zip(fr, inside):                  # fr is sorted by start
                if prev is not None and abs(fs - prev) <= SPAN:
                    same[fs - prev + SPAN] += 1
                if prev is None or abs(fs - prev) > TOL:               # a new molecule starts
                    ev_o += 1; ev_a += counted; counted = False
                counted |= x or y; prev = fe
            M['events_overlap'][i, j] = ev_o; M['events_any_end'][i, j] = ev_a + counted
        if j % 2000 == 0:
            print('peak', j, flush=True)
    rule = {k: dict(exact_entries=float((M[k] == stored).mean()), total=int(M[k].sum())) for k in ['overlap', 'any_end', 'ends']}
    best = max(rule, key=lambda k: rule[k]['exact_entries'])
    events = M['events_overlap' if best == 'overlap' else 'events_any_end']
    raw = M[best] if best != 'ends' else M['any_end']
    multi = raw >= 2
    report = dict(nuclei=n, peaks=P, stored_total=int(stored.sum()), counting_rule=rule, rule_reproducing_the_matrix=best, tolerance_bp=TOL,
                  entries_with_two_or_more_fragments=int(multi.sum()), of_which_contain_an_abutting_pair=int((multi & (events < raw)).sum()),
                  fragments=int(raw.sum()), events_after_merging_abutting=int(events.sum()),
                  repeat_pairs=dict(before=int((raw.astype(np.int64) * (raw - 1)).sum()), after=int((events.astype(np.int64) * (events - 1)).sum())),
                  gap_histogram=dict(offset_bp=list(range(-SPAN, SPAN + 1)), same_nucleus=same.tolist(), different_nuclei=other.tolist()),
                  abutting_share_of_neighbour_pairs=dict(same_nucleus=float(same[SPAN - TOL:SPAN + TOL + 1].sum() / max(same.sum(), 1)),
                                                         different_nuclei=float(other[SPAN - TOL:SPAN + TOL + 1].sum() / max(other.sum(), 1))),
                  code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out / 'fragment_linkage.json').write_text(json.dumps(report, indent=1))
    sparse.save_npz(out / 'development_events.npz', sparse.csr_matrix(events.astype(np.int32)))
    sparse.save_npz(out / 'development_recount.npz', sparse.csr_matrix(M[best].astype(np.int32)))
    print('LINKAGE', json.dumps({k: v for k, v in report.items() if k != 'gap_histogram'}))
    print('GAPS same', same[SPAN - 12:SPAN + 13].tolist(), 'different', other[SPAN - 12:SPAN + 13].tolist())


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--inputs', required=True); p.add_argument('--fragments', required=True); p.add_argument('--out', required=True)
    p.add_argument('--limit', type=int, default=0)
    run(p.parse_args())

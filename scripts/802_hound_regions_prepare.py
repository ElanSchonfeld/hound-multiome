"""HOUND change 1, prepare step: the region sets for training HOUND's cell-specific step on regions it currently skips."""
from pathlib import Path
import argparse, gzip, hashlib, json
import numpy as np
import pandas as pd
from scipy import sparse


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def tss_distal(peaks, gtf, flank):
    """Script 348's rule: a region is distal when no annotated transcript start lies within flank bp of its interval."""
    tss = {}
    with gzip.open(gtf, 'rt') as fh:
        for line in fh:
            if line.startswith('#'):
                continue
            x = line.split('\t')
            if x[2] == 'transcript':
                tss.setdefault(x[0], []).append(int(x[3]) - 1 if x[6] == '+' else int(x[4]) - 1)
    distal = np.ones(len(peaks), bool)
    for chrom, frame in peaks.groupby('chrom'):
        positions = np.unique(tss.get(chrom, [])); assert len(positions), f'No TSS reference for {chrom}'
        left = np.searchsorted(positions, frame.start.to_numpy() - flank, side='left')
        right = np.searchsorted(positions, frame.end.to_numpy() + flank, side='left')
        distal[frame.index] = left == right
    return distal


def nearest_gap(a, b):
    """For every region of table a: bp to the nearest region of table b on its chromosome (negative = they overlap)."""
    gap = np.full(len(a), np.inf)
    for chrom, fa in a.groupby('chrom'):
        fb = b[b.chrom.eq(chrom)].sort_values('start')
        if not len(fb):
            continue
        bs = fb.start.to_numpy(); be = np.maximum.accumulate(fb.end.to_numpy())
        s = fa.start.to_numpy(); e = fa.end.to_numpy(); i = np.searchsorted(bs, s, side='right')
        left = np.where(i > 0, s - be[np.maximum(i - 1, 0)], np.inf)           # region of b starting at or before s
        right = np.where(i < len(bs), bs[np.minimum(i, len(bs) - 1)] - e, np.inf)
        gap[a.index.get_indexer(fa.index)] = np.minimum(left, right)
    return gap


def run(config):
    cfg = json.loads(config.read_text()); I, K, E = cfg['inputs'], cfg['classes'], cfg['expected']
    out = Path(cfg['output']); out.mkdir(parents=True, exist_ok=True); ev_dir = Path(I['events_dir'])
    assert sha(I['trainer_prepared']) == I['trainer_prepared_sha'] and sha(ev_dir / 'recount_train.npz') == I['recount_train_sha']
    assert sha(ev_dir / 'peaks_train.csv.gz') == I['peaks_train_sha'] and sha(I['gtf']) == I['gtf_sha']
    a = np.load(I['trainer_prepared']); fit, g = a['fit'], a['groups']
    ids = np.load(I['cell_ids'], allow_pickle=True)['cell_ids'].astype(str)
    np.testing.assert_array_equal(ids, a['cell_ids'].astype(str))                                    # known answer 1a
    m = pd.read_csv(ev_dir / 'peaks_train.csv.gz'); v = pd.read_csv(ev_dir / 'peaks_validation.csv.gz')
    assert len(m) == E['training_split_regions'] and len(v) == E['validation_split_regions']

    # known answer 2: the tables are the manifest's train and validation splits. Sealed rows are dropped on the next line.
    man = pd.read_csv(I['manifest'], usecols=['peak', 'chrom', 'start', 'end', 'window_id', 'cache_run', 'cache_row', 'genomic_split', 'eligible'])
    man = man[man.genomic_split.isin(['train', 'validation']) & man.cache_run.eq('da2_42') & man.eligible]
    keys = ['peak', 'chrom', 'start', 'end', 'cache_row', 'window_id']
    for split, table in [('train', m), ('validation', v)]:
        ref = man[man.genomic_split.eq(split)].sort_values('cache_row').reset_index(drop=True)
        pd.testing.assert_frame_equal(ref[keys], table[keys], check_dtype=False)
    del man
    panel_sha = hashlib.sha256('\n'.join(m.peak).encode()).hexdigest()

    Y = sparse.load_npz(ev_dir / 'recount_train.npz').tocsr()[fit].tocsc()                           # training nuclei only
    assert Y.shape == (len(fit), len(m))
    G = sparse.csr_matrix((np.ones(len(g)), (g, np.arange(len(g)))), shape=(32, len(g)))
    cols, train, inner, audit, sentinel = [a[k] for k in ['columns', 'train', 'inner', 'audit', 'sentinel']]
    assert np.array_equal(cols, np.unique(cols)) and cols.max() < len(m) and len(cols) == E['columns'] and len(train) == E['current']
    group_counts = (G @ Y[:, cols]).toarray()
    assert np.array_equal(group_counts.astype(np.float32), a['counts']), 'known answer 1b failed: the recount is not the matrix the trainer was prepared from'
    reads = np.asarray(Y.sum(0)).ravel().astype(np.int64); nuclei = np.asarray((Y > 0).sum(0)).ravel()
    events = np.asarray(sparse.load_npz(ev_dir / 'events_train.npz').tocsr()[fit].sum(0)).ravel().astype(np.int64)
    assert (events <= reads).all() and ((events > 0) == (reads > 0)).all()

    distal = tss_distal(m, I['gtf'], K['tss_flank'])
    assert int(distal.sum()) == E['distal'], ('known answer 3 failed', int(distal.sum()))
    inner_windows = m.window_id.iloc[inner].unique(); in_inner = m.window_id.isin(inner_windows).to_numpy()
    assert len(inner_windows) == E['inner_windows'] and not in_inner[train].any() and in_inner[sentinel].all() and distal[train].all()
    current = np.zeros(len(m), bool); current[train] = True
    covered = (reads >= K['min_reads']) & (nuclei >= K['min_nuclei']); outside = ~in_inner
    added = dict(A=np.flatnonzero(distal & covered & outside & ~current),
                 B=np.flatnonzero(distal & ~covered & (reads >= K['sparse_floor_reads']) & outside & ~current),
                 C=np.flatnonzero(~distal & covered & outside))
    used = np.r_[train, inner, sentinel]
    for k, ix in added.items():                                                                      # known answer 4
        assert len(ix) == E[k], ('class size differs from the pre-stated one', k, len(ix))
        assert not np.isin(ix, used).any() and not in_inner[ix].any() and ix.max() < len(m)
    assert len(np.unique(np.concatenate(list(added.values())))) == sum(map(len, added.values()))

    # known answer 5: leak checks against the validation (development) split
    planted = nearest_gap(v.iloc[:2000], v); assert (planted < 0).all(), 'the overlap detector does not fire on a planted overlap'
    validation_windows = set(v.window_id); leak = {}
    for k, ix in dict(current=train, **added).items():
        gap = nearest_gap(m.iloc[ix], v)
        leak[k] = dict(regions=len(ix), every_region_is_a_manifest_train_split_row=True,
                       overlapping_a_validation_region=int((gap < 0).sum()),
                       sharing_a_genome_window_with_a_validation_region=int(m.window_id.iloc[ix].isin(validation_windows).sum()),
                       nearest_validation_region_bp=float(gap.min()))
        assert leak[k]['overlapping_a_validation_region'] == 0 and leak[k]['sharing_a_genome_window_with_a_validation_region'] == 0

    def describe(ix):
        return dict(regions=len(ix), reads=int(reads[ix].sum()), median_reads=float(np.median(reads[ix])), min_reads=int(reads[ix].min()),
                    max_reads=int(reads[ix].max()), merged_events=int(events[ix].sum()), distal=int(distal[ix].sum()), audit_regions=int(np.isin(ix, audit).sum()),
                    already_a_count_column=int(np.isin(ix, cols).sum()))
    arms = {}
    for name, spec in cfg['arms'].items():
        ix = np.r_[train, added[spec['class']]] if spec['class'] != 'same' else train
        joint = 40 * 2 * len(train)                                                                   # presentations in the 40 joint passes
        arms[name] = dict(regions=len(ix), current=len(train), added=len(ix) - len(train), count_columns=len(np.union1d(cols, ix)),
                          new_count_columns=len(np.union1d(cols, ix)) - len(cols), reads=int(reads[ix].sum()),
                          share_of_reads_from_current=float(reads[train].sum() / reads[ix].sum()),
                          loss_scale_fragments=float(reads[ix].astype(np.float32).mean()), loss_scale_merged_events=float(events[ix].sum() / len(ix)),
                          looks_per_region_in_joint_passes=joint / len(ix),
                          baseline_pass_with_equal_looks_per_current_region=int(round(40 * len(train) / len(ix))))
    assert arms['regsame']['loss_scale_fragments'] == float(a['counts'][:, np.searchsorted(cols, train)].sum(0).mean())

    np.savez_compressed(out / 'regions.npz', prepared_sha=I['trainer_prepared_sha'], panel_sha=panel_sha, base_train=train, base_columns=cols,
                        **{'added_' + k: ix.astype(np.int64) for k, ix in added.items()})
    regions_sha = sha(out / 'regions.npz'); (out / 'configs').mkdir(exist_ok=True); written = {}
    for name, spec in cfg['arms'].items():
        for seed in cfg['seeds']:
            parent = Path(I['parent_configs']) / f"hound_arm_{cfg['parent_arm']}_seed{seed}.json"; c = json.loads(parent.read_text())
            assert c['seed'] == seed and c['scratch']['events'] and 'regions' not in c
            c['regions'] = dict(file=str(out / 'regions.npz'), sha=regions_sha, arm=spec['class'], **{k: cfg['rules'][k] for k in ['pass_length', 'loss_scale', 'added_ranking_weight']},
                                launcher=cfg['launcher'], parent_config=f"configs/{parent.name}", parent_config_sha=sha(parent),
                                note=f"{spec['meaning']}. Everything else is {parent.name}. See configs/hound_regions.json and scripts/802_hound_regions_prepare.py.")
            path = out / 'configs' / f'hound_arm_{name}_seed{seed}.json'; path.write_text(json.dumps(c, indent=1)); written[path.name] = sha(path)

    report = dict(status='passed', code=sha(__file__), config=sha(config), regions_file=str(out / 'regions.npz'), regions_sha=regions_sha, panel_sha=panel_sha,
                  nuclei_used=len(fit), heldout_nuclei_read=0, sealed_test_rows_used=0,
                  known_answers=dict(cell_order_equal=True, group_counts_equal_trainer_on_columns=len(cols), tables_equal_manifest_splits=True,
                                     distal=int(distal.sum()), class_sizes_equal_prestated=True, overlap_detector_fires_on_planted_case=int((planted < 0).sum())),
                  bookkeeping=dict(training_split_regions=len(m), in_inner_windows=int(in_inner.sum()), outside_inner_windows=int(outside.sum()),
                                   distal_outside_below_sparse_floor_not_tested=int((distal & outside & ~current & ~covered & (reads < K['sparse_floor_reads'])).sum()),
                                   near_start_outside_not_well_covered_not_tested=int((~distal & outside & ~covered).sum())),
                  classes=dict(current=describe(train), **{k: describe(ix) for k, ix in added.items()}), arms=arms, leak_checks=leak,
                  inputs={k: I[k] for k in I}, configs=written)
    (out / 'regions_report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(dict(arms={k: (r['regions'], r['added']) for k, r in arms.items()}, leak_checks=leak, regions_sha=regions_sha), indent=1))
    print('REGIONS_PREPARE_PASSED', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--config', type=Path, required=True)
    run(p.parse_args().config)

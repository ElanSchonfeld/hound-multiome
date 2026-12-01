"""Rebuild training windows, microstates and the stage-three nucleus partition for a selected RNA representation."""
from pathlib import Path
import argparse, gzip, hashlib, importlib.util, json, shutil, sys
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import hound_rebuild as HR
from hound_rank import dynamic_statistics


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / file); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def disjoint_states(h, libraries, n, seed):
    """412 lines 19-25, unchanged."""
    from sklearn.cluster import KMeans
    labels = np.empty(len(h), int); centers = []; offset = 0; libs = np.unique(libraries)
    for i, lib in enumerate(libs):
        ids = np.flatnonzero(libraries == lib); k = n // len(libs) + int(i < n % len(libs))
        km = KMeans(k, n_init=10, random_state=seed).fit(h[ids]); labels[ids] = km.labels_ + offset
        centers.extend(km.cluster_centers_); offset += k
    return labels, np.asarray(centers)


def split_reliability(G, g, yf, columns, E, seeds):
    """449 / 494 / 536 split-half microstate rate correlation, minimum over seeds."""
    group = sparse.csr_matrix((np.ones(len(g)), (g, np.arange(len(g)))), shape=(G, len(g))); corr = []
    for seed in seeds:
        rng = np.random.default_rng(seed); half = np.empty(len(g), int)
        for state in range(G):
            ids = rng.permutation(np.flatnonzero(g == state)); half[ids] = np.arange(len(ids)) % 2
        rates = []
        for h in (0, 1):
            gh = group.multiply((half == h)[None, :]); r = (gh @ yf[:, columns]).toarray() / np.asarray(gh @ E)[:, None]
            r /= np.maximum(r.mean(0), 1e-15); rates.append(r - 1)
        corr.append((rates[0] * rates[1]).mean(0) / np.sqrt(np.maximum((rates[0] ** 2).mean(0) * (rates[1] ** 2).mean(0), 1e-30)))
    return np.min(corr, axis=0), group


def run(cfg, programs, tmp):
    c = cfg['chain']; rec = {}
    H = HR.cells_and_h(cfg, 'original' if programs == 'original' else 'rebuild'); K = H['h'].shape[1] - 1
    m, pan = HR.panels(cfg); m = pan['train']; assert m.genomic_split.eq('train').all() and len(m) == 139936
    y = HR.counts(cfg, H['cells'], {'train': pan['train'], 'validation': pan['validation'].iloc[:0]})['train']
    fit = H['fit']; h = H['h']; libs = H['cells'].iloc[fit]['sample'].to_numpy(); yf = y[fit].astype(float).tocsc()
    gz = HR.at(cfg, 'gtf'); assert HR.sha(gz) == cfg['gtf_sha256']; gtf = Path(tmp) / 'gencode.vM25.annotation.gtf'
    if not gtf.exists():
        with gzip.open(gz, 'rb') as a, open(gtf, 'wb') as b: shutil.copyfileobj(a, b, 1 << 24)
    distal = module('tf348_835', '348_tf_conditioning_probe.py').tss_distal(m, gtf, c['tss_flank'])
    # ---- 412: dispersion over fit nuclei
    yr = yf.tocsr(); depth = np.asarray(yr.sum(1)).ravel(); count = np.asarray(yr.sum(0)).ravel(); p = count / depth.sum()
    positive = np.asarray((yr > 0).sum(0)).ravel()
    disp412 = (np.asarray(yr.power(2).T @ (1 / np.maximum(depth, 1))).ravel() / np.maximum(p, 1e-12) - count) / len(fit)
    # ---- 415: 40 microstates, reliability, specialist selection, held-out windows
    s = c['s415']; groups415, _ = disjoint_states(h[fit, :K], libs, s['microstates'], s['seed'])
    rng = np.random.default_rng(s['seed']); halves = np.empty(len(fit), int)
    for g_ in np.unique(groups415):
        ids = rng.permutation(np.flatnonzero(groups415 == g_)); halves[ids] = np.arange(len(ids)) % 2
    exposure = depth.copy()
    supported = distal & (count >= s['min_fit_counts']) & (positive >= s['min_positive_fit_cells'])
    Gh = [np.array([(groups415 == g_) & (halves == hf) for g_ in range(s['microstates'])], float) for hf in (0, 1)]
    Eh = [g_ @ exposure for g_ in Gh]; assert all((e > 0).all() for e in Eh)
    reliability415 = np.zeros(yr.shape[1]); signal = np.zeros(yr.shape[1])
    for j in range(0, yr.shape[1], 2048):
        rates = [np.asarray(g_ @ yr[:, j:j + 2048]) / e[:, None] for g_, e in zip(Gh, Eh)]
        u, v = [r - r.mean(0) for r in rates]; cov = (u * v).mean(0)
        reliability415[j:j + u.shape[1]] = cov / np.sqrt(np.maximum((u * u).mean(0) * (v * v).mean(0), 1e-30)); signal[j:j + u.shape[1]] = cov
    eligible = np.flatnonzero(supported & (reliability415 > .1) & (signal > 0))
    selected = eligible[np.argsort(-disp412[eligible], kind='stable')[:s['specialist_peaks']]]
    windows = m.iloc[selected].window_id.unique().copy(); rng.shuffle(windows)
    held = windows[:max(1, int(.1 * len(windows)))]
    inner415 = selected[np.isin(m.iloc[selected].window_id, held)]; train415 = selected[~np.isin(m.iloc[selected].window_id, held)]
    audit415 = train415[np.argsort(-reliability415[train415], kind='stable')[:1024]]
    rec['415'] = dict(selected=len(selected), training=len(train415), inner=len(inner415), supported=int(supported.sum()), minimum_group_cells=int(np.bincount(groups415).min()))
    w415 = set(m.iloc[inner415].window_id); isin415 = m.window_id.isin(w415).to_numpy()
    rec['count_split'] = dict(train_peaks=int((~isin415).sum()), inner_peaks=int(isin415.sum()))
    # ---- 443: 32 microstates, dynamic dispersion, train / inner
    s = c['s443']; g, _ = disjoint_states(h[fit, :K], libs, s['microstates'], s['seed'])
    G = np.eye(s['microstates'])[g].T; Y = np.asarray(G @ yr); Eg = G @ depth
    dispersion = dynamic_statistics(Y, Eg); support = distal & (Y.sum(0) >= s['min_fit_counts']) & (positive >= s['min_positive_fit_cells'])
    elig = support & (dispersion > s['minimum_excess_dispersion'])
    def top(mask, n):
        ids = np.flatnonzero(mask); return ids[np.argsort(-dispersion[ids], kind='stable')[:n]]
    train443 = top(elig & ~isin415, s['train_peaks']); inner = top(elig & isin415, s['inner_peaks'])
    assert not set(m.iloc[train443].window_id) & set(m.iloc[inner].window_id)
    rec['443'] = dict(train=len(train443), inner=len(inner), distal=int(distal.sum()), supported_distal=int(support.sum()), dynamic_eligible=int(elig.sum()),
                      available_training=int((elig & ~isin415).sum()), available_inner=int((elig & isin415).sum()),
                      minimum_selected_excess_dispersion=float(dispersion[np.r_[train443, inner]].min()), group_sizes=np.bincount(g).tolist())
    # ---- 449: reliability filter, sentinels, audit
    s = c['s449']; Gn = s['microstates']; iw = m.iloc[inner].window_id.unique(); outside = ~m.window_id.isin(iw).to_numpy()
    E = np.asarray(yr[:, outside].sum(1)).ravel(); cols443 = np.sort(np.r_[train443, inner])
    minimum, group = split_reliability(Gn, g, yr, cols443, E, s['reliability_seeds']); ix = np.searchsorted(cols443, train443)
    train449 = train443[minimum[ix] > s['minimum_split_correlation']][:s['maximum_train_peaks']]
    group_counts = (group @ yr).toarray(); group_exposure = np.asarray(group @ E)
    available = m.window_id.isin(iw).to_numpy() & ~np.isin(np.arange(len(m)), inner)
    flat = dynamic_statistics(group_counts, group_exposure) <= 0
    rng = np.random.default_rng(s['seed']); sentinel = []
    for mask in (~distal, distal & flat):
        pool = np.flatnonzero(available & mask & (group_counts.sum(0) >= 100))
        sentinel.extend(rng.choice(pool, min(len(pool), s['sentinel_peaks'] // 2), False))
    sentinel = np.sort(sentinel); assert len(sentinel) == s['sentinel_peaks']
    audit = np.random.default_rng(s['seed']).choice(train449, min(s['audit_peaks'], len(train449)), False)
    rec['449'] = dict(train=len(train449), inner=len(inner), previous_train=len(train443), sentinels=len(sentinel))
    # ---- 494: expanded train, columns, counts, reliability
    columns = np.sort(np.unique(np.r_[cols443, sentinel])); Ycol = (group @ yr[:, columns]).toarray().astype(np.float32)
    mn, _ = split_reliability(Gn, g, yr, columns, E, s['reliability_seeds'])
    rel494 = np.maximum(mn, 0).astype(np.float32); rel494[np.searchsorted(columns, sentinel)] = 0
    # ---- 536: the 2,560 new-QC fit nuclei
    q = c['s536']; s3 = np.load(HR.at(cfg, 'stage3_prepared'), allow_pickle=True)
    keep = pd.Index(H['ids']).isin(s3['cell_ids'].astype(str)); ids = np.flatnonzero(keep)
    assert (H['ids'][ids] == s3['cell_ids'].astype(str)).all(), 'stage-3 cohort order differs from the reference order'
    fit3 = np.flatnonzero(H['cells'].iloc[ids].split.eq('fit')); val3 = np.flatnonzero(H['cells'].iloc[ids].split.eq('validation'))
    assert len(fit3) == 2560 and len(val3) == 554 and (fit3 == s3['fit']).all() and (val3 == s3['val']).all()
    g3 = g[keep[fit]]; assert set(g3) == set(range(Gn))
    G3 = sparse.csr_matrix((np.ones(len(g3)), (g3, np.arange(len(g3)))), shape=(Gn, len(g3)))
    Y3 = y[ids[fit3]].tocsc(); e3 = np.asarray(Y3[:, np.flatnonzero(outside)].sum(1)).ravel(); ge3 = np.asarray(G3 @ e3)
    counts3 = (G3 @ Y3[:, columns]).toarray(); disp3 = dynamic_statistics(counts3, ge3)
    tr = np.searchsorted(columns, train443); pos3 = np.asarray((Y3[:, train443] > 0).sum(0)).ravel()
    sup3 = (counts3[:, tr].sum(0) >= q['minimum_counts']) & (pos3 >= q['minimum_cells']) & (disp3[tr] > 0); train = train443[sup3]
    mn3, _ = split_reliability(Gn, g3, Y3.tocsr(), columns, e3, q['reliability_seeds']); reliability = np.maximum(mn3, 0).astype(np.float32)
    rec['536'] = dict(fit_cells=len(fit3), validation_cells=len(val3), train_peaks=len(train), dropped_training_peaks=int((~sup3).sum()), microstate_sizes=np.bincount(g3).tolist())
    stage3 = dict(columns=columns, inner=inner, audit=audit, sentinel=sentinel, train=train, h=h[ids], cell_ids=H['ids'][ids], fit=fit3, val=val3, groups=g3,
                  group_exposure=ge3, counts=counts3.astype(np.float32), reliability=reliability, rna_mean=H['rna_mean'], rna_std=H['rna_std'],
                  cohort=np.asarray('new_qc'), qc_pass=np.ones(len(ids), bool), qc_sha=s3['qc_sha'], reference_cell_ids=H['ids'], reference_h=h, reference_fit=fit)
    count = dict(h=h, cell_ids=H['ids'], fit=fit, val=H['val'], groups=groups415, halves=halves, exposure=exposure, selected=selected, train=train415,
                 inner=inner415, audit=audit415, reliability=reliability415, dispersion=disp412)
    return rec, stage3, count, dict(K=K, programs=programs, usage=H['inputs'])


def known_answer(cfg, rec, stage3):
    k = cfg['known_answers']; checks = {}; ok = []
    for step, exp in k['records'].items():
        checks[step] = {}
        for key, v in exp.items():
            got = rec[step][key]; good = abs(got - v) < 1e-9 if isinstance(v, float) else got == v
            checks[step][key] = dict(got=got, expected=v, ok=bool(good)); ok.append(bool(good))
    old = np.load(HR.at(cfg, 'stage3_prepared'), allow_pickle=True); arrays = {}
    for key in ('train', 'inner', 'audit', 'sentinel', 'columns', 'groups', 'fit', 'val', 'cell_ids'):
        a, b = np.asarray(stage3[key]), np.asarray(old[key]); arrays[key] = bool(a.shape == b.shape and (a.astype(str) == b.astype(str)).all())
    for key in ('group_exposure', 'counts', 'reliability', 'h', 'reference_h', 'rna_mean', 'rna_std'):
        a, b = np.asarray(stage3[key], float), np.asarray(old[key], float); arrays[key] = bool(a.shape == b.shape and np.allclose(a, b, rtol=1e-6, atol=1e-6))
    checks['mouse_npz_arrays'] = arrays
    checks['passed'] = bool(all(ok) and all(arrays.values()))
    return checks


def main():
    a = argparse.ArgumentParser(); a.add_argument('--config', required=True); a.add_argument('--selection', required=True)
    a.add_argument('--programs', choices=['original', 'rebuild'], required=True); a.add_argument('--tmp', required=True); a = a.parse_args()
    cfg = HR.load_config(a.config); sel = json.loads(Path(a.selection).read_text())
    cfg['inputs'] = {**cfg['inputs'], **sel['inputs']}; cfg.update(chain=sel['chain'], known_answers=sel['known_answers'], gtf_sha256=sel['gtf_sha256'])
    out = HR.out_root(cfg, False) / 'selection' / ('october_replay_k27' if a.programs == 'original' else f"k{cfg['programs_k']}")
    if a.programs == 'rebuild':
        ka = json.loads((out.parent / 'october_replay_k27' / 'known_answer.json').read_text()); assert ka['passed'], 'the K = 27 replay did not reproduce October'
    rec, stage3, count, info = run(cfg, a.programs, a.tmp); out.mkdir(parents=True, exist_ok=True)
    print('835 RECORD', json.dumps(rec), flush=True)
    for name, arrays in (('stage3_prepared.npz', stage3), ('count_prepared.npz', count)):
        np.savez_compressed(out / f'{name}.pending.npz', **arrays); (out / f'{name}.pending.npz').replace(out / name)
    HR.save(dict(record=rec, info=info, code=HR.sha(__file__), stage3_sha256=HR.sha(out / 'stage3_prepared.npz'), count_sha256=HR.sha(out / 'count_prepared.npz')), out / 'complete.json')
    if a.programs == 'original':
        ka = known_answer(cfg, rec, stage3); HR.save(ka, out / 'known_answer.json'); print('835 KNOWN ANSWER', json.dumps(ka), flush=True)
        assert ka['passed'], 'the K = 27 replay does not reproduce October'
    print('835 DONE', out, flush=True)


if __name__ == '__main__':
    main()

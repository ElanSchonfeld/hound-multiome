"""Matched small Poisson bilinear probes on distal variable Fold-4 peaks."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA


def tss_distal(peaks, gtf, flank):
    tss = {}
    with open(gtf) as fh:
        for line in fh:
            if line.startswith('#'):
                continue
            x = line.split('\t')
            if x[2] == 'transcript':
                tss.setdefault(x[0], []).append(int(x[3])-1 if x[6]=='+' else int(x[4])-1)
    distal = np.ones(len(peaks), bool)
    for chrom, frame in peaks.groupby('chrom'):
        positions = np.unique(tss.get(chrom, []))
        assert len(positions), f'No TSS reference for {chrom}'
        # Any interval overlap with any transcript TSS +/-flank excludes the peak.
        left = np.searchsorted(positions, frame.start.to_numpy()-flank, side='left')
        right = np.searchsorted(positions, frame.end.to_numpy()+flank, side='left')
        distal[frame.index] = left == right
    return distal


def rna_tfs(d, path, candidates, min_fraction, dimensions):
    import hdf5plugin
    import anndata as ad
    a = ad.read_h5ad(path, backed='r')
    idx = a.obs_names.get_indexer(d['cells'].index); assert (idx >= 0).all()
    symbols = a.var.gene_symbol.astype(str).to_numpy()
    cols = np.flatnonzero(np.isin(symbols, candidates))
    order = np.argsort(idx)
    # Backed CSR supports row slicing; restrict columns before densification.
    Y = a.X[idx[order]][:, cols].toarray()[np.argsort(order)].astype(float)
    a.file.close()
    n = d['nfit']; frac = (Y[:n] > 0).mean(0)
    # The existing permitted-gene RNA library supplies the denominator, matching scHPF inputs.
    log = np.log1p(Y / d['cells'].rna_counts_permitted.to_numpy()[:, None] * 1e4)
    variance = log[:n].var(0)
    eligible = np.flatnonzero((frac >= min_fraction) & (variance > 1e-8))
    chosen = eligible[np.argsort(-variance[eligible], kind='stable')[:dimensions]]
    assert len(chosen) >= 5, 'Insufficient expressed TFs'
    table = pd.DataFrame(dict(gene=symbols[cols], fraction=frac, variance=variance, selected=np.isin(np.arange(len(cols)), chosen)))
    missing = sorted(set(candidates)-set(symbols))
    return log[:, chosen], table, missing


def run(d, out, D, *, candidates, min_fraction, dimensions, flank, hv_quantile, dna_components, seeds, penalty, max_iter, top):
    import torch
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root/'src'))
    from convex_head import ConvexHead, predict
    params = dict(candidates=candidates, min_fraction=min_fraction, dimensions=dimensions, flank=flank,
                  hv_quantile=hv_quantile, dna_components=dna_components, seeds=seeds, penalty=penalty, max_iter=max_iter, top=top)
    key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()+Path(__file__).read_bytes()).hexdigest()[:12]
    dest = out / ('tf_'+key); dest.mkdir(exist_ok=True)
    D['save_json'](params, dest/'parameters.json')
    tf, genes, missing = rna_tfs(d, D['GEN']/'pooled/counts.h5ad', candidates, min_fraction, dimensions)
    genes.to_csv(dest/'tf_genes.csv', index=False)
    n = d['nfit']; y = d['y']; peaks = d['peaks']
    distal = tss_distal(peaks, root/'data/reference/gencode.vM25.annotation.gtf', flank)
    # Pearson variance across fitting cells, computed sparsely, no validation counts.
    fit_y = y[:n].astype(float); depth = np.asarray(fit_y.sum(1)).ravel()
    p = np.asarray(fit_y.sum(0)).ravel()/depth.sum()
    weighted_square = np.asarray(fit_y.power(2).T @ (1/np.maximum(depth, 1))).ravel()
    dispersion = (weighted_square/np.maximum(p, 1e-12)-fit_y.sum(0).A1)/n
    windows = peaks.window_id.to_numpy(); unique = np.unique(windows)
    records, nominations, fits, split_records = [], [], [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        test_windows = rng.choice(unique, len(unique)//5, replace=False)
        train_window = ~np.isin(windows, test_windows)
        cutoff = np.quantile(dispersion[distal & train_window], hv_quantile)
        eligible = distal & (dispersion >= cutoff)
        train = np.flatnonzero(eligible & train_window); test = np.flatnonzero(eligible & ~train_window)
        assert not set(windows[train]) & set(windows[test])
        zfit = PCA(n_components=dna_components, random_state=seed, svd_solver='full').fit(d['z'][train])
        z = zfit.transform(d['z']); sd = z[train].std(0); z = (z-z[train].mean(0))/sd
        depth_rna = d['h'][:, -1:]
        arms = [('scHPF27', d['h'][:, :-1]), ('TF', tf), ('TF_permuted', tf[rng.permutation(len(tf))]), ('depth_only', np.empty((len(tf),0)))]
        for arm, rep in arms:
            h = np.column_stack([rep, depth_rna]); sd = h[:n].std(0); sd[sd < 1e-8] = 1
            h = (h-h[:n].mean(0))/sd
            head = ConvexHead(h[:n], np.zeros(n), [z[train]], y[:n][:,train], penalty=penalty)
            result = head.fit(max_iter=max_iter, gtol=1e-7)
            loss, gradient = head.objective(result.x)
            np.save(dest/f'{arm}_{seed}_theta.npy', result.x)
            fits.append(dict(seed=seed, arm=arm, dimensions=rep.shape[1], train_peaks=len(train), evaluation_peaks=len(test),
                             iterations=result.nit, converged=bool(result.success), max_gradient=float(abs(gradient).max()), loss=loss))
            print('TF probe fit', fits[-1], flush=True)
            for split, ids in [('fit', np.arange(n)), ('validation', np.arange(n,len(h)))]:
                Y = y[ids][:,test]
                P = predict(result.x,h.shape[1],z.shape[1],h[ids],np.zeros(len(ids)),z[test])
                names, G = D['groups'](d, ids)
                families = np.array([s.split(':')[0] for s in names])
                bulk, pred = (G@Y).toarray(), G@P
                # Same fixed unpooled readout in all arms avoids favoring family shrinkage.
                observed = np.log2(D['raw_rates'](bulk)); predicted = np.log2(D['raw_rates'](pred))
                for target in ('Calb1','Sox6'):
                    t = np.flatnonzero(families==target); o = np.flatnonzero(families!=target)
                    so, sp = D['score'](observed,t,o), D['score'](predicted,t,o)
                    picked = np.argsort(-sp,kind='stable')[:min(top,len(test))]
                    records.append(dict(seed=seed,arm=arm,split=split,target=target,peaks=len(test),
                                        specificity_r=D['corr'](so,sp),top_mean=float(so[picked].mean()),
                                        top_positive=float((so[picked]>0).mean()),nominated=len(picked)))
                    nominations.extend(dict(seed=seed,arm=arm,split=split,target=target,rank=rank+1,
                                             peak=peaks.peak.iloc[test[j]],observed=float(so[j]),predicted=float(sp[j])) for rank,j in enumerate(picked))
        split_records.extend(dict(seed=seed,peak=peaks.peak.iloc[i],role='train' if train_window[i] else 'evaluation',
                                  dispersion=dispersion[i],cutoff=cutoff) for i in np.r_[train,test])
    for name, rows in [('scores',records),('fits',fits),('nominations',nominations),('peak_splits',split_records)]:
        pd.DataFrame(rows).to_csv(dest/f'{name}.csv', index=False)
    D['save_json'](dict(missing_tf_genes=missing,selected_tf_genes=genes.loc[genes.selected,'gene'].tolist(),
                       distal_peaks=int(distal.sum()),normalization='TF log1p CP10k using permitted-gene totals; fit-only z-score; no imputation or batch correction.',
                       selection='Distal all-transcript TSS +/-2kb; Pearson-dispersion threshold trained on fit nuclei and train windows. Evaluation mask uses fit nuclei only.',
                       interpretation='Fold-4 internal window split and validation-cell probe, not new independent genomic validation. TFs missing from masked RNA are not restored.'),dest/'method.json')
    return dest, pd.DataFrame(records)

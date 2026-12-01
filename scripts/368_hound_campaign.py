"""Isolated HOUND audit, reference reproduction and bounded CPU diagnostics."""
from pathlib import Path
import argparse
import importlib.util
import json
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy import sparse
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from hound import (sha, save_json, Bilinear, ResidualHead, profile_loss,
                   validate_request, request_scores, distinguishability)
from convex_head import predict


def module(name):
    spec = importlib.util.spec_from_file_location('hound_'+name, ROOT/'scripts'/name)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


R = module('320_v2_rung0.py')
BASE = ROOT/'data/processed/baseline_v2'
BORZOI = BASE/'borzoi_v1'
V2 = BORZOI/'accessibility_genomic_v2'
GEN = BORZOI/'rna_genomic_v1'
DEFAULT_OUT = V2/'hound_v1'


def load(cfg):
    """Read shared sparse container, immediately restrict columns and cells.
    The source npz physically includes test entries, but no test outcomes are
    exposed, transformed, inspected or used in derived quantities.
    """
    portable = os.environ.get('HOUND_COLAB') == '1' and (ROOT/'colab_bundle_manifest.json').is_file()
    if not Path('/HOUND_DATA').is_dir() and not portable:
        raise RuntimeError('External data volume is not mounted')
    cells = pd.read_csv(GEN/'pooled/cells.csv', index_col=0)
    tier = pd.read_csv(R.DOUBLETS, sep='\t', index_col=0).tier.reindex(cells.index)
    assert tier.notna().all() and sha(R.DOUBLETS) == R.CFG['cells']['doublet_exclusion']['sha256']
    select = cells.split.isin(['fit', 'validation']) & ~tier.eq('genotype_supported')
    cells = cells.loc[select].copy()
    fit = np.flatnonzero(cells.split.eq('fit')); val = np.flatnonzero(cells.split.eq('validation'))
    assert (len(fit), len(val)) == (cfg['fit_cells'], cfg['validation_cells'])
    order = pd.read_csv(BASE/'da2_42/cells.csv', index_col=0).index
    rows = order.get_indexer(cells.index); assert (rows >= 0).all()
    manifest = pd.read_csv(GEN/'peak_manifest.csv.gz').query("cache_run == 'da2_42' and eligible").copy()
    m = {s: manifest.loc[manifest.genomic_split.eq(s)].sort_values('cache_row').reset_index(drop=True)
         for s in ('train', 'validation')}
    columns = np.concatenate([m[s].cache_row.to_numpy() for s in ('train', 'validation')])
    raw = sparse.load_npz(BASE/'da2_42/counts.npz').tocsc()[:, columns].tocsr()[rows]
    ntrain = len(m['train'])
    y = {'train': raw[:, :ntrain].tocsr(), 'validation': raw[:, ntrain:].tocsr()}; del raw
    usage = pd.read_csv(GEN/'pooled/schpf/usage.csv.gz', index_col=0).loc[cells.index].to_numpy(float)
    raw_h = np.c_[usage, np.log(cells.rna_counts_permitted.to_numpy(float))]
    h = (raw_h - raw_h[fit].mean(0)) / raw_h[fit].std(0)
    a = np.load(V2/'head_inputs/head_inputs.npz')
    np.testing.assert_allclose(h[fit], a['h'], rtol=1e-6, atol=1e-6)
    mean, std, P = [a[k] for k in ('whiten_mean', 'whiten_std', 'whiten_P')]
    ref = V2/cfg['reference']
    theta = np.load(ref/'adapted/theta.npy')
    assert sha(ref/'adapted/theta.npy') == json.loads((ref/'adapted/complete.json').read_text())['theta_sha256']
    np.testing.assert_allclose(theta, a['theta'], atol=0, rtol=0)
    def whiten(features):
        return ((np.asarray(features, dtype=np.float64)-mean)/std) @ P
    adapted = np.load(ref/'fold4_features.npy', mmap_mode='r')
    zval = np.empty((len(adapted), P.shape[1]), np.float64)
    for i in range(0, len(adapted), 512):
        zval[i:i+512] = whiten(adapted[i:i+512])
    # Historical dump intentionally mixes adapted theta with FROZEN z_fold4.
    # Verify the frozen cache separately and always recompute adapted projection.
    frozen = np.load(BORZOI/'features/da2_42.npy', mmap_mode='r')
    check_rows = np.arange(0, len(zval), 251)
    np.testing.assert_allclose(whiten(frozen[m['validation'].cache_row.to_numpy()[check_rows]]),
                               a['z_fold4'][check_rows], atol=1e-4, rtol=1e-4)
    return dict(cells=cells, fit=fit, val=val, h=h, y=y, m=m, theta=theta,
                zval=zval, whiten=whiten, reference=ref, raw_h=raw_h)


def metric(y, mu, block, draws, seed):
    """Reproduce 320's estimator without changing centering or thinning draws."""
    y = y.astype(np.int64).tocsr(); n = y.shape[0]
    rpb = np.bincount(block).astype(float); nblock = rpb*n
    T, p = R.margins(y.toarray())
    O = R.residuals(y.toarray(), T, p)
    P = R.residuals(mu, T, p, prediction=True)
    pb, pc = R.sums(O, P, block); del O, P
    hb = []
    for thin_seed in range(42, 52):
        half = y.copy(); half.data = np.random.default_rng(thin_seed).binomial(half.data, .5)
        aa = half.toarray(); bb = (y-half).toarray()
        A = R.residuals(aa, *R.margins(aa)); B = R.residuals(bb, *R.margins(bb))
        hb.append(R.sums(A, B, block)[0]); del A, B, aa, bb
    hb = np.stack(hb)
    half_r = float(R.r_from(hb.sum(1), nblock.sum()).mean())
    ceiling = float(R.ceiling_of(half_r))
    r = float(R.r_from(pb.sum(0), nblock.sum()))
    rng = np.random.default_rng(seed); nb = len(rpb)
    wb = np.stack([np.bincount(rng.integers(nb, size=nb), minlength=nb) for _ in range(draws)]).astype(float)
    cb = R.ceiling_of(np.mean([R.r_from(wb@b, wb@nblock) for b in hb], 0))
    fractions = R.r_from(wb@pb, wb@nblock)/cb
    nll = (mu.sum()-y.multiply(np.log(mu)).sum())/mu.size
    # Uncentered pooled abundance readout 322; denominator computed independently.
    obs_mean = np.log1p(np.asarray(y.sum(0)).ravel()/y.sum()*1e6)
    pred_mean = np.log1p(mu.sum(0)/mu.sum()*1e6)
    seq_half = []
    for thin_seed in range(42, 52):
        a = y.copy(); a.data = np.random.default_rng(thin_seed).binomial(a.data, .5)
        x, z = np.asarray(a.sum(0)).ravel(), np.asarray((y-a).sum(0)).ravel()
        seq_half.append(np.corrcoef(np.log1p(x/x.sum()*1e6), np.log1p(z/z.sum()*1e6))[0, 1])
    seq_ceiling = float(R.ceiling_of(np.mean(seq_half)))
    seq_r = float(np.corrcoef(obs_mean, pred_mean)[0, 1])
    return dict(pooled_r=r, thinning_half_r=half_r, ceiling=ceiling, pooled_r_fraction=r/ceiling,
                fraction_block_ci=np.quantile(fractions, [.025, .975]).tolist(),
                count_ratio=float(mu.sum()/y.sum()), poisson_nll=float(nll),
                sequence_only_r=seq_r, sequence_only_ceiling=seq_ceiling, sequence_only_fraction=seq_r/seq_ceiling,
                n_cells=n, n_regions=y.shape[1], bootstrap_draws=draws), fractions


def predict_panel(d, ids, columns, theta=None, z=None):
    return predict(d['theta'] if theta is None else theta, 28, 256, d['h'][ids],
                   np.zeros(len(ids)), d['zval'][columns] if z is None else z)


def reproduce(d, cfg, out):
    output = out/'baseline_metrics.json'
    if output.exists():
        return json.loads(output.read_text())
    start = time.monotonic(); results = {}
    _, block = np.unique(d['m']['validation'].window_id, return_inverse=True)
    expected = pd.read_csv(V2/'step3_trunk/primary_pairs.csv')
    for split, ids in [('fit', d['fit']), ('validation', d['val'])]:
        mu = predict_panel(d, ids, np.arange(len(block)))
        result, _ = metric(d['y']['validation'][ids], mu, block, cfg['bootstrap_draws'], cfg['seed'])
        old = expected.query("arm == 'tower_18746' and reference == 'schpf'")
        old = float(old.loc[old.evaluation.eq(split+'_x_fold4'), 'pooled_r_fraction'].iloc[0])
        result['saved_pooled_r_fraction'] = old
        result['absolute_reproduction_error'] = abs(result['pooled_r_fraction']-old)
        assert result['absolute_reproduction_error'] < 1e-7
        results[split] = result
        print('reproduced', split, result, flush=True)
        del mu
    results.update(reference=cfg['reference'], seconds=time.monotonic()-start,
                   device='cpu', fold3_evaluated=False, raw_trunk_forward_rerun=False,
                   scope='checkpoint head plus checkpoint-specific saved fold4 features; trunk extraction not rerun')
    save_json(results, output)
    return results


def make_requests(d, quantiles):
    """Diagnostic definitions from fitting RNA only. No Anxa1 or subtype claim."""
    h = d['h'][:, 0]; cuts = np.quantile(h[d['fit']], quantiles)
    records = []
    for name, target, off in [
        ('factor_0_high_vs_low', h >= cuts[3], h <= cuts[0]),
        ('factor_0_middle_vs_extremes', (h >= cuts[1]) & (h <= cuts[2]), (h <= cuts[0]) | (h >= cuts[3]))]:
        request = dict(name=name, cell_ids=d['cells'].index.astype(str).tolist(),
            target=target.astype(float).tolist(), off_target=off.astype(float).tolist(),
            allowed=np.zeros(len(h), bool).tolist(), uncertain=(~(target|off)).tolist(),
            provenance=dict(source='fixed consensus scHPF factor column 0', cuts=cuts.tolist(),
                fitting='RNA fitting cells only; quantile boundaries frozen before ATAC scoring',
                interpretation='label-free diagnostic request, not an established biological target'),
            off_target_universe='explicit opposite RNA-factor states within retained DA2/DA3 nuclei; non-DA brain unmeasured')
        validate_request(request, request['cell_ids']); records.append(request)
    return records


def subset_request(request, ids):
    return {**request, **{k: [request[k][int(i)] for i in ids]
            for k in ('cell_ids', 'target', 'off_target', 'allowed', 'uncertain')}}


def free_coefficients(d, cfg, out):
    """Familiar development loci, disjoint cells. This is not sequence prediction."""
    if (out/'free_metrics.json').exists():
        return json.loads((out/'free_metrics.json').read_text())
    rng = np.random.default_rng(cfg['seed'])
    # Uniform genomic-block sampling without reading development ATAC for selection.
    m = d['m']['validation']; blocks = m.window_id.unique()
    chosen = rng.choice(blocks, min(cfg['free_development_peaks'], len(blocks)), replace=False)
    columns = np.sort([int(rng.choice(np.flatnonzero(m.window_id.eq(b)))) for b in chosen])
    m.iloc[columns].to_csv(out/'free_panel.csv', index=False)
    fit, val = d['fit'], d['val']
    h = torch.tensor(d['h'], dtype=torch.float32)
    y = torch.tensor(d['y']['validation'][fit][:, columns].toarray(), dtype=torch.float32)
    z = d['zval'][columns]; th = d['theta']; k, f = 28, 256
    w0 = th[1:1+k, None] + th[1+k+f:].reshape(k, f) @ z.T / np.sqrt(k)
    b0 = th[0] + z @ th[1+k:1+k+f]
    w = torch.nn.Parameter(torch.tensor(w0, dtype=torch.float32)); b = torch.nn.Parameter(torch.tensor(b0, dtype=torch.float32))
    opt = torch.optim.Adam([w, b], lr=cfg.get('free_learning_rate', .02)); started = time.monotonic()
    # Shrink to constant slopes, not to the reference prediction; intercept unpenalized.
    for step in range(cfg['free_updates']):
        opt.zero_grad(); eta = h[fit]@w+b
        loss = profile_loss(eta, y) + cfg['free_l2'] * w.square().mean()
        loss.backward(); opt.step()
    torch.save(dict(w=w.detach(), b=b.detach(), optimizer=opt.state_dict(), steps=cfg['free_updates'],
                    config=cfg, columns=columns), out/'free_coefficients.pt')
    _, block = np.unique(m.iloc[columns].window_id, return_inverse=True)
    results = {}
    mu_all = torch.exp((h@w+b).clamp(-18, 12)).detach().numpy().astype(float)
    for label, ids in [('validation', val)] + [('validation_'+lib, val[d['cells'].iloc[val]['sample'].eq(lib).to_numpy()]) for lib in ['da2', 'da3']]:
        base = predict_panel(d, ids, columns)
        # Same cell/peak bootstrap draws, so paired difference is meaningful.
        ref, rb = metric(d['y']['validation'][ids][:, columns], base, block, cfg['bootstrap_draws'], cfg['seed'])
        new, nb = metric(d['y']['validation'][ids][:, columns], mu_all[ids], block, cfg['bootstrap_draws'], cfg['seed'])
        results[label] = dict(reference=ref, free=new, paired_fraction_ci=np.quantile(nb-rb, [.025, .975]).tolist())
    results.update(seconds=time.monotonic()-started, seed=cfg['seed'], peaks=len(columns), fit_cells=len(fit),
                   scope='free per-peak coefficients fit to fold4 fit-cell ATAC; no development labels enter sequence training',
                   converged=False, convergence_note='fixed update diagnostic; not a biological ceiling')
    save_json(results, out/'free_metrics.json')
    return results


def frozen_panel(d, cfg, out):
    """Training-only abundance/variation strata; promoter balance is not yet included."""
    m = d['m']['train']; y = d['y']['train'][d['fit']]
    total = np.asarray(y.sum(0)).ravel()
    sq = np.asarray(y.power(2).sum(0)).ravel()
    variation = sq/np.maximum(total, 1)
    # Strata use fitting observations at TRAIN loci only.
    abundance = pd.qcut(pd.Series(total).rank(method='first'), 4, labels=False).to_numpy()
    variable = pd.qcut(pd.Series(variation).rank(method='first'), 2, labels=False).to_numpy()
    strata = abundance*2+variable
    rng = np.random.default_rng(cfg['seed']); columns=[]
    for group in np.unique(strata):
        pool = np.flatnonzero(strata == group)
        columns.extend(rng.choice(pool, min(len(pool), cfg['pilot_train_peaks']//len(np.unique(strata))), False))
    columns = np.sort(columns)
    manifest = m.iloc[columns].copy(); manifest['abundance_stratum']=abundance[columns]; manifest['variation_stratum']=variable[columns]
    manifest.to_csv(out/'training_panel.csv', index=False)
    return columns


def head_pilot(d, cfg, out):
    """Matched 2x2 on original frozen features. Adopted-trunk train features need extraction first."""
    if (out/'head_pilot.json').exists(): return json.loads((out/'head_pilot.json').read_text())
    columns = frozen_panel(d, cfg, out)
    features = np.load(BORZOI/'features/da2_42.npy', mmap_mode='r')
    z = torch.tensor(d['whiten'](features[d['m']['train'].cache_row.to_numpy()[columns]]), dtype=torch.float32)
    # Untouched fold4 block subset for bounded CPU diagnostics; historical fold4 is not a new final test.
    rng = np.random.default_rng(cfg['seed']+1)
    vc = np.sort(rng.choice(len(d['zval']), cfg['free_development_peaks'], False))
    zv = torch.tensor(d['whiten'](features[d['m']['validation'].cache_row.to_numpy()[vc]]), dtype=torch.float32)
    fit, val = d['fit'], d['val']; h = torch.tensor(d['h'], dtype=torch.float32)
    y = torch.tensor(d['y']['train'][fit][:, columns].toarray(), dtype=torch.float32)
    rel = y.sum(0)/(y.sum(0)+cfg['reliability_half_count'])
    theta = np.load(V2/'rung0/schpf/theta.npy')
    _, block = np.unique(d['m']['validation'].iloc[vc].window_id, return_inverse=True)
    batches = [np.random.default_rng(cfg['seed']+i).choice(len(columns), cfg['peak_batch'], False) for i in range(cfg['updates'])]
    results = {}; bootstrap = {}
    for nonlinear in (False, True):
        for lam in (1., cfg['profile_weight']):
            torch.manual_seed(cfg['seed'])
            name = ('residual' if nonlinear else 'bilinear')+'_lambda'+str(int(lam))
            model = Bilinear(theta, 28, 256)
            if nonlinear: model = ResidualHead(model, 256, cfg['head_width'])
            with torch.no_grad():
                error = float((model(h[fit[:16]], z[:8])-Bilinear(theta,28,256)(h[fit[:16]],z[:8])).abs().max())
            assert error == 0
            opt = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
            checkpoint = out/(name+'.pt'); start=0
            if checkpoint.exists():
                ck = torch.load(checkpoint, weights_only=False); assert ck['config']==cfg
                model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); start=ck['step']
            started = time.monotonic()
            for step in range(start, cfg['updates']):
                c = batches[step]; opt.zero_grad()
                loss = profile_loss(model(h[fit],z[c]), y[:,c], lam, rel[c])
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step()
                if (step+1)%50 == 0 or step+1 == cfg['updates']:
                    tmp=checkpoint.with_suffix('.pending.pt')
                    torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step+1,config=cfg),tmp);tmp.replace(checkpoint)
            with torch.no_grad():
                pred = np.concatenate([model(h[val],zv[i:i+16]).clamp(-18,12).exp().numpy() for i in range(0,len(vc),16)],1).astype(float)
            score, draws = metric(d['y']['validation'][val][:,vc],pred,block,cfg['bootstrap_draws'],cfg['seed'])
            bootstrap[name] = draws
            results[name] = dict(**score,seconds=time.monotonic()-started,updates=cfg['updates'],
                 cell_peak_examples=cfg['updates']*cfg['peak_batch']*len(fit),parameters=sum(p.numel() for p in model.parameters()),
                 initialization_max_error=error, checkpoint=checkpoint.name)
            print('head pilot',name,score['pooled_r_fraction'],flush=True)
    base = bootstrap['bilinear_lambda1']
    for name in bootstrap:
        results[name]['paired_fraction_ci_vs_continuation']=np.quantile(bootstrap[name]-base,[.025,.975]).tolist()
    results['scope']='frozen ORIGINAL Borzoi features and rung0 start; matched examples/updates, wall time reported; not an adapted-trunk result'
    save_json(results,out/'head_pilot.json'); return results


def population_reports(d, cfg, out):
    requests = make_requests(d, cfg.get('population_quantiles', [.2,.4,.6,.8])); save_json(requests, out/'population_requests.json')
    reports={}; candidates=[]; frontiers=[]
    m=d['m']['validation']; fit,val=d['fit'],d['val']
    # Raw predicted counts, standardized by a TRAIN-region fragment proxy, never by fold4 totals.
    exposure=np.asarray(d['y']['train'].sum(1)).ravel().astype(float)
    exposure/=np.median(exposure[fit])
    mu=np.vstack([predict_panel(d, np.arange(i,min(i+128,len(d['cells']))), np.arange(len(m))).astype(np.float32)
                  for i in range(0,len(d['cells']),128)])
    standardized=mu/exposure[:,None]
    Yfit=d['y']['validation'][fit];Yval=d['y']['validation'][val]
    for req in requests:
        rf,rv=subset_request(req,fit),subset_request(req,val)
        reports[req['name']]=distinguishability(d['h'],req,seed=cfg['seed'])
        reports[req['name']]['representation']='all 27 scHPF factors plus the preserved RNA-depth coordinate'
        reports[req['name']]['candidate_score_scope']='candidate rates additionally divide by training-region exposure; certificate applies at common external exposure, not that cell-specific division'
        pred=request_scores(standardized[fit],rf,cfg['thresholds'],cfg.get('off_target_tail_quantile',.9))
        scores=pred['utility']; selected=np.argsort(-scores,kind='stable')[:20]
        tf,of=np.array(rf['target']),np.array(rf['off_target'])
        tv,ov=np.array(rv['target']),np.array(rv['off_target'])
        # Conventional observed contrast shortlist from fitting cells, confirmed on validation cells.
        obs_target=np.asarray(tf@Yfit).ravel()/(tf@exposure[fit])
        obs_off=np.asarray(of@Yfit).ravel()/(of@exposure[fit])
        observed_order=np.argsort(-(obs_target-obs_off))[:20]
        for source,chosen in [('model',selected),('conventional_fit_count_difference',observed_order)]:
            for rank,c in enumerate(chosen):
                vtarget=float(tv@Yval[:,c].toarray().ravel());voff=float(ov@Yval[:,c].toarray().ravel())
                row=dict(request=req['name'],source=source,rank=rank+1,peak=m.iloc[c].peak,chrom=m.iloc[c].chrom,
                    start=int(m.iloc[c].start),end=int(m.iloc[c].end),assembly='mm10',window_id=m.iloc[c].window_id,
                    target_rate=float(pred['target_rate'][c]),off_target_rate=float(pred['off_target_rate'][c]),
                    off_target_tail=float(pred['off_target_tail'][c]),fit_observed_difference=float(obs_target[c]-obs_off[c]),
                    validation_target_counts=vtarget,validation_off_target_counts=voff,
                    validation_target_rate=vtarget/(tv@exposure[val]),validation_off_target_rate=voff/(ov@exposure[val]),
                    off_target_universe=req['off_target_universe'],endpoint='endogenous accessibility; reporter/AAV unvalidated',
                    observed_support='descriptive disjoint-cell confirmation, not multiplicity-adjusted discovery',
                    exposure='train-region fragment total / fitting median; proxy may contain biology')
                candidates.append(row)
        for f in pred['frontier']:
            for c in selected:
                frontiers.append(dict(request=req['name'],peak=m.iloc[c].peak,threshold=f['threshold'],
                                      coverage=float(f['coverage'][c]),leakage=float(f['leakage'][c])))
    pd.DataFrame(candidates).to_csv(out/'natural_candidates.csv',index=False)
    pd.DataFrame(frontiers).to_csv(out/'coverage_leakage.csv',index=False)
    save_json(reports,out/'distinguishability.json')
    del mu, standardized
    return reports


def run(cfg, out, stage):
    torch.set_num_threads(2)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    sources=[Path(__file__),ROOT/'src/hound.py',ROOT/'src/convex_head.py',ROOT/'scripts/320_v2_rung0.py',ROOT/'scripts/209_genomic_accessibility_heads.py']
    identity=dict(config=cfg,sources={p.name:sha(p) for p in sources},
        inputs={str(p.relative_to(ROOT)):sha(p) for p in [BASE/'da2_42/counts.npz',BORZOI/'features/da2_42.npy',
            V2/'rung0/schpf/theta.npy',GEN/'peak_manifest.csv.gz',GEN/'pooled/cells.csv',
            GEN/'pooled/schpf/usage.csv.gz',V2/'head_inputs/head_inputs.npz',V2/cfg['reference']/'state.pt',
            V2/cfg['reference']/'adapted/theta.npy',V2/cfg['reference']/'fold4_features.npy']})
    path=out/'manifest.json'
    if path.exists():
        old=json.loads(path.read_text());assert old==identity,'Inputs/config/code changed: use a new output directory'
    else:save_json(identity,path)
    d=load(cfg)
    if stage in ('baseline','all'):reproduce(d,cfg,out)
    if stage in ('free','all'):free_coefficients(d,cfg,out)
    if stage in ('heads','all'):head_pilot(d,cfg,out)
    if stage in ('populations','all'):population_reports(d,cfg,out)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=ROOT/'configs/hound_v1.json')
    p.add_argument('--out',type=Path,default=DEFAULT_OUT)
    p.add_argument('--stage',choices=['all','baseline','free','heads','populations'],default='all')
    args=p.parse_args();run(json.loads(args.config.read_text()),args.out,args.stage)

"""Fit native cNMF and a documented adaptation of Sims consensus scHPF."""
from pathlib import Path
import argparse,copy,hashlib,json,random,time,ast,importlib.metadata
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn import neighbors,metrics
import igraph as ig
import joblib,schpf,cnmf
from cnmf.cnmf import cNMF,load_df_from_npz

ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'data/processed/baseline_v2'
OUT=BASE/'borzoi_v1/rna_programs_v1';CFG=json.loads((ROOT/'configs/rna_programs_v1.json').read_text())


def save(value,path):
    tmp=path.with_suffix('.pending.json');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def status(**record):save({**record,'updated_unix':time.time()},OUT/'status.json')


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def prepare(run,dest,probe=False):
    dest.mkdir(parents=True,exist_ok=True)
    source=ROOT/'data/processed/da23_v1/da23_selected_v2/rna_counts.h5ad'
    provenance={'raw_counts_sha256':sha(source),'cells_sha256':sha(BASE/run/'cells.csv'),
        'config':CFG,'probe':probe,'versions':{p:importlib.metadata.version(p) for p in ['cnmf','schpf','numpy','scipy','scikit-learn','scanpy','numba','igraph']}}
    if (dest/'input_provenance.json').exists():assert json.loads((dest/'input_provenance.json').read_text())==provenance
    else:save(provenance,dest/'input_provenance.json')
    if (dest/'counts.h5ad').exists():return ad.read_h5ad(dest/'counts.h5ad')
    cells=pd.read_csv(BASE/run/'cells.csv',index_col=0)
    raw=ad.read_h5ad(source,backed='r')
    a=raw[cells.index].to_memory();raw.file.close();a.obs=cells
    a.X=sparse.csr_matrix(a.X);assert np.all(a.X.data>=0) and np.all(a.X.data==np.floor(a.X.data))
    np.testing.assert_allclose(np.asarray(a.X.sum(1)).ravel(),cells.rna_counts_model.to_numpy(),rtol=0,atol=0)
    fit=np.flatnonzero(a.obs.split.eq('fit'))
    if probe:
        rng=np.random.default_rng(42)
        rows=np.concatenate([rng.choice(fit,min(400,len(fit)),replace=False),rng.choice(np.flatnonzero(a.obs.split.eq('validation')),80,replace=False)])
        a=a[rows].copy();fit=np.flatnonzero(a.obs.split.eq('fit'))
    keep=np.asarray((a.X[fit]>0).sum(0)).ravel()>=max(3,int(np.ceil(len(fit)*CFG['minimum_fitting_detection_fraction'])))
    a=a[:,keep].copy()
    if probe:
        ranked=pd.read_csv(BASE/run/'features.csv').feature
        a=a[:,[g for g in ranked if g in a.var_names][:1000]].copy()
    assert np.all(np.asarray(a.X.sum(1)).ravel()>0)
    a.write_h5ad(dest/'counts.h5ad');a.obs.to_csv(dest/'cells.csv')
    save({'run':run,'probe':probe,'cells':a.n_obs,'genes':a.n_vars,'raw_integer_counts':True,
        'filter':'Detected in >=1% fitting cells, minimum 3 cells; no label/ATAC selection.'},dest/'data.json')
    return a


def seeds(n):
    return [42,123,2026]+np.random.default_rng(42).integers(3000,2**31-1,size=max(0,n-3)).tolist()


def consensus_hpf(models,x,val,dest,min_support,max_iter):
    # Follow the pinned Sims wrapper: CV-selected genes, correlation distance,
    # Jaccard kNN graph, Walktrap optimum+2, median Gamma parameters, refinement.
    # Compatibility fixes: sparse .A -> .toarray; keep actual cluster labels,
    # not positions in an unsorted value_counts vector; bound valid cut counts.
    source=ROOT/'vendor/gene_programs/consensus_scHPF_wrapper_scHPF_consensus.py'
    tree=ast.parse(source.read_text());functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['get_param_dfs','get_spectra','get_genescore_spectra','refit_local_params']]
    namespace=dict(np=np,pd=pd,schpf=schpf)
    exec(compile(ast.Module(body=functions,type_ignores=[]),str(source),'exec'),namespace)
    gs=namespace['get_genescore_spectra'](models);cv=gs.std()/gs.mean()
    gs=gs.loc[:,cv.nlargest(min(1000,len(cv))).index]
    distance=np.clip(1-gs.T.corr().to_numpy(),0,2);np.fill_diagonal(distance,0)
    assert np.isfinite(distance).all()
    nn=min(len(gs)-1,max(5,int(.25*len(models))))
    binary=neighbors.kneighbors_graph(distance,nn,metric='precomputed').tocsr()
    edges=[];weights=[]
    for i,j in zip(*binary.nonzero()):
        left=binary.indices[binary.indptr[i]:binary.indptr[i+1]];right=binary.indices[binary.indptr[j]:binary.indptr[j+1]]
        shared=len(np.intersect1d(left,right));weight=shared/(len(left)+len(right)-shared)
        if weight>0:edges.append((int(i),int(j)));weights.append(weight)
    ig.set_random_number_generator(random.Random(42))
    graph=ig.Graph(n=len(gs),edges=edges,directed=False);walk=graph.community_walktrap(weights=weights,steps=4)
    count=min(len(gs),walk.optimal_count+2);labels=pd.Series(walk.as_clustering(count).membership,index=gs.index)
    support=labels.value_counts().sort_index();keep=support[support>=min_support].index.tolist()
    assert keep,'No factor clusters meet restart support; inspect rather than relax silently'
    eta_shape,eta_rate,beta_shape,beta_rate=namespace['get_spectra'](models)
    global_params=(eta_shape.median().to_numpy(),eta_rate.median().to_numpy(),beta_shape.groupby(labels).median().loc[keep],beta_rate.groupby(labels).median().loc[keep])
    np.random.seed(42)
    model=namespace['refit_local_params'](x,global_params,len(keep),bp=models[0].bp,dp=models[0].dp,
        project_kw={'max_iter':1,'verbose':False})
    # The upstream "test" argument is ONLY within-animal validation here.
    validation_loss=schpf.loss.projection_loss_function(schpf.loss.mean_negative_pois_llh,val,model.nfactors,
        proj_kwargs={'reinit':False,'verbose':False})
    model.fit(x,loss_function=validation_loss,reinit=False,verbose=False,max_iter=max_iter)
    pd.DataFrame({'factor':labels.index,'cluster':labels.to_numpy(),'retained':labels.isin(keep).to_numpy()}).to_csv(dest/'consensus_membership.csv',index=False)
    support.rename('restart_factors').to_csv(dest/'consensus_support.csv')
    save({'walktrap_optimal_clusters':walk.optimal_count,'cut_clusters':count,'retained_clusters':keep,
        'minimum_support':min_support,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'adaptations':['Modern sparse API','Actual cluster IDs used for support filtering','Bounded valid Walktrap cut','seed 42','Validation replaces wrapper test input']},dest/'consensus_decisions.json')
    return model


def fit_hpf(a,dest,probe=False):
    dest.mkdir(parents=True,exist_ok=True);fit=a.obs.split.eq('fit').to_numpy();val=a.obs.split.eq('validation').to_numpy()
    x=a.X[fit].tocoo();v=a.X[val].tocoo();models=[];records=[]
    ks=[8] if probe else CFG['k_grid'];n=5 if probe else CFG['restarts']
    for k in ks:
        candidates=[]
        for seed in seeds(n):
            path=dest/f'k{k}_seed{seed}.joblib';started=time.monotonic()
            if path.exists():m=joblib.load(path)
            else:
                np.random.seed(seed);m=schpf.scHPF(k,max_iter=40 if probe else CFG['schpf_max_iter'],min_iter=10,check_freq=5,verbose=False)
                m.fit(x);joblib.dump(m,path)
            m.name=f'k{k}_seed{seed}';candidates.append(m)
            records.append(dict(k=k,seed=seed,loss=float(m.loss[-1]),loss_checks=len(m.loss),seconds=time.monotonic()-started))
            status(stage='schpf_restarts',run=dest.parent.name,probe=probe,k=k,seed=seed,completed=len(records))
            pd.DataFrame(records).to_csv(dest/'restarts.csv',index=False)
        models.extend(sorted(candidates,key=lambda m:m.loss[-1])[:CFG['schpf_top_models_per_k']])
    model=consensus_hpf(models,x,v,dest,3 if probe else CFG['schpf_minimum_cluster_size'],20 if probe else CFG['schpf_consensus_refinement_iterations'])
    joblib.dump(model,dest/'consensus.joblib');before=[p.copy() for p in [model.beta.vi_shape,model.beta.vi_rate,model.eta.vi_shape,model.eta.vi_rate]]
    np.random.seed(42);projected=model.project(a.X.tocoo(),recalc_bp=False,replace=False,max_iter=50,verbose=False)
    for before_array,after in zip(before,[projected.beta.vi_shape,projected.beta.vi_rate,projected.eta.vi_shape,projected.eta.vi_rate]):np.testing.assert_array_equal(before_array,after)
    pd.DataFrame(projected.cell_score(),index=a.obs_names).to_csv(dest/'usage.csv.gz')
    pd.DataFrame(model.gene_score(),index=a.var_names).to_csv(dest/'gene_scores.csv.gz')
    save({'method':'consensus_scHPF','factors':model.nfactors,'cells':a.n_obs,'genes':a.n_vars,'projection_gene_parameters_unchanged':True,
          'convergence_loss':'Mean Poisson NLL over nonzero entries, native scHPF; not comparable to cNMF error.'},dest/'complete.json')


def fit_cnmf(a,dest,probe=False):
    dest.mkdir(parents=True,exist_ok=True);fit=a.obs.split.eq('fit').to_numpy();training=a[fit].copy()
    training.write_h5ad(dest/'fitting_counts.h5ad');obj=cNMF(output_dir=str(dest),name='native')
    ks=[8] if probe else CFG['k_grid']
    if not Path(obj.paths['nmf_run_parameters']).exists():
        obj.prepare(str(dest/'fitting_counts.h5ad'),components=ks,n_iter=5 if probe else CFG['restarts'],seed=42,
            num_highvar_genes=min(a.n_vars,500 if probe else CFG['cnmf_hvgs']),max_NMF_iter=200 if probe else CFG['cnmf_max_iter'])
    obj.factorize(worker_i=0,total_workers=1,skip_completed_runs=True);obj.combine()
    # Native fitting TPM and fitting TPM SD are reused for all held-out cells.
    tpm=a.copy();totals=np.asarray(tpm.X.sum(1)).ravel();tpm.X=sparse.diags(1e6/totals)@tpm.X
    tpm.var_names=a.var_names;hvgs=Path(obj.paths['nmf_genes_list']).read_text().splitlines()
    stats=load_df_from_npz(obj.paths['tpm_stats'])
    for k in ks:
        threshold=2. if probe else CFG['cnmf_density_threshold']
        obj.consensus(k,density_threshold=threshold,show_clustering=False,build_ref=False)
        _,gene_scores,spectra,_=obj.load_results(K=k,density_threshold=threshold)
        # cNMF 1.7.1 returns genes x programs despite the API docstring's orientation.
        assert spectra.index.tolist()==a.var_names.tolist();spectra=spectra.T
        sd=stats.loc[hvgs,'__std'].to_numpy();assert np.all(sd>0)
        query=tpm[:,hvgs].X@sparse.diags(1/sd)
        fixed=spectra.loc[:,hvgs].to_numpy()/sd
        before=fixed.copy();usage=obj.refit_usage(query,fixed);np.testing.assert_array_equal(before,fixed)
        pd.DataFrame(usage,index=a.obs_names,columns=spectra.index).to_csv(dest/f'usage_k{k}.csv.gz')
        gene_scores.to_csv(dest/f'gene_scores_k{k}.csv.gz')
        spectra.to_csv(dest/f'gene_tpm_k{k}.csv.gz')
    save({'method':'cNMF','k_grid':ks,'cells':a.n_obs,'genes':a.n_vars,'hvg_count':len(hvgs),'projection_programs_unchanged':True,
        'density_threshold':threshold,'convergence_loss':'Native NMF reconstruction error, not comparable to scHPF nonzero-count NLL.'},dest/'complete.json')


def main(run,probe):
    assert Path('/HOUND_DATA').is_dir();OUT.mkdir(exist_ok=True)
    dest=OUT/(f'probe_{int(time.time())}' if probe else run)
    a=prepare(run,dest,probe);report={'run':run,'probe':probe,'directory':str(dest),'cells':a.n_obs,'genes':a.n_vars,'timings':{}}
    for name,fn in [('cnmf',fit_cnmf),('schpf',fit_hpf)]:
        if not (dest/name/'complete.json').exists():
            status(stage='fitting_'+name,run=run,probe=probe);started=time.monotonic();fn(a,dest/name,probe);report['timings'][name]=time.monotonic()-started
    save(report,dest/'complete.json');save(report,OUT/('probe_latest.json' if probe else f'{run}_summary.json'))
    status(stage='probe_complete' if probe else 'representation_complete',run=run,probe=probe)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',choices=CFG['runs'],default='da2_42');p.add_argument('--probe',action='store_true');args=p.parse_args();main(args.run,args.probe)

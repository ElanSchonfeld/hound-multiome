"""Evaluate saved predictions without refitting or changing the held-out target panel."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import gammaln,xlogy
from scipy.stats import pearsonr,spearmanr
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'data/processed/baseline_v2'
MODELS=['fitting_mean','subtype_mean','count_rna_depth','binary_linear_L2','count_linear_L2','count_mlp','measured_ATAC_depth','count_sequence_rna_cnn']

def correlation(a,b):
    a=np.asarray(a).ravel();b=np.asarray(b).ravel()
    return float(pearsonr(a,b).statistic) if np.std(a)>1e-10 and np.std(b)>1e-10 else np.nan

def center(a):return a-a.mean(0,keepdims=True)-a.mean(1,keepdims=True)+a.mean()

def summarize():
    all_scores=[];all_groups=[];all_strata=[]
    for run in sorted(BASE.glob('da*_*')):
        evaluation=run/'evaluation'
        if not (evaluation/'fitting_mean_summary.json').exists():continue
        out=run/'evaluation_review';out.mkdir(exist_ok=True)
        cells=pd.read_csv(run/'cells.csv',index_col=0);targets=pd.read_csv(run/'targets.csv')
        if not (out/'saturated_nll.npy').exists():
            y=sparse.load_npz(run/'counts.npz')[cells.split.eq('test').to_numpy()].tocsc().astype(float)
            y.data=y.data-xlogy(y.data,y.data)+gammaln(y.data+1)
            np.save(out/'saturated_nll.npy',np.asarray(y.mean(0)).ravel())
        saturated=np.load(out/'saturated_nll.npy')
        null=pd.read_csv(evaluation/'fitting_mean_metrics.csv.gz').set_index('peak').loc[targets.peak]
        for model in MODELS:
            source=evaluation/f'{model}_summary.json';cache=out/f'{model}.json'
            if not source.exists():continue
            if not cache.exists():
                summary=json.loads(source.read_text());d=pd.read_csv(evaluation/f'{model}_metrics.csv.gz').set_index('peak').loc[targets.peak]
                score={'run':run.name,'model':model,'targets':len(d),'test_cells':summary['test_cells'],'AP':summary['AP'],'AUROC':summary['AUROC'],'binary_log_loss':summary['binary_log_loss'],'AP_lift':float(d.AP.mean()/null.AP.mean()),'AP_skill':float(((d.AP-d.observed_detection)/(1-d.observed_detection)).mean())}
                if 'count_NLL' in d:
                    score['count_NLL']=summary['count_NLL']
                    score['count_deviance_explained']=float(1-(d.count_NLL.to_numpy()-saturated).sum()/(null.count_NLL.to_numpy()-saturated).sum())
                    score['predicted_observed_count_ratio']=float((d.observed_count+d.count_mean_bias).sum()/d.observed_count.sum())
                for control in ['subtype_mean','count_rna_depth','measured_ATAC_depth']:
                    path=evaluation/f'{control}_metrics.csv.gz'
                    if not path.exists():continue
                    c=pd.read_csv(path).set_index('peak').loc[d.index]
                    score[f'AP_gain_vs_{control}']=float((d.AP-c.AP).mean())
                    score[f'fraction_peaks_AP_better_than_{control}']=float((d.AP[d.AP.notna()]>c.AP[d.AP.notna()]).mean())
                    if 'count_NLL' in d:score[f'NLL_reduction_vs_{control}']=float((c.count_NLL-d.count_NLL).mean())
                strata=[]
                bins=pd.cut(targets.fit_prevalence,[0,.05,.1,.2,.5,1],labels=['<5%','5–10%','10–20%','20–50%','50–100%'],include_lowest=True)
                for label in bins.cat.categories:
                    keep=bins.eq(label).to_numpy()
                    if not keep.any():continue
                    z=d.iloc[np.flatnonzero(keep)];baseline=null.iloc[np.flatnonzero(keep)]
                    strata.append({'run':run.name,'model':model,'fitting_detection':label,'peaks':int(keep.sum()),'AP':float(z.AP.mean()),'AUROC':float(z.AUROC.mean()),'AP_lift':float(z.AP.mean()/baseline.AP.mean())})
                pd.DataFrame(strata).to_csv(out/f'{model}_strata.csv',index=False)
                groups=[]
                if 'count_NLL' in d:
                    table=pq.read_table(evaluation/f'{model}_groups.parquet',columns=['peak','level','group','n','observed_count','predicted_count']).to_pandas()
                    for level in ['primary_family','primary_subtype']:
                        t=table[table.level.eq(level)];obs=t.pivot(index='group',columns='peak',values='observed_count');pred=t.pivot(index='group',columns='peak',values='predicted_count').loc[obs.index,obs.columns]
                        # Shape evaluation removes the overall capture budget; calibration above retains it.
                        a=np.log1p(obs.to_numpy()*1e6/obs.to_numpy().sum(1,keepdims=True));b=np.log1p(pred.to_numpy()*1e6/pred.to_numpy().sum(1,keepdims=True))
                        ac=center(a);bc=center(b);score[f'{level}_specificity_r']=correlation(ac,bc)
                        support=t.groupby('group').n.first()
                        for i,g in enumerate(obs.index):
                            groups.append({'run':run.name,'model':model,'level':level,'group':g,'n':int(support[g]),'profile_pearson':correlation(a[i],b[i]),'profile_spearman':float(spearmanr(a[i],b[i]).statistic),'specificity_pearson':correlation(ac[i],bc[i]),'predicted_observed_ratio':float(pred.iloc[i].sum()/obs.iloc[i].sum())})
                    pd.DataFrame(groups).to_csv(out/f'{model}_groups.csv',index=False)
                cache.write_text(json.dumps(score,indent=2)+'\n')
            all_scores.append(json.loads(cache.read_text()))
            group_path=out/f'{model}_groups.csv'
            if group_path.exists():all_groups.append(pd.read_csv(group_path))
            all_strata.append(pd.read_csv(out/f'{model}_strata.csv'))
    if not all_scores:return
    destination=BASE/'evaluation_review';destination.mkdir(exist_ok=True)
    pd.DataFrame(all_scores).to_csv(destination/'scorecard.csv',index=False)
    pd.concat(all_groups,ignore_index=True).to_csv(destination/'group_scores.csv',index=False)
    pd.concat(all_strata,ignore_index=True).to_csv(destination/'prevalence_scores.csv',index=False)
    print('Reviewed',len(all_scores),'completed model/run combinations.',flush=True)

if __name__=='__main__':summarize()

"""Fresh DA-only HMoE inference with preserved Gad2 and population sensitivity."""
from pathlib import Path
import os
COHORT=globals().get("COHORT",os.environ.get("CLEANSTART_DA_COHORT","da23_selected_v2"))
import sys,json,hashlib
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
ROOT=Path(__file__).resolve().parents[1]
MODEL=ROOT.parent.parent/'m2h_final/hmoe_annotate';sys.path.insert(0,str(MODEL))
import hmoe_model as hm
R=ROOT/'reports/step1'/COHORT
a=ad.read_h5ad(ROOT/'data/processed/da23_v1'/('selected_da' if COHORT=='da23_selected_v1' else COHORT)/'rna_counts.h5ad')
manifest=json.loads((R/'selection_manifest.json').read_text())
assert manifest['status']=='user_approved_provisional_DA_core'
assert a.n_obs==manifest['selected_cells']
assert set(a.obs.parent_cca_cluster)==set(manifest['selected_clusters'])
assert set(a.obs['sample'])=={'da2','da3'}
bundle=hm.load_model(MODEL/'model')
for representation in ['raw_gates','sct_gates']:
 assert all(isinstance(model,dict) for gate in bundle[representation].values() for model in gate['child_models'].values())
symbols=a.var.gene_symbol.astype(str).str.casefold();unique=~symbols.duplicated(keep=False)
lookup={symbol:i for i,symbol in enumerate(symbols) if unique.iloc[i]}
features=bundle['feature_names'];pairs=[(j,lookup[g.casefold()]) for j,g in enumerate(features) if g.casefold() in lookup]
target,source=np.array(pairs).T
raw=a.X;assert np.all(raw.data>=0) and np.all(raw.data==np.floor(raw.data))
c=raw[:,source].tocoo();aligned=sparse.csr_matrix((c.data,(c.row,target[c.col])),shape=(a.n_obs,len(features)),dtype='float32')
pd.DataFrame({'model_gene':[features[j] for j in target],'query_gene':a.var.gene_symbol.iloc[source].to_numpy()}).to_csv(R/'hmoe_gene_alignment.csv',index=False)
def predict(counts,block=256):
 n=counts.shape[0];rate=np.asarray(counts.sum(0),dtype='float64').ravel()/float(counts.sum());original=hm.sct_transform
 def transform(x):
  x=np.asarray(x,dtype='float64');mu=np.outer(x.sum(1),rate);den=np.sqrt(mu+mu**2/100.);den[den<1e-12]=1.
  return np.clip((x-mu)/den,-np.sqrt(n),np.sqrt(n)).astype('float32')
 hm.sct_transform=transform
 try:return np.vstack([hm.predict_proba(bundle,counts[i:i+block].toarray()) for i in range(0,n,block)])
 finally:hm.sct_transform=original
idx=np.random.default_rng(42).choice(a.n_obs,64,replace=False)
expected=hm.predict_proba(bundle,aligned[idx].toarray());actual=predict(aligned[idx],17)
error=float(np.max(np.abs(expected-actual)));assert np.allclose(expected,actual,atol=1e-6,rtol=1e-6)
print('Adapter verified; running pooled and per-animal inference',flush=True)
pooled=predict(aligned);per_sample=np.zeros_like(pooled)
for sample in ['da2','da3']:
 mask=a.obs['sample'].eq(sample).to_numpy();per_sample[mask]=predict(aligned[mask])
leaves=np.array(bundle['leaves']);families=np.array([hm.infer_family(x) for x in leaves]);family_names=np.unique(families)
result=a.obs[['sample','parent_cca_cluster','rna_counts','rna_genes']].copy()
for name,probs in [('pooled',pooled),('per_sample',per_sample)]:
 assert np.isfinite(probs).all() and np.allclose(probs.sum(1),1)
 fp=np.column_stack([probs[:,families==f].sum(1) for f in family_names])
 result[f'{name}_subtype']=leaves[probs.argmax(1)];result[f'{name}_confidence']=probs.max(1)
 result[f'{name}_family_marginal']=family_names[fp.argmax(1)];result[f'{name}_family_marginal_confidence']=fp.max(1)
 result[f'{name}_family']=[hm.infer_family(label) for label in result[f'{name}_subtype']]
 result[f'{name}_family_confidence']=[fp[i,np.flatnonzero(family_names==family)[0]] for i,family in enumerate(result[f'{name}_family'])]
 assert result[f'{name}_family'].eq(result[f'{name}_subtype'].map(hm.infer_family)).all()
 pd.DataFrame(probs,index=a.obs_names,columns=leaves).to_csv(R/f'hmoe_{name}_probabilities.csv.gz')
result.to_csv(R/'hmoe_predictions.csv.gz')
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
report=dict(status='fresh_selected_DA_comparator_not_ground_truth',cells=a.n_obs,model_features=len(features),matched_features=len(pairs),
 unmatched_features=[g for g in features if g.casefold() not in lookup],leaves=leaves.tolist(),
 source_sha256=sha(MODEL/'hmoe_model.py'),model_sha256={str(p.relative_to(MODEL)):sha(p) for p in (MODEL/'model').rglob('*') if p.is_file()},
 gad2_reassignment=False,adapter_max_error=error,
 pooled_vs_per_sample_subtype_agreement=float(result.pooled_subtype.eq(result.per_sample_subtype).mean()),
 pooled_vs_per_sample_family_agreement=float(result.pooled_family.eq(result.per_sample_family).mean()),
 caveat='HMoE and transfer share reference taxonomy/training information; agreement is not independent validation. HMoE residuals depend on input population.')
(R/'hmoe_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print({k:report[k] for k in ['cells','matched_features','model_features','pooled_vs_per_sample_subtype_agreement','pooled_vs_per_sample_family_agreement']})

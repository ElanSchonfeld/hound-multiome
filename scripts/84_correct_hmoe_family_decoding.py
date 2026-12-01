"""Restore the deployed HMoE label-decoding convention from frozen probabilities."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'reports/step1/da23_selected_v2'
p=R/'hmoe_predictions.csv.gz';h=pd.read_csv(p,index_col=0);before=h.copy();changes=[]
for mode in ['pooled','per_sample']:
 probs=pd.read_csv(R/f'hmoe_{mode}_probabilities.csv.gz',index_col=0).loc[h.index]
 subtype=pd.Series(probs.columns.to_numpy()[probs.to_numpy().argmax(1)],index=h.index)
 assert subtype.equals(h[mode+'_subtype'].rename(None)) or (subtype==h[mode+'_subtype']).all()
 family=subtype.str.split(':').str[0];marginal=probs.T.groupby(probs.columns.str.split(':').str[0]).sum().T
 h[mode+'_family_marginal']=marginal.idxmax(axis=1)
 h[mode+'_family_marginal_confidence']=marginal.max(axis=1)
 h[mode+'_family']=family
 h[mode+'_family_confidence']=[marginal.loc[cell,fam] for cell,fam in family.items()]
 for cell in h.index[h[mode+'_family_marginal'].ne(family)]:
  changes.append({'cell_id':cell,'mode':mode,'subtype':subtype.loc[cell],'reported_family':family.loc[cell],'marginal_family':h.loc[cell,mode+'_family_marginal']})
 assert h[mode+'_family'].eq(h[mode+'_subtype'].str.split(':').str[0]).all()
backup=R/'hmoe_predictions_marginal_family_superseded.csv.gz'
if not backup.exists():before.to_csv(backup)
h.to_csv(p);pd.DataFrame(changes).to_csv(R/'hmoe_family_decoding_audit.csv',index=False)
source=ROOT.parent.parent/'m2h_final/hmoe_annotate/annotate.py'
report={'reported_labels':'Subtype argmax; family inferred from winning subtype. Matches deployed annotate.py, with canonical Gad2 preserved.','routing':'Soft probability propagation through the tree; reporting family is not a separate marginal argmax.','adapter_error':'Earlier cleanstart adapter used argmax of summed leaf probabilities for reported family. Marginals are now diagnostic columns only.','subtype_predictions_changed':0,'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'marginal_vs_reported_disagreements_by_mode':pd.DataFrame(changes).groupby('mode').size().to_dict()}
(R/'hmoe_family_decoding_audit.json').write_text(json.dumps(report,indent=2)+'\n')
audit=json.loads((R/'hmoe_audit.json').read_text());audit['pooled_vs_per_sample_family_agreement']=float(h.pooled_family.eq(h.per_sample_family).mean());audit['family_decoding']=report['reported_labels'];(R/'hmoe_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
print(json.dumps(report,indent=2))

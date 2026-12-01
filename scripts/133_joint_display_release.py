"""Freeze the reviewed depth-sensitive WNN display recipe, without changing assays."""
from pathlib import Path
import hashlib,json
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'reports/step1/atac_v1/specificity_audit';O=D/'joint_depth'
m=pd.read_csv(O/'neighborhood_comparison.csv').set_index('variant');selected=['drop_both','drop_both_seed123','drop_both_seed2026'];assert set(selected)<=set(m.index)
base=m.loc['current'];q=m.loc[selected]
assert (q.subtype_agreement-base.subtype_agreement).abs().max()<.02
assert q.snap_unique_fragments_neighbor_depth_correlation.max()<base.snap_unique_fragments_neighbor_depth_correlation
assert q.rna_counts_neighbor_depth_correlation.max()<base.rna_counts_neighbor_depth_correlation
x=pd.read_csv(O/'drop_both_umap.csv',index_col=0);a=pd.read_csv(D/'WNN_weights.csv',index_col=0);assert x.index.equals(a.index) and np.isfinite(x).all().all()
x.columns=['UMAP1','UMAP2'];x.to_csv(O/'display_umap.csv')
config=dict(name='Paired RNA + ATAC WNN, reviewed component exclusions',variant='drop_both',seed=42,sensitivity_seeds=[123,2026],cells=len(x),rna_reduction='Existing RNA CCA; original components 1–30 except 12',atac_reduction='Binary TF–IDF original LSI 2–31 except 3, standardized, Harmony by animal, then WNN',excluded={'RNA_CCA':[12],'original_ATAC_LSI':[1,3]},rationale='LSI1 is almost entirely depth-associated and was already excluded. Removing original LSI3 and RNA CCA12 lowers within-animal/subtype neighborhood-depth association while preserving RNA-label agreement in the tested seeds. This is a descriptive representation choice, not proof that removed axes are purely technical.',scope='Default for paired RNA/ATAC result feature maps on the 4371 ATAC-eligible nuclei. Earlier RNA filtering/reference maps and modality-specific diagnostic embeddings remain explicitly labeled and unchanged.',limitations='Depth structure remains. RNA-defined labels are not independent ATAC ground truth. Counts, cell inclusion, subtype calls, differential tests and shortlist are unchanged. Do not use this jointly fitted display as an input to held-out prediction.',source_sha256={name:hashlib.sha256((O/name).read_bytes()).hexdigest() for name in ['drop_both_umap.csv','drop_both_neighbors.csv','drop_both_weights.csv','neighborhood_comparison.csv','component_depth_correlations.csv']})
(O/'display_embedding.json').write_text(json.dumps(config,indent=2)+'\n');print(q.to_string())

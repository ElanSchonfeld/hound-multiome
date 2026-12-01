"""Reference-preserving local Borzoi geometry and fixed benchmark scoring."""
import math
import numpy as np
import torch


def window_origins(panel, length):
    assert length in (2048,4096)
    center=(panel.start.to_numpy()+panel.end.to_numpy())//2
    reference=panel.input_start.to_numpy()
    return reference+128*np.floor_divide(center-reference-length//2+64,128)


def set_context(model, length, original_crop):
    from borzoi_pytorch.pytorch_borzoi_transformer import get_positional_embed
    n=length//128
    assert length in (2048,4096,524288)
    model.crop=original_crop if length==524288 else torch.nn.Identity()
    for block in model.transformer:
        attn=block[0].fn[1]
        full=get_positional_embed(4096,4096,attn.num_rel_pos_features,attn.to_v.weight.device)
        attn.positions=full[4096-n:4096+n-1].clone()
        expected=get_positional_embed(n,4096,attn.num_rel_pos_features,attn.to_v.weight.device)
        torch.testing.assert_close(attn.positions,expected,atol=0,rtol=0)


def pool_targets(embedding, starts, ends, origins):
    left=origins[:,None]+32*torch.arange(embedding.shape[-1],device=embedding.device)[None,:]
    weights=(torch.minimum(left+32,ends[:,None])-torch.maximum(left,starts[:,None])).clamp_min(0)
    assert torch.equal(weights.sum(1),ends-starts)
    return (embedding.float()*weights[:,None,:]).sum(-1)/weights.sum(1)[:,None]


def coefficients(head, z):
    return head.b+z@head.v,head.u+z@head.W.T/math.sqrt(head.k)


def benchmark_counts(b,w,h,depth,groups,columns):
    """Reproduce 347's per-cell total calibration over ALL Fold-4 peaks."""
    counts=np.zeros((groups.shape[0],len(columns)),dtype=np.float64)
    for i in range(0,len(h),128):
        mu=np.exp(np.clip(h[i:i+128]@w.T+b,-18,12))
        mu=(mu/mu.sum(1,keepdims=True)*depth[i:i+128,None]).astype(np.float32)
        counts+=groups[:,i:i+128]@mu[:,columns]
    return counts


def recovery(counts, depth, names, powered, winners, selection_winners, definitions, top):
    """Historical Section 5.9 annotations are benchmark strata, not targeting truth."""
    rows=[];rates=counts/depth[:,None];families=np.array([s.split(':')[0] for s in names])
    for j,d in enumerate(definitions):
        members=np.flatnonzero(names==d['target']) if d['kind']=='subtype' else np.flatnonzero(families==d['target'])
        others=np.setdiff1d(np.arange(len(names)),members)
        target=counts[members].sum(0)/depth[members].sum()
        if d['metric'] in ('A','C'):
            if d['metric']=='C':others=np.flatnonzero(families!=families[members[0]])
            other=counts[others].sum(0)/depth[others].sum()
        else:
            others=others[powered[others]];k={'max':1,'B2':2,'B3':3}[d['metric']]
            other=np.sort(rates[others],axis=0)[-k]
        score=np.divide(target,other,out=np.full_like(target,np.inf),where=other>0)
        score[target<=0]=-np.inf
        chosen=np.argsort(-score,kind='stable')[:top]
        rows.append(dict(**d,winners=int(winners[j].sum()),hits=int(winners[j,chosen].sum()),
            selection_aware_winners=int(selection_winners[j].sum()),selection_aware_hits=int(selection_winners[j,chosen].sum())))
    return rows

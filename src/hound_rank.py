"""Phase 1 capacity transfer and label-free microstate listwise supervision."""
import math
import numpy as np
import torch
from torch import nn


def expand_attention(model, rank):
    """Keep each learned update exactly; new A rows are random and new B columns zero."""
    changed=[]
    for name, module in model.named_modules():
        if not (name.startswith('transformer.') and name.endswith(('to_q','to_k','to_v','to_out'))):
            continue
        assert hasattr(module,'A') and module.A.ndim==2
        old=module.A.shape[0];assert rank>=old
        A=module.A.new_empty((rank,module.A.shape[1])).normal_(std=1/math.sqrt(module.A.shape[1]))
        B=module.B.new_zeros((module.B.shape[0],rank))
        A[:old]=module.A.detach();B[:,:old]=module.B.detach()
        module.A=nn.Parameter(A);module.B=nn.Parameter(B)
        changed.append(dict(name=name,old_rank=old,new_rank=rank,scale=module.scale))
    assert len(changed)==32
    return changed


def trainable_parameters(model):
    # Last pre-transformer CNN block is unet1.1, at 64-bp stride before max-pool.
    # Only its convolution base is unfrozen. BatchNorm statistics/affines stay fixed.
    stem_prefix='unet1.1.conv_layer.base.'
    adapters=[];stem=[]
    for name,p in model.named_parameters():
        p.requires_grad_(name.endswith(('.A','.B')) or name.startswith(stem_prefix))
        if name.startswith(stem_prefix):stem.append(p)
        elif p.requires_grad:adapters.append(p)
    assert len(stem)==2 and len(adapters)>0
    return adapters,stem,stem_prefix


def dynamic_statistics(counts, exposure):
    """Across-microstate Pearson dispersion, with the multinomial noise expectation removed."""
    Y=np.asarray(counts,dtype=float);E=np.asarray(exposure,dtype=float)
    assert Y.ndim==2 and np.all(E>0) and len(E)==len(Y)
    expected=E[:,None]/E.sum()*Y.sum(0)
    chi=np.sum((Y-expected)**2/np.maximum(expected,1e-12),axis=0)
    return chi/(len(E)-1)-1


def ranking_target(counts, exposure, pseudocount, temperature):
    """A total pseudocount distributed by exposure prevents zero logs without subtype priors."""
    assert pseudocount>0 and temperature>0
    E=exposure[:,None]
    rates=(counts+pseudocount*E/E.sum())/E
    return torch.softmax(rates.log()/temperature,dim=0)


def composite_loss(eta,log_total,counts,groups,exposure,normalization,weight,temperature,pseudocount):
    """Normalized count Poisson deviance + equal-peak listwise KL across 32 RNA states.

    The deviance differs from count Poisson NLL only by an observed-data constant.
    RNA depth stays in eta; training ATAC exposure standardizes both ranking sides.
    """
    logp=eta-torch.logsumexp(eta,dim=0)
    pg=torch.zeros_like(counts).index_add(0,groups,logp.exp())
    predicted_logq=torch.log_softmax((pg.clamp_min(1e-30).log()-exposure[:,None].log())/temperature,dim=0)
    q=ranking_target(counts,exposure,pseudocount,temperature)
    rank=(q*(q.clamp_min(1e-30).log()-predicted_logq)).sum(0).mean()/math.log(len(exposure))
    total=counts.sum(0)
    poisson=(log_total.exp()-total+total*(total.clamp_min(1).log()-log_total)).mean()/normalization
    # These diagnostics are amplitude/correlation readouts, not additional objectives.
    obs=counts/exposure[:,None];pred=pg/exposure[:,None]
    obs=obs/obs.mean(0).clamp_min(1e-20);pred=pred/pred.mean(0).clamp_min(1e-20)
    x=obs-1;y=pred-1
    cosine=(x*y).sum(0)/(x.square().sum(0)*y.square().sum(0)).clamp_min(1e-20).sqrt()
    ratio=(y.square().mean(0)/x.square().mean(0).clamp_min(1e-20)).sqrt()
    loss=poisson+weight*rank
    parts=dict(count=float(poisson.detach()),ranking=float(rank.detach()),microstate_cosine=float(cosine.mean().detach()),amplitude_ratio=float(ratio.mean().detach()))
    return loss,parts

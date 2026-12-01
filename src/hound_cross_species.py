"""Balanced primate supervision without subtype inputs to the sequence predictor."""
import math
import numpy as np
import torch


def balanced_cell_weights(lineages):
    """Equal lineage mass and equal cells within lineage; mean weight is one."""
    lineages=np.asarray(lineages);w=np.zeros(len(lineages),float)
    branches=np.unique(lineages);assert len(branches)==3
    for branch in branches:
        take=lineages==branch;w[take]=1/(len(branches)*take.sum())
    assert np.all(w>0)
    return w*len(w)


def coverage_mask(sd_ratio,gene_coverage,mask_retention,zero_sd,full_sd,min_genes,min_retention):
    """Fit species support from RNA only. The retained depth input is never masked."""
    assert 0<=zero_sd<full_sd
    scale=np.clip((np.asarray(sd_ratio)-zero_sd)/(full_sd-zero_sd),0,1)
    scale*=((np.asarray(gene_coverage)>=min_genes)&(np.asarray(mask_retention)>=min_retention))
    assert scale.shape==(27,) and np.isfinite(scale).all()
    return np.r_[scale,1.].astype(np.float32)


def profile_loss(eta,log_total,y,groups,exposure,weights,reliability,normalization,auxiliary_weight,aux_groups=None):
    """Weighted cell-measure likelihood; zeros retain their full profile supervision.

    Family labels determine sampling weights only. Neither logits nor RNA embeddings
    contain family labels. Repeating a cell population does not increase its mass.
    """
    weighted_y=y*weights[:,None]
    logp=torch.log_softmax(eta.float()+weights[:,None].log(),dim=0)
    total=weighted_y.sum(0);q=weighted_y/total.clamp_min(1e-20)
    profile=((q*(q.clamp_min(1e-30).log()-logp)).sum(0)*total).mean()/normalization
    count=(log_total.exp()-total+total*(total.clamp_min(1e-20).log()-log_total)).mean()/normalization
    membership=torch.nn.functional.one_hot(groups,len(exposure)).T.to(y.dtype)
    yg=membership@weighted_y;pg=membership@logp.exp()
    if aux_groups is not None:
        yg=yg[aux_groups];pg=pg[aux_groups];exposure=exposure[aux_groups]
    assert len(exposure)>1
    target=torch.softmax(((yg+exposure[:,None]/exposure.sum())/exposure[:,None]).log(),0)
    logrank=torch.log_softmax(pg.clamp_min(1e-30).log()-exposure[:,None].log(),0)
    auxiliary=(((target*(target.clamp_min(1e-30).log()-logrank)).sum(0)/math.log(len(exposure)))*reliability).mean()
    return count+profile+auxiliary_weight*auxiliary,dict(count=count.detach(),profile=profile.detach(),auxiliary=auxiliary.detach())


def consistency_loss(mouse_z,primate_z,reliability):
    """Cosine alignment only for independently verified active ortholog pairs."""
    similarity=torch.nn.functional.cosine_similarity(mouse_z.float(),primate_z.float(),dim=-1,eps=1e-8)
    return ((1-similarity)*reliability).sum()/reliability.sum().clamp_min(1)


def contrastive_consistency_loss(mouse_z,primate_z,reliability,temperature):
    """Symmetric pair identification; off-diagonal, distinct ortholog pairs are negatives."""
    assert temperature>0 and len(mouse_z)==len(primate_z)>=2
    x=torch.nn.functional.normalize(mouse_z.float(),dim=-1,eps=1e-8)
    z=torch.nn.functional.normalize(primate_z.float(),dim=-1,eps=1e-8)
    scores=x@z.T/temperature
    losses=-(torch.log_softmax(scores,1).diagonal()+torch.log_softmax(scores,0).diagonal())/2
    return (losses*reliability).sum()/reliability.sum().clamp_min(1)


def epoch_order(mouse_train,primate_train,epoch,seed,mouse_presentations,primate_presentations):
    """Exactly 50/50, with equal primate species presentations up to one remainder."""
    assert mouse_presentations==primate_presentations
    rng=np.random.default_rng(seed+epoch)
    def draw(ids,n):
        assert len(ids)>0
        return np.concatenate([rng.permutation(ids) for _ in range(math.ceil(n/len(ids)))])[:n]
    mouse=draw(np.asarray(mouse_train),mouse_presentations)
    species=[];peaks=[];names=sorted(primate_train)
    for j,name in enumerate(names):
        n=primate_presentations//len(names)+int((j-epoch)%len(names)<primate_presentations%len(names))
        species.extend([name]*n);peaks.extend(draw(np.asarray(primate_train[name]),n))
    order=rng.permutation(primate_presentations)
    return mouse,np.asarray(species)[order],np.asarray(peaks,dtype=int)[order]


def preparation_config(config):
    """These execution/loss-only choices do not change the verified CPU data selection."""
    return {k:v for k,v in config.items() if k not in ('device','microbatch','inference_microbatch',
        'consistency_objective','consistency_temperature','reuse_control_run')}

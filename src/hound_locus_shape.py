"""Untrained CPU prototype: conservative spatial pooling and masked locus attention."""
import math
import torch
from torch import nn


def spatial_bins(tower,starts,length=501,bins=16,stride=32,left_padding=5):
    """Rebin native tower features onto an insert-relative grid without losing mass."""
    assert tower.ndim==3 and starts.shape==(len(tower),)
    assert torch.all(starts>=0) and torch.all(starts+length<=tower.shape[1]*stride)
    native_left=stride*torch.arange(tower.shape[1],device=tower.device)
    left=starts[:,None]-left_padding+stride*torch.arange(bins,device=tower.device)[None]
    lo=torch.maximum(left,starts[:,None]);hi=torch.minimum(left+stride,starts[:,None]+length)
    overlap=(torch.minimum(hi[:,:,None],native_left[None,None]+stride)-torch.maximum(lo[:,:,None],native_left[None,None])).clamp_min(0)
    width=overlap.sum(-1);assert torch.all(width.sum(-1)==length)
    result=torch.einsum('bkl,blc->bkc',overlap.to(tower.dtype),tower)/width[:,:,None]
    return result,width


def neighbor_mask(present,training,drop_probability,isolated):
    mask=present.clone();assert mask[:,0].all()
    if isolated:mask[:,1:]=False
    elif training:
        drop=torch.rand(len(mask),device=mask.device)<drop_probability
        mask[drop,1:]=False
    return mask


class LocusShapeReadout(nn.Module):
    """Only DNA features, distance and augmentation orientation enter this readout.

    No observed neighbor counts, subtype labels, or gene strand enter forward.
    The frozen mean predictor remains external to this module.
    """
    def __init__(self,head,mean,std,projection,width=128,heads=4,layers=2,neighbor_dropout=.5,radius=100000):
        super().__init__()
        self.register_buffer('mean',mean.clone());self.register_buffer('std',std.clone())
        self.register_buffer('projection',projection.clone())
        self.W=nn.Parameter(head['W'].clone());self.u=nn.Parameter(head['u'].clone())
        self.register_buffer('temperature',head['log_temperature'].clamp(math.log(.5),math.log(4.)).exp())
        channels=len(mean);self.spatial_score=nn.Linear(channels,1,bias=False);self.footprint=nn.Linear(channels,1,bias=False)
        nn.init.zeros_(self.spatial_score.weight);nn.init.zeros_(self.footprint.weight)
        self.node=nn.Linear(projection.shape[1],width);self.position=nn.Linear(2,width,bias=False)
        layer=nn.TransformerEncoderLayer(width,heads,dim_feedforward=2*width,dropout=0.,batch_first=True,norm_first=True)
        self.locus=nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)
        self.correction=nn.Linear(width,27,bias=False);nn.init.zeros_(self.correction.weight)
        self.neighbor_dropout=neighbor_dropout;self.radius=radius

    def forward(self,features,widths,distances,orientations,present,isolated=False):
        assert features.ndim==4 and features.shape[:3]==widths.shape
        assert features.shape[:2]==distances.shape==orientations.shape==present.shape
        assert torch.all(widths>0) and torch.all(distances[:,0]==0)
        log_width=widths.log()
        weights=torch.softmax(log_width+self.spatial_score(features).squeeze(-1),-1)
        pooled=(features*weights[...,None]).sum(-2)
        uniform=(features*widths[...,None]).sum(-2)/widths.sum(-1,keepdim=True)
        z=(pooled-self.mean)/self.std@self.projection
        base_z=(uniform[:,0]-self.mean)/self.std@self.projection
        w=self.u+z[:,0]@self.W.T
        depth=self.u[27]+base_z@self.W[27]
        position=torch.stack([distances.sign()*torch.log1p(distances.abs())/math.log1p(self.radius),orientations*2-1],-1)
        mask=neighbor_mask(present,self.training,self.neighbor_dropout,isolated)
        token=self.node(z)+self.position(position)
        context=self.locus(token,src_key_padding_mask=~mask)[:,0]
        delta=self.correction(context)*mask[:,1:].any(1)[:,None]
        coefficients=torch.cat([w[:,:27]*self.temperature+delta,depth[:,None]],-1)
        footprint_logp=torch.log_softmax(log_width+self.footprint(features).squeeze(-1),-1)
        return coefficients,footprint_logp,mask


def footprint_loss(logp,counts):
    assert logp.shape==counts.shape and torch.all(counts>=0)
    return -(logp*counts).sum()/counts.sum().clamp_min(1)

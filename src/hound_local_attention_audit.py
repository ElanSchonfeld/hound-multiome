"""Reversible attention masks and reference-preserving factor-specific spatial pooling."""
import contextlib,importlib,types
import numpy as np
import torch
from torch import nn


@contextlib.contextmanager
def banded_attention(model,radius):
    saved=[];checks=[]
    def forward(self,x):
        n=x.shape[1];heads=self.heads;module=importlib.import_module(type(self).__module__)
        q,k,v=[projection(x).reshape(len(x),n,heads,-1).permute(0,2,1,3) for projection in [self.to_q,self.to_k,self.to_v]]
        q=q*self.scale
        logits=torch.einsum('b h i d,b h j d->b h i j',q+self.rel_content_bias,k)
        rk=self.to_rel_k(self.pos_dropout(self.positions)).reshape(len(self.positions),heads,-1).permute(1,0,2)
        logits=logits+module.fast_relative_shift(q+self.rel_pos_bias,rk)
        distance=abs(torch.arange(n,device=x.device)[:,None]-torch.arange(n,device=x.device)[None])
        blocked=distance>radius;attention=logits.masked_fill(blocked,-torch.inf).softmax(-1)
        if not self._band_checked:
            mass=float(attention[...,blocked].abs().max()) if blocked.any() else 0.
            assert mass==0 and torch.isfinite(attention).all()
            torch.testing.assert_close(attention.sum(-1),torch.ones_like(attention.sum(-1)),atol=1e-6,rtol=1e-6)
            checks.append(dict(tokens=n,radius=radius,maximum_blocked_mass=mass));self._band_checked=True
        output=torch.einsum('b h i j,b h j d->b h i d',self.attn_dropout(attention),v)
        return self.to_out(output.permute(0,2,1,3).reshape(len(x),n,-1))
    try:
        for block in model.transformer:
            attention=block[0].fn[1];saved.append((attention,attention.forward));attention._band_checked=False;attention.forward=types.MethodType(forward,attention)
        yield checks
    finally:
        for attention,original in saved:attention.forward=original;del attention._band_checked


class FactorSpatialPooling(nn.Module):
    def __init__(self,widths,shared,scale=None):
        super().__init__();self.register_buffer('widths',torch.as_tensor(widths,dtype=torch.float32))
        self.register_buffer('scale',torch.ones(27) if scale is None else torch.as_tensor(scale,dtype=torch.float32))
        self.theta=nn.Parameter(torch.zeros(1 if shared else 27,len(widths)))
        self.query=nn.Parameter(torch.zeros(1 if shared else 27,27))
    def weights(self,reference,bins):
        features=(bins[:,:,:27]-reference[:,None,:27])/self.scale
        scores=self.widths.log()[None,None]+self.theta[None]+torch.einsum('pbk,fk->pfb',features,self.query)
        return torch.softmax(scores,dim=-1).expand(-1,27,-1)
    def forward(self,reference,bins):
        base=torch.softmax(self.widths.log(),dim=-1)
        delta=self.weights(reference,bins)-base[None,None]
        correction=torch.einsum('pfb,pbf->pf',delta,bins[:,:,:27])
        return torch.cat([reference[:,:27]+correction,reference[:,27:]],dim=-1)


def tiled_coefficients(core,blank,full,length,span,blend=.75):
    # peak, window, padding, view, feature. Preserve the original depth coordinate.
    effect=(core[...,:27]-blank[:,None,...,:27]).sum(1)
    copies=core.shape[1]*length/span
    result={}
    for name,scale in [('sum',1.),('coverage_corrected',1./copies)]:
        value=blank.copy();value[...,:27]+=effect*scale;value[...,27]=full[:,None,:,27]
        gain=blank.copy();gain[...,:27]+=(full[:,None,:,:27]-blank[...,:27])*core.shape[1]*scale;gain[...,27]=full[:,None,:,27]
        result[name]=value;result[name+'_full75']=blend*full[:,None]+(1-blend)*value;result[name+'_matched_gain']=gain
    return result

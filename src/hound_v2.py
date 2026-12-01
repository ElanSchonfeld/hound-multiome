"""Insert-only augmentation and exact mixture evaluation; no genomic-context inputs."""
import types
import numpy as np
import torch
from torch.nn import functional as F
from scipy.special import logsumexp


def padded_insert(core,shifts,rc,background):
    assert core.ndim==2 and core.shape[1]==501 and background.shape[0]==len(core)
    assert torch.all((core>=0)&(core<4)) and torch.all((background>=0)&(background<5))
    starts=(background.shape[1]-501)//2+shifts
    assert torch.all(starts>=0) and torch.all(starts+501<=background.shape[1])
    oriented=torch.where(rc[:,None],3-core.flip(1),core).to(background.dtype)
    tokens=background.clone().scatter(1,starts[:,None]+torch.arange(501,device=core.device),oriented)
    return F.one_hot(tokens.long(),5)[...,:4].permute(0,2,1).float(),starts


def _linear(self,x):
    a=F.dropout(x,p=self.adapter_dropout,training=self.adapter_training)
    return self.base(x)+(a@self.A.T@self.B.T)*self.scale


def _conv(self,x):
    b=self.base;x_drop=F.dropout(x,p=self.adapter_dropout,training=self.adapter_training)
    a=F.conv1d(x_drop,self.A,None,b.stride,b.padding,b.dilation)
    return b(x)+F.conv1d(a,self.B)*self.scale


def enable_adapter_dropout(model,p):
    assert 0<=p<1
    for module in model.modules():
        if hasattr(module,'A') and hasattr(module,'B') and hasattr(module,'base'):
            assert module.A.ndim in (2,3)
            module.adapter_dropout=p;module.adapter_training=False
            module.forward=types.MethodType(_linear if module.A.ndim==2 else _conv,module)


def count_loss(log_total,observed):
    return (log_total.exp()-observed*log_total).mean()/observed.mean().clamp_min(1)


def mixture_rates(h,weights,log_total,fit,chunk=256):
    """Weights [view,peak,factor]; normalize each view over the fixed fitting cells.

    The arithmetic mean of positive bilinear rates is nonlinear in RNA state.
    Apply a shared insert-only total AFTER averaging allocation distributions.
    """
    assert weights.ndim==3 and len(log_total)==weights.shape[1]
    result=np.zeros((len(h),weights.shape[1]),np.float32)
    for j in range(0,weights.shape[1],chunk):
        ws=weights[:,j:j+chunk];total=np.zeros((len(h),ws.shape[1]),np.float64)
        for w in ws:
            eta=np.asarray(h,dtype=float)@w.T;den=logsumexp(eta[fit],axis=0)
            total+=np.exp(np.clip(eta-den+log_total[j:j+chunk],-30,20))/len(ws)
        result[:,j:j+chunk]=total
    return result

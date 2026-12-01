"""TorchTPU runtime operations and a tensor-only intact count/profile objective."""
import math
import types
import torch


def cpu_tree(value):
    """Portable checkpoints contain no TPU device objects."""
    if isinstance(value,torch.Tensor):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu_tree(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu_tree(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu_tree(v) for v in value)
    return value


def _fp32_norm(self,x):
    # TorchTPU 0.2 mixed bf16/fp32 LayerNorm backward fails StableHLO lowering.
    with torch.autocast(x.device.type,enabled=False):
        return torch.nn.functional.layer_norm(x.float(),self.normalized_shape,self.weight.float(),self.bias.float() if self.bias is not None else None,self.eps)


def stable_norms(model):
    for module in model.modules():
        if isinstance(module,torch.nn.LayerNorm):module.forward=types.MethodType(_fp32_norm,module)


class backend:
    def __init__(self):
        if not hasattr(torch,'tpu'):raise RuntimeError('torch_tpu must be installed before this process imports torch')
        self.random=getattr(getattr(torch,'accelerator',None),'random',None)
    def is_available(self):return torch.accelerator.is_available()
    def manual_seed_all(self,seed):torch.tpu.manual_seed_all(seed)
    def synchronize(self):torch.accelerator.synchronize()
    def get_device_name(self):return torch.tpu.get_device_properties().name
    def get_rng_state_all(self):
        return [(self.random.get_rng_state() if self.random is not None else torch.tpu.get_rng_state()).cpu()]
    def set_rng_state_all(self,states):
        assert len(states)==1,'This campaign uses one TPU chip.'
        torch.tpu.set_rng_state(states[0])


def repaired_loss(eta,log_total,y,groups,exposure,reliability,normalization,auxiliary_weight):
    """Same mathematical objective as hound_rank_repair; no per-call host reads."""
    assert not log_total.requires_grad,'The mean accessibility predictor is frozen.'
    logp=torch.log_softmax(eta.float(),dim=0);total=y.sum(0);q=y/total.clamp_min(1)
    profile=((q*(q.clamp_min(1e-30).log()-logp)).sum(0)*total).mean()/normalization
    count=(log_total.exp()-total+total*(total.clamp_min(1).log()-log_total)).mean()/normalization
    membership=torch.nn.functional.one_hot(groups,len(exposure)).T.to(y.dtype)
    yg=membership@y;pg=membership@logp.exp()
    target=torch.softmax(((yg+exposure[:,None]/exposure.sum())/exposure[:,None]).log(),0)
    logrank=torch.log_softmax(pg.clamp_min(1e-30).log()-exposure[:,None].log(),0)
    auxiliary=(((target*(target.clamp_min(1e-30).log()-logrank)).sum(0)/math.log(len(exposure)))*reliability).mean()
    return count+profile+auxiliary_weight*auxiliary,dict(count=count.detach(),profile=profile.detach(),auxiliary=auxiliary.detach())

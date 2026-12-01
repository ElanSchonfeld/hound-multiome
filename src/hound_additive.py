"""Exact mouse schedule with additive, bounded auxiliary trunk gradients."""
import math
import numpy as np
import torch


def schedule(mouse_train, primate_train, epoch, seed, batch, auxiliary_batch, polish=False):
    rng=np.random.default_rng(seed+epoch)
    mouse=np.concatenate([rng.permutation(mouse_train) for _ in range(1 if polish else 2)])
    steps=math.ceil(len(mouse)/batch)
    if polish:return mouse,{}
    names=np.concatenate([np.full(len(ids),name) for name,ids in sorted(primate_train.items())])
    ids=np.concatenate([ids for name,ids in sorted(primate_train.items())])
    order=np.random.default_rng(seed+100003+epoch).permutation(len(ids));names=names[order];ids=ids[order]
    chunks=math.ceil(len(ids)/auxiliary_batch);assert 0<chunks<=steps
    slots=np.linspace(0,steps-1,chunks,dtype=int);assert len(np.unique(slots))==chunks
    extra={int(slot):(ids[j*auxiliary_batch:(j+1)*auxiliary_batch],names[j*auxiliary_batch:(j+1)*auxiliary_batch]) for j,slot in enumerate(slots)}
    return mouse,extra


def norm(grads):
    values=[g.float().square().sum() for g in grads if g is not None]
    assert values
    return torch.stack(values).sum().sqrt()


def add_auxiliary(loss, trunk, mouse_head, primate_head, ratio, clip):
    """Primary gradients are already clipped exactly as in the mouse control.

    autograd.grad never writes the mouse .grad buffers. Auxiliary heads have
    independent clipping; their large gradients cannot rescale the mouse head.
    The shared trunk's final clip scales both trunk components equally.
    """
    values=torch.autograd.grad(loss,trunk+mouse_head+primate_head,allow_unused=True)
    return merge_auxiliary(values,trunk,mouse_head,primate_head,ratio,clip)


def merge_auxiliary(values, trunk, mouse_head, primate_head, ratio, clip):
    assert 0.25<=ratio<=0.5
    n=len(trunk);m=len(mouse_head)
    assert all(g is None for g in values[n:n+m]),'Primate graph reaches mouse head'
    primary=norm([p.grad for p in trunk]);secondary=norm(values[:n])
    assert bool(torch.isfinite(primary)&torch.isfinite(secondary)) and float(primary)>0 and float(secondary)>0
    scale=(ratio*primary/secondary).detach()
    scalar=float(scale)
    for p,g in zip(trunk,values[:n]):
        if g is not None:
            if p.grad is None:p.grad=scale*g
            else:p.grad.add_(g,alpha=scalar)
    for p,g in zip(primate_head,values[n+m:]):p.grad=g
    torch.nn.utils.clip_grad_norm_(primate_head,clip,error_if_nonfinite=True)
    merged=torch.nn.utils.clip_grad_norm_(trunk,clip,error_if_nonfinite=True)
    realized=scale*secondary/primary
    assert abs(float(realized)-ratio)<1e-5
    return dict(primary_trunk_norm=float(primary),unscaled_auxiliary_trunk_norm=float(secondary),
        auxiliary_scale=float(scale),auxiliary_trunk_ratio=float(realized),merged_trunk_norm_before_final_clip=float(merged))


def validate_config(config, original, preparation=False):
    """All curation/representation/optimizer fields remain bound to the control."""
    changed={'source_species','mouse_peaks_per_joint_epoch','primate_peaks_per_joint_epoch',
        'matched_control','primate_selection_scope','additive','consistency_objective','consistency_temperature','reuse_control_run'}
    if preparation:changed.update(['device','microbatch','inference_microbatch'])
    assert {k:v for k,v in config.items() if k not in changed}=={k:v for k,v in original.items() if k not in changed}
    assert config['source_species']==['Macaque','Marmoset']
    assert config['mouse_peaks_per_joint_epoch']==50000 and config['primate_peaks_per_joint_epoch']=='positive_reliability_once'
    assert config['consistency_objective']=='symmetric_infonce' and config['consistency_temperature']==.2
    assert config['additive']['minimum_reliability']==0 and config['additive']['gradient_check_peaks']==256
    assert .25<=config['additive']['trunk_gradient_ratio']<=.5

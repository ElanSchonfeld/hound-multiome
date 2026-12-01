"""Place the complete insert at a fixed center in an independent background."""
import torch


def check_preparation(config,registered):
    keys=('seed','base_checkpoint_sha','sealed_fold','tss_flank','specialist_peaks','min_fit_counts','min_positive_fit_cells','microstates')
    assert all(config[k]==registered[k] for k in keys), 'Preparation parameters changed: rebuild fitting-only specialist preparation before reusing it'


def insert_context(tokens,offsets,length,background):
    """Both profile and frozen-mean branches must consume this same returned input.

    Token 4 encodes unknown sequence as four zero channels in the existing model.
    It represents missing context, not a biologically established neutral flank.
    Alternative backgrounds must be generated independently of genomic flanks.
    Recenter the insert so genomic coordinate phase does not enter inference.
    """
    assert tokens.ndim==2 and tokens.shape==background.shape
    assert offsets.shape==(len(tokens),) and length>0
    assert torch.all(offsets>=0) and torch.all(offsets+length<=tokens.shape[1])
    positions=offsets[:,None]+torch.arange(length,device=tokens.device)[None]
    core=tokens.gather(1,positions)
    center=(tokens.shape[1]-length)//2
    return torch.cat([background[:,:center],core,background[:,center+length:]],dim=1)

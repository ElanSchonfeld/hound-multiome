"""Fixed motif evidence and an identity-initialized biological profile correction."""
import numpy as np
import torch
from torch import nn


def distinct_sites(hits):
    """Merge overlapping hits within a motif family, including paralog matches.

    Coordinates are half-open. Equal best hits retain their mean center and
    strand mass, so reversing a sequence does not change a tie-breaking rule.
    Each input row is (start, end, normalized_strength, forward_strand_mass).
    """
    components=[]
    for hit in sorted(hits):
        if not components or hit[0]>=max(x[1] for x in components[-1]):components.append([hit])
        else:components[-1].append(hit)
    result=[]
    for component in components:
        strength=max(x[2] for x in component)
        best=[x for x in component if abs(x[2]-strength)<1e-6]
        result.append((np.mean([(x[0]+x[1])/2 for x in best]),strength,np.mean([x[3] for x in best])))
    return result


def site_features(families,bins=16,length=501):
    """Family x positional bin x orientation x (count, strength), raw evidence."""
    out=np.zeros((len(families),bins,2,2),np.float32)
    for family,hits in enumerate(families):
        for center,strength,forward in distinct_sites(hits):
            # Linear deposition makes central sites and reverse complements exact.
            position=np.clip(center/length*bins-.5,0,bins-1)
            lo=int(np.floor(position));hi=min(lo+1,bins-1);fraction=position-lo
            for b,weight in [(lo,1-fraction),(hi,fraction)]:
                for strand,mass in [(0,forward),(1,1-forward)]:
                    out[family,b,strand]+=weight*mass*np.array([1,strength])
    return out


def reverse_features(x):
    return x.flip((-3,-2))


class MotifCorrection(nn.Module):
    """Shared spatial motif interactions, independent 27-factor species outputs.

    The zero output projections preserve every starting coefficient exactly.
    No depth coefficient, population label, or ATAC measurement enters forward.
    """
    def __init__(self,families,bins=16,width=64,species=('Mouse','Macaque','Marmoset')):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(families*bins*4,width),nn.GELU(),nn.Linear(width,width),nn.GELU())
        self.outputs=nn.ModuleDict({sp:nn.Linear(width,27,bias=False) for sp in species})
        for layer in self.outputs.values():nn.init.zeros_(layer.weight)
        assert sum(p.numel() for p in self.parameters())<1_000_000

    def forward(self,x,species):
        x=torch.log1p(x.float())
        z=(self.encoder(x.flatten(1))+self.encoder(reverse_features(x).flatten(1)))*.5
        delta=self.outputs[species](z)
        return torch.cat([delta,torch.zeros_like(delta[:,:1])],-1)

"""A zero-initialized sequence correction to a frozen RNA count predictor."""
import math
import torch
from torch import nn

class FrozenRNAReadout(nn.Module):
    def __init__(self,rna,features=1536,rank=8):
        super().__init__();self.rna=rna.requires_grad_(False).eval();self.rank=rank
        self.rna_projection=nn.Linear(rna.output.in_features,rank)
        self.dna_projection=nn.Linear(features,rank)
        self.feature_bias=nn.Linear(features,1)
        nn.init.zeros_(self.rna_projection.weight);nn.init.zeros_(self.rna_projection.bias)
        nn.init.xavier_uniform_(self.dna_projection.weight);nn.init.zeros_(self.dna_projection.bias)
        nn.init.zeros_(self.feature_bias.weight);nn.init.zeros_(self.feature_bias.bias)

    def train(self,mode=True):
        super().train(mode);self.rna.eval();return self

    def forward(self,x,features,columns):
        with torch.no_grad():
            latent=self.rna.encoder(x)
            base=nn.functional.linear(latent,self.rna.output.weight[columns],self.rna.output.bias[columns])
        correction=self.rna_projection(latent)@self.dna_projection(features).T/math.sqrt(self.rank)
        return base+correction+self.feature_bias(features).T

def pool_interval(embedding,start,end,output_start,bin_bp=32):
    """Mean of overlapping bin features, weighted by exact half-open overlap."""
    first=(start-output_start)//bin_bp;stop=(end-output_start+bin_bp-1)//bin_bp
    assert 0<=first<stop<=embedding.shape[-1]
    left=output_start+torch.arange(first,stop,device=embedding.device)*bin_bp
    weights=(torch.minimum(left+bin_bp,torch.tensor(end,device=left.device))-torch.maximum(left,torch.tensor(start,device=left.device))).to(embedding.dtype)
    assert int(weights.sum().item())==end-start
    return (embedding[...,first:stop]*weights).sum(-1)/(end-start)

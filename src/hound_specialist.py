"""Fixed-mean cell allocation with training-only contrast calibration."""
import math
import torch


class Specialist(torch.nn.Module):
    def __init__(self, reference, dimensions):
        super().__init__();old=reference['W'].shape[0]
        assert old==28 and dimensions>=old
        self.W=torch.nn.Parameter(torch.zeros(dimensions,reference['W'].shape[1]))
        self.u=torch.nn.Parameter(torch.zeros(dimensions))
        with torch.no_grad():
            self.W[:old].copy_(reference['W']/math.sqrt(old))
            self.u[:old].copy_(reference['u'])
        self.log_temperature=torch.nn.Parameter(torch.tensor(0.))
    def forward(self,h,z):
        w=self.u+z@self.W.T
        depth=h[:,27:28]@w[:,27:28].T
        biological=h@w.T-depth
        return depth+self.log_temperature.clamp(math.log(.5),math.log(4.)).exp()*biological


def allocation(eta, total, fitting_eta):
    """Use the same fitting-population denominator for fitting and new cells."""
    return torch.exp(eta-torch.logsumexp(fitting_eta,dim=0))*total


def specialist_loss(eta,y,groups,halves,exposure,correlation_weight,amplitude_weight):
    """Equal-peak microstate cross entropy and split-cell noise-corrected amplitude.

    RNA depth remains in eta. Training ATAC exposure enters the diagnostic rate
    contrasts; it is not substituted into the RNA-only inference path.
    """
    g=int(groups.max())+1;logp=eta-torch.logsumexp(eta,dim=0)
    pg=torch.zeros((g,y.shape[1]),device=y.device);yg=torch.zeros_like(pg)
    pg.index_add_(0,groups,logp.exp());yg.index_add_(0,groups,y)
    ce=-(yg/yg.sum(0).clamp_min(1)*pg.clamp_min(1e-20).log()).sum(0)
    rates=[]
    for half in (0,1):
        mask=halves==half;Y=torch.zeros_like(pg);E=torch.zeros(g,device=y.device)
        Y.index_add_(0,groups[mask],y[mask]);E.index_add_(0,groups[mask],exposure[mask])
        rate=(Y/E[:,None].clamp_min(1e-10))/(Y.sum(0)/E.sum()).clamp_min(1e-10)
        rates.append(rate)
    E=torch.zeros(g,device=y.device);E.index_add_(0,groups,exposure)
    weights=E/E.sum()
    center=lambda x:x-(x*weights[:,None]).sum(0)
    a,b=[center(x) for x in rates];observed=(a+b)/2
    prediction=center(pg/weights[:,None].clamp_min(1e-10))
    cov=(a*b*weights[:,None]).sum(0);pv=(prediction.square()*weights[:,None]).sum(0)
    ov=(observed.square()*weights[:,None]).sum(0)
    cosine=(prediction*observed*weights[:,None]).sum(0)/(pv*ov).clamp_min(1e-12).sqrt()
    good=cov>1e-8
    corr=((1-cosine)*good).sum()/good.sum().clamp_min(1)
    amplitude=((.5*(pv.clamp_min(1e-8).log()-cov.clamp_min(1e-8).log())).square().clamp_max(16)*good).sum()/good.sum().clamp_min(1)
    loss=ce.mean()+correlation_weight*corr+amplitude_weight*amplitude
    return loss,dict(profile=float(ce.mean().detach()),correlation=float(corr.detach()),amplitude=float(amplitude.detach()))

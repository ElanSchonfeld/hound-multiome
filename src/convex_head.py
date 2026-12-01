"""Full-batch convex fit of the direct head: log mu = o_c + b + u.h_c + v.z_p + h_c W z_p / sqrt(k)."""
import math
import numpy as np
import torch
from scipy.optimize import minimize


class ConvexHead:
    def __init__(self,h,offset,z_blocks,counts,device='cpu',dtype=torch.float64,penalty=1e-6,bounds=(-18,12)):
        """h: cells x k (fitting-scaled); offset: cells; z_blocks: list of peaks x F arrays; counts: sparse cells x peaks."""
        self.k=h.shape[1];self.F=z_blocks[0].shape[1];self.n=h.shape[0];self.P=sum(len(z) for z in z_blocks)
        self.N=float(self.n)*self.P;self.penalty=penalty;self.bounds=bounds;self.dt=dtype;self.dev=device
        self.h=torch.as_tensor(h,dtype=dtype,device=device);self.o=torch.as_tensor(offset,dtype=dtype,device=device)
        self.z=[torch.as_tensor(z,dtype=dtype,device=device) for z in z_blocks]
        # Sufficient statistics of y for the linear part of the loss, in float64.
        y=counts.tocsr().astype(np.float64);z=np.concatenate([np.asarray(b,dtype=np.float64) for b in z_blocks])
        assert y.shape==(self.n,self.P)
        rows=np.asarray(y.sum(1)).ravel();cols=np.asarray(y.sum(0)).ravel();h64=np.asarray(h,dtype=np.float64)
        self.stats=dict(total=rows.sum(),offset=float(rows@np.asarray(offset,dtype=np.float64)),
            h=h64.T@rows,z=z.T@cols,hz=h64.T@np.asarray(y@z))
        self.size=1+self.k+self.F+self.k*self.F;self.clamped=0

    def unpack(self,theta):
        k,F=self.k,self.F
        return theta[0],theta[1:1+k],theta[1+k:1+k+F],theta[1+k+F:].reshape(k,F)

    def objective(self,theta):
        b,u,v,W=self.unpack(theta);s=self.stats;scale=math.sqrt(self.k)
        t=lambda a:torch.as_tensor(a,dtype=self.dt,device=self.dev)
        Wt,ut,vt=t(W),t(u),t(v);cell=self.o+float(b)+self.h@ut
        total=0.;gu=np.zeros(self.k);gv=np.zeros(self.F);gW=np.zeros((self.k,self.F));self.clamped=0
        with torch.no_grad():
            for z in self.z:
                eta=self.h@(Wt@z.T)/scale+cell[:,None]+(z@vt)[None,:]
                self.clamped+=int(((eta<self.bounds[0])|(eta>self.bounds[1])).sum())
                e=eta.clamp(*self.bounds).exp()
                total+=float(e.sum(dtype=self.dt));rows=e.sum(1);cols=e.sum(0)
                gu+=(self.h.T@rows).cpu().double().numpy();gv+=(z.T@cols).cpu().double().numpy()
                gW+=((self.h.T@e)@z).cpu().double().numpy()/scale
        linear=b*s['total']+s['offset']+u@s['h']+v@s['z']+np.sum(W*s['hz'])/scale
        loss=(total-linear)/self.N+self.penalty/2*(u@u+v@v+np.sum(W*W))
        grad=np.concatenate([[total-s['total']],gu-s['h'],gv-s['z'],(gW-s['hz']/scale).ravel()])/self.N
        grad[1:]+=self.penalty*theta[1:]
        return loss,grad

    def initial(self):
        theta=np.zeros(self.size);theta[0]=math.log(self.stats['total']/self.N)-float(self.o.mean());return theta

    def fit(self,theta=None,max_iter=2000,gtol=1e-9,callback=None):
        theta=self.initial() if theta is None else theta
        result=minimize(self.objective,theta,jac=True,method='L-BFGS-B',callback=callback,
            options=dict(maxiter=max_iter,maxcor=20,gtol=gtol,ftol=1e-14))
        return result


def predict(theta,k,F,h,offset,z,scale=None,bounds=(-18,12)):
    """Expected counts for cells x peaks, float64 numpy."""
    b,u,v,W=theta[0],theta[1:1+k],theta[1+k:1+k+F],theta[1+k+F:].reshape(k,F)
    eta=(h@W)@z.T/math.sqrt(k)+(offset+b+h@u)[:,None]+(z@v)[None,:]
    return np.exp(np.clip(eta,*bounds))

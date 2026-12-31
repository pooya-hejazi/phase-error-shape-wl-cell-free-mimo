"""Standalone 16-prototype receiver, without benchmark competitors or payload truth."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from stream7 import (np,Setup,Gate,serving,COUNT,TAU,L,B,N,nominal,template,noise_model,spatial)
from compact7 import CENTERS,lift,LAG
from temporal import NOISE,ALPHA


def real_maps(basis,cov):
    """Solve the real 48 by 48 regression directly in double precision."""
    h,yp,ordinary,complement=basis
    total=cov.sum(-1)
    m=np.exp(-.5*np.diagonal(total,axis1=1,axis2=2))
    base=m[:,:,None]*m[:,None,:]
    factors=np.stack((total,cov[...,0],cov[...,1]),axis=-1)
    weight=base*np.exp(total)*ALPHA**LAG
    def terms(sign):
        end=weight if sign==1 else np.zeros_like(base)
        return np.concatenate((base[...,None]*np.expm1(sign*factors),end[...,None]),axis=-1)
    c,p=terms(1),terms(-1)
    def block(i):
        # The four real blocks use twice the real-coordinate covariance throughout.
        a,b=ordinary[i],complement[i]
        # All temporal coefficients are real. Compute needed slices directly.
        if i:
            def project(v,u):
                return np.einsum("btuq,rijq->brtiuj",v[:,1:,1:],u,optimize=True).reshape(len(m),80,24,24)
        else:
            def project(v,u):
                return np.einsum("btq,rijq->britj",v[:,0,1:],u,optimize=True).reshape(len(m),80,8,24)
        x,y=project(c,a),project(p,b)
        return np.concatenate([np.concatenate([x.real+y.real,y.imag-x.imag],-1),
                               np.concatenate([x.imag+y.imag,x.real-y.real],-1)],-2)
    M=block(1)
    M+=NOISE*np.eye(48)
    W=np.linalg.solve(M,block(0).swapaxes(-2,-1)).swapaxes(-2,-1)
    mu=(m[:,None,1:,None]*yp[None,:,None,:]).reshape(len(m),80,24)
    mean=np.concatenate([mu.real,mu.imag],-1)
    ref=m[:,0,None,None]*np.concatenate([h.real,h.imag],-1)
    offset=ref-(W@mean[...,None])[...,0]
    return np.concatenate([W,offset[...,None]],axis=-1)


def prepare(basis):
    book=np.empty((COUNT,80,16,49),np.float32)
    for i in range(0,COUNT,4):
        book[i:i+4]=real_maps(basis,lift(CENTERS[i:i+4]))
    return book


class Receiver(Setup):
    """One instance per geometry. Call step on each consecutive 3-block pilot window."""
    def __init__(self,net):
        self.serve=s=serving(net)
        r=s[0].ravel()
        local=(r[:,None]//(L//B))*L+net.ap[r]
        self.loc=local[:,None,:]+TAU*L*np.arange(2,-1,-1)[None,:,None]
        self.gate=Gate(net)
        basis=spatial(net,s)
        self.book=prepare(basis)
        self.nom=real_maps(basis,lift(CENTERS[:1]))[0]
        self.v0=noise_model(net,s[2],nominal()[0])
        self.delta=noise_model(net,s[2],nominal(4)[0])-self.v0
        # The clock branch has a distinct transition law.
        from episode import receiver
        from compact7 import pack
        fast=receiver(net,s,*template("clock"))
        self.fast=pack(fast["w"].reshape(80,8,-1),fast["b"].reshape(80,8),np.float64)
        self.reset()

    def step(self,pilots,publish_standby=None):
        if pilots.shape!=(3,TAU,L,N) or not np.iscomplexobj(pilots) or not np.isfinite(pilots).all():
            raise ValueError("Expected three finite complex pilot blocks, shape (3,10,100,4)")
        x,nominal_output=self.nominal(pilots)
        if publish_standby is not None:
            publish_standby(*nominal_output)
        action,blend=self.gate.step(pilots[-2],pilots[-1])
        self.update(action)
        if action=="hold":
            return nominal_output,nominal_output,action
        adjusted=self.clock(x) if action=="clock" else self.compact(x,action,blend)
        return nominal_output,adjusted,action

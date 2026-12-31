"""Causal CPU receiver steps. No payload truth or onset arguments."""
from compact7 import np,STEP,INDEX,pack,apply,lift,build,coefficients
from episode import (K,L,B,N,WIDTH,TAU,FIRST,serving,receiver,nominal,ALPHA)
from actions6 import LIMITS
from alarms6 import geometry,NOISE
from regime import template
from history6 import spatial
from rates import noise_model
from time import perf_counter_ns as tick

COUNT=16
ENTRY=LIMITS["one"]


def metric(est,v0,delta,blend):
    g=np.sqrt((est.real**2+est.imag**2).sum(1))
    v=est/np.where(g>0,g,1.)[:,None]
    v[g==0,0]=1.
    def project(a):
        return np.einsum("ki,ki->k",v.conj(),(a@v[...,None])[...,0]).real
    s=project(v0)
    if blend:
        s+=blend*project(delta)
    d=g*g+s
    return v,g/d,s/d


class Gate:
    def __init__(self,net):
        _,_,diff,los,power,q=geometry(net.ell,net.diff,net.ue)
        floor=NOISE+(1-ALPHA)*diff
        p=los+ALPHA*diff
        w=p/(floor+.1*p)**2
        den=(p*w).sum()
        self.w=(w/(2*N*den)).ravel()
        self.bias=(floor*w).sum()/den
        self.q=(q/(power/(power+diff+NOISE)).sum()).ravel()
        self.reset()

    def reset(self):
        self.j=0.
        self.age=17
        self.clock=False

    def step(self,older,latest):
        delta=latest-older
        x=(delta.real**2+delta.imag**2).sum(-1)
        j=self.w@x.ravel()-self.bias
        consecutive=self.age==0
        active=bool(j>(.85*ENTRY if consecutive else ENTRY))
        value=(j+self.j)*.5 if consecutive else j
        self.j=j
        self.age=0 if active else self.age+1
        if active:
            self.clock=bool(consecutive and value>.042 and np.vdot(self.q,latest.ravel()).real>.888)
        if self.clock:
            return ("clock" if active else "hold"),0.
        if active:
            return "active",.25*max(0.,min(1.,(value-.028)/.010))
        return ("return" if self.age<=16 else "hold"),0.


class Setup:
    """Prepare matched policies on the same geometry. Times for alternatives are disjoint."""
    def __init__(self,net):
        t=tick()
        self.serve=s=serving(net)
        r=s[0].ravel()
        local=(r[:,None]//(L//B))*L+net.ap[r]
        self.loc=local[:,None,:]+TAU*L*np.arange(2,-1,-1)[None,:,None]
        def stationary(model):
            rec=receiver(net,s,*model)
            return pack(rec["w"].reshape(80,8,-1),rec["b"].reshape(80,8),np.float64),rec["noise"]
        self.nom,self.v0=stationary(nominal())
        a=tick()
        self.gate=Gate(net)
        self.fast,_=stationary(template("clock"))
        self.delta=noise_model(net,s[2],nominal(4)[0])-self.v0
        b=tick()
        self.mid,_=stationary(nominal(2.25))
        self.high,_=stationary(nominal(4))
        c=tick()
        self.basis=spatial(net,s)
        d=tick()
        self.book=build(self.basis,COUNT)
        e=tick()
        self.setup=np.diff([t,a,b,c,d,e])*1.e-6
        self.reset()

    def reset(self):
        self.gate.reset()
        self.z=np.zeros(8)

    def nominal(self,pilots):
        # The input is the three most recent complete despread blocks, oldest first.
        x=np.take(pilots.reshape(-1,N),self.loc,axis=0).reshape(80,24)
        return x,metric(apply(self.nom,x),self.v0,self.delta,0.)

    def update(self,action):
        self.z=STEP@self.z
        self.z[-1]=action in ("active","clock")

    def clock(self,x):
        return metric(apply(self.fast,x),self.v0,self.delta,0.)

    def stationary(self,x,action,blend):
        mat=self.high if action=="active" else self.mid
        return metric(apply(mat,x),self.v0,self.delta,blend)

    def full(self,x,action,blend):
        w,b=coefficients(self.basis,lift(self.z[None]))
        u=np.concatenate((x,x.conj()),axis=1)
        z=(b[0]+(w[0]@u[...,None])[...,0]).reshape(K,WIDTH)
        return metric(z,self.v0,self.delta,blend)

    def compact(self,x,action,blend):
        index=INDEX[:COUNT]
        code=(index[:,:8]@self.z+index[:,8]).argmax()
        est=apply(self.book[code],x).astype(np.complex128)
        return metric(est,self.v0,self.delta,blend)

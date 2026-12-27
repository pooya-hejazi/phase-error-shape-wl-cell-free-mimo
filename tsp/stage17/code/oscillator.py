"""Stationary discrete-time tracking residuals and unequal reference observations."""
import numpy as np
from temporal import K,L,N,REF,ALPHA,cn

POLES=((.94,.09),(.88,.16))
MAX_LAG=10


def loop(radius,angle,c):
    """Match lag one at unit variance using positive component powers."""
    delta=radius**2
    tau=2*radius*np.cos(angle)
    p=2-tau
    i=1-tau+delta
    a=np.array([[1-p,1.],[-i,1.]])
    c0=i*(2*c+1-tau-delta)
    c1=tau-(1+delta)*c
    qv=.2*min(c0/i**2,(c1+c0/6)/(i**2/6+p*(p-i)))
    qf=c0-i*i*qv
    qw=c1+qf/6-p*(p-i)*qv
    assert min(qw,qf,qv)>0 and max(abs(np.linalg.eigvals(a)))<1
    q=np.diag([qw,0.])+qf*np.array([[1/3,.5],[.5,1]])+qv*np.outer([p,i],[p,i])
    cov=np.linalg.solve(np.eye(4)-np.kron(a,a),q.ravel()).reshape(2,2)
    assert np.max(abs(a@cov@a.T+q-cov))<1e-12
    assert abs(cov[0,0]-1)<1e-12 and abs((a@cov)[0,0]-c)<1e-12
    return a,q,cov,(qw,qf,qv)


LOOPS=[loop(*params,c) for params,c in zip(POLES,REF)]


def kernels(first_order=False,private=REF[2]):
    lag=np.arange(MAX_LAG+1)
    if first_order:
        return (REF[0]**lag,REF[1]**lag,private**lag)
    def profile(a,q,cov,powers):
        return np.array([(np.linalg.matrix_power(a,n)@cov)[0,0] for n in lag])
    return (*[profile(*spec) for spec in LOOPS],private**lag)


def track(rng,spec,v,length):
    a,q,cov,_=spec
    state=rng.normal(size=(*v.shape,2))@np.linalg.cholesky(cov).T
    noise=rng.normal(size=(length,*v.shape,2))@np.linalg.cholesky(q).T
    y=np.empty((length,*v.shape))
    for j in range(length):
        y[j]=state[...,0]
        state=state@a.T+noise[j]
    return np.sqrt(v)*y


def ar(x,r):
    x[1:]*=np.sqrt(1-r*r)
    for j in range(1,len(x)):
        x[j]+=r*x[j-1]
    return x


def references(net,seed):
    """Each group only selects its scheduled times. Noise is shared between cap controls."""
    rng=np.random.default_rng([26031,seed])
    t=256
    vu,va,ve=net.variances
    u=track(rng,LOOPS[0],vu,t)
    a=track(rng,LOOPS[1],va,t)
    e=ar(rng.normal(size=(t,K,L)),REF[2])*np.sqrt(ve)
    ph=np.exp(1j*(u[:,:,None]-a[:,None,:]+e))
    spec=N*(net.power-net.diff)
    d=net.diff/spec
    fading=ar(cn(rng,ph.shape),ALPHA)*np.sqrt(d)
    return ph*(1+fading),cn(rng,ph.shape)/np.sqrt(spec),d,spec


if __name__=="__main__":
    for tag,spec,corr in zip(("UE","AP"),LOOPS,kernels()):
        print(tag,spec[0],spec[3],corr,sep="\n")

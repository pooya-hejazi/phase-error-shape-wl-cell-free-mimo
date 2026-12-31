"""Generate one physical path. Decisions below only see known signatures and ordinary pilots."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
from pathlib import Path
import numpy as np
from temporal import K,L,N,TAU,B,Q,NOISE,ALPHA,REF,cn,layout
from oscillator import LOOPS
from rates import F,save,ProcessPoolExecutor,perf_counter

W=32
M0=np.exp(-.1625/2)
SCENES=("steady","quiet","high","split","private")
STRESS=("brief","memory")
MENUS=(80,160,320,640,1280,2560)
ROOT=Path(__file__).resolve().parent
WORKERS=6


def drive(net,scene,seed):
    """The first changed innovation moves the old state into the new regime."""
    assert scene in SCENES+STRESS+("medium",)
    rng=np.random.default_rng([432201,seed])
    when=int(rng.integers(32,352)) if scene!="steady" else F
    change=slice(when,when+64 if scene=="brief" else F)
    u,a,e=net.variances
    su=np.tile(np.sqrt(u),(F,1))
    sa=np.tile(np.sqrt(a),(F,1))
    se=np.ones(F)
    rho=np.full(F,REF[2])
    if scene in ("quiet","high","brief","medium"):
        factor={"quiet":.25,"medium":1.5}.get(scene,2.)
        su[change]*=factor
        sa[change]*=factor
    if scene=="split":
        for v in (su,sa):
            v[change]*=np.where(rng.permutation(v.shape[1])<v.shape[1]//2,.25,2.2)
    if scene=="private":
        se[change]=3.8
        rho[change]=.2
    if scene=="memory":
        rho[change]=.1
    return when,su,sa,se[:,None,None]*np.sqrt(e),rho


def loop_path(rng,spec,sigma,steps=None):
    a,q,cov,_=spec
    state=rng.normal(size=(sigma.shape[1],2))@np.linalg.cholesky(cov).T*sigma[0,:,None]
    draws=(rng.normal(size=sigma.shape+(2,))@np.linalg.cholesky(q).T)*sigma[...,None]
    trans={1:a}
    if steps is not None:
        for k in set(steps)-{1}:
            mat=np.linalg.matrix_power(a,int(k))
            target=cov-mat@cov@mat.T
            # Reuse the same standard innovations by replacing their Cholesky factor.
            mask=steps==k
            draws[mask]=draws[mask]@np.linalg.solve(np.linalg.cholesky(q).T,np.linalg.cholesky(target).T)
            trans[k]=mat
    out=np.empty_like(sigma)
    out[0]=state[:,0]
    for t in range(1,len(out)):
        mat=a if steps is None else trans[steps[t]]
        state=state@mat.T+draws[t]
        out[t]=state[:,0]
    return out


def physical(net,seed,scene,record=True):
    if isinstance(scene,tuple):
        from regime import switched
        when,su,sa,se,rho,ku,ka=switched(net,seed,*scene)
    else:
        when,su,sa,se,rho=drive(net,scene,seed)
        ku=ka=None
    rng=np.random.default_rng([432203,seed])
    u=loop_path(rng,LOOPS[0],su,ku)
    a=loop_path(rng,LOOPS[1],sa,ka)
    e=rng.normal(size=se.shape)*se
    for t in range(1,F):
        e[t]=rho[t]*e[t-1]+np.sqrt(1-rho[t]**2)*e[t]
    users=net.ue[::L//B].reshape(-1)
    pilots=np.sqrt(NOISE)*cn(rng,(F,TAU,L,N))
    channel=np.empty((F,K,L,N),complex) if record else None
    std=np.sqrt(net.diff[...,None])
    for first in range(0,F,W):
        sl=slice(first,first+W)
        g=cn(rng,(W,K,L,N))
        g[int(first==0):]*=np.sqrt(1-ALPHA**2)
        if first:
            g[0]+=ALPHA*last
        for t in range(1,W):
            g[t]+=ALPHA*g[t-1]
        last=g[-1].copy()
        phase=np.exp(1j*(u[sl,:,None]-a[sl,None,:]+e[sl]))
        h=(net.ell+std*g)*phase[...,None]
        pilots[sl]+=h[:,users].reshape(W,TAU,Q,L,N).sum(2)
        if record:
            channel[sl]=h
    return when,pilots,channel


def monitor(ell,diff,assignment,pilots):
    """Feature j uses only the ordinary pilots in window j, including its 31 increments."""
    users=assignment[::L//B]
    b=ell[users].sum(1)
    d=diff[users].sum(1)
    power=(abs(b)**2).sum(-1)
    den=power+d+NOISE
    windows=pilots[:F-W].reshape(-1,W,TAU,L,N)
    z=np.einsum("wtpan,pan->w",windows,(b.conj()/den[...,None])).real
    strength=(power/den).sum()
    if strength<=0:
        return np.full(len(z),M0),np.zeros(len(z))
    z/=W*strength
    delta=np.diff(windows,axis=1)
    total=(abs(ell[users])**2).sum((1,3))+N*d
    excess=(abs(delta)**2).sum(-1).mean(1)/2-N*(NOISE+(1-ALPHA)*d)
    norm=total+N*NOISE
    jump=(excess/norm).sum((1,2))/(total/norm).sum()
    return z,jump


def excursions(z):
    x=z-M0
    return np.maximum(np.minimum(x[1:],x[:-1]),np.minimum(-x[1:],-x[:-1]))


def alarm(z,jump,band):
    cross=np.flatnonzero(excursions(z)>band)
    if not len(cross):
        return F,"none",M0,0.
    j=int(cross[0]+1)
    end=(j+1)*W
    state="up" if z[j]>M0 else ("fast" if jump[j]>.075 else ("deep" if z[j]<.77 else "mid"))
    return end,state+("_early" if end<=256 else "_late"),float(z[j]),float(jump[j])


def scaled(z):
    limit=.5/.30**2
    return float(np.clip((-2*np.log(np.clip(z,1e-8,1))-.01)/.1525,0,limit))


def null_max(seed):
    net=layout(seed)
    _,pilots,_=physical(net,seed,"steady",record=False)
    z,j=monitor(net.ell,net.diff,net.ue,pilots)
    return dict(seed=seed,peak=float(excursions(z).max()))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    start=perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        rows=list(pool.map(null_max,range(1000,1099)))
    band=sorted(r["peak"] for r in rows)[94]
    assert 0<band<M0 and sum(r["peak"]>band for r in rows)<=4
    save("null.csv",rows)
    print("Band",band,"seconds",round(perf_counter()-start,1))

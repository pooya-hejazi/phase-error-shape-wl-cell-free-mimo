"""Power-dependent phase attenuation, sparse-time scheduling and weighted closure fits."""
import numpy as np
from oscillator import kernels, references
from temporal import K,L,ALPHA

BUDGETS=((10,4),(10,16),(10,64),(40,16),(40,64))
# The integration variable is the square root of the complex signal-to-noise ratio.
def angular_gain(x,n=128):
    t,w=np.polynomial.legendre.leggauss(n)
    v=1+np.cos(np.pi*(t+1)/2)
    return np.sqrt(np.pi)*x/4*(np.exp(.5*x[...,None]**2*(v-2))@(w*v))


def attenuation(nu,c,order=12):
    """E phase and E consecutive phase product for correlated complex Gaussian errors."""
    assert np.all(nu>c) and np.min(c)>=0
    a=angular_gain(1/np.sqrt(nu))
    x,w=np.polynomial.hermite.hermgauss(order)
    z=(x[:,None]+1j*x[None,:]).ravel()
    arg=abs(1+np.sqrt(c[...,None])*z)/np.sqrt((nu-c)[...,None])
    axis=np.linspace(0,np.ceil(arg.max()),int(np.ceil(arg.max()))*2000+1)
    b=np.interp(arg,axis,angular_gain(axis))**2@(np.outer(w,w).ravel()/np.pi)
    assert min(a.min(),b.min())>0 and max(a.max(),b.max())<=1+1e-10
    return a,b


def closure_sum(y):
    """Real sum over all unordered rectangles, using row inner products."""
    s=y@y.conj().swapaxes(-1,-2)
    p=abs(y)**2
    z=abs(s)**2-p@p.swapaxes(-1,-2)
    return (z.sum(axis=(-2,-1))-np.trace(z,axis1=-2,axis2=-1))/4


def shared(y,a):
    """Log ratio of same-time ordinary and complementary pair sums."""
    def terms(values):
        p=values.sum(axis=-1)
        return abs(p)**2-(abs(values)**2).sum(axis=-1),(p*p-(values**2).sum(axis=-1)).real
    def adjust(g,f):
        return np.clip(.5*np.log(np.maximum(g,1e-10)/np.maximum(f,1e-10)),0,.5)
    z=y*a[:,None]
    u,v=terms(z)
    vu=adjust(u.mean(axis=1),v.mean(axis=1)).ravel()
    u,v=terms(z.swapaxes(-1,-2))
    va=adjust(u.mean(axis=(0,1)),v.mean(axis=(0,1)))
    return vu,va


def legacy(y,a,b):
    """How often the unpooled log inversion is undefined, even with correct attenuation."""
    n,m=y.shape[:2]
    i,j=np.triu_indices(5,1)
    def tiles(z):
        return z.reshape(n,-1,y.shape[2]//5,5,L//5,5).transpose(1,0,2,4,3,5).reshape(-1,K*L//25,5,5)
    def prod(z):
        p=z[...,i,:]*z[...,j,:].conj()
        return p[...,i]*p[...,j].conj()
    r=prod(tiles(y))
    mean=r.real.mean(0)/prod(tiles(a))[0]
    lag=(r[1::2]*r[::2].conj()).real.mean(0)/prod(tiles(b))[0]
    bad=(mean<=0)|(lag<=0)
    return bad.mean(),bad.any(axis=(-2,-1)).mean()


def private(m0,m1,mult):
    # Pre-specified constrained fit; use a fixed nominal pair if logs are undefined.
    if min(m0,m1)<=0 or not np.isfinite(m0+m1):
        return .01,.70,True
    variance=float(np.clip(-2*np.log(m0)/mult,0,.2))
    if variance<1e-10:
        return 0.,.70,True
    return variance,float(np.clip(1+np.log(m1)/(mult*variance),0,.995)),False


def fit(y,a,b,cap,m):
    vu,va=shared(y,a)
    lag=y[:,1::2]*y[:,::2].conj()
    weight=(a*b)**2
    sub=vu[:,None]+va
    k=kernels()
    change=vu[:,None]*(1-k[0][1])+va*(1-k[1][1])
    link0=a*np.exp(-sub.reshape(a.shape)/2)
    link1=b*np.exp(-change.reshape(a.shape))
    pair0=(weight*y.real.mean(1)/link0).sum()/weight.sum()
    pair1=(weight*lag.real.mean(1)/link1).sum()/weight.sum()
    total=closure_sum(weight).sum()
    assert total>1e-10
    def avg(obs,correction):
        return closure_sum(obs*(weight/correction)[:,None]).sum()/obs.shape[1]/total
    r0=avg(y,a)
    r1=avg(lag,b)
    uncorrected=avg(lag,a*a)
    bad,tiles=legacy(y,a,b)
    estimates={"pair":(pair0,pair1,1),"closure":(r0,r1,4),"white":(r0,uncorrected,4)}
    for method,(x,z,size) in estimates.items():
        v,r,fallback=private(x,z,size)
        diag=dict(method=method,cap=cap,per_user=m,cost=K*m,level=x,lag=z,private=v,memory=r,
                  boundary=int(r in (0.,.995) or fallback),fallback=int(fallback),
                  bad_rectangle=bad,bad_tile=tiles)
        yield diag,(vu,va,np.full((K,L),v)),kernels(private=r)


def training(net,seed):
    clean,noise,d,power=references(net,seed)
    for cap in (10,40):
        groups=K//cap
        nu=d+1/(cap*power)
        a,b=(val.reshape(groups,cap,L) for val in attenuation(nu,ALPHA*d))
        for size,m in BUDGETS:
            if cap!=size:
                continue
            t=np.arange(m)
            time=(t//2)*2*groups+2*np.arange(groups)[:,None]+t%2
            assert np.all(np.diff(time,axis=1)[:,::2]==1) and len(np.unique(time))==groups*m
            ix=(time[:,:,None],np.arange(K).reshape(groups,1,cap))
            z=clean[ix]+noise[ix]/np.sqrt(cap)
            y=z/abs(z)
            for diag,variances,corr in fit(y,a,b,cap,m):
                diag.update(layout=seed,nu_med=np.median(nu),nu_p10=np.quantile(nu,.1),nu_p90=np.quantile(nu,.9),
                            private_mean=net.variances[2].mean(),
                            rmse_ue=np.mean((variances[0]-net.variances[0])**2)**.5,
                            rmse_ap=np.mean((variances[1]-net.variances[1])**2)**.5)
                yield diag,variances,corr

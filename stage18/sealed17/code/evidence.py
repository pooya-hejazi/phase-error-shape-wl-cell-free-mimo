"""Observable evidence. No hidden onset, regime, phase or channel sample is an input."""
from regime import STATES,template
from stream import np,TAU,L,B,N,ALPHA,NOISE,F
from oscillator import kernels

STEP=8
TIMES=np.arange(16,F,STEP)
LAGS=(1,4,8)
# Bins are indexed by regular pilot first and access point second.
def geometry(ell,diff,assignment):
    users=assignment[::L//B]
    v=ell[users]
    b=v.sum(1)
    d=diff[users].sum(1)
    los=(abs(v)**2).sum((1,3))/N
    power=(abs(b)**2).sum(-1)
    q=b/(power+d+NOISE)[...,None]
    return users,b,d,los,power,q


def features(geo,pilots):
    """Row i uses samples up to and including block TIMES[i]-1."""
    users,b,d,los,power,q=geo
    n=min(len(pilots),F-STEP)//STEP-1
    assert n>0
    sl=pilots[STEP:(n+1)*STEP]
    z=np.einsum("tpan,pan->tpa",sl,q.conj()).real.reshape(n,STEP,TAU,L).mean(1)
    weights=power/(power+d+NOISE)
    coherence=z.sum((1,2))/weights.sum()
    # Spatial variation in AP coherence, with small denominators regularized.
    spread=np.mean(((z-weights*coherence[:,None,None]).sum(1)/(weights.sum(0)+1))**2,axis=1)
    feats=[coherence,np.log(spread+1e-8)]
    for lag in LAGS:
        delta=sl-pilots[STEP-lag:(n+1)*STEP-lag]
        loss=1-ALPHA**lag
        x=(abs(delta)**2).sum(-1).reshape(n,STEP,TAU,L).mean(1)/(2*N)-NOISE-loss*d
        p=los+ALPHA**lag*d
        weight=p/(NOISE+loss*d+.10*p)**2
        value=(x*weight).sum((1,2))/(weight*p).sum()
        feats.append(value)
        if lag==1:
            # Excess dispersion of the lag flux across bins, including weak-link regularization.
            offset=(x-value[:,None,None]*p)/(NOISE+loss*d+.1*p)
            feats.append(np.log(np.mean(offset**2,axis=(1,2))+1e-9))
    return np.column_stack(feats)


def trailing(x,w):
    if w==1:
        return x
    y=np.cumsum(x,axis=0)
    return (y[w-1:]-np.concatenate((np.zeros_like(y[:1]),y[:-w]),axis=0))/w


def estimate(matrix):
    # matrix[state, independent layout, time, feature]
    result={}
    for width in (1,4):
        blocks=np.array([[trailing(x,width) for x in group] for group in matrix])
        x=blocks.reshape(len(STATES),-1,blocks.shape[-1])
        center=x.mean(1)
        cov=np.stack([np.cov(s.T) for s in x])
        reg=.9*cov+.1*np.eye(x.shape[-1])*cov
        result[str(width)]={"center":center.tolist(),"prec":np.linalg.inv(reg).tolist(),
                            "logdet":np.linalg.slogdet(reg)[1].tolist()}
    return result


def discriminants(x,fit):
    out=[]
    for width in (1,4):
        spec=fit[str(width)]
        h=trailing(x,width)
        r=h[:,None,:]-np.array(spec["center"])
        sq=np.einsum("tki,kij,tkj->tk",r,np.array(spec["prec"]),r)
        score=-.5*(sq+np.array(spec["logdet"]))
        full=np.zeros((len(x),len(STATES)))
        full[width-1:]=score-score[:,:1]
        out.append(full)
    return out


def realcov(c,p):
    return .5*np.concatenate((np.concatenate(((c+p).real,(p-c).imag),axis=2),
                               np.concatenate(((c+p).imag,(c-p).real),axis=2)),axis=1)


def conditional(ell,diff,assignment,key,model=None):
    """Per-bin exact second moments, used in a real Gaussian quasi-likelihood."""
    users=assignment[::L//B]
    h=ell[users].transpose(0,2,3,1).reshape(-1,N,4)
    summ=h.sum(-1)
    bh=summ[:,:,None]
    hT=h.swapaxes(-1,-2)
    spec,k=template(key) if model is None else model
    u,a,e=(p.flat[0] for p in spec)
    v=u+a+e
    d=diff[users].sum(1).ravel()
    m=np.exp(-v/2)
    mats=[]
    for lag in (0,1):
        ap=a*k[1][lag]
        total=ap+u*k[0][lag]+e*k[2][lag]
        def terms(sign):
            p0=np.expm1(sign*ap)
            p1=np.expm1(sign*total)-p0
            return m*m*(p0*bh@(bh.swapaxes(1,2).conj() if sign==1 else bh.swapaxes(1,2))
                       +p1*h@(hT.conj() if sign==1 else hT))
        diffuse=d*ALPHA**lag*np.exp(total-v)+NOISE*(lag==0)
        mats.append(realcov(terms(1)+np.eye(N)*diffuse[:,None,None],terms(-1)))
    mu=m*np.concatenate((summ.real,summ.imag),1)
    return mu,*mats


def bank(ell,diff,assignment,pilots):
    """Score y_t given y_{t-1} with all four antennas. Aggregate quadratic sufficient statistics."""
    n=min(len(pilots),F-STEP)//STEP-1
    assert n>0
    raw=pilots[STEP-1:(n+1)*STEP].reshape(-1,TAU*L,N)
    vec=np.concatenate((raw.real,raw.imag),axis=-1)
    diffvec=vec[1:]-vec[:-1]
    # The pair covariance is diagonalized by its sum and difference channels.
    def stats(x):
        r=x.reshape(n,STEP,-1,2*N).transpose(0,2,1,3)
        return r.sum(2),r.swapaxes(-1,-2)@r
    plus=stats((vec[1:]+vec[:-1])/np.sqrt(2))
    minus=stats(diffvec/np.sqrt(2))
    old=stats(vec[:-1])
    def energy(values,mu,mat):
        s,total=values
        sign,ld=np.linalg.slogdet(mat)
        assert np.all(sign==1)
        prec=np.linalg.inv(mat)
        g=np.einsum("bij,bj->bi",prec,mu)
        return (np.einsum("tbij,bij->t",total,prec)-2*np.einsum("tbi,bi->t",s,g)
               +STEP*(ld.sum()+(mu*g).sum()))
    result=[]
    for key in STATES:
        mu,c0,c1=conditional(ell,diff,assignment,key)
        result.append(-.5*(energy(plus,np.sqrt(2)*mu,c0+c1)+energy(minus,0*mu,c0-c1)
                          -energy(old,mu,c0)))
    a=np.stack(result,axis=1)
    return a-a[:,:1]

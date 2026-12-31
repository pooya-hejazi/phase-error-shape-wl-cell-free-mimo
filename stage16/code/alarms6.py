"""Per-block tests against an independent, complete-episode null calibration."""
from episode import (layout,physical,F,ROOT,np,save,ProcessPoolExecutor,WORKERS,N,FIRST,ALPHA,nominal)
from evidence import geometry,conditional,NOISE
from oscillator import LOOPS
import json

REF=nominal()
INJECTION=np.array([loop[1][0,0] for loop in LOOPS])
FACTOR=np.exp(-1.5*sum(v.flat[0]*q for v,q in zip(REF[0],INJECTION)))


def log_test(net,y):
    # The earlier pilot law is common, hence the joint log ratio equals the conditional one.
    args=(net.ell,net.diff,net.ue,"base")
    mu,v,c=conditional(*args)
    var,k=REF
    changed=tuple(a*(1+3*q) for a,q in zip(var,(*INJECTION,0)))
    mf,f,_=conditional(*args,model=(changed,k))
    assert np.allclose(mf,FACTOR*mu)
    l0=c@np.linalg.inv(v)
    e0=v-l0@c.swapaxes(1,2)
    e1=f-FACTOR**2*(v-e0)
    # Condition on y[n-1] to test the incoming transition into y[n].
    raw=y.reshape(len(y),-1,N)
    x=np.concatenate((raw.real,raw.imag),axis=-1).transpose(1,0,2)
    forecast=mu[:,None,:]+(x[:,:-1]-mu[:,None,:])@l0.swapaxes(1,2)
    def energy(x,mat):
        sign,ld=np.linalg.slogdet(mat)
        assert np.all(sign==1)
        return ld.sum()+np.einsum("bti,bti->t",x@np.linalg.inv(mat),x)
    return .5*(energy(x[:,1:]-forecast,e0)-energy(x[:,1:]-FACTOR*forecast,e1))


def signals(net,y):
    """Output at service time t uses at most pilot t-1, with -inf for ineligible slots."""
    _,_,d,los,_,_=geometry(net.ell,net.diff,net.ue)
    floor=NOISE+(1-ALPHA)*d
    p=los+ALPHA*d
    w=p/(floor+.1*p)**2
    raw=(abs(np.diff(y,axis=0))**2).sum(-1)/(2*N)-floor
    j=np.einsum("tpl,pl->t",raw,w)/(p*w).sum()
    def pad(x):
        return np.r_[np.full(FIRST,-np.inf),x]
    return {"one":pad(j[1:]),"two":pad((j[1:]+j[:-1])/2),
            "conditional":pad(log_test(net,y)[1:])}


def peaks(i):
    net=layout(i)
    _,y,_=physical(net,i,("base",False),record=False)
    return dict(seed=i,**{k:float(v.max()) for k,v in signals(net,y[:-1]).items()})


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        out=list(pool.map(peaks,range(28000,28099)))
    save("null6.csv",out)
    cut={k:sorted(r[k] for r in out)[94] for k in ("one","two","conditional")}
    (ROOT/"limits6.json").write_text(json.dumps(cut,indent=2))
    print(cut)

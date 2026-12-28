"""Evaluate all permissible interventions on one common continuous channel trajectory."""
from stream import (np,ROOT,F,W,SCENES,STRESS,MENUS,WORKERS,ProcessPoolExecutor,perf_counter,
                    layout,physical,monitor,alarm,scaled,save,cn,K,L,N,Q,B,TAU,ALPHA)
from temporal import D,HISTORY,Panel,solve_right
from rates import serving,noise_model,observe,TOTAL,WIDTH
from calibrate import attenuation,fit,kernels
from dataclasses import replace
import csv
import sys

ACTIONS=("hold","scale",*map(str,MENUS))
TAKE=10
PAYLOAD=TOTAL-TAU
FIXED_TIME=224
FIRST=HISTORY
assert (TAU,Q,N,K,L,B,F,W)==(10,4,4,40,100,2,512,32)


def rows(name):
    with (ROOT/name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def receiver(net,serve,var,profile):
    """Solve only the panels used for payload. Rows retain the original serving order."""
    panel,pos,aps=serve
    selected=replace(net,ap=net.ap[panel.ravel()],ue=net.ue[panel.ravel()])
    w,b=[],[]
    for start in range(0,panel.size,50):
        mod=Panel(selected,start,var,profile)
        idx=pos.repeat(2)[start:start+50,None]*D+np.arange(D)
        row=np.arange(len(idx))[:,None]
        weights=solve_right(mod.xy(1,HISTORY)[row,idx],mod.history(HISTORY))
        mu=np.tile(mod.my,(1,HISTORY))
        offset=mod.mu[row,idx]-np.einsum("ndj,nj->nd",weights,np.hstack([mu,mu.conj()]))
        w.append(weights)
        b.append(offset)
    return dict(w=np.concatenate(w).reshape(K,2,D,-1),b=np.concatenate(b).reshape(K,2,D),
                noise=noise_model(net,aps,var))


def observations(net,serve,pilots):
    panel=serve[0]
    pairs=net.ap[:L//B]
    sums=pilots[:, :,pairs].reshape(F,TAU*L//B,D)
    y=np.stack([sums[FIRST-lag:F-lag,panel] for lag in (1,2,3)],axis=3)
    y=y.transpose(1,2,0,3,4).reshape(K,2,F-FIRST,HISTORY*D)
    return np.concatenate((y,y.conj()),axis=3)


def extra(net,channel,seed):
    """Block t selects user group floor(t/2) mod 4. All decision times align to eight blocks."""
    power=N*(net.power-net.diff)
    d=net.diff/power
    a,b=(z.reshape(4,TAKE,L) for z in attenuation(d+1/(TAKE*power),ALPHA*d))
    groups=(np.arange(F)//2)%4
    indices=groups[:,None]*TAKE+np.arange(TAKE)
    rng=np.random.default_rng([432205,seed])
    noise=cn(rng,(F,TAKE,L))/np.sqrt(TAKE*power[indices])
    project=net.ell.conj()/power[...,None]
    z=np.empty_like(noise)
    for start in range(0,F,W):
        t=np.arange(start,start+W)
        k=indices[t]
        z[t]=np.einsum("tkan,tkan->tka",channel[t[:,None],k],project[k])+noise[t]
    return z/abs(z),a,b


def fitted(ref,start,cost):
    z,a,b=ref
    assert start%8==0 and cost in MENUS and start+cost//TAKE<F
    y=z[start:start+cost//TAKE].reshape(-1,4,2,TAKE,L).transpose(1,0,2,3,4).reshape(4,-1,TAKE,L)
    assert y.shape[1]==cost//K
    return next(s for s in fit(y,a,b,TAKE,cost//K) if s[0]["method"]=="closure")


def cost_at(t,action):
    if action in ("hold","scale") or t==F:
        return 0
    return max(b for b in MENUS if b<=int(action) and t+b//TAKE<F)


def nominal(scale2=1.):
    return ((np.full(K,.25**2*scale2),np.full(L,.30**2*scale2),np.full((K,L),.10**2)),
            kernels(private=.70))


def rollout(net,serve,pilots,h,receivers):
    """Direct score uses actual channels only after all counterfactual filters are fixed."""
    ys=observations(net,serve,pilots)
    scores={name:np.zeros((F,K)) for name in receivers}
    for lo in range(FIRST,F,W):
        hi=min(lo+W,F)
        data=h[lo:hi].transpose(0,2,3,1)[:,serve[2]].reshape(hi-lo,K,WIDTH,K)
        for key,(begin,rec) in receivers.items():
            first=max(lo,begin)
            if hi<=first:
                continue
            y=ys[:,:,first-FIRST:hi-FIRST]
            scores[key][first:hi]=observe(y,data[first-lo:],rec)[2]
    return scores


def account(old,new,t,b):
    switch=t+b//TAKE
    assert FIRST<=t<=switch<=F and (not b or switch<F)
    count=np.full(F,PAYLOAD)
    count[:FIRST]=0
    count[t:switch]-=TAKE
    assert count.sum()==(F-FIRST)*PAYLOAD-b
    mix=old.copy()
    mix[switch:]=new[switch:]
    eta=(count[:,None]*mix).sum(0)/(F*TOTAL)
    price=TAKE*old[t:switch].sum()/(F*TOTAL)
    benefit=PAYLOAD*(new[switch:]-old[switch:]).sum()/(F*TOTAL)
    assert np.isfinite(eta).all()
    assert abs(eta.sum()-PAYLOAD*old[FIRST:].sum()/(F*TOTAL)-(benefit-price))<1e-9
    return eta,price,benefit


def evaluate(job):
    seed,scene,band=job
    net=layout(seed)
    when,pilots,h=physical(net,seed,scene)
    z,j=monitor(net.ell,net.diff,net.ue,pilots)
    t,cell,level,delta=alarm(z,j,band)
    serve=serving(net)
    ref=extra(net,h,seed)
    base=(F,"hold")
    receivers={base:(FIRST,receiver(net,serve,*nominal()))}
    meta={base:(0,0)}
    aliases={}
    for name in (*ACTIONS,"scheduled160","scheduled640"):
        if name.startswith("scheduled"):
            start,action=FIXED_TIME,name[9:]
        else:
            start,action=t,name
        b=cost_at(start,action)
        key=base if start==F or action=="hold" else (start,"scale" if action=="scale" else str(b))
        aliases[name]=key
        if key in receivers:
            continue
        if action=="scale":
            spec=nominal(scaled(level))
            fallback=0
        else:
            diag,v,profile=fitted(ref,start,b)
            spec=v,profile
            fallback=diag["fallback"]
        receivers[key]=(start+b//TAKE,receiver(net,serve,*spec))
        meta[key]=b,fallback
    scores=rollout(net,serve,pilots,h,receivers)
    results=[]
    for name,key in aliases.items():
        b,fallback=meta[key]
        start=key[0]
        eta,price,benefit=account(scores[base],scores[key],start,b)
        results.append(dict(seed=seed,scene=scene,change=when,alarm=t,cell=cell,level=level,delta=delta,
                     request=name,start=start,cost=b,ready=start+b//TAKE,fallback=fallback,
                     net=eta.sum(),tail=np.quantile(eta,.05),negative=(eta<0).sum(),
                     price=price,benefit=benefit))
    return results


def generate(split):
    design={"train":(2000,40,SCENES),"test":(4000,64,SCENES),"stress":(6000,64,STRESS)}
    first,n,scenes=design[split]
    threshold=sorted(float(r["peak"]) for r in rows("null.csv"))
    assert len(threshold)==99 and len(set(threshold))==99
    jobs=[(first+i*len(scenes)+j,s,threshold[94]) for i in range(n) for j,s in enumerate(scenes)]
    before=perf_counter()
    outcomes=[]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for i,chunk in enumerate(pool.map(evaluate,jobs),1):
            outcomes.extend(chunk)
            if i%20==0 or i==len(jobs):
                print(split,i,round(perf_counter()-before,1),flush=True)
    save(split+".csv",outcomes)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    generate(sys.argv[1])

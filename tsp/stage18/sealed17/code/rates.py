"""Uplink prediction, local matched filtering and two statistical decoding checks."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import csv
import numpy as np
from temporal import (K,L,B,D,Q,N,TAU,PANELS,PANEL_SIZE,NOISE,HISTORY,ALPHA,
                      layout,cn,Panel,filters,risk,solve_right)
from oscillator import kernels
from calibrate import training

ROOT=Path(__file__).resolve().parent
SEEDS=range(64,96)
F,TOTAL,BW=512,200,20.
WINDOWS=512
PAIRS=2
WIDTH=PAIRS*D


def save(name,rows):
    with (ROOT/name).open("w",encoding="utf-8",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def prelog(delay,cost):
    useful=(F-(HISTORY-1+delay))*(TOTAL-TAU)-cost
    assert 0<useful<F*TOTAL
    return useful/(F*TOTAL)


def serving(net):
    # For every user store the 2 local pilot panels and its target row within each.
    pairs=net.ap[:L//B]
    best=np.argsort(-net.power[:,pairs].sum(2),axis=1)[:,:PAIRS]
    pilot,pos=np.divmod(np.argsort(net.ue[::L//B].ravel()),Q)
    panel=pilot[:,None]*(L//B)+best
    aps=pairs[best].reshape(K,-1)
    assert np.array_equal(net.ue[panel,pos[:,None]],np.broadcast_to(np.arange(K)[:,None],panel.shape))
    assert np.array_equal(aps,net.ap[panel].reshape(K,-1))
    return panel,pos,aps


def noise_model(net,aps,variances):
    """Fixed positive metric for the pilot-based decoder, no payload truth or moments."""
    u,a,e=variances
    mu=np.exp(-.5*(u[:,None]+a+e))
    ell=net.ell[:,aps,:].transpose(1,0,2,3)  # target, interfering UE, AP, antenna
    m=mu[:,aps].transpose(1,0,2)
    coherent=(m[...,None]*ell).reshape(K,K,WIDTH)
    idx=np.arange(K)
    coherent[idx,idx]=0
    # Mean interference outer products plus diagonal centered powers for every user.
    v=net.power[:,aps].transpose(1,0,2)-abs(ell[...,0]*m)**2
    return (coherent.transpose(0,2,1)@coherent.conj()+
            np.eye(WIDTH)*(1+np.repeat(v.sum(axis=1),N,axis=1))[:,:,None])


def prepare(net,serve,delay,models):
    panel,pos,aps=serve
    den=N*net.power.sum()
    receivers={}
    for name,cost,v,kern,also_cl in models:
        noise=noise_model(net,aps,v)
        for tag in (("wl","cl") if also_cl else ("wl",)):
            receivers[name,tag]=dict(cost=cost,noise=noise,error=0.,
                        w=np.zeros((K,PAIRS,D,2*HISTORY*D),complex),
                        b=np.zeros((K,PAIRS,D),complex))
    for start in range(0,PANELS,PANEL_SIZE):
        truth=Panel(net,start,net.variances,kernels())
        xx,ss=truth.xy(delay,HISTORY),truth.history(HISTORY)
        u,p=np.where((panel>=start)&(panel<start+PANEL_SIZE))
        loc=panel[u,p]-start
        rows=pos[u,None]*D+np.arange(D)
        for name,cost,v,kern,also_cl in models:
            mod=truth if name=="oracle" else Panel(net,start,v,kern)
            x,s=mod.xy(delay,HISTORY),mod.history(HISTORY)
            if also_cl:
                cl,wl=filters(x,s)
                items=(("cl",cl),("wl",wl))
            else:
                items=(("wl",solve_right(x,s)),)
            dy=np.tile(mod.my,(1,HISTORY))
            ybar=np.concatenate((dy,dy.conj()),axis=1)
            for tag,w in items:
                item=receivers[name,tag]
                err=risk(truth,xx,ss,w,mod,HISTORY)
                item["error"]+=err.sum()/den
                item["w"][u,p]=w[loc[:,None],rows]
                item["b"][u,p]=mod.mu[loc[:,None],rows]-np.einsum("ndj,nj->nd",item["w"][u,p],ybar[loc])
    assert min(rec["error"] for rec in receivers.values())>=receivers["oracle","wl"]["error"]-1e-10
    assert all(np.isfinite(rec['b']).all() and (abs(rec["w"]).sum((2,3))>0).all() for rec in receivers.values())
    return receivers


def test_windows(net,serve,seed,delay,count,batch=32):
    """Independent stationary windows. Generate only the required physical lags."""
    panel,_,aps=serve
    ids=net.panel_edges()[panel].reshape(-1)
    rng=np.random.default_rng([522061,seed,delay])
    times=np.array([0,1,2,2+delay])
    lag=abs(times[:,None]-times)
    cholesky=[np.linalg.cholesky(corr[lag]) for corr in kernels()]
    fading=np.linalg.cholesky(ALPHA**lag)
    assert count%batch==0
    for _ in range(count//batch):
        phases=[]
        for c,v in zip(cholesky,net.variances):
            sample=c@rng.normal(size=(4,batch*v.size))
            phases.append(sample.reshape((4,batch)+v.shape)*np.sqrt(v))
        user,ap,private=phases
        u=np.exp(1j*(user[:,:,:,None]-ap[:,:,None,:]+private))
        g=(fading@cn(rng,(4,batch*K*L*N))).reshape(4,batch,K,L,N)
        h=u[...,None]*(net.ell+g*np.sqrt(net.diff[...,None]))
        yr=h[:3].reshape(3,batch,K*L,N)[:,:,ids].reshape(3,batch,K,PAIRS,Q,D).sum(axis=4)
        # One noise sample per physical pilot and AP, shared between co-pilot targets.
        noise=np.sqrt(NOISE)*cn(rng,(3,batch,PANELS,D))
        yr+=noise[:,:,panel]
        y=yr[::-1].transpose(2,3,1,0,4).reshape(K,PAIRS,batch,HISTORY*D)
        data=h[-1].transpose(0,2,3,1)[:,aps].reshape(batch,K,WIDTH,K)
        yield np.concatenate((y,y.conj()),axis=3),data


def score(a,p,b,q):
    assert np.min(q)>0
    return (1-np.log(q)-(1-2*(b*a).real+abs(b)**2*p)/q)/np.log(2.)


def observe(y,data,rec):
    est=(y@rec["w"].swapaxes(-1,-2)+rec["b"][:,:,None,:])
    est=est.transpose(2,0,1,3).reshape(len(data),K,WIDTH)
    norm=np.linalg.norm(est,axis=2)
    v=est/np.where(norm>0,norm,1.)[:,:,None]
    v[norm==0,0]=1
    channel=(v.conj()[:,:,None,:]@data).squeeze(2)
    a=channel.diagonal(axis1=1,axis2=2)
    p=1+(abs(channel)**2).sum(axis=2)
    # A fully pilot-based metric. Its assumed residual power may be inaccurate.
    residual=np.einsum("bki,kij,bkj->bk",v.conj(),rec["noise"],v).real
    assert residual.min()>=1-1e-10
    total=norm**2+residual
    direct=score(a,p,norm/total,residual/total)
    return a,p,direct


def decode(a,p):
    """Two-way split for statistical auxiliary scores and pooled plug-in diagnostic."""
    alpha=a.reshape(2,-1,K).mean(1)
    power=p.reshape(2,-1,K).mean(1)
    b=alpha.conj()/power
    q=1-abs(alpha)**2/power
    held=score(alpha[::-1],power[::-1],b,q).mean(0)
    pooled=-np.log2(1-abs(alpha.mean(0))**2/power.mean(0))
    assert np.all(held<=pooled+1e-10)
    return held,pooled


def evaluate(seed,windows=WINDOWS,scale=1.):
    net=layout(seed)
    sensitivity=scale!=1.
    if sensitivity:
        u,a,e=net.variances
        net.variances=(u*scale**2,a*scale**2,e)
    serve=serving(net)
    nominal=tuple(np.full_like(x,sd**2) for x,sd in zip(net.variances,(.25,.30,.10)))
    fixed=[("oracle",0,net.variances,kernels(),True),("ar1",0,net.variances,kernels(True),False)]
    fits=[("nominal",0,nominal,kernels(private=.70),True)]
    diagnostics=[]
    for diag,v,profile in training(net,seed):
        diagnostics.append(diag)
        cap,cost,method=diag["cap"],diag["cost"],diag["method"]
        if sensitivity and (cap!=10 or not (method=="closure" or (method=="pair" and cost==640))):
            continue
        if method=="white" and (cap,cost)!=(10,640):
            continue
        fits.append((f"{method}_{cap}_{cost}",cost,v,profile,cap==10 and cost==640 and method!="white"))
    rows=[]
    for delay in ((1,) if sensitivity else (1,8)):
        models=fixed+(fits if delay==1 else [])
        receivers=prepare(net,serve,delay,models)
        scores={key:[] for key in receivers}
        for y,data in test_windows(net,serve,seed,delay,windows):
            for key,rec in receivers.items():
                scores[key].append(observe(y,data,rec))
        for (model,tag),rec in receivers.items():
            a,p,direct=(np.concatenate(s) for s in zip(*scores[model,tag]))
            held,pooled=decode(a,p)
            scale=prelog(delay,rec["cost"])
            netse=scale*held
            row=dict(layout=seed,delay=delay,method=model,filter=tag,extra=rec["cost"],prelog=scale,
                     nmse=rec["error"],gross=held.sum(),net=netse.sum(),mbps=BW*netse.sum(),
                     user_avg=netse.mean(),user_p05=np.quantile(netse,.05),
                     plug_net=scale*pooled.sum(),pilot_net=scale*direct.mean(0).sum(),
                     pilot_neg=int((direct.mean(0)<0).sum()))
            assert np.isfinite(list(row.values())[4:]).all()
            rows.append(row)
    return rows,diagnostics


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    before=perf_counter()
    rates,diags=[],[]
    with ProcessPoolExecutor(max_workers=4) as exe:
        for i,(r,d) in enumerate(exe.map(evaluate,SEEDS)):
            rates.extend(r)
            diags.extend(d)
            print(i+1,round(perf_counter()-before,1),flush=True)
    save('rates.csv',rates)
    save('diagnostics.csv',diags)

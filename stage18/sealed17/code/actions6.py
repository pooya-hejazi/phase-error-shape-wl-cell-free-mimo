"""Short-pulse receivers. Inputs to the activation and prediction rules are regular pilots only."""
from alarms6 import (signals,np,REF,ROOT,FACTOR,json,F,layout,physical,nominal,save,
                     FIRST,ProcessPoolExecutor,WORKERS)
from episode import (observations,serving,receiver,K,WIDTH,TOTAL,PAYLOAD,rows,perf_counter)
from rates import score
from history6 import moving
from train5 import jobs

W=(0.,.10,.25,.50,1.)
TAIL=16
WINDOWS=(0,8,16)
MAIN6=("rise8","rise16")
GATES=("one","two","conditional")
LIMITS=json.loads((ROOT/"limits6.json").read_text())


def triggers(net,y):
    # For service t include only signals from pilots available by t-1.
    z=signals(net,y[:F-1])
    out={k:v>LIMITS[k] for k,v in z.items()}
    active=out["one"]
    for t in range(FIRST,len(active)):
        if active[t-1] and z["one"][t]>.85*LIMITS["one"]:
            active[t]=True
    return out


def age(mask):
    t=np.arange(len(mask))
    return t-np.maximum.accumulate(np.where(mask,t,-F))


def predict(ys,idx,rec):
    x=ys[:,:,idx-FIRST]@rec["w"].swapaxes(-1,-2)+rec["b"][:,:,None,:]
    return x.transpose(2,0,1,3).reshape(len(idx),K,WIDTH)


def scorebank(est,h,serve,idx,v0,v4):
    # Channel truth is used only for scoring each candidate on the same trajectory.
    gains=np.linalg.norm(est,axis=-1)
    beams=est/np.where(gains==0,1.,gains)[...,None]
    beams[gains==0,0]=1.
    a,p=[],[]
    for start in range(0,len(idx),32):
        sl=slice(start,start+32)
        data=h[idx[sl]].transpose(0,2,3,1)[:,serve[2]].reshape(-1,K,WIDTH,K)
        ch=(beams[sl].conj()[:,:,None,:]@data).squeeze(2)
        a.append(ch.diagonal(axis1=1,axis2=2))
        p.append(1+(abs(ch)**2).sum(2))
    def proj(v):
        return np.einsum("bki,kij,bkj->bk",beams.conj(),v,beams).real
    s0,s4=proj(v0),proj(v4)
    s=s0+np.array(W)[:,None,None]*(s4-s0)
    total=gains**2+s
    return score(np.vstack(a),np.vstack(p),gains/total,s/total)


def candidates(net,y,h,serve,flags):
    # Only solve/evaluate templates on the union of blocks where a policy can change.
    ys=observations(net,serve,y)
    ages={k:age(x) for k,x in flags.items()}
    idx=np.flatnonzero(np.minimum.reduce(list(ages.values()))<=TAIL)
    if not len(idx):
        return idx,ages,{}
    recs={name:receiver(net,serve,*nominal(b)) for name,b in (("base",1),("mid",2.25),("high",4))}
    v0,v4=recs["base"]["noise"],recs["high"]["noise"]
    models={k:predict(ys,idx,v) for k,v in recs.items()}
    # A pure target innovation change scales the nominal estimate, including its intercept.
    models["target"]=FACTOR*models["base"]
    t,est=moving(net,serve,ys,flags["one"],TAIL)
    models["path"]=models["base"].copy()
    models["path"][np.searchsorted(idx,t)]=est
    banks={k:scorebank(value,h,serve,idx,v0,v4) for k,value in models.items()}
    return idx,ages,banks


def policy_grid():
    # A stationary control may keep a different predictor for its recovery interval.
    for gate in GATES:
        for name in ("base","mid","high","target"):
            for i in range(len(W)):
                for tail in WINDOWS:
                    for follow in (("mid","high") if tail else ("base",)):
                        yield gate,name,i,tail,follow
    for i in range(len(W)):
        for tail in WINDOWS:
            yield "one","path",i,tail,"path"


def run_rule(rule,idx,ages,bank):
    gate,key,i,tail,follow=rule
    if not len(idx):
        return np.empty((0,K))
    a=ages[gate][idx,None]
    return np.where(a==0,bank[key][i],
                    np.where(a<=tail,bank[follow][0],bank["base"][0]))


def validation(job):
    seed,scene=job
    net=layout(seed)
    _,y,h=physical(net,seed,(scene,False))
    idx,ages,bank=candidates(net,y,h,serving(net),triggers(net,y))
    base=bank["base"][0] if len(idx) else np.empty((0,K))
    return np.array([(run_rule(p,idx,ages,bank)-base).sum() for p in policy_grid()])*PAYLOAD/(F*TOTAL)


if __name__=="__main__":
    start=perf_counter()
    ordered=jobs(29000,32,MAIN6)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        x=np.stack(list(pool.map(validation,ordered)))
    assert np.isfinite(x).all()
    results=[]
    for rule,v in zip(policy_grid(),x.T):
        gate,mode,i,tail,follow=rule
        results.append(dict(gate=gate,mode=mode,weight=W[i],tail=tail,follow=follow,
                            rise8=v[::2].mean(),rise16=v[1::2].mean(),mean=v.mean()))
    save("tuning6.csv",results)
    rules=list(policy_grid())
    def best(gate,key=None):
        ids=[j for j,s in enumerate(rules) if s[0]==gate and
             (s[1]==key if key else s[1]!="path")]
        j=max(ids,key=lambda i:x[:,i].mean())
        print(rules[j],x[:,j].mean(),flush=True)
        return rules[j]
    choice={g:best(g) for g in GATES}
    choice["target"]=best("one","target")
    choice["path"]=best("one","path")
    (ROOT/"rules6.json").write_text(json.dumps(choice,indent=2))
    print("seconds",perf_counter()-start)

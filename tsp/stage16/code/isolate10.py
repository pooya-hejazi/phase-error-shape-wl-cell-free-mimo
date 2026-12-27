"""Independent follow-up with two endpoint queues feeding one shared uplink."""
import dispatch10 as job
from dispatch10 import (np,ROOT,RELEASE,CASES,read,allowance,path,serving,split,replay,result,fifo,capture)
from confirm10 import HERE,NEW,signature,hashlib,sys,json
from evaluate10 import ARMS,SUB,save,ProcessPoolExecutor
from unittest.mock import patch

CONTRASTS=("fixed","shared_reserve","select","blind","open","all")
SCENARIOS={"isolated":("mixed",0.),"local":("local",0.),"partial":("mixed",.1),"slow":("slow",0.)}


def feed(available,projected,core,local,air,residual,forecast):
    """Offer staged summaries only between the current core completion and next release."""
    staged=fifo(np.asarray(projected),(1-residual)*local)
    if not air and not residual:
        return fifo(np.asarray(available),np.asarray(core)),staged
    high=np.empty(len(core))
    low=np.empty(len(staged))
    t=0.
    k=0
    for j in range(len(core)):
        t=high[j]=max(t,available[j])+core[j]
        next_release=RELEASE[j+1] if j+1<len(core) else float("inf")
        while k<=j:
            start=max(t,staged[k])
            if start+air+residual*forecast>next_release:break
            t=low[k]=start+air+residual*local[k]
            if not residual:assert t<=next_release
            k+=1
    assert k==len(staged)
    if not residual:
        np.testing.assert_allclose(high,fifo(np.asarray(available),np.asarray(core)),rtol=0.,atol=1.e-7)
    return high,low


def stage(d,v,h,r,label,residual,estimate):
    air=8000*8.e-6/CASES[label].rate
    def scheduler(available,projected,core,summary):
        np.testing.assert_allclose(r.summary+air,summary,atol=1.e-10)
        return feed(available,projected,core,r.summary,air,residual,estimate)
    with patch.object(job,"upstream",scheduler):
        side=split(d,v,h,r,label)
    if not residual:np.testing.assert_allclose(side.arr,v.arr,rtol=0.,atol=1.e-7)
    return side


def one(seed):
    d=read(seed,"confirm/traces")
    with patch.object(job,"ROOT",HERE):r=capture(seed)
    cal=allowance()
    estimate=float(np.median(capture(69005).summary))
    data=[]
    for case,(label,residual) in SCENARIOS.items():
        v=path(d,r,label,cal)
        h=serving(d,v)
        isolated=stage(d,v,h,r,label,residual,estimate)
        shared=split(d,v,h,r,label)
        names=ARMS if case=="isolated" else SUB
        for arm in names+("shared_reserve","shared_select","shared_open","shared_blind"):
            side=shared if arm.startswith("shared_") else isolated
            o=replay(d,v,h,side,arm.removeprefix("shared_"))
            record=result(d,v,h,o)
            assert record["left"]<1.e-7 and record["timely"]<=record["sent"]<=record["requests"]
            data.append(dict(seed=seed,rank=r.rank,case=case,rule=arm,**record))
    return data


def summarize(data):
    means=[]
    for case,arm in dict.fromkeys((r["case"],r["rule"]) for r in data):
        values=[r for r in data if r["case"]==case and r["rule"]==arm]
        assert [int(r["seed"]) for r in values]==list(NEW)
        means.append(dict(case=case,rule=arm,n=len(values),**{k:np.mean([float(r[k]) for r in values])
                     for k in values[0] if k not in ("seed","rank","case","rule")}))
    draws=np.random.default_rng(10846).integers(len(NEW),size=(100000,len(NEW)))
    def nets(a):
        return np.array([float(r["net"]) for r in data if r["case"]=="isolated" and r["rule"]==a])
    paired=[]
    for arm in CONTRASTS:
        z=nets("reserve")-nets(arm)
        z[abs(z)<1.e-10]=0.
        low,high=np.quantile(z[draws].mean(1),[.025/6,1-.025/6])
        loo=(z.sum()-z)/(len(z)-1)
        paired.append(dict(control=arm,delta=z.mean(),low=low,high=high,positive=(z>0).sum(),
                           negative=(z<0).sum(),tie=(z==0).sum(),loo_min=loo.min(),loo_max=loo.max()))
    return means,paired


def seal():
    assert signature()==json.loads((ROOT/"followup_lock10.json").read_text())
    files=sorted(p for p in HERE.rglob("*") if p.is_file())
    assert len(files)==2*len(NEW)+2
    return {f.relative_to(ROOT).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in
           files+[ROOT/"followup_lock10.json",ROOT/"isolate10.py"]}


if __name__=="__main__":
    assert __debug__
    sig=ROOT/"isolation_lock10.json"
    if sys.argv[1:]==["freeze"]:
        with sig.open("x") as f:json.dump(seal(),f,indent=2)
    else:
        assert not sys.argv[1:] and json.loads(sig.read_text())==seal()
        assert not (ROOT/"fresh10.csv").exists()
        with ProcessPoolExecutor(max_workers=4) as pool:
            data=[r for batch in pool.map(one,NEW) for r in batch]
        means,paired=summarize(data)
        save("fresh10.csv",data)
        save("fresh_means10.csv",means)
        save("fresh_paired10.csv",paired)
        print(len(data),len(means),len(paired))

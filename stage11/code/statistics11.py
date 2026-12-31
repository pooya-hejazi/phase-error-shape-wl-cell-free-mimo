"""Whole-layout summaries. Keep endpoint exposure and scoring populations separate."""
from network11 import *
from episode import rows
METRICS=("net","gain","revision","displacement","matched_gain","zero","lost","restored","requests",
         "sent","timely","expired","updates","control","interrupts","wake","drain","p99","left","blocking")


def interval(z,draws,m):
    z=np.array(z,dtype=float)
    z[abs(z)<1.e-10]=0
    assert z.size==draws.shape[1]
    lo,hi=np.quantile(z[draws].mean(1),[.025/m,1-.025/m])
    reduced=(z.sum()-z)/(len(z)-1)
    return dict(mean=z.mean(),low=lo,high=hi,positive=int(sum(z>0)),tie=int(sum(z==0)),
        negative=int(sum(z<0)),loo_low=min(reduced),loo_high=max(reduced))


def endpoints_report():
    out=[]
    null=np.zeros(4999)
    rng=np.random.default_rng(110524)
    for seed in SEEDS:
        a,b=endpoints(seed)
        u=b.offset>np.percentile(b.offset,99)
        v=b.side>np.percentile(b.side,99)
        counts=np.rint(np.fft.irfft(np.fft.rfft(u)*np.conj(np.fft.rfft(v)),n=F)).astype(int)
        assert counts[0]==sum(u&v)
        null+=counts[rng.integers(1,F,len(null))]
        rec=dict(seed=seed,first=int(b.rank<a.rank),overlap=int(b.overlap.sum()),joint=counts[0],
                 chance=sum(u)*sum(v)/F,side99=np.percentile(b.side,99)*1000)
        for k,r in (("idle",a),("busy",b)):
            rec[k+"50"],rec[k+"99"]=np.percentile(r.offset,[50,99])*1000
            rec[k+"late"]=int(sum(r.offset>1.))
            rec[k+"send99"]=1000*np.percentile(r.app,99)
            rec[k+"slip99"]=1000*np.percentile(r.slip,99)
        out.append(rec)
    draws=rng.integers(len(out),size=(50000,len(out)))
    delta=[dict(metric=k,**interval([r["busy"+k]-r["idle"+k] for r in out],draws,2))
           for k in ("50","99")]
    obs=sum(r["joint"] for r in out)
    shift=dict(p=(1+sum(null>=obs))/5000,observed=obs,expected=sum(r["chance"] for r in out),
               null_mean=null.mean(),null95=np.percentile(null,95),overlap=sum(r["overlap"] for r in out),
               total=F*len(out))
    return out,delta,[shift]


def summarize(data):
    groups={}
    for r in data:groups.setdefault((r["case"],int(r["seed"])>=80040,r["rule"]),[]).append(r)
    means=[]
    for (case,quiet,rule),a in groups.items():
        assert [int(r["seed"]) for r in a]==list(range(80040,80048) if quiet else range(80000,80040))
        means.append(dict(case=case,quiet=int(quiet),rule=rule,n=len(a),
                   **{k:np.mean([float(r[k]) for r in a]) for k in METRICS}))
    draws=np.random.default_rng(110523).integers(40,size=(50000,40))
    def nets(m):return np.array([float(r["net"]) for r in groups["loaded",False,m]])
    paired=[dict(rule=m,**interval(nets("reserve")-nets(m),draws,len(PRIMARY))) for m in PRIMARY]
    return means,paired


if __name__=="__main__":
    assert __debug__
    for f,group in zip(("endpoints11","latency11","dependence11"),endpoints_report()):save(f+".csv",group)
    means,pairs=summarize(rows("streams11.csv"))
    save("means11.csv",means)
    save("paired11.csv",pairs)
    print("Exposure and score summaries",len(means),len(pairs))

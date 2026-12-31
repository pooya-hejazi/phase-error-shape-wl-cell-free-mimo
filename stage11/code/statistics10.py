"""Whole-record comparisons in the prespecified order, conditional on one host."""
from episode import rows
from evaluate10 import np,PRIMARY,SEEDS,CASES,SUB,ARMS,save,capture,allowance


def contrasts(data):
    main={a:sorted([r for r in data if r["case"]=="mixed" and r["rule"]==a
                   and int(r["seed"])<70048],key=lambda r:r["seed"]) for a in ARMS}
    paired=[]
    draws=np.random.default_rng(10845).integers(48,size=(20000,48))
    ranks=np.array([int(r["rank"]) for r in main["reserve"]])
    for key,arm in PRIMARY:
        z=np.array([float(i[key])-float(j[key]) for i,j in zip(main["reserve"],main[arm])])
        z[abs(z)<1.e-10]=0.
        samples=z[draws].mean(1)
        low,high=np.quantile(samples,[.025/len(PRIMARY),1-.025/len(PRIMARY)])
        loo=(z.sum()-z)/47
        group=[z[(ranks-1)//8!=i].mean() for i in range(7)]
        paired.append(dict(metric=key,control=arm,delta=z.mean(),low=low,high=high,
            positive=(z>0).sum(),negative=(z<0).sum(),tie=(z==0).sum(),
            loo_min=loo.min(),loo_max=loo.max(),batch_min=min(group),batch_max=max(group)))
    return paired


def mean(data):
    out=[]
    for case in CASES:
        for quiet in (False,True):
            if quiet and case not in ("mixed","local"):continue
            for arm in (ARMS if case in ("mixed","local") else SUB):
                a=[r for r in data if r["case"]==case and r["rule"]==arm and (int(r["seed"])>=70048)==quiet]
                assert len(a)==len({r["seed"] for r in a})==(8 if quiet else 48)
                d={k:np.mean([float(r[k]) for r in a]) for k in a[0] if k not in
                   ("rule","case","seed","rank") and a[0][k]}
                out.append(dict(case=case,quiet=int(quiet),rule=arm,n=len(a),**d))
    return out


def timings():
    runs=[capture(i) for i in SEEDS]
    fields=("up","summary","down","rev","route","weights","idle","busy","difference","nominal_idle",
            "nominal_busy","slip_idle","slip_busy")
    out=[]
    for key in fields:
        def values(r):
            if key=="difference":return r.wake[:,1]-r.wake[:,0]
            if key in ("idle","busy"):return r.wake[:,int(key=="busy")]
            if key.startswith("nominal"):return r.kernel[:,int(key.endswith("busy"))]
            if key.startswith("slip"):return r.slip[:,int(key.endswith("busy"))]
            return np.atleast_1d(getattr(r,key))
        a=np.concatenate([values(r) for r in runs])*1000
        out.append(dict(field=key,n=len(a),mean=a.mean(),p50=np.median(a),p95=np.percentile(a,95),
                   p99=np.percentile(a,99),p999=np.percentile(a,99.9),max=a.max(),above_1000=(a>1000).sum()))
    return out


if __name__=="__main__":
    data=rows("streams10.csv")
    print("scratch ms",vars(allowance()))
    for name,group in (("means10",mean(data)),("paired10",contrasts(data)),("costs10",timings())):
        save(name+".csv",group)
        print(name,len(group))

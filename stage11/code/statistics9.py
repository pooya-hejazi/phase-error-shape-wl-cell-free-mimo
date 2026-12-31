"""Whole-stream paired resampling. All thresholds are fixed before service replay."""
from select9 import *
from episode import rows

def analyze():
    assert __debug__ and signatures()==json.loads((ROOT/"selector_lock9.json").read_text())
    lines=rows("scores9.csv")
    lookup={(int(r["seed"]),r["case"],r["mode"]):r for r in lines}
    assert len(lookup)==len(lines)==len(SEEDS)*sum(map(len,MODES.values()))
    fields=tuple(lines[0])[3:]
    summary,contrasts=[],[]
    for cohort,ids in (("changed",list(SEEDS)[:48]),("quiet",list(SEEDS)[48:])):
        n=len(ids)
        w=np.random.default_rng([90484,n]).multinomial(n,[1/n]*n,10000)/n
        for key,modes in MODES.items():
            a=np.array([[[float(lookup[i,key,m][k] or "nan") for k in fields] for m in modes] for i in ids])
            rate=a[:,:,0]
            assert np.isfinite(rate).all()
            assert np.allclose(a[:,:,1],rate-rate[:,[0]],atol=2.e-10,rtol=0.)
            if cohort=="changed":np.testing.assert_allclose(rate,a[:,:,-2:].mean(2),atol=2.e-10,rtol=0.)
            if cohort=="quiet":assert np.isnan(a[:,:,-2:]).all()
            avg=rate.mean(0)
            q=modes.index("select")
            alt=max((k for k in range(len(modes)) if k!=q),key=avg.__getitem__)
            for k,mode in enumerate(modes):
                b=a[:,k,:]
                r=dict(zip(fields,b.mean(0)))
                summary.append(dict(group=cohort,case=key,mode=mode,n=n,**r,
                    complete=np.isfinite(b[:,fields.index("all_ready")]).sum(),best_other=modes[alt]))
            for field in ("net","first","last","short","long"):
                if cohort=="quiet" and field in ("short","long"):continue
                if key!="mixed" and field!="net":continue
                obs=a[:,:,fields.index(field)]
                delta=obs[:,[q]]-obs
                ci=np.percentile(w@delta,[2.5,97.5,2.5/6,100-2.5/6],axis=0)
                for k,mode in enumerate(modes):
                    if k==q:continue
                    d=delta[:,k]
                    planned=int(cohort=="changed" and field=="net" and key=="mixed" and mode in PRIMARY)
                    r=dict(group=cohort,case=key,mode=mode,field=field,planned=planned,
                           delta=d.mean(),lo=ci[0,k],hi=ci[1,k],lower=ci[2,k],upper=ci[3,k],
                           wins=(d>1.e-10).sum(),losses=(d< -1.e-10).sum(),ties=(abs(d)<=1.e-10).sum())
                    contrasts.append(r)
                    if planned:print(mode,*(round(x,7) for x in (avg[q],avg[k],r["delta"],r["lower"],r["upper"])))
    assert sum(r["planned"] for r in contrasts)==6
    save("summary9.csv",summary)
    save("contrasts9.csv",contrasts)

if __name__=="__main__":analyze()

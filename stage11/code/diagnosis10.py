"""Post hoc diagnostics. Keep these out of the frozen families."""
import dispatch10 as job
from isolate10 import (np,NEW,HERE,read,patch,allowance,capture,path,serving,stage,replay,
                       result,save,ARMS)
from episode import rows


def neutral(seed):
    d=read(seed,"confirm/traces")
    with patch.object(job,"ROOT",HERE):r=capture(seed)
    v=path(d,r,"no_contention",allowance())
    h=serving(d,v)
    s=stage(d,v,h,r,"no_contention",0.,np.median(capture(69005).summary))
    for arm in ("fixed","reserve","run","cpu_only","open","blind","select","all"):
        o=replay(d,v,h,s,arm)
        yield dict(seed=seed,rule=arm,**result(d,v,h,o))


def contrasts(data):
    def net(m):return np.array([float(i["net"]) for i in data if i["rule"]==m])
    draws=np.random.default_rng(10847).integers(32,size=(100000,32))
    for m in ARMS:
        z=net("run")-net(m)
        z[abs(z)<1.e-10]=0.
        low,high=np.quantile(z[draws].mean(1),[.025,.975])
        yield dict(control=m,net=net(m).mean(),delta=z.mean(),positive=sum(z>0),
                   negative=sum(z<0),tie=sum(z==0),low=low,high=high)


if __name__=="__main__":
    data=[r for r in rows("fresh10.csv") if r["case"]=="isolated"]
    old={(r["seed"],r["rule"]):float(r["net"]) for r in data}
    checks=[r for seed in NEW for r in neutral(seed)]
    assert len(checks)==32*8
    for r in checks:
        if r["rule"] in ("reserve","fixed"):
            assert abs(r["net"]-old[str(r["seed"]),r["rule"]])<1.e-10
    save("neutral10.csv",checks)
    save("exploratory10.csv",list(contrasts(data)))

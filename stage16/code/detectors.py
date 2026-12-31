"""Train moments on independent stationary layouts and calibrate whole-episode maxima."""
import json
from episode import (layout,physical,rows,save,np,ROOT,WORKERS,ProcessPoolExecutor,perf_counter)
from evidence import features,geometry,discriminants,bank,trailing,STATES,STEP,TIMES

NAMES=("short","long","dual","predict8","predict32")


def scores(net,y,fit):
    r=features(geometry(net.ell,net.diff,net.ue),y)
    x,v=discriminants(r,fit)
    bank8=bank(net.ell,net.diff,net.ue,y)
    bank32=np.zeros_like(bank8)
    bank32[3:]=trailing(bank8,4)
    # Retain short evidence for onset. Slow evidence helps on weak changes
    # only if the current short-window score still prefers that state to nominal.
    dual=np.maximum(x,np.where(x>0,v,0))
    return dict(short=x,long=v,dual=dual,predict8=bank8,predict32=bank32)


def output(matrix,cut):
    return np.where(matrix.max(1)>cut,matrix.argmax(1),0)


def simulation(job):
    seed,scene=job
    net=layout(seed)
    _,y,_=physical(net,seed,(scene,True),record=False)
    return features(geometry(net.ell,net.diff,net.ue),y)


def calibrate(seed):
    net=layout(seed)
    _,y,_=physical(net,seed,("base",False),record=False)
    fit=json.loads((ROOT/"discriminant.json").read_text())
    return dict(seed=seed,**{k:float(v.max()) for k,v in scores(net,y,fit).items()})


def load_fit():
    return (json.loads((ROOT/"discriminant.json").read_text()),
            json.loads((ROOT/"bands.json").read_text()))


def scan(net,y,fit,bands):
    return {k:output(v,bands[k]) for k,v in scores(net,y,fit).items()}


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    from evidence import estimate
    t=perf_counter()
    jobs=[(11000+i*16+k,name) for i,name in enumerate(STATES) for k in range(16)]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        matrix=np.array(list(pool.map(simulation,jobs))).reshape(len(STATES),16,len(TIMES),6)
        fits=estimate(matrix)
        (ROOT/"discriminant.json").write_text(json.dumps(fits,indent=2),encoding="utf-8")
        print("Templates",np.round(fits["1"]["center"],5),round(perf_counter()-t),flush=True)
        nulls=list(pool.map(calibrate,range(12000,12099)))
    save("null5.csv",nulls)
    h={k:sorted(r[k] for r in nulls)[94] for k in NAMES}
    assert min(h.values())>=0
    (ROOT/"bands.json").write_text(json.dumps(h,indent=2),encoding="utf-8")
    print(h,round(perf_counter()-t))

"""Frozen comparisons. Run after measurement. Never overwrite archived results."""
from dispatch10 import *
from continuous10 import manifest,save,hashlib,json,sys
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
ARMS=("fixed","reserve","run","monitor","blind","all","open","select","delay_only","cpu_only",
      "uniform","quick32","prio_bank","prio_c4","prio_c8","prio_c16","prio_c32",
      "prio_clock_only","prio_clock_gate","prio_full","prio_path","prio_strength",
      "park_open","park_blind","park_all","park_prio_bank","park_prio_c8","park_prio_c32")
SUB=("fixed","reserve","run","open","blind","all","park_open","prio_bank","prio_c8","select")
PRIMARY=[("net",m) for m in ("fixed","blind","all","open","prio_bank","park_open")]+[("expired","blind")]


def seal():
    assert manifest()==json.loads((ROOT/"trace_lock10.json").read_text())
    inputs=json.loads((ROOT/"timing_lock10.json").read_text())
    def digest(f):return hashlib.sha256((ROOT/f).read_bytes()).hexdigest()
    assert {f:digest(f) for f in inputs}==inputs
    files=["timing_lock10.json","protocol10.md","dispatch10.py","evaluate10.py",
           "followup9.py","select9.py","service9.py","continuous9.py","host10.json","timing10/system.json"]
    files+=sorted(p.relative_to(ROOT).as_posix() for p in ROOT.glob("*10/*.npz"))
    assert len(files)==10+2*len(SEEDS)+1
    return {f:digest(f) for f in files}


def one(seed):
    d=read(seed,"traces10")
    r=capture(seed)
    cal=allowance()
    data=[]
    for label in CASES:
        if seed>=70048 and label not in ("mixed","local"):continue
        v=path(d,r,label,cal)
        h=serving(d,v)
        s=split(d,v,h,r,label)
        for arm in (ARMS if label in ("mixed","local") else SUB):
            o=replay(d,v,h,s,arm)
            record=result(d,v,h,o)
            assert record["left"]<1.e-7 and record["timely"]<=record["sent"]<=record["requests"]
            assert np.all(o.start+1.e-7>=v.arr) and np.all(o.done>o.core)
            data.append(dict(seed=seed,rank=r.rank,case=label,rule=arm,**record))
    return data


if __name__=="__main__":
    assert __debug__
    sig=ROOT/"policy_lock10.json"
    if sys.argv[1:]==["freeze"]:
        with sig.open("x") as f:json.dump(seal(),f,indent=2)
    else:
        assert not sys.argv[1:] and json.loads(sig.read_text())==seal()
        assert not (ROOT/"streams10.csv").exists()
        data=[]
        t0=perf_counter()
        with ProcessPoolExecutor(max_workers=4) as pool:
            for i,group in enumerate(pool.map(one,SEEDS)):
                data.extend(group)
                if (i+1)%8==0:print("streams",i+1,"seconds",round(perf_counter()-t0,1),flush=True)
        save("streams10.csv",data)

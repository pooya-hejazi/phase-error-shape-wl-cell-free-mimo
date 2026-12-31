"""Locked design and batch-level primary analysis. Do not select policies on these records."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
from pathlib import Path
import numpy as np
from datetime import datetime,timezone
import hashlib,json

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"
RESULT=ROOT/"results"
LOCK=ROOT/"audit/lock16.json"
CHANGED=range(1600000,1600096)
QUIET=range(1600096,1600112)
ALL=range(1600000,1600112)
def plan():
    rng=np.random.default_rng(160612)
    changed=rng.permutation(list(CHANGED)).reshape(16,6)
    quiet=rng.permutation(list(QUIET))
    qorder=rng.permutation([0,1]*8)
    out=[]
    for j in range(16):
        order=rng.permutation([0,1]*3)
        pairs=list(zip(changed[j],order))+[(quiet[j],qorder[j])]
        for k in rng.permutation(7):
            seed,arm=map(int,pairs[k])
            out.extend([(seed,arm),(seed,1-arm)])
    assert sorted(i for i,_ in out[::2])==list(ALL)
    assert sum(a for i,a in out[::2] if i in CHANGED)==48
    return out

def assess(difference):
    assert set(difference)==set(CHANGED)
    order=[s for s,_ in plan()[::2] if s in CHANGED]
    x=np.array([difference[k] for k in order],float).reshape(16,6)
    assert np.isfinite(x).all()
    batch=x.mean(axis=1)
    mean=batch.mean()
    se=batch.std(ddof=1)/4
    lo,hi=mean+2.131449545559323*se*np.array([-1.,1.])
    boots=np.random.default_rng(160613).choice(batch,(100000,16)).mean(1)
    loo=(16*mean-batch)/15
    family = mean+2.4898797034798834*se*np.array([-1.,1.])
    return dict(mean=mean,se=se,low=lo,high=hi,interval975=family.tolist(),decision="superior" if family[0]>0 else "lower" if family[1]<0 else "unresolved",
                bootstrap=np.quantile(boots,[.025,.975],method="linear").tolist(),batch_means=batch.tolist(),
                loo=[loo.min(),loo.max()],sd_layout=x.std(ddof=1),wins=int((x>0).sum()),ties=int((x==0).sum()),losses=int((x<0).sum()))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def inventory(files):
    return {f.relative_to(ROOT).as_posix():sha(f) for f in sorted(files)}

def stamp():
    return datetime.now(timezone.utc).isoformat()

def write(path,value):
    with path.open("x",encoding="utf-8") as f:json.dump(value,f,indent=2,allow_nan=False)

def verify(lock=LOCK):
    meta=json.loads(lock.read_text(encoding="utf-8"))
    for name,value in meta["files"].items():assert sha(ROOT/name)==value,name
    if lock==LOCK:assert meta["plan"]==[list(a) for a in plan()]
    return meta

def freeze():
    assert not any(DATA.rglob("*.npz"))
    source=[p for p in (ROOT/"code").rglob("*.py") if p.name not in ("wire15.py","replay15.py","analyze15.py")]+[ROOT/"code/limits6.json",ROOT/"code/transport11.csv",ROOT/"protocol16.md",ROOT/"audit/test_radio15.py",ROOT/"audit/test_receiver16.py",ROOT/"audit/residual.py"]
    assert {"residual16.py","radio15.py","acquire15.py","study15.py","setup15.py"}<={p.name for p in source}
    assert assess({s:1.0 for s in CHANGED})["decision"]=="superior"
    assert assess({s:0. for s in CHANGED})["decision"]=="unresolved"
    assert assess({s:-1. for s in CHANGED})["decision"]=="lower"
    write(LOCK,dict(utc=stamp(),plan=plan(),files=inventory(source)))
    verify()
    print("LOCK",sha(LOCK),stamp())

if __name__=="__main__":
    import sys
    assert __debug__ and sys.argv[1:]==["freeze"]
    freeze()

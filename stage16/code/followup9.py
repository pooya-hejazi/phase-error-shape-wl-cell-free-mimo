"""Independent follow-up, defined after observing the main resource comparison."""
import select9 as base
from select9 import *
from continuous9 import trace,tick
from episode import rows
from unittest.mock import patch
import sys
COHORT=range(61000,61032)
ARMS=("fixed","select","blind","all","cpu_only","delay_only","prio_bank","prio_c8",
      "prio_c16","prio_c32","quick32","joint_bank","joint_c8","open")
FIELDS=("net","sent","timely","expired","updates","control","on8","on32","on_clock","zero","gain")


def relaxed(rule,proposal,large,t,deadline,tx_end,wire,share,delay,active_return,charge):
    assert rule=="select"
    latest=deadline-.85*delay-wire
    w=share*(latest-t)-.003*charge
    if active_return or tx_end>latest or w<.080:return 0
    if proposal==1:return 1
    return C32 if large and w>=.095 else C8


def seals():
    assert manifest()==json.loads((ROOT/"trace_lock9.json").read_text())
    assert signatures()==json.loads((ROOT/"selector_lock9.json").read_text())
    return {f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in
        ("validation9.md","followup9.py","selector_lock9.json")}


def collect():
    folder=ROOT/"traces9"
    folder.mkdir(exist_ok=True)
    t=tick()
    trace(59003,True)
    for i in COHORT:
        with (folder/f"{i}.npz").open("xb") as f:
            rec=trace(i)
            assert len(set(rec["order"]))==6
            np.savez_compressed(f,**rec)
        if i%4==3:print(i,round((tick()-t)*1.e-9,1),flush=True)


def evaluate_more():
    out=[]
    case=CASES["mixed"]
    for i in COHORT:
        d=read(i)
        v=calendar(i,case)
        h=core(d,v,case)
        s=split(d,v,case,h)
        for m in ARMS:
            if m=="open":
                # Only the admission callback differs from the original frozen selection.
                with patch.object(base,"choose",relaxed):o=priority(d,v,case,h,s,"select")
            else:o=evaluate(d,v,case,m,h,h,s)
            out.append(dict(seed=i,mode=m,**scoreline(d,v,h,o)))
    save("followup9.csv",out)
    w=np.random.default_rng(90485).multinomial(32,[1/32]*32,10000)/32
    summary=[]
    for field in FIELDS:
        data=np.array([float(r[field]) for r in out]).reshape(32,len(ARMS))
        delta=data[:,[-1]]-data
        ci=np.percentile(w@delta,[2.5,97.5,2.5/4,100-2.5/4],axis=0)
        for k,m in enumerate(ARMS):
            planned=int((field=="net" and m in ("fixed","select","blind")) or
                        (field=="expired" and m=="blind"))
            summary.append(dict(field=field,mode=m,avg=data[:,k].mean(),delta=delta[:,k].mean(),
                 lo=ci[0,k],hi=ci[1,k],lower=ci[2,k],upper=ci[3,k],planned=planned))
            if planned:print(summary[-1])
    assert sum(r["planned"] for r in summary)==4
    save("followup_summary9.csv",summary)


if __name__=="__main__":
    assert __debug__
    if sys.argv[1:]==["freeze"]:
        with (ROOT/"followup_lock9.json").open("x") as f:json.dump(seals(),f,indent=2)
    else:
        assert seals()==json.loads((ROOT/"followup_lock9.json").read_text())
        if sys.argv[1:]==["collect"]:collect()
        else:
            assert not sys.argv[1:]
            evaluate_more()

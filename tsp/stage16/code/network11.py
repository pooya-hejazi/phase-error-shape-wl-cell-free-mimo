"""Measured concurrent endpoint service with an extra forwarder. Durations in ms."""
from continuous11 import ROOT,SEEDS,T,FIRST,PAYLOAD,TOTAL,hashlib,json,np,sys,save,manifest
from setup11 import seal as setup_seal
from episode import rows
from service9 import calendar,Case,fifo,NS
from evaluate10 import ARMS,ProcessPoolExecutor
from unittest.mock import patch
import dispatch10 as job
from isolate10 import feed

PRIMARY=("fixed","fixed_loaded","run","cpu_only","open","blind","all")
CASES=("loaded","clear","peak","small","local","mixed","idle_wake","independent")
COMPARE=("fixed","fixed_loaded","reserve","run","open","blind","select","cpu_only","all","prio_bank","prio_c8")
F=T-1


def archive(seed):
    with np.load(ROOT/f"timing11/{seed}.npz") as f:
        assert int(f["seed"])==seed
        q=np.diff(f["packet"])*1.e-6
        w=np.diff(f["trigger"][:,:,:4],axis=2)*1.e-6
        assert q.shape==(2+2*F,3) and w.shape==(T-FIRST,2,3) and (q>0).all() and (w[:,:,1:]>0).all()
        return NS(rank=int(f["rank"]),route=q[0,2],weights=q[1,2],up=q[2::2,0],
            summary=q[3::2,0],down=q[2::2,2][2:],rev=q[3::2,2][2:],wake=w[:,:,1])


def endpoints(seed):
    modes=[]
    for loaded in (0,1):
        with np.load(ROOT/f"queues11/{seed}_{loaded}.npz") as r:
            assert int(r["seed"])==seed and int(r["loaded"])==loaded
            due=r["release"]
            a,b=r["core"],r["side"]
            assert a.shape==b.shape==(F,2) and (np.diff(due)==1000000).all()
            assert (b.any()==bool(loaded))
            for z in ([a,b] if loaded else [a]):
                assert (z[:,0]>=due).all() and (z[:,1]>z[:,0]).all() and (np.diff(z,axis=0)>0).all()
            modes.append(NS(offset=(a[:,1]-due)*1.e-6,app=(a[:,1]-a[:,0])*1.e-6,
                         slip=(a[:,0]-due)*1.e-6,rank=int(r["rank"]),size=int(r["size"])))
            if loaded:
                modes[-1].side=(b[:,1]-due)*1.e-6
                modes[-1].overlap=np.maximum(a[:,0],b[:,0])<np.minimum(a[:,1],b[:,1])
    assert abs(modes[0].rank-modes[1].rank)==1 and modes[0].size==modes[1].size
    return modes


def calibration():
    r=archive(69005)
    return NS(ret=float(np.median(r.rev)),tail=float(np.percentile(r.rev,75)-np.median(r.rev)),
              up=float(np.median(endpoints(79005)[1].offset)),guard=float(np.percentile(r.wake[:,1],95)))


def hop(name):
    if name=="mixed":return Case(),None
    if name=="local":return Case(rate=float("inf")),0.
    key="clear" if name=="clear" else "loaded"
    size=64 if name=="small" else 1500
    row,=[r for r in rows("transport11.csv") if r["scenario"]==key and int(r["frame_bytes"])==size]
    cfg=Case(rate=float(row["capacity_Gbps"]))
    latency=float(row["maximum_us" if name=="peak" else "mean_us"])*.001
    return cfg,latency-size*8.e-6/cfg.rate


def protocol(d,r,core,case,cal):
    cfg,offset=hop(case)
    def clock(seed,config):
        v=calendar(seed,config)
        if offset is not None:
            for a in (v.up,v.down,v.rev,v.summary,v.nominal):a.fill(offset)
        return v
    r.up=core.offset
    with patch.dict(job.CASES,{case:cfg}),patch.object(job,"calendar",clock):
        v=job.path(d,r,case,cal)
    v.cost=np.full(F,v.size*8.e-6/cfg.rate)
    assert core.size==v.size
    v.available=v.available+core.offset
    v.arr=np.maximum.accumulate(fifo(v.available,v.cost)+v.up)[2:]
    return v,job.serving(d,v)


def adapt(d,r,v,h,case,assist):
    cfg,_=hop(case)
    air=8000*8.e-6/cfg.rate
    def scheduler(available,projected,core,summary):
        # The local probe already includes scheduling and in-flight queuing.
        ready=np.maximum.accumulate(np.asarray(projected)+assist.side)
        return feed(available,ready,core,np.zeros(F),air,0.,0.)
    with patch.dict(job.CASES,{case:cfg}),patch.object(job,"upstream",scheduler):
        stage=job.split(d,v,h,r,case)
    np.testing.assert_allclose(stage.arr,v.arr,rtol=0.,atol=1.e-7)
    return stage


def one(seed):
    d=job.read(seed,"traces11")
    r=archive(seed)
    idle,both=endpoints(seed)
    cal=calibration()
    out=[]
    for case in CASES:
        if seed>=80040 and case!="loaded":continue
        if case=="idle_wake":r.wake[:,1]=r.wake[:,0]
        if case=="independent":r=archive(seed)
        v0,h0=protocol(d,r,idle,case,cal)
        v,h=protocol(d,r,idle if case=="independent" else both,case,cal)
        s=adapt(d,r,v,h,case,both)
        for arm in (ARMS+("fixed_loaded",) if case=="loaded" else COMPARE):
            if arm=="fixed":o=h0
            elif arm=="fixed_loaded":o=h
            else:o=job.replay(d,v,h,s,arm)
            rec=job.result(d,v,h0,o)
            assert rec["left"]<1.e-7 and rec["timely"]<=rec["sent"]<=rec["requests"]
            rec["matched_gain"]=float(np.sum((o.ok.astype(int)-h.ok.astype(int))*d.score[0]))*PAYLOAD/(T*TOTAL)+rec["revision"]
            out.append(dict(seed=seed,case=case,rule=arm,order=both.rank,**rec))
    return out


def seal():
    assert manifest()==json.loads((ROOT/"trace_lock11.json").read_text())
    assert setup_seal()==json.loads((ROOT/"setup_lock11.json").read_text())
    deps=["traffic_lock11.json","setup_lock11.json","concurrent11.py","traffic11.md","protocol11.md",
          "network11.py","isolate10.py","dispatch10.py","service9.py","select9.py","followup9.py",
          "evaluate10.py","transport11.csv","host11.json"]
    files=[ROOT/f for f in deps]
    for folder,n in (("traces11",48),("timing11",50),("queues11",99)):
        data=sorted((ROOT/folder).glob("*"))
        assert len(data)==n
        files.extend(data)
    return {f.relative_to(ROOT).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


if __name__=="__main__":
    assert __debug__
    sig=ROOT/"protocol_lock11.json"
    if sys.argv[1:]==["freeze"]:
        with sig.open("x") as f:json.dump(seal(),f,indent=2)
    else:
        assert json.loads(sig.read_text())==seal() and not (ROOT/"streams11.csv").exists()
        with ProcessPoolExecutor(max_workers=4) as pool:
            data=[r for group in pool.map(one,SEEDS) for r in group]
        save("streams11.csv",data)
        print(len(data),"replays")

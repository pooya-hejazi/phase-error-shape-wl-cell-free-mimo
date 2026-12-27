"""Shared startup in ms. Both arms can send pilots immediately after routing."""
from study15 import DATA,np
from service9 import calendar,Case,RELEASE,FIRST,T
from network11 import hop
from types import SimpleNamespace as NS
import dispatch10 as job

CFG,LAG=hop("loaded")
assert CFG.rate==10 and abs(LAG-.01233)<1.e-12
UNIT=8.e-6/CFG.rate

def prepare(seed):
    d=job.read(seed,"../data/radio")
    with np.load(DATA/"aux"/f"{seed}.npz") as f:
        assert int(f["seed"])==seed
        q=np.diff(f["packet"])*1.e-6
        w=np.diff(f["trigger"][:,:,:4],axis=2)*1.e-6
        assert q.shape==(6144,3) and w.shape==(T-FIRST,2,3) and (q>0).all() and (w[:,:,1:]>0).all()
        r=NS(route=q[0,2],down=q[2::2,2][2:],rev=q[3::2,2][2:],wake=w[:,:,1])
    v=calendar(seed+100000,Case(rate=CFG.rate))
    for a in (v.up,v.down,v.rev,v.nominal):a.fill(LAG)
    v.base=d.p["route"]+d.p["base"]
    v.route=v.cpu.time(d.p["route"])+r.route+7040*UNIT
    v.end=v.cpu.time(v.base)
    with np.load(DATA/"radio"/f"{seed}.npz") as f:
        d.sampled=f["sampled"][FIRST:]
        d.gate_setup=int(f["setup"][1])
        d.gate_ns=f["ns"][FIRST:][:,[0,3,4]].sum(1)
        d.selected=len(f["selected"])
    return d,r,v

def thresholds(v):
    return int(np.ceil(max(0.,v.route+LAG-RELEASE[0])*1.e6))

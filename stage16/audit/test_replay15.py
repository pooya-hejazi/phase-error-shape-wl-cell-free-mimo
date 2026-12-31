"""Synthetic edge cases. No outcome or campaign file is accessed."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
from unittest.mock import patch
import replay15 as r
from replay15 import NS,np,job,N,RELEASE,LAG,UNIT
from service9 import calendar,Case
from study15 import plan,CHANGED,assess
import analyze15 as an


def fixture():
    z=np.zeros(N)
    p=dict(route=.18,gate=.032,base=2.,clock=.3,delta=.1,c4=1.,c8=2.,c16=4.,c32=7.)
    x=dict(local=z+.015,nom=z+.102,merge=z+.007,state=z+.004,clock=z+.1,c32=z+.080,c4=z+.045,c8=z+.061)
    hit=np.ones(N,bool)
    d=NS(seed=1599900,p=p,x=x,ap=78,bins=147,active=hit,clock=hit.copy(),
         track=hit,hist=~hit,score=np.ones((11,N)),order=np.array(["rise8","mild16"]*3),
         sampled=hit.copy(),gate_setup=32000,gate_ns=np.full(N,26000,dtype=np.int64),selected=64)
    d.score[1:]=1.25
    d.score[:,150:155]*=-1.
    aux=NS(down=z+.037,rev=z+.040,route=.061,wake=np.full((N,2),.034))
    init=calendar(d.seed+100000,Case(rate=10))
    for f in (init.down,init.rev,init.up,init.nominal):f.fill(LAG)
    init.base=p["route"]+p["base"]
    init.end=init.cpu.time(init.base)
    init.route=.25
    arms=[NS(size=14400,pilot_ns=np.full(N+2,75000,dtype=np.int64),rank=i) for i in [0,1]]
    return d,aux,init,arms


def test():
    costs = np.array([38000,39001,38999,37000,37001])
    req = np.array([0,0,0,1,1])
    debit,left,_ = r.meter(1000,costs,req,np.full(5,100000))
    np.testing.assert_array_equal(debit,[40000]*5)
    np.testing.assert_array_equal(left,[0,1,0,0,1])
    demand = np.zeros(30,dtype=np.int64)
    demand[20:] = 150000
    windows = np.full(30,500000)
    windows[0:3] = 0,999,1000
    debit,left,credit = r.meter(0,demand,np.zeros(30,int),windows)
    assert debit[:3].tolist()==[0,0,1000] and debit.max()==100000
    assert credit.max()==624000 and debit[20:].sum()==624000+9*39000+10000
    assert r.background_return(2.,2.25,.25,.5,3.) == (2.25,3.,True)
    assert r.background_return(2.,2.25,.250001,.5,3.) == (2.25,2.5,False)
    assert r.background_return(2.,2.6,.01,.5,3.) == (0.,0.,False)
    d,aux,init,(a,b) = fixture()
    with patch.object(r,"prepare",return_value=(d,aux,init)),patch.object(r,"read_arm",side_effect=[a,b]*6):
        row,logs = r.one(d.seed,1,False,0)
        assert row["timely"]>0 and row["delta"]==row["adaptive"]-row["fixed"]
        assert row["extra_uplink"]==0 and row["peak256"]==16 and row["band_blocked"]>0
        assert row["interrupts"]==0 and abs(row["left_ms"])<1.e-10
        assert row["matched"]==row["fixed"] and row["swap_delta"]==row["delta"]
        sent=np.flatnonzero(logs["attempted"])
        assert (sent[16:]-sent[:-16]>=256).all() and (sent[16:]-sent[:-16]==256).any()
        assert (logs['adaptive_done'][logs['adaptive_applied']]<=r.DUE[logs['adaptive_applied']]).all()
        # A future stall and a different score cannot change the prior schedule.
        cut=1600
        d.score*=3.
        b.pilot_ns[cut+2:]+=1_700_000
        _,m=r.one(d.seed,1,False,0)
        for k in ('adaptive_choice','adaptive_applied','adaptive_done','fixed_done','adaptive_admit','debit_ns','work_end'):
            np.testing.assert_array_equal(logs[k][:cut],m[k][:cut])
        assert not m["spent_ns"][cut:].any() and not m["adaptive_applied"][cut:].any()
        assert (m["adaptive_done"][cut:]>r.DUE[cut:]).all()
        np.testing.assert_array_equal(logs["fixed_done"],m["fixed_done"])
        b.pilot_ns[:]=75000
        # A staging timeout and a canceled computation both leave the nominal queue intact.
        aux.rev[:]=1.7
        late,slow=r.one(d.seed,1,False,0)
        assert late["stage_timeout"]>0 and late["sent"]==0 and late["revision"]==0
        assert late["peak256"]==16 and late["band_blocked"]>0
        d.x["clock"][:]=4.
        long,aborted=r.one(d.seed,1,False,0)
        assert long["expired_cpu"]>0 and long["attempts"]==0
        d.gate_setup=1_000_000_000
        cold,backlog=r.one(d.seed,1,False,0)
        assert cold["sent"]==0 and cold["tail_ns"]>0
        for trace in (slow,aborted,backlog):
            np.testing.assert_array_equal(trace["adaptive_done"],logs["fixed_done"])
        d.x["nom"][:]=2.
        full,empty=r.one(d.seed,1,False,0)
        assert full["spent_ms"]==0 and not empty["attempted"].any()
    fake=[dict(row,seed=s,batch=1+i//7,quiet=int(s not in CHANGED),adaptive_first=k,
               delta=float((-1)**(i//7))) for i,(s,k) in enumerate(plan()[::2])]
    assert an.summary(fake)["primary"]["decision"]=="unresolved"
    for sign,label in [(1,'superior'),(-1,'lower')]:
        assert assess({s:sign for s in CHANGED})["decision"]==label
    print("PASS. Reserved slots, exhausted grants, no nominal changes, rolling limits, timeout, cancellation, causality and inference.")


if __name__=="__main__":
    assert __debug__
    test()

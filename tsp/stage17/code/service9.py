"""Work calendars for a continuously loaded control path. Times in ms."""
from continuous9 import (ROOT,np,T,FIRST,SEEDS,NAMES,COMPONENTS,SETUP,EPOCH,TOTAL,PAYLOAD,
                         json,hashlib,save,manifest)
from dataclasses import dataclass
from bisect import bisect_left
from types import SimpleNamespace as NS

@dataclass(frozen=True)
class Case:
    share:float=0.
    delay:float=.05
    rate:float=1.
    redraw:float=.125
    cost:float=1.
    tax:float=0.

CASES={"mixed":Case(),"rapid":Case(redraw=1.),"clear":Case(1.),"loaded":Case(.4),
       "remote":Case(1.,.18),"joint":Case(.4,.18),"severe":Case(.25,.15),
       "slow":Case(rate=.5),"fast":Case(rate=2.5),"cost5":Case(cost=5.),"blocking":Case(tax=.005)}
# Uploaded slots j=0,...,3070 precede payload in j+1. First two fill the buffer.
RELEASE=np.arange(T-1)+.05
DUE=RELEASE[FIRST-1:]+1.
STATE=np.array([(1.,.05),(.4,.05),(1.,.18),(.4,.18)])
STEP=16


class Clock:
    def __init__(self,rates):
        self.rate=list(map(float,rates))
        self.prefix=np.r_[0.,np.cumsum(rates)*STEP].tolist()
        self.last=len(self.rate)-1
    def share(self,t):
        return self.rate[min(int(t//STEP),self.last)]
    def at(self,t):
        i=min(int(t//STEP),self.last)
        return self.prefix[i]+(t-i*STEP)*self.rate[i]
    def time(self,w):
        i=max(0,min(self.last,bisect_left(self.prefix,w)-1))
        return i*STEP+(w-self.prefix[i])/self.rate[i]
    def work(self,t):
        x=np.minimum((t//STEP).astype(int),self.last)
        return np.asarray(self.prefix)[x]+(t-x*STEP)*np.asarray(self.rate)[x]
    def times(self,w):
        i=np.clip(np.searchsorted(self.prefix,w)-1,0,self.last)
        return i*STEP+(w-np.asarray(self.prefix)[i])/np.asarray(self.rate)[i]


class Spare:
    """Residual work w after strict, instantly preemptive core priority.
    start and end are in the server's own work units. Earliest inverse wins ties.
    """
    def __init__(self,start,end):
        assert len(start)==len(end) and np.all(end>=start)
        assert np.all(start[1:]>=end[:-1]-1.e-8)
        self.end=end
        self.start=np.r_[start,np.inf]
        self.used=np.r_[0.,np.cumsum(end-start)]
        self.pos=np.maximum.accumulate(start-self.used[:-1])
        self.where=self.pos.tolist()
        self.busy=self.used.tolist()
    def work(self,t):
        k=np.searchsorted(self.end,t)
        return np.maximum(0.,np.minimum(t,self.start[k])-self.used[k])
    def times(self,x):
        return x+self.used[np.searchsorted(self.pos,x)]
    def time(self,x):
        return x+self.busy[bisect_left(self.where,x)]


def fifo(ready,work):
    acc=np.cumsum(np.broadcast_to(work,ready.shape))
    return acc+np.maximum.accumulate(ready-(acc-work))


def calendar(seed,case):
    n=T//STEP
    rng=np.random.default_rng([90482,seed])
    states=rng.choice(4,n,p=[.5,.2,.2,.1])
    reset=rng.random(n)<case.redraw
    reset[0]=True
    table=STATE[states[np.maximum.accumulate(np.arange(n)*reset)]]
    if case.share:table[:]=(case.share,case.delay)
    d=np.repeat(table[:,1],STEP)[:-1]
    eps=np.random.default_rng([90483,seed]).uniform(.8,1.2,(4,T-1))
    u,b,r,s=eps*d
    return NS(cpu=Clock(table[:,0]),nominal=d,up=u,down=b[2:],rev=r[2:],summary=s,states=table)


def read(seed, folder="traces9"):
    with np.load(ROOT/f"{folder}/{seed}.npz",allow_pickle=False) as t:
        assert int(t["seed"])==seed
        active,clock,track=t["flags"][FIRST:].astype(bool).T
        # A clock vote suppresses history on subsequent recovery until a new alert.
        last=np.maximum.accumulate(np.where(active,np.arange(len(active)),0))
        hist=track & ~clock[last]
        ns=dict(zip(COMPONENTS,t["ns"][FIRST:].T*1.e-6))
        assert all(np.array_equal(hist,ns[name]>0) for name in ("c4","c8","c16","c32"))
        assert np.array_equal(clock,ns["clock"]>0)
        return NS(seed=seed,ap=int(t["aps"]),bins=int(t["bins"]),x=ns,
            p=dict(zip(SETUP,t["setup"]*1.e-6)),active=active,clock=clock,track=track,hist=hist,
            score=t["payload"][FIRST:].T,order=t["order"])


def core(d,v,case,taxed=False):
    """High-priority route. The fixed-only receiver never pays extra handoff work."""
    unit=8.e-6/case.rate
    tax=case.tax if taxed else 0.
    c=v.cpu
    u0=(64*d.bins+64*d.ap)*unit+tax
    down=(12800+64*d.ap)*unit+tax
    config=c.time(d.p["route"])+7040*unit
    first=d.p["route"]+d.p["base"]
    up=fifo(np.maximum(RELEASE,config+v.nominal[0]),u0)
    arr=np.maximum.accumulate(up+v.up)[2:]
    work=d.x["nom"]+tax
    end=fifo(np.maximum(first,c.work(arr)),work)
    ready=c.times(end)
    tx=fifo(np.maximum(ready,config),down)
    done=np.maximum.accumulate(tx+v.down)
    return NS(up=up,ingress=u0,arr=arr,first=first,work=work,end=end,ready=ready,down=down,
              tx=tx,done=done,config=config,ok=done<=DUE,wait=c.times(end-work)-arr)


def split(d,v,case,h):
    """Background gate distribution and all summary arrivals. No predictions are selected here."""
    unit=8.e-6/case.rate
    c=v.cpu
    cpu=Spare(np.r_[0.,h.end-h.work],np.r_[h.first,h.end])
    ingress=Spare(h.up-h.ingress,h.up)
    out=Spare(np.r_[0.,h.tx-h.down],np.r_[h.config,h.tx])
    gate_ready=c.time(cpu.time(d.p["gate"]))
    dispatch=out.work(gate_ready)+78400*unit
    received=out.time(dispatch)+v.nominal[0]
    loc=d.x["local"]
    proj=fifo(np.maximum(RELEASE,received),np.r_[loc[0],loc[0],loc])
    upload=ingress.times(fifo(ingress.work(proj),8000*unit))
    arrival=np.maximum.accumulate(upload+v.summary)[2:]
    start=np.maximum(arrival,h.ready)
    gate=cpu.work(c.work(start))
    return NS(cpu=cpu,down=out,gate=np.maximum.accumulate(gate),dispatch=dispatch,
              upload=upload,receive=received,initial=d.p["gate"],air=unit*(12800+64*d.ap))

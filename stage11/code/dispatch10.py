"""Work and queues in ms. No channel scores enter the event loop."""
from select9 import (ROOT,np,T,FIRST,ID,C8,C32,NS,Case,RELEASE,DUE,STEP,read,calendar,
                     choose,plan,service,initial,scoreline,fifo)
from followup9 import relaxed
from continuous10 import SEEDS
N=T-FIRST
C4=ID["c4"]
LOCAL=Case(rate=float("inf"))
CASES={"mixed":Case(),"local":LOCAL,"no_contention":Case(),"no_wake":Case(),
       "joint":Case(.4,.18),"rapid":Case(redraw=1.),"slow":Case(rate=.5),
       "remote":Case(1.,.18),"clear":Case(1.),"loaded":Case(.4)}
# Common setup and clocks. Each path is coupled by the original packet generation.
def capture(seed):
    with np.load(ROOT/f"timing10/{seed}.npz") as f:
        assert int(f["seed"])==seed
        q=np.diff(f["packet"])*1.e-6
        w=np.diff(f["trigger"][:,:,:4],axis=2)*1.e-6
        assert q.shape==(2+2*(T-1),3) and w.shape==(N,2,3) and (q>0).all() and (w[:,:,1:]>0).all()
        return NS(rank=int(f["rank"]),route=q[0,2],weights=q[1,2],up=q[2::2,0],
            summary=q[3::2,0],down=q[2::2,2][2:],rev=q[3::2,2][2:],wake=w[:,:,1],
            kernel=w[:,:,2],slip=w[:,:,0])


def upstream(a,b,s,u):
    """Two FIFO releases. Core first among ready packets. No in-flight preemption."""
    k=j=0
    size=len(a)
    out=[0.]*size
    side=[0.]*size
    t=0.
    while k<size or j<size:
        if j==size or (k<size and a[k]<=max(t,b[j])):
            t=max(a[k],t)+s[k]
            out[k]=t
            k+=1
        else:
            t=max(b[j],t)+u[j]
            side[j]=t
            j+=1
    return np.array(out),np.array(side)


def path(d,r,label,cal):
    cfg=CASES[label]
    v=calendar(d.seed+100000,cfg)
    if label=="local":
        for col in ("nominal","up","down","rev","summary"):
            getattr(v,col).fill(0.)
    c=v.cpu
    factor=8.e-6/cfg.rate
    u=64*(d.bins+d.ap)
    b=12800+64*d.ap
    w=r.wake.copy()
    if label=="no_wake":w.fill(0.)
    if label=="no_contention":w[:,1]=w[:,0]
    v.wake=w.tolist()
    v.nom=d.x["nom"].tolist()
    v.tx=(r.down+b*factor).tolist()
    v.returning=(r.rev+b*factor).tolist()
    v.wire=b*factor+cal.ret
    v.tail=cal.tail
    v.stop=cal.guard
    v.observed=np.maximum(0.,v.up[2:]+r.up[2:]-cal.up).tolist()
    v.size=u
    v.cost=r.up+u*factor
    v.route=c.time(d.p["route"])+r.route+7040*factor
    v.available=np.maximum(RELEASE,v.route+v.nominal[0])
    v.arr=np.maximum.accumulate(fifo(v.available,v.cost)+v.up)[2:]
    v.base=d.p["route"]+d.p["base"]
    v.end=c.time(v.base)
    return v


def serving(d,v):
    """Lean service. Configure the detector only in gaps ending by the next pilot release."""
    c=v.cpu
    o=initial(N)
    start=np.empty(N)
    finish=np.empty(N)
    last=v.end
    for i,arr in enumerate(v.arr.tolist()):
        start[i]=max(last,arr)+v.wake[i][0]
        last=finish[i]=c.time(c.at(start[i])+v.nom[i])
    tx=fifo(np.maximum(finish,v.route),np.array(v.tx))
    done=np.maximum.accumulate(tx+v.down)
    o.ok=done<=DUE
    o.wait=start-v.arr
    o.done=done
    o.start=start
    o.core=finish
    o.tx=tx
    o.traffic=v.size
    o.setup=v.base
    o.load=sum(v.nom)/c.at(T)
    o.ready=o.first=v.end
    o.drain=max(0.,done[-1]-T)
    o.busy=np.zeros(N,bool)
    o.wake=sum(a for a,_ in v.wake)
    o.block=np.zeros(N)
    return o


def split(d,v,h,r,label):
    c=v.cpu
    work=d.p["gate"]
    spent=0.
    for i,finish in enumerate(h.core):
        # The next upload cannot be released before DUE[i].
        slack=max(0.,c.at(DUE[i])-c.at(finish))
        if slack<=.005:continue
        spent+=.005
        if work+.005<=slack:
            stop=c.time(c.at(finish)+.005+work)
            break
        work-=slack-.005
    else:raise RuntimeError("no provisioning opportunity")
    factor=8.e-6/CASES[label].rate
    tx=max(stop,h.tx[i])+r.weights+78400*factor
    configured=tx+v.nominal[0]
    loc=d.x["local"]
    proj=fifo(np.maximum(RELEASE,configured),np.r_[loc[0],loc[0],loc])
    a,b=upstream(v.available.tolist(),proj.tolist(),v.cost.tolist(),(r.summary+8000*factor).tolist())
    arr=np.maximum.accumulate(a+v.up)[2:]
    assert np.allclose(arr[:i+1],v.arr[:i+1],rtol=0.,atol=1.e-7)
    return NS(k=i+1,arr=arr.tolist(),side=np.maximum.accumulate(b+v.summary)[2:].tolist(),
              now=stop,tx=tx,configured=configured,restart=spent)


def grant(c,t,end):
    edge=(int(t//STEP)+1)*STEP
    if end<=t:return 0.
    return c.share(t)*(min(end,edge)-t)+min(.4,c.share(t))*max(0.,end-edge)


def decide(rule,p,built,t,due,wire,observed,busy,c,common,head,prefix,prep,tail,pending):
    standby=t+wire if pending else t
    if rule=="reserve":
        if busy:return 0
        # Threshold the noisy delay estimate at gaps between the assumed path classes.
        lower=0. if observed<.020 else .144 if observed>.1 else .040
        latest=due-wire-lower-tail
        if standby>latest:return 0
        budget=grant(c,t,latest)-.003
        if budget<.080 or built<common:return 0
        if p==1:return 1
        if built>=prep and budget>=.095:return C32
        if built>=prefix:return C8
        return C4 if built>=head else 0
    if built<prefix:return 0
    callback=relaxed if rule=="open" else choose
    return callback("select" if rule=="open" else rule,p,built>=prep,t,due,standby,
                    wire,c.share(t),observed,busy,1.)

def replay(d,v,h,s,name):
    if name=="fixed":return h
    park=name.startswith("park_") or name=="reserve"
    rule=name.removeprefix("park_")
    c=v.cpu
    p=plan(d,"select" if rule in ("reserve","open","monitor","run") else rule)
    if rule=="monitor":
        p.prep=p.prefix=0.
        p.req.fill(0)
    if rule=="run":rule="reserve"
    common=d.p["clock"]+d.p["delta"]
    head=common+d.p["c4"]
    gate=p.gate.tolist()
    req=p.req.tolist()
    due=DUE.tolist()
    now,tx,done=s.now,s.tx,h.done[s.k-1]
    o=initial(N)
    o.restart=s.restart
    if rule=="monitor":o.ready=o.first=s.now
    first_map=common if rule=="reserve" else p.prefix
    o.busy=np.zeros(N,bool)
    o.block=np.zeros(N)
    o.done=h.done.copy()
    o.start=h.start.copy()
    o.core=h.core.copy()
    o.tx=h.tx.copy()
    o.wake=sum(a for a,_ in v.wake[:s.k])
    o.traffic=v.size+8000
    o.setup=v.base+d.p["gate"]+p.prep
    built=commit=last_rev=0.
    q=previous=0
    unit=.002 if p.multi else .001

    def build(limit,expiry):
        nonlocal built
        if built>=p.prep or now>=limit:return False
        end=min(limit,T,expiry-v.stop) if park else min(limit,T)
        if end<=now:return False
        cap=c.at(end)-c.at(now)
        charge=min(cap,.005)
        o.restart+=charge
        old=built
        built=min(p.prep,built+cap-charge)
        def completion(goal):
            return c.time(c.at(now)+charge+(goal-old))
        if old<first_map<=built:o.first=completion(first_map)
        if built>=p.prep:o.ready=completion(p.prep)
        return end==limit and built<p.prep

    # q counts completed gate jobs. Tables use only the remaining time between jobs.
    for i in range(s.k,N+1):
        arrival=s.arr[i] if i<N else float("inf")
        expiry=RELEASE[i+2] if i<N else T
        while q<i and max(now,s.side[q])<arrival:
            release=s.side[q]
            build(release,expiry)
            now=max(now,release)
            prop=req[q]
            now=c.time(c.at(now)+gate[q]+(unit if prop else 0.))
            j=0
            if prop:
                o.requests+=1
                o.control+=unit
                o.admit[q]=now
                j=decide(rule,prop,built,now,due[q],v.wire,v.observed[q],last_rev>now,c,
                         common,head,p.prefix,p.prep,v.tail,o.tx[q]>now)
            if j:
                cost=service(d,q,j)
                assert cost>0
                switch=.003 if previous!=j else 0.
                o.activation+=int(switch>0)
                o.control+=switch
                o.extra+=cost
                now=c.time(c.at(now)+switch+cost)
                tx=max(tx,now)+v.returning[q]
                last_rev=tx
                commit=max(commit,tx+v.rev[q])
                o.choice[q]=j
                o.sent[q]=True
                o.issued[q]=commit
                o.applied[q]=max(o.done[q],commit)<=due[q]
            previous=j
            q+=1
        busy=build(arrival,expiry)
        if i==N:break
        o.busy[i]=busy
        # A noninterruptible kernel can block an arrival. No second preemption of it.
        o.block[i]=max(0.,now-max(arrival,o.core[i-1]))
        wake=v.wake[i][int(busy)]
        o.wake+=wake
        o.start[i]=max(now,arrival)+wake
        now=o.core[i]=c.time(c.at(o.start[i])+v.nom[i])
        tx=o.tx[i]=max(now,tx)+v.tx[i]
        done=o.done[i]=max(done,tx+v.down[i])
    assert q==N and (not park or not o.busy.any())
    o.ok=o.done<=DUE
    o.left=p.prep-built
    o.wait=o.start-s.arr
    o.load=(sum(v.nom)+sum(gate)+o.control+o.extra)/c.at(T)
    o.drain=max(0.,now-T,done-T,commit-T,s.configured-T)
    return o


def result(d,v,h,o):
    summary=scoreline(d,v,h,o)
    return dict(**summary,restored=int((~h.ok&o.ok).sum()),interrupts=int(o.busy.sum()),
                wake=o.wake,blocking=o.block.sum(),on4=int((o.choice==C4).sum()),
                p99=np.percentile(o.done-DUE+1,99),excess=float(np.maximum(o.done-DUE,0).sum()))


def allowance():
    a=capture(69005)
    return NS(ret=float(np.median(a.rev)),tail=float(np.percentile(a.rev,75)-np.median(a.rev)),
              up=float(np.median(a.up)),guard=float(np.percentile(a.wake[:,1],95)))

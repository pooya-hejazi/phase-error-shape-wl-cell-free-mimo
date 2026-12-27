"""Receiver selection. Admission callbacks have no channel truth or service-time samples."""
from service9 import *
ID={m:i for i,m in enumerate(NAMES)}
C8,C32=ID["c8"],ID["c32"]
MULTI=("select","blind","lag16","uniform","all","cpu_only","delay_only")
SINGLE=("bank","c4","c8","c16","c32","clock_gate","clock_only","full","path","strength")
PRIMARY=("fixed","joint_bank","joint_c8","prio_bank","prio_c8","prio_c32")
STANDARD=("fixed","joint_bank","joint_c8","joint_c16","joint_c32","joint_full",
    "prio_bank","prio_c8","prio_c16","prio_c32","prio_full","prio_clock_gate","quick32",
    "select","blind","lag16","uniform","all","cpu_only","delay_only")
EXTRA=tuple(k+m for k in ("joint_","prio_") for m in SINGLE if k+m not in STANDARD)
SMALL=PRIMARY+("select","prio_c16","quick32","blind","uniform","all","lag16")
MODES={name:STANDARD+EXTRA if name=="mixed" else STANDARD if name in ("rapid","clear") else SMALL for name in CASES}


def plan(d,rule):
    multi=rule in MULTI
    m="c32" if multi or rule=="quick32" else rule.split("_",1)[1]
    direct=m in ("path","strength")
    state=m not in ("bank","clock_gate","clock_only")
    gate=d.x["merge"]+(d.x["state"] if state else 0.)
    clock=(d.active if m=="clock_only" else np.zeros(len(d.active),bool) if direct else d.clock)
    hist=(d.track if direct else np.zeros(len(d.active),bool) if not state and m!="bank" else d.hist)
    req=np.where(clock,1,np.where(hist,ID[m],0))
    p=d.p
    common=(0 if direct else p["clock"])+(p["delta"] if state or m=="bank" else 0.)
    prep=common+(p["stationary"] if m=="bank" else p[m] if m in ("c4","c8","c16","c32") else 0.)
    prefix=common+p["c8"] if multi else prep
    return NS(m=m,gate=gate,req=req,multi=multi,prep=prep,prefix=prefix)


def choose(rule,proposal,large,t,deadline,tx_end,wire,share,delay,active_return,charge):
    """CPU clock and packet times are observed here. Service durations enter only after selection."""
    if active_return:return 0
    if rule=="all":return C8 if proposal==C32 and not large else proposal
    if rule in ("blind","delay_only"):share=1.
    if rule in ("blind","cpu_only"):delay=.05
    latest=deadline-1.2*delay-wire
    if tx_end>latest:return 0
    budget=share*(latest-t)-.003*charge
    if rule=="uniform":cost=.15
    elif proposal==1:cost=.125
    elif rule in MULTI:
        if large and budget>=.15:return C32
        return C8 if budget>=.12 else 0
    elif proposal in (ID["path"],ID["strength"],ID["full"]):cost=4.
    elif proposal==ID["bank"]:cost=.13
    elif proposal==C32 and rule!="quick32":cost=.15
    else:cost=.12
    if budget<cost:return 0
    return C8 if proposal==C32 and not large else proposal


def service(d,i,j):
    x=d.x
    if j==1:return x["clock"][i]
    if j in (4,5,6):return x["solve"][i]+x["path" if j==5 else "dec"][i]
    return x[NAMES[j]][i]


def initial(n):
    return NS(choice=np.zeros(n,int),applied=np.zeros(n,bool),sent=np.zeros(n,bool),
              control=0.,activation=0,ready=np.nan,first=np.nan,restart=0.,left=0.,
              extra=0.,requests=0,admit=np.zeros(n),issued=np.zeros(n))


def priority(d,v,case,h,s,rule):
    c=v.cpu
    p=plan(d,rule)
    n=len(p.req)
    o=initial(n)
    work=s.initial
    built=0.
    previous=0
    tx=commit=0.
    decision=(.002 if p.multi else .001)*case.cost
    setup=p.prep
    def idle(end):
        nonlocal built
        if built>=setup or end<=work:return
        tax=min(.005,end-work)
        o.restart+=tax
        old=built
        built=min(setup,built+max(0.,end-work-tax))
        if old<p.prefix<=built:o.first=c.time(s.cpu.time(work+tax+(p.prefix-old)))
        if built==setup:o.ready=c.time(s.cpu.time(work+tax+(setup-old)))
    horizon=s.cpu.work(c.at(T))
    for i,(release,gate,proposal) in enumerate(zip(s.gate.tolist(),p.gate.tolist(),p.req.tolist())):
        if built<setup:idle(min(release,horizon))
        work=max(work,release)+gate
        if not proposal:
            previous=0
            continue
        o.requests+=1
        work+=decision
        o.control+=decision
        t=c.time(s.cpu.time(work))
        o.admit[i]=t
        if built<p.prefix:
            previous=0
            continue
        lag=16 if rule=="lag16" else 0
        # Older generations' uploads are always delivered before their successors.
        eta=c.share(max(0.,t-lag))
        latency=v.up[max(0,i+2-lag)]
        j=choose(rule,proposal,built>=setup,t,DUE[i],h.tx[i],s.air,eta,latency,tx>t,case.cost)
        if not j:
            previous=0
            continue
        o.choice[i]=j
        if previous!=j:
            charge=.003*case.cost
            o.control+=charge
            work+=charge
            o.activation+=1
        previous=j
        cost=service(d,i,j)
        assert cost>0
        work+=cost
        o.extra+=cost
        finish=c.time(s.cpu.time(work))
        # Gate distribution precedes all summary arrivals. No earlier revision is still serializing.
        tx=s.down.time(s.down.work(finish)+s.air)
        commit=max(commit,tx+v.rev[i])
        o.sent[i]=True
        o.issued[i]=commit
        o.applied[i]=h.ok[i] and commit<=DUE[i]
    if built<setup:idle(horizon)
    o.left=setup-built
    o.ok=h.ok
    o.drain=max(0.,h.done[-1]-T,commit-T,c.time(s.cpu.time(work))-T)
    o.wait=h.wait
    o.traffic=64*(d.bins+d.ap)+8000
    o.setup=h.first+s.initial+setup
    o.load=(h.work.sum()+p.gate.sum()+o.control+o.extra)/c.at(T)
    return o


def fixed(d,v,case,h):
    o=initial(len(h.ok))
    o.ok=h.ok
    o.ready=o.first=v.cpu.time(h.first)
    o.wait=h.wait
    o.traffic=64*(d.bins+d.ap)
    o.setup=h.first
    o.load=h.work.sum()/v.cpu.at(T)
    o.drain=max(0.,h.done[-1]-T)
    return o

def joint(d,v,case,rule):
    """Previous staged, combined upload. The guard now uses a delayed-by-transit observed sample."""
    p=plan(d,rule)
    c=v.cpu
    unit=8.e-6/case.rate
    route=d.p["route"]+d.p["gate"]
    work=route+d.p["base"]
    tx=c.time(route)+79040*unit
    commit=tx+v.nominal[0]
    loc=d.x["local"]
    proj=fifo(np.maximum(RELEASE,commit),np.r_[loc[0],loc[0],loc])
    up=fifo(proj,(64*d.bins+8000)*unit)
    arr=np.maximum.accumulate(up+v.up)[2:]
    air=(12800+64*d.ap)*unit
    o=initial(len(arr))
    o.ok=np.zeros(len(arr),bool)
    start=np.empty(len(arr))
    built=0.
    horizon=c.at(T)
    guard=.001*case.cost
    for i,(release,nom,gate,j) in enumerate(zip(c.work(arr).tolist(),d.x["nom"].tolist(),
                                                  p.gate.tolist(),p.req.tolist())):
        gap=min(release,horizon)-work
        if built<p.prep and gap>0:
            tax=min(.005,gap)
            o.restart+=tax
            new=min(p.prep,built+max(0.,gap-tax))
            if new==p.prep:o.ready=o.first=c.time(work+tax+(p.prep-built))
            built=new
        work=max(work,release)
        start[i]=work
        work+=nom
        tx=max(tx,c.time(work))+air
        commit=max(commit,tx+v.down[i])
        o.ok[i]=commit<=DUE[i]
        work+=gate
        if not j:continue
        o.requests+=1
        work+=guard
        o.control+=guard
        t=c.time(work)
        o.admit[i]=t
        if built<p.prep:continue
        reserve=4. if j in (4,5,6) else .15
        if max(tx,t+reserve/c.share(t))+air+1.2*v.up[i+2]>DUE[i]:continue
        cost=service(d,i,j)
        assert cost>0
        o.choice[i]=j
        work+=cost
        o.extra+=cost
        tx=max(tx,c.time(work))+air
        commit=max(commit,tx+v.rev[i])
        o.issued[i]=commit
        o.sent[i]=True
        o.applied[i]=o.ok[i] and commit<=DUE[i]
    if built<p.prep and c.at(T)>work:
        tax=min(.005,c.at(T)-work)
        o.restart+=tax
        new=min(p.prep,built+max(0.,c.at(T)-work-tax))
        if new==p.prep:o.ready=o.first=c.time(work+tax+(p.prep-built))
        built=new
    o.left=p.prep-built
    o.wait=c.times(start)-arr
    o.drain=max(0.,commit-T,c.time(work)-T)
    o.setup=route+d.p["base"]+p.prep
    o.traffic=64*d.bins+8000
    o.load=(d.x["nom"].sum()+p.gate.sum()+o.control+o.extra)/c.at(T)
    return o


def evaluate(d,v,case,mode,h,ht,s):
    if mode=="fixed":return fixed(d,v,case,h)
    if mode.startswith("joint_"):return joint(d,v,case,mode)
    return priority(d,v,case,ht,s,mode)


def scoreline(d,v,h,o):
    assert np.all(o.sent==(o.choice>0)) and np.all(o.sent[o.applied]) and np.all(o.ok[o.applied])
    assert np.all(o.issued[o.sent]>=o.admit[o.sent]) and np.min(o.wait)>-1.e-7
    f=PAYLOAD/(T*TOTAL)
    base=o.ok*d.score[0]
    revise=np.where(o.applied,d.score[o.choice,np.arange(len(o.choice))]-d.score[0],0.)
    val=base+revise
    by=np.pad(val,(FIRST,0)).reshape(6,EPOCH).sum(1)*f*6
    short=np.char.endswith(d.order,"8")
    n=int(o.sent.sum())
    summary=dict(net=f*val.sum(),gain=f*(val-h.ok*d.score[0]).sum(),
        revision=f*revise.sum(),displacement=f*(base-h.ok*d.score[0]).sum(),
        zero=int((~o.ok).sum()),lost=int((~o.ok&h.ok).sum()),requests=o.requests,
        sent=n,timely=int(o.applied.sum()),expired=n-int(o.applied.sum()),
        on_clock=int((o.choice==1).sum()),on8=int((o.choice==C8).sum()),on32=int((o.choice==C32).sum()),
        activations=o.activation,control=o.control,updates=o.extra,setup=o.setup,first_ready=o.first,
        all_ready=o.ready,left=o.left,restart=o.restart,wait=o.wait.mean(),peak=o.wait.max(),
        drain=o.drain,load=o.load,bytes_in=o.traffic,first=by[0],last=by[-1],
        short=by[short].mean() if short.any() else "",long=by[~short].mean() if short.any() else "")
    assert abs(summary["gain"]-summary["revision"]-summary["displacement"])<1.e-9
    return summary


def signatures():
    return {f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in
            ("plan9.md","protocol9.md","trace_lock9.json","service9.py","select9.py","statistics9.py")}


def run():
    assert __debug__ and signatures()==json.loads((ROOT/"selector_lock9.json").read_text())
    assert manifest()==json.loads((ROOT/"trace_lock9.json").read_text())
    out=[]
    routing=[]
    for seed in SEEDS:
        d=read(seed)
        for key,case in CASES.items():
            v=calendar(seed,case)
            h=core(d,v,case)
            ht=core(d,v,case,True) if case.tax else h
            s=split(d,v,case,ht)
            for mode in MODES[key]:
                o=evaluate(d,v,case,mode,h,ht,s)
                line=scoreline(d,v,h,o)
                if mode=="select" and key=="mixed":
                    regimes=np.repeat(v.states,STEP,axis=0)[2:-1]
                    for k,state in enumerate(STATE):
                        mask=(regimes==state).all(axis=1)
                        routing.append(dict(seed=seed,state=k,count=mask.sum(),request=((d.clock|d.hist)&mask).sum(),
                            fixed=(mask&o.ok&~o.applied).sum(),miss=(mask&~o.ok).sum(),sent=(mask&o.sent).sum(),
                            timely=(mask&o.applied).sum(),clock=(mask&(o.choice==1)).sum(),
                            c8=(mask&(o.choice==C8)).sum(),c32=(mask&(o.choice==C32)).sum()))
                if not case.tax and not mode.startswith("joint_"):assert line["displacement"]==0
                out.append(dict(seed=seed,case=key,mode=mode,**line))
        if (seed+1)%7==0:print(seed,len(out),flush=True)
    save("cases9.csv",[dict(case=k,**vars(c)) for k,c in CASES.items()])
    save("routing9.csv",routing)
    save("scores9.csv",out)


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["freeze"]:
        with (ROOT/"selector_lock9.json").open("x") as f:json.dump(signatures(),f,indent=2)
    else:
        assert not sys.argv[1:]
        run()

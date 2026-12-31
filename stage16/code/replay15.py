"""Pilot-only transport and a central detector with per-target service and return quotas."""
from types import SimpleNamespace as NS
from copy import copy
from study15 import DATA, np
from service9 import RELEASE, DUE, T, FIRST, PAYLOAD, TOTAL
from setup15 import prepare, thresholds, UNIT, LAG, job

N = T-FIRST
BUDGET_NS, DISPATCH_NS = 40_000, 1_000
CREDIT_NS, PEAK_NS = 16*(BUDGET_NS-DISPATCH_NS), 100_000
WINDOW, CAP = 256, 16
CAL = NS(up=.0838, ret=.0369, tail=.0006)


def read_arm(seed, mode, v):
    with np.load(DATA/"wire"/f"{seed}_{mode}.npz") as f:
        assert (int(f["seed"]), int(f["mode"])) == (seed, mode)
        assert int(f["route_ns"]) == thresholds(v)
        pilot_ns = f["core"][:,1] - f["release"]
        assert pilot_ns.shape == (T-1,) and (pilot_ns>0).all()
        return NS(size=int(f["size"]), rank=int(f["rank"]), pilot_ns=pilot_ns)


def route(d, r, init, arm):
    """Payloads are identical in size, but each arm uses its own local recording."""
    assert arm.size == 64*(d.bins+d.ap)
    v = copy(init)
    payload = 12800+64*d.ap
    v.wake = r.wake.tolist()
    v.nom = d.x["nom"].tolist()
    v.tx = (r.down+payload*UNIT).tolist()
    v.returning = (r.rev+payload*UNIT).tolist()
    v.wire = payload*UNIT+CAL.ret
    v.tail = CAL.tail
    v.observed = np.maximum(0.,arm.pilot_ns[2:]*1.e-6+LAG-CAL.up).tolist()
    v.size = arm.size
    ready = RELEASE + arm.pilot_ns*1.e-6
    v.arr = job.fifo(ready,arm.size*UNIT)[2:]+LAG
    assert (v.arr>=RELEASE[2:]).all()
    return v


def budget(c,finished):
    """Conservative eligible processor work, in integer ns, up to 5 us before release."""
    return np.fromiter((int(job.grant(c,t,d-.005)*1.e6+1.e-5)
                        for t,d in zip(finished,DUE)),dtype=np.int64,count=N)


def meter(setup_ns,gate_ns,req,capacity):
    """Resume monitoring in FIFO order. Expired work cannot revise a past decision."""
    assert setup_ns>=0 and np.all(gate_ns>=0) and np.all(capacity>=0)
    demand = gate_ns + 2000*(req!=0)
    backlog,debit,credits = np.empty((3,len(req)),dtype=np.int64)
    remaining,credit = int(setup_ns),0
    for i,(work,cap) in enumerate(zip(demand.tolist(),capacity.tolist())):
        credit = min(CREDIT_NS,credit+BUDGET_NS-DISPATCH_NS)
        remaining += work
        used = min(remaining,credit,PEAK_NS-DISPATCH_NS,max(0,cap-DISPATCH_NS))
        credit -= used
        remaining -= used
        backlog[i],credits[i] = remaining,credit
        debit[i] = (DISPATCH_NS+used) if cap>=DISPATCH_NS else 0
    assert (debit<=capacity).all() and (debit<=PEAK_NS).all() and (credits>=0).all()
    assert np.all(np.cumsum(debit)<=np.arange(1,len(req)+1)*BUDGET_NS)
    assert debit.sum()-DISPATCH_NS*(debit>0).sum()+remaining==setup_ns+demand.sum()
    return debit,backlog,credits


def background_return(ready,nominal_tx,local,air,due):
    """Cancelable local staging must leave room for a complete wire frame."""
    start = max(ready,nominal_tx)
    limit = due-air
    if start>limit:return 0.,0.,False
    if start+local>limit:return start,limit,False
    return start,start+local+air,True


def adaptive(d,v):
    """A reserved processor and output port. Nothing adaptive can borrow a nominal slot."""
    c = v.cpu
    p = job.plan(d,"select")
    common = d.p["clock"]+d.p["delta"]
    head = common+d.p["c4"]
    # Generate the foreground trace independently for this input. The windows below
    # depend only on each completed nominal job and the next scheduled release.
    o = job.serving(d,v)
    cap = o.capacity_ns = budget(c,o.core)
    o.debit,o.backlog,o.credits_ns = meter(d.gate_setup,d.gate_ns,p.req,cap)
    eligible = np.where((o.backlog==0)&(o.debit>0),p.req,0)
    o.cpu_limited = (eligible==0)&(p.req!=0)
    o.requests = int(np.count_nonzero(p.req))
    o.setup = v.base + d.p["gate"] + p.prep
    for key in ("attempted","expired_cpu","band_limited","stage_timeout","no_slot"):
        setattr(o,key,np.zeros(N,bool))
    for key in ("return_begin","return_end","work_end"):
        setattr(o,key,np.zeros(N))
    o.spent_ns = np.zeros(N,np.int64)
    o.restart = 0.
    air = (12800+64*d.ap)*UNIT
    built,previous,window_used = 0,0,0
    prep = round(1.e6*p.prep)
    for i,finish in enumerate(o.core):
        if i>=WINDOW:window_used -= int(o.attempted[i-WINDOW])
        spent = int(o.debit[i])
        available = int(cap[i])
        j = 0
        if eligible[i]:
            now = o.admit[i] = c.time(c.at(finish)+spent*1.e-6)
            # Map thresholds and built work use the same integer-ns units.
            j = job.decide("reserve",int(eligible[i]),built,now,DUE[i],v.wire,
                           v.observed[i],False,c,round(common*1.e6),round(head*1.e6),
                           round(p.prefix*1.e6),prep,v.tail,o.tx[i]>now)
            if j and window_used>=CAP:
                j = 0
                o.band_limited[i] = True
        if j:
            # Demand is revealed by running the admitted job, not to the selector.
            switch = 3000 if previous!=j else 0
            cost = round(1.e6*job.service(d,i,j))
            assert cost>0
            paid = min(available-spent,cost+switch)
            o.activation += int(switch>0)
            o.control += min(switch,paid)*1.e-6
            o.extra += max(0,paid-switch)*1.e-6
            spent += paid
            if paid<cost+switch:
                o.expired_cpu[i] = True
            else:
                now = c.time(c.at(finish)+spent*1.e-6)
                begin,end,sent = background_return(now,o.tx[i],v.returning[i]-air,air,DUE[i])
                o.no_slot[i] = begin==0
                if begin:
                    o.attempted[i] = True
                    window_used += 1
                    o.return_begin[i],o.return_end[i] = begin,end
                    o.stage_timeout[i] = not sent
                if sent:
                    o.sent[i] = True
                    o.choice[i] = j
                    o.issued[i] = end+v.rev[i]
                    o.applied[i] = o.ok[i] and o.issued[i]<=DUE[i]
        previous = j
        if built<prep and spent<available:
            fee = min(5000,available-spent)
            spent += fee
            o.restart += fee*1.e-6
            work = min(prep-built,available-spent)
            if built<round(common*1.e6)<=built+work:
                o.first = c.time(c.at(finish)+(spent+round(common*1.e6)-built)*1.e-6)
            spent += work
            built += work
            if built==prep:o.ready = c.time(c.at(finish)+spent*1.e-6)
        o.spent_ns[i] = spent
        o.work_end[i] = c.time(c.at(finish)+spent*1.e-6) if spent else finish
    o.left = (prep-built)*1.e-6
    o.load = (v.base+sum(v.nom)+o.spent_ns.sum()*1.e-6)/c.at(T)
    o.window_peak = int(np.convolve(o.attempted,np.ones(WINDOW,np.int64),mode="valid").max())
    m = o.spent_ns>0
    a = o.attempted
    assert np.all(o.spent_ns<=cap) and np.all(o.work_end[m]<=DUE[m]-.005+1.e-9)
    assert np.all(o.work_end[:-1]<=o.start[1:]+1.e-9)
    assert np.all(o.return_begin[a]>=o.tx[a]) and np.all(o.return_end[a]<=DUE[a]+1.e-9)
    assert np.all(o.return_end[:-1]<=o.core[1:]+1.e-9)
    assert np.array_equal(o.sent,a & ~o.stage_timeout)
    assert o.window_peak<=CAP and not (o.sent & o.cpu_limited).any()
    assert np.array_equal(o.applied,o.sent & (np.maximum(o.done,o.issued)<=DUE))
    assert np.all(o.admit[o.sent]>=o.core[o.sent]) and not (o.applied & ~o.ok).any()
    return o


def one(seed,batch,quiet,first):
    d,r,init = prepare(seed)
    a,b = [read_arm(seed,mode,init) for mode in (0,1)]
    assert abs(a.rank-b.rank)==1 and bool(b.rank<a.rank)==bool(first)
    v0,v = route(d,r,init,a),route(d,r,init,b)
    fixed = job.serving(d,v0)
    o = adaptive(d,v)
    # A separate, predeclared sensitivity replay exchanges the two pilot records.
    matched,swapped = job.serving(d,v),adaptive(d,v0)
    for nominal,under_load in ((matched,o),(fixed,swapped)):
        for name in ('start','core','tx','done','ok'):
            assert np.array_equal(getattr(nominal,name),getattr(under_load,name))
    records = [(v0,fixed),(v,o),(v,matched),(v0,swapped)]
    # Truth is read by the scorer only after all choices have been made.
    base,f,m,s = [job.result(d,path,fixed,arm) for path,arm in records]
    delta = f["net"]-base["net"]
    swap_delta = s["net"]-m["net"]
    row = dict(seed=seed,batch=batch,quiet=int(quiet),adaptive_first=first,
        aps=d.ap,bins=d.bins,selected=d.selected,baseline_bytes=a.size,extra_uplink=0,
        fixed=base["net"],adaptive=f["net"],delta=delta,matched=m["net"],swap_adaptive=s["net"],
        swap_delta=swap_delta,symmetric=(delta+swap_delta)*.5,
        revision=f["revision"],displacement=f["displacement"],
        arrival_effect=m["net"]-base["net"],post_arrival=f["net"]-m["net"],
        fixed_missed=base["zero"],adaptive_missed=f["zero"],matched_missed=m["zero"],
        lost=f["lost"],restored=f["restored"],timely=f["timely"],sent=f["sent"],
        requests=f["requests"],flags=int(d.active.sum()),sampled=int(d.sampled.sum()),
        gate_setup_ms=d.p["gate"],monitor_us=o.debit.mean()*.001,max_monitor_ns=int(o.debit.max()),
        backlogged=int((o.backlog>0).sum()),tail_ns=int(o.backlog[-1]),
        cpu_blocked=int(o.cpu_limited.sum()),band_blocked=int(o.band_limited.sum()),peak256=o.window_peak,
        extra_return_bytes=f["sent"]*(12800+64*d.ap),return_ratio=f["sent"]/N,
        map_ms=o.setup-v.base-d.p["gate"]-o.left,restart_ms=o.restart,revision_ms=o.extra+o.control,
        left_ms=o.left,interrupts=int(o.busy.sum()),control_load=o.load,
        fixed_median_us=np.median(a.pilot_ns)*.001,adaptive_median_us=np.median(b.pilot_ns)*.001,
        fixed_p99_us=np.percentile(a.pilot_ns,99)*.001,adaptive_p99_us=np.percentile(b.pilot_ns,99)*.001,
        fixed_late=int((a.pilot_ns>1000000).sum()),adaptive_late=int((b.pilot_ns>1000000).sum()))
    assert abs(delta-row["revision"]-row["displacement"])<1.e-10
    assert row["lost"]-row["restored"]==row["adaptive_missed"]-row["fixed_missed"]
    row.update(attempts=int(o.attempted.sum()),stage_timeout=int(o.stage_timeout.sum()),
        expired_cpu=int(o.expired_cpu.sum()),no_slot=int(o.no_slot.sum()),
        available_ms=o.capacity_ns.sum()*1.e-6,spent_ms=o.spent_ns.sum()*1.e-6,
        empty=int((o.capacity_ns==0).sum()),swap_revision=s['revision'])
    assert abs(row["symmetric"]-.5*(row["revision"]+row["swap_revision"]))<1.e-10
    assert abs(row["displacement"]-row["arrival_effect"])<1.e-10
    assert row['attempts']==row['sent']+row['stage_timeout']
    assert bool(np.all(d.order=="base"))==bool(quiet)
    log = dict(seed=seed,fixed_done=fixed.done,matched_done=matched.done,adaptive_done=o.done,
        adaptive_issued=o.issued,adaptive_choice=o.choice,adaptive_applied=o.applied,fixed_arr=v0.arr,
        adaptive_arr=v.arr,adaptive_sent=o.sent,adaptive_admit=o.admit,adaptive_start=o.start,
        adaptive_tx=o.tx,fixed_start=fixed.start,debit_ns=o.debit,backlog_ns=o.backlog,
        band_limited=o.band_limited,cpu_limited=o.cpu_limited,busy=o.busy,
        swap_done=swapped.done,swap_choice=swapped.choice,swap_applied=swapped.applied)
    for k in ("capacity_ns","spent_ns","work_end","return_begin","return_end","attempted",
              "expired_cpu","stage_timeout","no_slot","credits_ns"):
        log[k]=getattr(o,k)
    log['adaptive_core']=o.core
    for name,obj in (("matched",matched),("fixed",fixed),("swap",swapped)):
        for field in ("start","core","tx"):
            log[name+"_"+field]=getattr(obj,field)
    for key in ("issued","sent","admit","capacity_ns","spent_ns","work_end","return_begin",
                "return_end","attempted","expired_cpu","stage_timeout","no_slot","credits_ns",
                "debit","backlog","band_limited","cpu_limited"):
        suffix = key+"_ns" if key in ("debit","backlog") else key
        log["swap_"+suffix]=getattr(swapped,key)
    return row,log

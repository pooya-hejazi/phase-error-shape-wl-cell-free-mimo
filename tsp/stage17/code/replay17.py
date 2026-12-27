"""Causal replay for the two-block interferer forecast. Times in ms, service debits in ns."""
from study17 import ROOT,DATA,RESULT,LOCK,ALL,CHANGED,QUIET,inventory,verify,sha,plan,assess,np,write,stamp
from service9 import calendar,Case,RELEASE,DUE,STEP,fifo
import csv,sys,json
from types import SimpleNamespace as Record

RLOCK=ROOT/"audit/replay_lock17.json"
SEAL=ROOT/"audit/records17.json"
UNIT,LAG=8.e-7,.01233
N=len(DUE)
IDX=np.arange(N)
SCALE=190./(200*3072)

def gap(clock,finish,deadline):
    stop=deadline-.005
    if finish>=stop:return 0
    boundary=(int(finish//STEP)+1)*STEP
    work=clock.share(finish)*(min(stop,boundary)-finish)+.4*max(0.,stop-boundary)
    return int(work*1.e6)

def spend(cap,debt,need):
    left=cap
    if debt:
        left=max(0,left-5000)
        work=min(debt,left)
        debt-=work
        left-=work
    attempted=left>=1000
    served=min(need,left-1000) if attempted else 0
    left-=served+1000*attempted
    return cap-left,debt,attempted,served==need

def schedule(d,arr,mode,factor=1,common=False):
    assert mode in ('M','W','A')
    c=d.clock
    t=c.time(sum(d.setup[:2 if mode=='M' else 3])*1.e-6)
    debt=int(d.setup[3])*factor if mode=='A' else 0
    start,core=np.empty((2,N))
    cap,spent=np.zeros((2,N),np.int64)
    used,attempt=np.zeros((2,N),bool)
    for i in range(N):
        start[i]=max(arr[i],t)+d.wake[i]
        j=1 if mode=='M' else (3 if used[i] and not common else 2)
        t=core[i]=c.time(c.at(start[i])+(d.ns[i,0]+d.ns[i,j])*1.e-6)
        if mode=='A' and i+1<N:
            cap[i]=gap(c,t,DUE[i])
            spent[i],debt,attempt[i],used[i+1]=spend(int(cap[i]),debt,int(d.ns[i,4])*factor)
    tx=fifo(np.maximum(core,d.route),d.down)
    end=np.maximum.accumulate(tx)+LAG
    ok=end<=DUE
    active=spent>0
    assert (spent<=cap).all() and not used[0] and not spent[-1]
    assert np.all(~used[1:] | attempt[:-1])
    assert np.all(c.work(core[active])+spent[active]*1.e-6<=c.work(DUE[active]-.005)+1.e-9)
    assert np.all(core[:-1]<=start[1:]) and np.all(start>=arr)
    return Record(start=start,finish=core,tx=tx,end=end,ok=ok,used=used,attempt=attempt,
                  cap=cap,spent=spent,debt=debt)

def inputs(seed,first):
    c=calendar(seed+100000,Case(rate=10.)).cpu
    with np.load(DATA/"radio"/f"{seed}.npz") as r,np.load(DATA/"aux"/f"{seed}.npz") as s:
        assert int(r["seed"])==int(s["seed"])==seed
        setup,ns,scores,order,onsets=[r[k] for k in ("setup","ns","score","order","onsets")]
        aps,bins=int(r['aps']),int(r['bins'])
        wake=np.diff(s['trigger'][:,:,:4],axis=2)[:,0,1]*1.e-6
        legs=np.diff(s['packet'])*1.e-6
    assert (ns>0).all() and (setup>0).all() and (wake>0).all() and (legs>0).all()
    assert ns.shape==(N,5) and scores.shape==(N,3) and np.isfinite(scores).all()
    route=c.time(setup[0]*1.e-6)+legs[0,2]+7040*UNIT
    down=legs[6::2,2]+(12800+64*aps)*UNIT
    assert down.shape==(N,)
    arr=[]
    ranks=[]
    for mode in (0,1):
        with np.load(DATA/"wire"/f"{seed}_{mode}.npz") as w:
            assert int(w["seed"])==seed and int(w["mode"])==mode
            assert int(w["size"])==64*(aps+bins)
            assert int(w["route_ns"])==int(np.ceil(max(0.,route+LAG-.05)*1.e6))
            ranks.append(int(w["rank"]))
            ready=RELEASE+(w["core"][:,1]-w["release"])*1.e-6
            arr.append(fifo(ready,64*(aps+bins)*UNIT)[2:]+LAG)
    assert ranks[0]-ranks[1]==2*first-1 and all((v>=RELEASE[2:]).all() for v in arr)
    return Record(clock=c,setup=setup,ns=ns,wake=wake,route=route,down=down),arr,scores,order,onsets

def compare(seed,first,batch):
    d,(f,a),s,labels,onsets=inputs(seed,first)
    m=schedule(d,f,'M')
    w=schedule(d,f,'W')
    x=schedule(d,a,'A')
    wa=schedule(d,a,'W')
    same=schedule(d,a,'A',common=True)
    heavy=schedule(d,a,'A',factor=2)
    for key in ('start','finish','tx','end','ok'):
        np.testing.assert_array_equal(getattr(same,key),getattr(wa,key))
    # Time masks are fixed before access to scores.
    def net(z,k):
        return float(s[z.ok,k].sum()*SCALE) if k<2 else float((z.ok*np.where(z.used,s[:,2],s[:,1])).sum()*SCALE)
    M,W,A,H,C,B=[net(z,k) for z,k in [(m,0),(w,1),(x,2),(heavy,2),(same,2),(wa,1)]]
    change=x.ok*x.used*(s[:,2]-s[:,1])
    timing=(x.ok.astype(int)-wa.ok)*s[:,1]
    events=np.zeros(N,int)
    for name,onset in zip(labels,onsets):
        if name!='base':
            length=8 if name.endswith("8") else 16
            events[onset-3:onset-3+length]=length
    assert (events>0).sum()==(0 if seed in QUIET else 72)
    r=dict(seed=seed,batch=batch,quiet=int(seed in QUIET),adaptive_first=int(first),
           adaptive=A,whitened=W,matched_filter=M,delta=A-W,original=A-M,
           upload=B-W,delivery=float(timing.sum()*SCALE),spatial=float(change.sum()*SCALE),
           identical_service=C-B,doubled=H-W,
           adaptive_misses=int((~x.ok).sum()),whitened_misses=int((~w.ok).sum()),original_misses=int((~m.ok).sum()),
           attempts=int(x.attempt.sum()),ready=int(x.used.sum()),timely=int((x.used & x.ok).sum()),
           capacity_ms=x.cap.sum()*1.e-6,spent_ms=x.spent.sum()*1.e-6,unfinished_ms=x.debt*1.e-6,
           nominal_ms=d.setup[:2].sum()*1.e-6,inverse_ms=d.setup[2]*1.e-6,prep_ms=d.setup[3]*1.e-6,
           pilot_us=np.median(d.ns[:,0])*.001,white_us=np.median(d.ns[:,2])*.001,refresh_us=np.median(d.ns[:,4])*.001)
    for size in (0,8,16):
        mask=events==size
        r["spatial_"+str(size)]=float(.95*change[mask].mean()) if mask.any() else 0.
    assert abs(r["delta"]-sum(r[k] for k in ("upload","delivery","spatial")))<1.e-9
    return r

def analysis():
    assert __debug__ and sha(LOCK)==verify(RLOCK)["plan_sha"]==verify(SEAL)["plan_sha"]
    verify()
    rows=[compare(seed,first,i//7+1) for i,(seed,first) in enumerate(plan()[::2])]
    changed=[x for x in rows if not x["quiet"]]
    quiet=[x for x in rows if x["quiet"]]
    assert len(changed)==96 and len(quiet)==16
    def desc(group):
        return {k:float(np.mean([x[k] for x in group])) for k in list(rows[0])[4:]}
    def test(name):
        z=assess({x["seed"]:x[name] for x in changed})
        b=z['batch_means']
        z["lag1"]=float(np.corrcoef(b[:-1],b[1:])[0,1])
        return z
    report=dict(primary=test("delta"),original=test("original"),changed=desc(changed),quiet=desc(quiet),
              fixed_first=desc([x for x in changed if not x["adaptive_first"]]),
              adaptive_first=desc([x for x in changed if x["adaptive_first"]]))
    return rows,report

if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    if sys.argv[1:]==["freeze"]:
        verify()
        assert not any((DATA/"wire").glob("*.npz")) and not SEAL.exists()
        write(RLOCK,dict(files=inventory([ROOT/"code/replay17.py",ROOT/"audit/test_schedule17.py"]),utc=stamp(),plan_sha=sha(LOCK)))
        print(sha(RLOCK))
    elif not sys.argv[1:]:
        rows,out=analysis()
        RESULT.mkdir(exist_ok=True)
        with (RESULT/"pairs.csv").open("x",encoding="utf-8",newline="") as file:
            table=csv.DictWriter(file,fieldnames=list(rows[0]),lineterminator="\n")
            table.writeheader()
            table.writerows(rows)
        write(RESULT/"summary.json",out)
        print(json.dumps(out,indent=2))
    elif sys.argv[1:]==["verify"]:
        rows,out=analysis()
        with (RESULT/"pairs.csv").open(encoding="utf-8") as file:
            saved=list(csv.DictReader(file))
        assert len(rows)==len(saved)==112
        for line,ref in zip(rows,saved):
            assert line.keys()==ref.keys()
            for k,n in line.items():np.testing.assert_allclose(n,float(ref[k]),rtol=1.e-10,atol=1.e-10)
        prior=json.loads((RESULT/"summary.json").read_text())
        for name,obj in out.items():
            for k,v in obj.items():
                if isinstance(v,str):assert v==prior[name][k]
                else:np.testing.assert_allclose(v,prior[name][k],rtol=1.e-10,atol=1.e-10)
        print("Verified 112 layouts, timing inputs, receiver decisions and both contrasts.")
    else:raise ValueError("use freeze, verify or no arguments")

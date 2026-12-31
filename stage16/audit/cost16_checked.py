"""Stage 16. Prespecified timing summaries and supplementary inference for sealed records."""
import csv, json, math, sys
from itertools import combinations
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
from study15 import CHANGED, QUIET, RESULT, DATA, LOCK, verify, sha, plan, write, np
from analyze15 import RLOCK, DLOCK
from replay15 import prepare, read_arm, route, adaptive
from monitor15 import check_radio, check_payload

df, crit = 15, 2.4898797034798834

def detectability(se, order):
    # U = sqrt(chi-square(df) / df). Integrate P(Z + effect / se > crit * U).
    nodes, weights = np.polynomial.legendre.leggauss(order)
    u = 2.5 * (nodes + 1.)
    density = 2 * (df / 2)**(df / 2) * u**(df-1) * np.exp(-df*u*u/2) / math.gamma(df/2)
    mass = weights * 2.5 * density
    assert abs(mass.sum() - 1.) < 1.e-10
    def power(effect):
        tails = [0.5*math.erfc((crit*x-effect/se)/math.sqrt(2.)) for x in u]
        return float(np.dot(mass, tails))
    assert abs(power(0.)-.0125)<1.e-10
    lo, hi = 0., 10.*se
    for _ in range(60):
        mid = (lo+hi)/2
        if power(mid)<.8:
            lo = mid
        else:
            hi = mid
    assert abs(power(hi)-.8)<1.e-10
    return hi


def diagnostics(rows):
    assert len(rows)==96 and all(not row["quiet"] for row in rows)
    d=np.array([r["delta"] for r in rows]).reshape(16,6)
    first=np.array([r["adaptive_first"] for r in rows],int).reshape(16,6)
    assert (first.sum(1)==3).all()
    # Fix scores by measurement period and reassign three adaptive-first slots per block of six.
    period=(2*first-1)*d
    patterns=-np.ones((20,6),int)
    for k,idx in enumerate(combinations(range(6),3)):
        patterns[k,list(idx)]=1
    assert (patterns.sum(1)==0).all()
    options=patterns@period.T
    chosen=np.random.default_rng(160614).integers(20,size=(100000,16))
    simulated=options[chosen,np.arange(16)].sum(1)
    p=(1+int(np.sum(abs(simulated)>=abs(d.sum()))))/100001
    se=d.mean(1).std(ddof=1)/4
    mde=detectability(se,128)
    assert abs(mde-detectability(se,80))<1e-10
    coarse={}
    for col,name in (("delta","primary"),("symmetric","controlled")):
        x=np.array([r[col] for r in rows]).reshape(8,12).mean(1)
        coarse[name]=(x.mean()+np.array([-1.,1.])*2.3646242515927844*x.std(ddof=1)/np.sqrt(8)).tolist()
    return dict(sharp_null_p=p,mde80=mde,coarse=coarse)

def stats(x):
    x=np.asarray(x,float)
    if not len(x):return dict(n=0)
    assert np.isfinite(x).all()
    return dict(n=len(x),mean=float(x.mean()),median=float(np.median(x)),p95=float(np.percentile(x,95)),p99=float(np.percentile(x,99)))

def timing(group):
    setup=[]
    residual=[]
    cold=[]
    kernels=[]
    completed=[]
    flags=0
    events={str(n):[0,0,0] for n in (8,16)}
    for row in group:
        seed=int(row["seed"])
        with np.load(DATA/"radio"/f"{seed}.npz") as r, np.load(RESULT/"decisions"/f"{seed}.npz") as out:
            fl,history=check_radio(seed,r)
            check_payload(r["payload"],fl,history)
            flags+=int(fl[:,0].sum())
            s,sub=r["setup"]*1.e-6,r["residual_ns"]*1.e-6
            setup.append(s)
            residual.append(sub)
            ns=r["ns"][3:]
            kernels.append(ns)
            sent=out["adaptive_sent"]
            applied=out["adaptive_applied"]
            choice=out["adaptive_choice"]
            # Choice 0 means no revision. Column 0 times the monitor, not a revision.
            assert np.isin(choice,[0,1,7,8,9,10]).all()
            assert np.array_equal(choice!=0,sent)
            costs=np.zeros(len(ns),dtype=ns.dtype)
            costs[sent]=ns[np.flatnonzero(sent),np.take([0,5,0,0,0,0,0,10,11,12,13],choice[sent])]
            assert np.array_equal(costs>0,sent) and applied.sum()==row["timely"]
            completed.extend(costs[applied]*.001)
            for onset,name in zip(r["onsets"],r["order"]):
                if name=="base":continue
                n=8 if name.endswith("8") else 16
                t=slice(onset+1-3,onset+n-3)
                counts=events[str(n)]
                counts[0]+=1
                counts[1]+=int(fl[t,0].any())
                counts[2]+=int(applied[t].any())
            d,aux,init=prepare(seed)
            arm=route(d,aux,init,read_arm(seed,1,init))
            o=adaptive(d,arm)
            assert np.array_equal(o.applied,applied)
            assert abs((s[3]+s[4]+s[9])-(row["map_ms"]+row["left_ms"]))<1.e-8
            np.testing.assert_allclose(row["spent_ms"],sum(row[k] for k in ("map_ms","restart_ms","revision_ms"))+o.debit.sum()*1.e-6,atol=1.e-8,rtol=0.)
            assert o.left==0 and init.end<o.first<=o.ready
            cold.append((init.end,o.first,o.ready))
    route_ms,gate,base,delta,clock,_,m4,m8,m16,m32=np.array(setup).T
    low,high,fast,b4,b8,b16,b32=np.array(residual).T
    common,background=route_ms+base,delta+clock+m32
    boot,first,ready=np.array(cold).T
    measured=np.concatenate(kernels)
    timings={name:stats(measured[measured[:,k]>0,k]*.001) for name,k in
             (("nominal",1),("clock",5),("c4",10),("c8",11),("c16",12),("c32",13))}
    timings["delivered_revisions"]=stats(completed)
    times=dict(nominal_with_route=common,nominal_residual=low,gate=gate,clock_and_high=delta+clock,
               maps32=m32,additional_with_gate=background+gate,additional_residual=high+fast+b32,
               nominal_complete=boot,first_clock_ready=first[np.isfinite(first)],full_bank_ready=ready[np.isfinite(ready)])
    sums={k:int(sum(row[k] for row in group)) for k in
          ("sent","requests","timely","attempts","expired_cpu","cpu_blocked","band_blocked","stage_timeout","no_slot","adaptive_missed","fixed_missed","restored","lost")}
    return dict(layouts=len(group),setup_ms={k:stats(x) for k,x in times.items()},kernel_us=timings,
                totals=sums,flags=flags,events=events,with_revision=sum(1 for r in group if r["timely"]>0),
                matched_nominal_target_checks=2*len(group)*3069)

def main():
    assert __debug__
    verify()
    assert verify(RLOCK)["plan_sha"]==verify(DLOCK)["plan_sha"]==sha(LOCK)
    with (RESULT/"pairs.csv").open(newline="",encoding="utf-8") as file:
        rows=[{k:float(v) for k,v in row.items()} for row in csv.DictReader(file)]
    assert [(r["seed"],r["adaptive_first"]) for r in rows]==plan()[::2]
    disturbed=[r for r in rows if r["seed"] in CHANGED]
    controls=[r for r in rows if r["seed"] in QUIET]
    report=diagnostics(disturbed)
    report.update(changed=timing(disturbed),quiet=timing(controls))
    assert all(v[0]==288 for v in report["changed"]["events"].values())
    path=RESULT/"cost16.json"
    if path.exists():assert json.loads(path.read_text(encoding="utf8"))==report
    else:write(path,report)
    print("Verified setup, execution work, detector and service, plus batch diagnostics.")

if __name__=="__main__":main()

"""Read the full sealed experiment. No outcome-based exclusions or tuning."""
from study15 import ROOT,DATA,RESULT,LOCK,ALL,CHANGED,QUIET,np,assess,plan,sha,inventory,write,verify,stamp
from replay15 import one
import csv,sys

RLOCK=ROOT/"audit/replay_lock16.json"
DLOCK=ROOT/"audit/records16.json"
def summary(rows):
    changed=[r for r in rows if not r["quiet"]]
    quiet=[r for r in rows if r["quiet"]]
    assert len(changed)==96 and len(quiet)==16
    def describe(sub):
        keys=list(rows[0])[4:]
        return dict(n=len(sub),**{k:float(np.mean([r[k] for r in sub])) for k in keys},
                    wins=sum(1 for r in sub if r["delta"]>0),median_delta=float(np.median([r["delta"] for r in sub])))
    b=[describe([r for r in changed if r["batch"]==j]) for j in range(1,17)]
    primary=assess({r['seed']:r['delta'] for r in changed})
    controlled=assess({r['seed']:r['symmetric'] for r in changed})
    np.testing.assert_allclose(primary['batch_means'],[x["delta"] for x in b],atol=1.e-10)
    for group in (primary,controlled):
        consecutive=np.array(group["batch_means"])
        group["adjacent_pairs"]=consecutive.reshape(-1,2).mean(1).tolist()
        if np.ptp(consecutive[:-1]) and np.ptp(consecutive[1:]):
            group["lag1"]=float(np.corrcoef(consecutive[:-1],consecutive[1:])[0,1])
    detail={}
    for k in ('delta','revision','displacement','arrival_effect','post_arrival','monitor_us','return_ratio','symmetric'):
        x=np.array([r[k] for r in changed])
        detail[k]=dict(sd=float(x.std(ddof=1)),min=float(x.min()),median=float(np.median(x)),max=float(x.max()))
    assert all(sum(int(r['adaptive_first']) for r in changed if r["batch"]==k)==3 for k in range(1,17))
    assert all(0<=r['peak256']<=16 and 0<=r['max_monitor_ns']<=100000 and r['extra_uplink']==0 for r in rows)
    limits={k:max(int(r[k]) for r in rows) for k in ('peak256','max_monitor_ns','selected','tail_ns')}
    return dict(primary=primary,controlled=controlled,changed=describe(changed),quiet=describe(quiet),by_batch=b,dispersion=detail,limits=limits,
                fixed_first=describe([r for r in changed if not r['adaptive_first']]),
                adaptive_first=describe([r for r in changed if r['adaptive_first']]))

def run():
    verify()
    assert verify(RLOCK)['plan_sha']==sha(LOCK)
    assert verify(DLOCK)['plan_sha']==sha(LOCK)
    decisions=RESULT/"decisions"
    decisions.mkdir(parents=True)
    records=[]
    for i,(seed,order) in enumerate(plan()[::2]):
        row,logs=one(seed,1+i//7,seed in QUIET,order)
        with (decisions/f"{seed}.npz").open("xb") as f:np.savez_compressed(f,**logs)
        records.append(row)
    result=summary(records)
    assert len(records)==len(ALL) and all(np.isfinite(list(row.values())).all() for row in records)
    with (RESULT/"pairs.csv").open("x",encoding="utf-8",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    write(RESULT/"summary.json",result)
    print(result["primary"])
    print(result["controlled"])
    for group in ('changed','quiet'):
        print(group,[(k,round(v,6)) for k,v in result[group].items() if k in ('fixed','adaptive','matched','delta','symmetric','revision','displacement','adaptive_missed','fixed_missed')])

if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    if sys.argv[1:]==["freeze"]:
        verify()
        assert not DLOCK.exists() and not (RESULT/"pairs.csv").exists()
        assert not any((DATA/"wire").glob("*.npz"))
        write(RLOCK,dict(files=inventory([ROOT/"code"/f for f in ("analyze15.py","replay15.py","wire15.py")]+[ROOT/"audit/test_wire15.py",ROOT/"audit/test_replay15.py",ROOT/"audit/cost16.py"]),utc=stamp(),plan_sha=sha(LOCK)))
        print(sha(RLOCK))
    elif not sys.argv[1:]:run()
    else:raise ValueError("use freeze or no argument")

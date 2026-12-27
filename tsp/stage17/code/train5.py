"""Fit next-interval rate choices with a distinct stream cohort."""
from detectors import (np,ROOT,json,layout,physical,save,load_fit,scan,STEP,TIMES,STATES,NAMES,
                       ProcessPoolExecutor,WORKERS,perf_counter)
from episode import (serving,receiver,rollout,F,PAYLOAD,TOTAL,FIRST)
from regime import MAIN,template

def run(job):
    seed,scene=job
    net=layout(seed)
    onset,y,h=physical(net,seed,(scene,False))
    ids=scan(net,y,*load_fit())
    serve=serving(net)
    rec={k:(FIRST,receiver(net,serve,*template(k))) for k in STATES}
    scores=rollout(net,serve,y,h,rec)
    # Each row of gross corresponds to eight FUTURE payloads starting at the decision.
    gross=np.column_stack([scores[k][TIMES[0]:].reshape(len(TIMES),STEP,-1).sum(2).mean(1)
                           for k in STATES])
    assert np.isfinite(gross).all()
    result=[]
    for mode,codes in ids.items():
        for j in np.unique(codes):
            if j==0:
                continue
            part=gross[codes==j]
            result.append(dict(seed=seed,scene=scene,mode=mode,state=STATES[j],count=len(part),
                               **dict(zip(STATES,(part-part[:,:1]).sum(0)))))
    return result


def estimate(data):
    table={}
    means=[]
    for mode in NAMES:
        table[mode]=[0]
        for j,key in enumerate(STATES[1:],1):
            subset=[r for r in data if r["mode"]==mode and r["state"]==key]
            count=sum(int(r["count"]) for r in subset)
            gain=np.array([sum(float(r[k]) for r in subset) for k in STATES])/max(count,1)
            # Avoid chasing rare states. Under 8 layouts use the detected template.
            pick=int(gain.argmax()) if len(subset)>=8 else j
            table[mode].append(pick)
            means.append(dict(mode=mode,state=key,episodes=len(subset),blocks8=count,pick=STATES[pick],
                              **dict(zip(STATES,gain))))
    return table,means


def jobs(first,n,scenes):
    return [(first+i*len(scenes)+j,key) for i in range(n) for j,key in enumerate(scenes)]


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    t=perf_counter()
    ordered=jobs(13000,12,MAIN)
    out=[]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for i,chunk in enumerate(pool.map(run,ordered),1):
            out.extend(chunk)
            if i%24==0:
                print(i,round(perf_counter()-t),flush=True)
    table,means=estimate(out)
    save("rate_train.csv",out)
    save("choices.csv",means)
    (ROOT/"choices.json").write_text(json.dumps(table,indent=2),encoding="utf-8")
    print(table)

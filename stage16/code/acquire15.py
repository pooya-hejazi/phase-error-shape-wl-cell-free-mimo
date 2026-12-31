"""Windows recording. The receiver and analysis cannot inspect an incomplete cohort."""
from study15 import DATA,ALL,ROOT,LOCK,sha,plan,stamp,write,verify,inventory,np
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import platform,sys
import measure10 as meter
import radio15
from setup15 import prepare,thresholds
from time import perf_counter

def radio_worker(core,seeds):
    meter.pin(core)
    for seed in seeds:
        trace=radio15.trace(seed)
        assert trace["selected"].size==min(64,int(trace["bins"])) and trace["features"].shape==(3072,2)
        c,b=trace["setup"],trace["residual_ns"]
        assert b.shape==(7,) and (b>0).all() and (b<=c[[2,3,4,6,7,8,9]]).all() and b[1]==c[3]
        assert (np.diff(c[6:])>np.diff(b[3:])).all() and (np.diff(b[3:])>0).all()
        with (DATA/"radio"/f"{seed}.npz").open("xb") as f:np.savez_compressed(f,**trace)
    return len(seeds)

def radio():
    assert not list((DATA/"radio").glob("*.npz"))
    order=[s for s,_ in plan()[::2]]
    assert list(radio15.SEEDS)==list(ALL)
    with ProcessPoolExecutor(max_workers=4) as ex:
        jobs=[ex.submit(radio_worker,6+2*k,order[k::4]) for k in range(4)]
        assert sum(j.result() for j in jobs)==112

def lengths(seed):
    if seed not in ALL:seed=plan()[0][0]
    with np.load(DATA/"radio"/f"{seed}.npz") as r:
        n=int(r["aps"])
        return 64*(int(r["bins"])+n),12800+64*n

def aux():
    assert not list((DATA/"aux").glob("*.npz"))
    meter.SEEDS=ALL
    meter.lengths=lengths
    meter.DIR=DATA/"aux"
    meter.collect(False)

def wire():
    import wire15
    assert verify(ROOT/"audit/replay_lock16.json")["plan_sha"]==sha(LOCK)
    setup={s:thresholds(prepare(s)[2]) for s in ALL}
    wire15.collect(plan(),DATA/"wire",setup=setup)

def seal():
    assert verify(ROOT/"audit/replay_lock16.json")["plan_sha"]==sha(LOCK)
    sys.path.insert(0,str(ROOT/"audit"))
    from test_wire15 import verify as check_wire
    check_wire(plan(),DATA/"wire",DATA/"radio")
    for folder,count in [("radio",112),("aux",113),("wire",224)]:
        assert len(list((DATA/folder).glob("*.npz")))==count
    for seed in ALL:
        with np.load(DATA/"aux"/f"{seed}.npz") as a:
            assert a["packet"].shape==(6144,4) and a["trigger"].shape==(3069,2,5)
    files=[f for f in DATA.rglob("*") if f.is_file()]
    write(ROOT/"audit/records16.json",dict(files=inventory(files),utc=stamp(),plan_sha=sha(LOCK)))

if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=2 or sys.argv[1] not in ("all","radio","aux","wire","seal","baseline","transfers"):
        raise ValueError("Run with assertions in a fresh capture directory")
    verify()
    steps=dict(radio=radio,aux=aux,wire=wire,seal=seal)
    for sub in ("radio","aux","wire"):(DATA/sub).mkdir(parents=True,exist_ok=True)
    runs={"all":list(steps),"baseline":["radio","aux"],"transfers":["wire","seal"]}
    for name in runs.get(sys.argv[1],[sys.argv[1]]):
        verify()
        print(name,stamp(),flush=True)
        a=perf_counter()
        if name=="radio":
            write(DATA/"host.json",dict(utc=stamp(),python=platform.python_version(),numpy=np.__version__,platform=platform.platform(),
                                        cpu=platform.processor(),radio_cores=[6,8,10,12],threads=1,cohort=len(ALL)))
        steps[name]()
        print(name,"complete",round(perf_counter()-a,2),"s",stamp(),flush=True)

"""Verify the sealed replay, calendar invariants and a future-data negative control."""
from pathlib import Path
import os,sys,json,hashlib
os.environ["OPENBLAS_NUM_THREADS"]="1"
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
import network11 as net
from network11 import ROOT,SEEDS,endpoints,archive,calibration,job,rows,np
from continuous11 import schedules,trace
from exploratory11 import report

def close(records,saved):
    assert len(records)==len(saved)
    for r,s in zip(records,saved):
        assert r.keys()==s.keys()
        for k,v in r.items():
            if isinstance(v,str):assert v==s[k],(k,v,s[k])
            else: np.testing.assert_allclose(float(v),float(s[k]),rtol=1.e-9,atol=1.e-9,equal_nan=True)

def validate():
    assert net.seal()==json.loads((ROOT/"protocol_lock11.json").read_text())
    for name in ("traffic","setup","trace","protocol"):
        files=json.loads((ROOT/(name+"_lock11.json")).read_text())
        for path,sha in files.items():
            assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==sha,path
    assert len(rows("transport11.csv"))==6
    access=rows('access11.csv')
    assert len(access)==4 and sum(int(r['valid']) for r in access)==399054
    assert all(int(r['under_1ms'])==0 and float(r['min_ms'])>1 and
               int(r['receive'])==int(r['valid'])+int(r['nonpositive']) for r in access)
    assert sorted(float(r['one']) for r in rows("null6.csv"))[94]==json.loads((ROOT/'limits6.json').read_text())['one']
    streams=rows("streams11.csv")
    close(report(),rows("exploratory11.csv"))
    for s in SEEDS:
        order,times,_,_=schedules(s)
        d=job.read(s,"traces11")
        assert np.array_equal(d.order,order)
        with np.load(ROOT/f"traces11/{s}.npz") as r:assert np.array_equal(r["onsets"],times)
        assert np.isfinite(d.score).all()
        assert 13440<=64*(d.bins+d.ap)<=15488
        if s in (80000,80040):close(net.one(s),[r for r in streams if int(r['seed'])==s])
    print("All recorded input hashes, 48 schedules, thresholds, access counts, two complete replay subsets and exploratory contrasts agree.")

def causal():
    d=job.read(80000,'traces11')
    r=archive(d.seed)
    _,b=endpoints(d.seed)
    v,h=net.protocol(d,r,b,'loaded',calibration())
    stage=net.adapt(d,r,v,h,'loaded',b)
    horizon=1536
    rules=['reserve','run','cpu_only','blind','open','all','prio_c32']
    ref=[job.replay(d,v,h,stage,name) for name in rules]
    assert sum(o.sent[:horizon].sum() for o in ref)>0
    d.score.fill(np.nan)
    for k in ('c8','c32','clock','merge'):d.x[k][horizon:]*=1.1
    d.clock[horizon:]=False
    d.hist[horizon:]=False
    for name,a in zip(rules,ref):
        o=job.replay(d,v,h,stage,name)
        for k in ('choice','sent','applied','start','done','admit'):
            np.testing.assert_array_equal(getattr(a,k)[:horizon],getattr(o,k)[:horizon])
    print("Removing channel scores and perturbing later flags and service times left earlier actions unchanged in seven policies.")

if __name__=="__main__":
    assert __debug__ and sys.argv[1:] in ([],["radio"])
    validate()
    causal()
    if sys.argv[1:]:
        rec=trace(80000,True)
        with np.load(ROOT/"traces11/80000.npz") as f:
            for k in ("seed","aps","bins","flags","order","onsets"):np.testing.assert_array_equal(rec[k],f[k])
            np.testing.assert_allclose(rec["payload"],f["payload"],rtol=1.e-8,atol=1.e-8)
        print("Regenerated all pilot decisions and decoder scores on the first layout.")

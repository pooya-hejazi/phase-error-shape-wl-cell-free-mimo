"""Independent one-way feasibility check on WiMuNet measurements. Raw ZIPs are never redistributed."""
from pathlib import Path
import numpy as np
from continuous11 import ROOT,sys,hashlib,save
from urllib.request import urlopen
import io,zipfile
BASE="https://raw.githubusercontent.com/wimunet/empirical_analysis_5G_tdd_patterns_for_industry_4_0/"
REV="6534c24b6cb3d9fe5a18a84d026cba8ba5e79eb1"
DIGEST={"l1":"66bae3af0c5eedf5081b4e90b39a35c8c03bd2dbcba097a94daa9040db139721",
        "l4":"2d03c1a9534cba9addb5bc0a5eb2fa71253067e1754629f3f9cdc7a0dadf2b5e"}


def delays(level,source):
    if source:
        b=(Path(source)/(level+".npz")).read_bytes()
    else:
        path="/Delays/Experiment%203/1000_BSR/NoBackground_BSR_TDD44/"+level+"_1000.npz"
        with urlopen(BASE+REV+path,timeout=60) as f:b=f.read(11_000_000)
    if hashlib.sha256(b).hexdigest()!=DIGEST[level]:raise ValueError("unexpected data")
    with zipfile.ZipFile(io.BytesIO(b)) as archive:
        assert sum(e.file_size for e in archive.infolist())<35_000_000
    with np.load(io.BytesIO(b),allow_pickle=False) as data:
        for d,tx,rx in (("uplink","ue","bs"),("downlink","bs","ue")):
            t,u=[data["timestamps_"+d+"_"+e] for e in (tx,rx)]
            n=len(u)
            assert len(t)>=n and np.array_equal(data["sequences_"+d+"_"+tx][:n],data["sequences_"+d+"_"+rx])
            assert (np.diff(t)>=0).all() and (np.diff(u)>=0).all()
            x=(u-t[:n])*1000
            assert np.isfinite(x).all()
            y=x[x>0]
            yield dict(level=level,direction=d,send=len(t),receive=n,unmatched=len(t)-n,
                       nonpositive=int((x<=0).sum()),valid=len(y),under_1ms=int((y<=1).sum()),
                       min_ms=min(y),median_ms=np.median(y),p95_ms=np.percentile(y,95),max_ms=max(y))


if __name__=="__main__":
    assert __debug__ and len(sys.argv)<=2
    table=[r for k in DIGEST for r in delays(k,sys.argv[1] if len(sys.argv)>1 else None)]
    save("access11.csv",table)
    print(sum(r["valid"] for r in table),"positive paired delays")

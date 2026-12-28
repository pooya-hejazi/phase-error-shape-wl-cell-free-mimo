"""Synthetic fixtures only. No recorded outcomes are read."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
from replay17 import schedule,spend,gap,Record,np,N,DUE
from service9 import Clock,STEP

def run():
    assert spend(500,1000,2500)==(500,1000,False,False)
    assert spend(6000,1000,2500)==(6000,0,False,False)
    assert spend(1000,0,1)==(1000,0,True,False)
    assert spend(9499,1000,2500)==(9499,0,True,False)
    assert spend(9500,1000,2500)==(9500,0,True,True)
    c=Clock([1.,.4]*100)
    assert 299999<=gap(c,15.9,16.505)<=300000
    assert gap(c,16.,16.)==0
    elapsed=np.tile([60000,40000,40000,50000,150000],(N,1))
    elapsed[13,4]=2_000_000
    d=Record(clock=c,setup=[100000,100000,40000,1_000_000],ns=elapsed,wake=np.full(N,.04),route=.2,down=np.full(N,.05))
    arr=DUE-.9
    a=schedule(d,arr,'A')
    assert not a.used[1] and a.used[2] and not a.used[14] and a.used[15]
    assert a.spent[13]==a.cap[13]
    assert a.spent[-1]==0 and a.debt==0
    assert (a.finish[a.used]-a.start[a.used]>=.11-1.e-9).all()
    # Increasing future work and delaying future pilots must leave earlier choices unchanged.
    d.ns[400:]*=30
    arr[400:]+=2.
    blocked=schedule(d,arr,'A')
    assert np.array_equal(a.used[:401],blocked.used[:401])
    assert not blocked.used[401:].any() and not blocked.ok[401:].any()
    f=schedule(d,arr,'W')
    z=schedule(d,arr,'A',common=True)
    for k in ('start','finish','tx','end','ok'):np.testing.assert_array_equal(getattr(f,k),getattr(z,k))
    print("Causal schedule, cutoff, partial work, fallback and common-service invariance passed.")

if __name__=="__main__":
    assert __debug__
    run()

"""Independent scalar reconstruction of the Stage 17 schedules and principal estimates."""
from pathlib import Path
from bisect import bisect_left
import csv, json, statistics, math, sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def compare(a,b):
    assert math.isclose(float(a),float(b),rel_tol=1.e-10,abs_tol=1.e-8),(a,b)

def pair(row):
    seed=int(row['seed'])
    with np.load(ROOT/f'data/radio/{seed}.npz') as r:
        setup,work,score=r["setup"].tolist(),r["ns"].tolist(),r["score"]
        nb,na=int(r["bins"]),int(r["aps"])
    with np.load(ROOT/f'data/aux/{seed}.npz') as r:
        legs=(np.diff(r["packet"])*1.e-6).tolist()
        wake=((r["trigger"][:,0,2]-r["trigger"][:,0,1])*1.e-6).tolist()
    rng=np.random.default_rng([90482,seed+100000])
    possible=rng.choice(4,192,p=[.5,.2,.2,.1])
    reset=rng.random(192)<.125
    speeds=[]
    for i,tag in enumerate(possible):
        if i==0 or reset[i]:v=1. if tag in (0,2) else .4
        speeds.append(v)
    acc=[0.]
    for v in speeds:acc.append(acc[-1]+16*v)
    def forward(t):
        j=min(191,int(t//16))
        return acc[j]+(t-16*j)*speeds[j]
    def inverse(u):
        j=min(191,max(0,bisect_left(acc,u)-1))
        return 16*j+(u-acc[j])/speeds[j]
    route=inverse(setup[0]*1.e-6)+legs[0][2]+7040*8.e-7
    paths=[]
    for mode in [0,1]:
        with np.load(ROOT/f'data/wire/{seed}_{mode}.npz') as w:
            late=((w['core'][:,1]-w['release'])*1.e-6).tolist()
            assert int(w['size'])==64*(na+nb)
            assert int(w['route_ns'])==math.ceil(max(0,route+.01233-.05)*1.e6)
        last=0.
        pilot=[]
        serial=64*(na+nb)*8.e-7
        elapsed,origin=0.,0.
        for j,dt in enumerate(late):
            last=max(last,j+.05+dt)+64*(na+nb)*8.e-7
            # Keep both FIFO evaluations. A sub-ns float difference can change floor(capacity).
            elapsed+=serial
            origin=max(origin,j+.05+dt-(elapsed-serial))
            assert abs(origin+elapsed-last)<1.e-8
            pilot.append(origin+elapsed+.01233)
        paths.append(pilot[2:])
    def run(arm,source,stress=1,equal=False):
        ready=False
        remaining=setup[3]*stress
        t=inverse(sum(setup[:2 if arm==0 else 3])*1.e-6)
        link=route
        flags=[]; phase=[]; used=[]; tries=0
        for i,arrival in enumerate(paths[source]):
            due=(i+2+.05)+1.
            mode=2 if ready else min(arm,1)
            phase.append(mode)
            t=max(t,arrival)+wake[i]
            effort=work[i][0]+work[i][1+(1 if equal else mode)]
            t=inverse(forward(t)+effort*1.e-6)
            link=max(t,link)+legs[6+2*i][2]+(12800+64*na)*8.e-7
            flags.append(link+.01233<=due)
            ready=False
            if arm!=2 or i==3068:continue
            end=due-.005
            bound=(int(t//16)+1)*16
            wage=speeds[min(191,int(t//16))]
            cap=int(max(0.,wage*(min(bound,end)-t)+.4*max(0.,end-bound))*1.e6)
            spare=cap
            if remaining:
                n=min(remaining,max(0,spare-5000))
                spare=max(0,spare-5000-n)
                remaining-=n
            if spare>=1000:
                tries+=1
                cost=1000+stress*work[i][4]
                ready=cost<=spare
                spare=max(0,spare-cost)
            used.append(cap-spare)
            if cap>spare:assert inverse(forward(t)+(cap-spare)*1.e-6)<=end+1.e-8
        phase=np.array(phase)
        flags=np.array(flags)
        value=math.fsum(score[np.arange(len(phase)),phase][flags])*190/(3072*200)
        return value,phase,flags,tries,sum(used)
    M,_,om,_,_=run(0,0)
    W,_,ow,_,_=run(1,0)
    A,choice,ok,count,work_ns=run(2,1)
    F,_,of,_,_=run(1,1)
    common,_,same,_,_=run(2,1,equal=True)
    double=run(2,1,stress=2)[0]
    assert np.array_equal(of,same)
    gain=(score[:,2]-score[:,1])*ok*(choice==2)
    for k,v in dict(adaptive=A,whitened=W,matched_filter=M,delta=A-W,original=A-M,upload=F-W,
                   spatial=sum(gain)*.95/3072,delivery=(A-F)-sum(gain)*.95/3072,
                   identical_service=common-F,doubled=double-W,attempts=count,ready=sum(choice==2),
                   timely=sum((choice==2)&ok),spent_ms=work_ns/1.e6,
                   adaptive_misses=sum(~ok),whitened_misses=sum(~ow),original_misses=sum(~om)).items():
        compare(v,row[k])

def main():
    assert __debug__
    with (ROOT/'results/pairs.csv').open() as f: rows=list(csv.DictReader(f))
    assert len(rows)==112 and sorted(int(x['seed']) for x in rows)==list(range(1700000,1700112))
    for row in rows:pair(row)
    report=json.loads((ROOT/'results/summary.json').read_text())
    for name,key in [('primary','delta'),('original','original')]:
        batches=[]
        for j in range(16):
            b=[r for r in rows[7*j:7*j+7] if int(r["seed"])<1700096]
            assert len(b)==6 and sum(int(r["adaptive_first"]) for r in b)==3
            batches.append(statistics.mean(float(r[key]) for r in b))
        mu=statistics.mean(batches)
        se=statistics.stdev(batches)/4
        r=report[name]
        compare(r["mean"],mu)
        compare(r["se"],se)
        for z,interval in [(2.131449545559323,[r["low"],r["high"]]),(2.4898797034798834,r["interval975"])]:
            compare(interval[0],mu-z*se)
            compare(interval[1],mu+z*se)
    print("Independent reproduction passed for 112 pairs, both adjusted intervals and the scheduling controls.")

if __name__=="__main__":main()

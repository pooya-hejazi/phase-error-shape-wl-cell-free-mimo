"""Independent scalar replay of the sealed rank comparison, after reporting."""
from bisect import bisect_left
from pathlib import Path
import csv, json, math, statistics, sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'holdout'
sys.path.insert(0,str(ROOT/'sealed17/audit'))
from independent17 import compare

def pair(seed,first,index):
    with np.load(DATA/f'radio/{seed}.npz') as raw,np.load(DATA/f'probes/{seed}.npz') as probe:
        assert int(raw['seed'])==int(probe['seed'])==seed
        setup,work,score=raw['setup'].tolist(),raw['ns'],raw['score']
        prep,extra,third=int(raw['extra_setup'][0]),raw['extra_ns'],raw['extra_score'][:,0]
        aps,bins=int(raw['aps']),int(raw['bins'])
        legs=(np.diff(probe['packet'])[:,2]*1.e-6).tolist()
        wake=((probe['trigger'][:,0,2]-probe['trigger'][:,0,1])*1.e-6).tolist()
    rng=np.random.default_rng([90482,seed+100000])
    states=rng.choice(4,192,p=[.5,.2,.2,.1])
    reset=rng.random(192)<.125
    rate=[]
    acc=[0.]
    for i,state in enumerate(states):
        if i==0 or reset[i]:v=1. if state in (0,2) else .4
        rate.append(v)
        acc.append(acc[-1]+16*v)
    def clock(units):
        j=min(191,max(0,bisect_left(acc,units)-1))
        return 16*j+(units-acc[j])/rate[j]
    route=clock(setup[0]*1.e-6)+legs[0]+7040*8.e-7
    row={}
    for mode,key in enumerate(('R1','R3')):
        with np.load(DATA/f'wire/{seed}_{mode}.npz') as w:
            assert (int(w['seed']),int(w['mode']),int(w['rank']))==(seed,mode,2*index+(mode!=first))
            assert int(w['size'])==64*(aps+bins)
            assert int(w['route_ns'])==math.ceil(max(0.,route+.01233-.05)*1.e6)
            late=((w['core'][:,1]-w['release'])*1.e-6).tolist()
        assert len(late)==3071 and len(wake)==3069
        debt=prep if mode else setup[3]
        active,update=(extra[:,0],extra[:,2]) if mode else (work[:,3],work[:,4])
        candidate=third if mode else score[:,2]
        row[key+'_extra_ms']=debt*1.e-6
        row[key+'_update']=statistics.median(update.tolist())/1000
        t=clock(sum(setup[:3])*1.e-6)
        link=route
        ready=False
        served=timely=0
        values=[]
        serial=64*(aps+bins)*8.e-7
        elapsed=origin=0.
        for j,dt in enumerate(late):
            # Preserve the FIFO arithmetic before flooring the gap to integer ns.
            elapsed+=serial
            origin=max(origin,j+.05+dt-(elapsed-serial))
            if j<2:continue
            i=j-2
            due=j+.05+1.
            begin=max(t,origin+elapsed+.01233)+wake[i]
            b=min(191,int(begin//16))
            load=int(work[i,0])+int(active[i] if ready else work[i,2])
            t=clock(acc[b]+(begin-16*b)*rate[b]+load*1.e-6)
            link=max(t,link)+legs[6+2*i]+(12800+64*aps)*8.e-7
            served+=ready
            if link+.01233<=due:
                timely+=ready
                values.append(candidate[i] if ready else score[i,1])
            ready=False
            stop=due-.005
            if i==3068 or t>=stop:continue
            edge=(int(t//16)+1)*16
            spare=int((rate[min(191,int(t//16))]*(min(edge,stop)-t)+.4*max(0.,stop-edge))*1.e6)
            if debt:
                paid=min(debt,max(0,spare-5000))
                debt-=paid
                spare-=5000+paid
            ready=spare>=1000+int(update[i])
        row[key]=math.fsum(values)*190/(3072*200)
        row[key+'_ready']=served
        row[key+'_timely']=timely
        row[key+'_miss']=3069-len(values)
    row['vs_R1']=row['R3']-row['R1']
    return row

def main():
    if not __debug__:raise RuntimeError('Enable assertions')
    assert (ROOT/'audit/capture18.json').is_file()
    report=json.loads((ROOT/'results/holdout18.json').read_text())
    with (ROOT/'results/holdout18.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==32
    plan=json.loads((ROOT/'audit/design18.json').read_text())['plan']
    assert len(plan)==64 and sorted(s for s,_ in plan[::2])==list(range(1800000,1800032))
    actual=[]
    for i,row in enumerate(rows):
        seed,first=plan[2*i]
        assert plan[2*i+1]==[seed,1-first]
        assert (int(row['seed']),int(row['first']))==(seed,first)
        actual.append(pair(seed,first,i))
        for key,v in actual[-1].items():compare(v,row[key])
    for key in actual[0]:
        groups=[]
        for i in range(0,32,2):
            assert {plan[2*i][1],plan[2*i+2][1]}=={0,1}
            groups.append(statistics.mean(x[key] for x in actual[i:i+2]))
            compare(groups[-1],statistics.mean(float(x[key]) for x in rows[i:i+2]))
        mean=statistics.mean(groups)
        se=statistics.stdev(groups)/4
        compare(mean,report[key]['mean'])
        compare(se,report[key]['se'])
        for sign,end in zip((-1,1),report[key]['ci95'],strict=True):
            compare(mean+sign*2.131449545559323*se,end)
    for first in (0,1):
        compare(statistics.mean(x['vs_R1'] for i,x in enumerate(actual) if plan[2*i][1]==first),
                report[f'first{first}'])
    assert sum(x['vs_R1']>0 for x in actual)==report['wins']
    print('Independent replay passed for 32 rank pairs, 16 batches and the primary interval.')

if __name__=='__main__':main()

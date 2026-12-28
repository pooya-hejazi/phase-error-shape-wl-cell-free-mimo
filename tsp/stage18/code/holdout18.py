"""Independent, fixed-size timed rank comparison. Only 'capture' uses Windows."""
import cost18
from cost18 import a,r,np,tick
from reconstruct import study17 as st,ProcessPoolExecutor,shutil,tempfile
from types import SimpleNamespace
import json,sys,csv
from pathlib import Path
RP=a.rp
ROOT=a.ROOT
D=ROOT/'holdout'
DESIGN=ROOT/'audit/design18.json'
SEAL=ROOT/'audit/capture18.json'
RESULT=ROOT/'results'
SEEDS=range(1800000,1800032)
def plan():
    rng=np.random.default_rng(180612)
    pairs=[]
    for group in rng.permutation(list(SEEDS)).reshape(16,2):
        for seed,first in zip(group,rng.permutation([0,1])):
            pairs.extend([(int(seed),int(first)),(int(seed),int(1-first))])
    return pairs

def errors(V,bg):
    return np.stack([V[:,i:i+4,i:i+4] for i in range(0,16,4)],1)-bg
def setup(net):
    f,original,bins,aps=a.sp.profile(net)
    t=tick()
    serve=a.radio.c.serving(net)
    end=a.res.endpoint(a.res.geometry(net,serve),1,delay=2)
    B,M,m,h=end[:4]
    W=a.sp.solve_right(B,M)
    maps=a.pack(W,h-(W@m[...,None])[...,0],np.float64)
    V2=a.res.corrected(end,a.res.affine(maps[None]))[0]
    future=r.prepare(net,serve,f[2],errors(V2,end[5]),3,check=False)
    prep=tick()-t
    np.testing.assert_array_equal(maps,f[-1])
    models=[]
    for limit in [1,0]:
        t=tick()
        serve=a.radio.c.serving(net)
        bg=np.eye(4)+a.res.geometry(net,serve)[-1]
        model=r.prepare(net,serve,f[2],errors(f[2],bg),limit,check=False)
        models.append((model,tick()-t))
    for model in [future,models[0][0],models[1][0]]:
        ev=np.linalg.eigvalsh(model.R)
        assert ev.min()>0 and ev.max()<=1+1.e-7
    return f,original,bins,aps,future,models,[prep,models[0][1],models[1][1]]

def trace(seed,smoke=False):
    net=a.radio.c.layout(seed)
    f,setupcost,bins,aps,future,models,extras=setup(net)
    ns=np.empty((3069,8),np.int64)
    scores=np.empty((3069,5))
    pilots=np.empty((35,10,100,4),complex)
    previous=[f[3],f[3]]
    for start,y,truth in a.radio.c.blocks(net,seed):
        pilots[3:]=y
        for i in range(32):
            k=start+i-3
            if k<0:continue
            t=tick()
            x=a.sp.gather(f,pilots[i:i+3])
            h=a.apply(f[1],x)
            ns[k,0]=tick()-t
            out=[None]*7
            for j in range(7):
                col=(seed+k+j)%7
                t=tick()
                if col==0:
                    v=a.sp.whiten(h,f[3])
                elif col<3:
                    v=a.sp.whiten(h,previous[col-1])
                elif col<5:
                    z=r.woodbury(models[col-3][0],h[None],h[None])[0]
                    v=r.from_r(h,z)
                elif col==5:
                    v=a.sp.update(x,f)
                else:
                    v=cost18.inverse(future,a.apply(f[-1],x))
                ns[k,col+1]=tick()-t
                out[col]=v
            if smoke:
                pred=a.apply(f[-1],x)
                direct=r.woodbury(future,h[None],pred[None])[0]
                np.testing.assert_allclose(direct,(out[6]@h[...,None])[...,0],rtol=1.e-8,atol=2.e-8)
            previous=out[5:]
            data=truth[i].transpose(1,2,0)[aps].reshape(40,16,40)
            scores[k]=[a.radio.c.signed(data,z) for z in out[:5]]
        pilots[:3]=pilots[-3:]
        if smoke:return scores[:29],ns[:29]
    assert (ns>0).all() and np.isfinite(scores).all() and scores[0,0]==scores[0,1]==scores[0,2]
    labels,onsets,*_=a.radio.c.schedules(seed)
    return dict(seed=seed,aps=np.unique(aps).size,bins=len(bins),setup=setupcost,
                ns=ns[:,[0,4,1,2,6]],score=scores[:,[3,0,1]],order=labels,onsets=onsets,
                extra_ns=ns[:,[3,5,7]],extra_score=scores[:,[2,4]],extra_setup=extras)

def worker(cpu,seeds):
    import measure10
    measure10.pin(cpu)
    trace(a.radio.SMOKE,True)
    for seed in seeds:
        record=trace(seed)
        with (D/'radio'/f'{seed}.npz').open('xb') as f:np.savez_compressed(f,**record)
    return len(seeds)
def lengths(seed):
    if seed not in SEEDS:seed=plan()[0][0]
    with np.load(D/'radio'/f'{seed}.npz') as raw:
        aps,bins=int(raw['aps']),int(raw['bins'])
    return 64*(aps+bins),12800+64*aps
def routing(seed):
    with np.load(D/'radio'/f'{seed}.npz') as raw,np.load(D/'probes'/f'{seed}.npz') as probe:
        clock=RP.calendar(seed+100000,RP.Case(rate=10.)).cpu
        leg=np.diff(probe['packet'])[0,2]*1.e-6
        return int(np.ceil(max(0.,clock.time(raw['setup'][0]*1.e-6)+leg+7040*RP.UNIT+RP.LAG-.05)*1.e6))

def files(paths):
    return {p.relative_to(ROOT).as_posix():st.sha(p) for p in paths if p.is_file()}
def verify(lock):
    record=json.loads(lock.read_text())
    for name,val in record['files'].items():assert st.sha(ROOT/name)==val,name
    return record
def design():
    assert not D.exists() and not SEAL.exists()
    src=[ROOT/'holdout18.md',ROOT/'protocol18.md',*sorted((ROOT/'code').glob('*.py')),
         *sorted((a.FROZEN/'code').rglob('*.py')),a.FROZEN/'protocol17.md',a.FROZEN/'audit/test_wire15.py',ROOT/'results/ranks18.json',ROOT/'results/kernels18.npz']
    st.write(DESIGN,dict(utc=st.stamp(),plan=plan(),files=files(src)))
def capture():
    import measure10 as meter,wire15
    sys.path.insert(0,str(a.FROZEN/'audit'))
    from test_wire15 import verify as wirecheck
    assert verify(DESIGN)['plan']==[list(x) for x in plan()]
    D.mkdir()
    for sub in ('radio','probes','wire'):(D/sub).mkdir()
    order=[s for s,_ in plan()[::2]]
    print('Radio start',st.stamp(),flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs=[pool.submit(worker,6+2*k,order[k::4]) for k in range(4)]
        assert sum(x.result() for x in jobs)==32
    print('Wake and return start',st.stamp(),flush=True)
    meter.SEEDS=SEEDS
    meter.lengths=lengths
    meter.DIR=D/'probes'
    meter.collect(False)
    print('Separate recordings start',st.stamp(),flush=True)
    a.radio.SEEDS=SEEDS
    wire15.collect(plan(),D/'wire',{s:routing(s) for s in SEEDS})
    wirecheck(plan(),D/'wire',D/'radio')
    for folder,n in [('radio',32),('probes',33),('wire',64)]:assert len(list((D/folder).glob('*.npz')))==n
    verify(DESIGN)
    st.write(SEAL,dict(utc=st.stamp(),design=st.sha(DESIGN),files=files(sorted(D.rglob('*')))))
    print('Capture closed',st.stamp())
def compare(seed,first):
    d,(zero,one),score,labels,onsets=RP.inputs(seed,first)
    with np.load(D/'radio'/f'{seed}.npz') as f:
        perf=f['extra_ns']
        value=f['extra_score']
        extra=f['extra_setup']
    assert (extra>0).all() and (perf>0).all() and (labels!='base').all() and np.isfinite(value).all()
    names,times,*_=a.radio.c.schedules(seed)
    np.testing.assert_array_equal(labels,names)
    np.testing.assert_array_equal(onsets,times)
    row=dict(seed=seed,first=first)
    for key in ('R1','R3','fixed','F1','Fall','R3common'):
        u=SimpleNamespace(**vars(d))
        u.setup=d.setup.copy()
        u.ns=d.ns.copy()
        isbg=key.startswith('R')
        if key.startswith('R3'):
            u.setup[3]=extra[0]
            u.ns[:,3:5]=perf[:,[0,2]]
        if key in ('F1','Fall'):
            u.setup[2]=extra[1 if key=='F1' else 2]
            u.ns[:,2]=d.ns[:,1] if key=='F1' else perf[:,1]
        z=RP.schedule(u,one if key=='R3' else zero,'A' if isbg else 'W')
        candidate=score[:,1]
        if isbg:
            candidate=np.where(z.used,score[:,2] if key=='R1' else value[:,0],candidate)
            row[key+'_ready']=int(z.used.sum())
            row[key+'_timely']=int((z.used&z.ok).sum())
            row[key+'_update']=float(np.median(u.ns[:,4]))/1000
            row[key+'_extra_ms']=u.setup[3]*1.e-6
        elif key=='F1':candidate=score[:,0]
        elif key=='Fall':candidate=value[:,1]
        row[key]=float(candidate[z.ok].sum()*RP.SCALE)
        row[key+'_miss']=int((~z.ok).sum())
    for col in ('R1','fixed','F1','Fall'):row['vs_'+col]=row['R3']-row[col]
    row['common']=row['R3common']-row['R1']
    return row

def analyze():
    assert verify(DESIGN)['plan']==[list(x) for x in plan()]
    assert verify(SEAL)['design']==st.sha(DESIGN)
    with tempfile.TemporaryDirectory(prefix='holdout-') as name:
        RP.DATA=Path(name)/'input'
        shutil.copytree(D,RP.DATA)
        (RP.DATA/'probes').rename(RP.DATA/'aux')
        rows=[compare(s,f) for s,f in plan()[::2]]
    report={}
    for k in list(rows[0])[2:]:
        data=np.array([v[k] for v in rows])
        groups=data.reshape(16,2).mean(1)
        se=groups.std(ddof=1)/4
        report[k]=dict(mean=groups.mean(),se=se,ci95=(groups.mean()+2.131449545559323*se*np.array([-1,1])).tolist())
    for j in (0,1):
        report[f'first{j}']=np.mean([row['vs_R1'] for row in rows if row['first']==j])
    report['wins']=sum(row['vs_R1']>0 for row in rows)
    return rows,report
def finish(check):
    rows,result=analyze()
    csvpath=RESULT/'holdout18.csv'
    jpath=RESULT/'holdout18.json'
    if check:
        with csvpath.open() as f:
            for one,two in zip(rows,csv.DictReader(f),strict=True):
                assert one.keys()==two.keys()
                np.testing.assert_allclose(list(one.values()),list(map(float,two.values())),atol=1e-9,rtol=1e-10)
        saved=json.loads(jpath.read_text())
        assert saved.keys()==result.keys()
        for k,item in result.items():
            if isinstance(item,dict):
                for sub in item:np.testing.assert_allclose(item[sub],saved[k][sub],rtol=1e-9,atol=1e-9)
            else:np.testing.assert_allclose(item,saved[k],rtol=1e-9,atol=1e-9)
    else:
        with csvpath.open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        st.write(jpath,result)
    print('Fresh rank 3 minus rank 1',result['vs_R1'])
if __name__=='__main__':
    assert __debug__
    mode=sys.argv[1:] or ['verify']
    if mode==['smoke']:
        import measure10 as meter
        meter.pin(6)
        score,ns=trace(a.radio.SMOKE,True)
        assert np.isfinite(score).all() and (ns>0).all() and score[0,0]==score[0,1]==score[0,2]
        print('Development layout and prospective inverse test passed')
    elif mode==['freeze']:design()
    elif mode==['capture']:capture()
    elif mode==['report']:finish(False)
    elif mode==['verify']:finish(True)
    else:raise ValueError(mode)

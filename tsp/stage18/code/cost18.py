"""Local single-thread kernel timings, kept separate from frozen replay."""
import ranks18 as r
from time import perf_counter_ns as tick
import json,platform
from pathlib import Path
from ranks18 import a,np,adj
NAMES=('pilot','fixed','one1','oneAll','two1','two2','two3','twoAll')
def inverse(model,pred):
    if not model.r:return model.R
    z=np.take(np.append(pred,0.),model.slots)+model.means
    u=model.R@z
    M=np.eye(model.r)+adj(z)@u
    return model.R-u@np.linalg.solve(M,adj(u))

def measure(seed):
    net=a.radio.c.layout(seed)
    f,_,_,aps=a.sp.profile(net)
    serve=a.radio.c.serving(net)
    E={d:a.fit(net,serve,d)['W'][2] for d in (1,2)}
    models={(d,k):r.prepare(net,serve,f[2],E[d],k) for d,k in r.OPTIONS}
    blocks=a.radio.blocks(net,seed)
    y=np.concatenate([next(blocks)[1],next(blocks)[1]])
    samples=np.empty((56,len(NAMES)),dtype=np.int64)
    def fore(k,h):
        return r.from_r(h,r.woodbury(models[1,k],h[None],h[None])[0])
    def back(k,x):
        return inverse(models[2,k],a.apply(f[-1],x))
    for j in range(-1,56):
        t=tick()
        x=a.sp.gather(f,y[j+1:j+4])
        h=a.apply(f[1],x)
        elapsed=tick()-t
        if j>=0:samples[j,0]=elapsed
        tasks=[lambda:a.sp.whiten(h,f[3]),lambda:fore(1,h),lambda:fore(0,h),
               lambda:a.sp.update(x,f),lambda:back(2,x),lambda:back(3,x),lambda:back(0,x)]
        out=[None]*7
        for i in range(7):
            col=(i+seed+j)%7
            t=tick()
            out[col]=tasks[col]()
            elapsed=tick()-t
            if j>=0:samples[j,col+1]=elapsed
        if j==-1:
            for k,mat in zip((1,2,3,0),out[3:],strict=True):
                z=r.woodbury(models[2,k],h[None],a.apply(f[-1],x)[None])[0]
                np.testing.assert_allclose(z,(mat@h[...,None])[...,0],rtol=1.e-8,atol=2.e-8)
    assert (samples>0).all()
    return samples

def report(ns):
    assert ns.shape==(96,56,8) and (ns>0).all()
    costs={k:ns[:,:,i] for i,k in enumerate(NAMES)}
    for k in ('fixed','one1','oneAll'):costs['joint_'+k]=costs['pilot']+costs[k]
    return {k:[np.median(t,axis=1).mean()*.001,np.quantile(t,.95,axis=1).mean()*.001] for k,t in costs.items()}
if __name__=='__main__':
    assert __debug__
    seeds=[x[0] for x in a.SEEDS if x[0] not in a.studyquiet]
    if len(a.sys.argv)==3 and a.sys.argv[1]=='capture':
        dest=Path(a.sys.argv[2])
        if dest.exists():raise FileExistsError(dest)
        raw=[]
        for i,seed in enumerate(seeds):
            raw.append(measure(seed))
            if (i+1)%16==0:print('Timed layouts',i+1,flush=True)
        with dest.open('xb') as f:np.savez_compressed(f,ns=np.stack(raw),seeds=seeds,names=NAMES,platform=platform.platform(),numpy=np.__version__)
    else:
        assert len(a.sys.argv)==1
        dest=a.ROOT/'results/kernels18.npz'
    with np.load(dest) as f:
        assert list(f['names'])==list(NAMES) and list(f['seeds'])==seeds
        print(json.dumps(report(f['ns']),indent=2))

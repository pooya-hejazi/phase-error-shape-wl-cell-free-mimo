"""Independent, single-thread Numba microbenchmark. Never used to replace locked service data.
Print stored summaries (no arguments), or run --bench OUT.npz to collect new times."""
import sys,os,platform
from pathlib import Path
from time import perf_counter_ns
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'stage18/code'))
for var in ('MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var]='1'
import ranks18 as r
from ranks18 import a,np
from cost18 import inverse
import numba as nb
from numba import njit
NAMES=('pilot','W','one1','oneAll','two1','two3')
@njit
def predict(y,loc,mat):
    out=np.empty((40,16),np.complex128)
    x=np.empty(48,np.float64)
    for i in range(80):
        for j in range(6):
            index=loc[i,j]
            for k in range(4):
                z=y[index,k]
                x[4*j+k]=z.real
                x[4*j+k+24]=z.imag
        for row in range(8):
            real=mat[i,row,48]
            imag=mat[i,row+8,48]
            for j in range(48):
                real+=mat[i,row,j]*x[j]
                imag+=mat[i,row+8,j]*x[j]
            out[i//2,i%2*8+row]=complex(real,imag)
    return out

@njit
def output(h,P):
    v=np.empty_like(h)
    b=np.empty(40)
    q=np.empty(40)
    for k in range(40):
        norm=0.
        d=1.
        for i in range(16):
            val=0j
            for j in range(16):val+=P[k,i,j]*h[k,j]
            v[k,i]=val
            norm+=val.real*val.real+val.imag*val.imag
            d+=(val*h[k,i].conjugate()).real
        norm=np.sqrt(norm)
        q[k]=1./d
        b[k]=q[k]*norm
        if norm:
            for i in range(16):v[k,i]/=norm
        else:v[k,0]=1.
    return v,b,q

@njit
def prepare(P,pred,slots,means,count):
    # Dense unpadded sequential rank-one inverse updates. Copy each
    # input once, using the result as scratch for the next update.
    T=P.copy()
    g=np.empty(16,np.complex128)
    z=np.empty(16,np.complex128)
    for k in range(40):
        for m in range(min(count[k],slots.shape[2])):
            for i in range(16):
                ix=slots[k,i,m]
                z[i]=pred[ix//16,ix%16] if ix<640 else means[k,i,m]
            d=1.
            for i in range(16):
                val=0j
                for j in range(16):val+=T[k,i,j]*z[j]
                g[i]=val
                d+=(val*z[i].conjugate()).real
            for i in range(16):
                scale=g[i]/d
                for j in range(16):T[k,i,j]-=scale*g[j].conjugate()
    return T
@njit
def fore(h,P,slots,means,count):
    return output(h,prepare(P,h,slots,means,count))
@njit
def back(y,loc,mat,P,slots,means,count):
    return prepare(P,predict(y,loc,mat),slots,means,count)

def experiment(seed):
    net=a.radio.c.layout(seed)
    f,_,_,aps=a.sp.profile(net)
    serve=a.radio.c.serving(net)
    count=a.selection(net,aps)[2]
    models={}
    for lag in (1,2):
        E=a.fit(net,serve,lag)['W'][2]
        for cap in ([1,0] if lag==1 else [1,3]):
            m=r.prepare(net,serve,f[2],E,cap)
            models[lag,cap]=(m,(m.R,m.slots,m.means,count))
    loc=np.ascontiguousarray(f[0].reshape(80,6))
    blocks=a.radio.c.blocks(net,seed)
    data=np.concatenate([next(blocks)[1],next(blocks)[1]])
    times=np.empty((56,6),np.int64)
    largest=0.
    for j in range(-1,56):
        window=data[j+1:j+4]
        y=window.reshape(-1,4)
        start=perf_counter_ns()
        h=predict(y,loc,f[1])
        elapsed=perf_counter_ns()-start
        if j>=0:times[j,0]=elapsed
        tasks=[(output,(h,f[3])),(fore,(h,*models[1,1][1])),(fore,(h,*models[1,0][1])),
            (back,(y,loc,f[-1],*models[2,1][1])),(back,(y,loc,f[-1],*models[2,3][1]))]
        results=[None]*5
        for index in range(5):
            arm=(seed+j+index)%5
            fn,args=tasks[arm]
            start=perf_counter_ns()
            v=fn(*args)
            elapsed=perf_counter_ns()-start
            if j>=0:times[j,1+arm]=elapsed
            results[arm]=v
        # These reference calls are outside every timed region.
        x=a.sp.gather(f,window)
        ref=a.apply(f[1],x)
        pred=a.apply(f[-1],x)
        checks=[(ref,h)]
        for idx in range(3):
            old=a.sp.whiten(ref,f[3]) if idx==0 else r.from_r(ref,r.woodbury(models[1,2-idx][0],ref[None],ref[None])[0])
            checks.extend(zip(old,results[idx]))
        for idx,cap in enumerate((1,3)):
            original=a.sp.update(x,f) if cap==1 else inverse(models[2,3][0],pred)
            checks.append((original,results[3+idx]))
        for left,right in checks:
            diff=np.max(abs(left-right))
            if not np.isfinite(diff) or diff>2.e-8:
                np.testing.assert_allclose(left,right,atol=2.e-8,rtol=0.)
            largest=max(largest,diff)
    assert np.all(times>0)
    return times,largest

def summarize(path):
    with np.load(path,allow_pickle=False) as z:
        times=z['ns']
        assert times.shape==(96,56,6) and (times>0).all()
        assert z['err'].max()<2e-8
        print('Platform',z['host'],'max absolute discrepancy',z['err'].max())
        print('Means of layout medians and 95th percentiles in microseconds')
        for i,key in enumerate(NAMES):
            t=times[:,:,i]+(times[:,:,0] if 1<=i<=3 else 0)
            print(key,np.median(t,axis=1).mean()/1000,np.quantile(t,.95,axis=1).mean()/1000)
if __name__=='__main__':
    dest=root/'evidence/compiled.npz'
    if '--bench' in sys.argv:
        dest=Path(sys.argv[2])
        assert dest.suffix=='.npz' and not dest.exists()
        seeds=[k for k,_,_ in a.SEEDS if k not in a.radio.QUIET]
        result=[]
        for i,seed in enumerate(seeds):
            result.append(experiment(seed))
            if i%16==0:print('layout',i+1,flush=True)
        times,err=zip(*result)
        np.savez_compressed(dest,ns=np.stack(times),err=err,seeds=seeds,
            host=[platform.platform(),platform.processor(),platform.python_version(),np.__version__,nb.__version__])
    summarize(dest)


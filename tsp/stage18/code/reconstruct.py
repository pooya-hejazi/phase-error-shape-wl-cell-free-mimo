"""Reproduce the locked WL radio vectors and schedules, without acquiring timing."""
import os,sys,shutil,tempfile,hashlib,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
os.environ['OPENBLAS_NUM_THREADS']='1'
ROOT=Path(__file__).resolve().parents[1]
FROZEN=ROOT/'sealed17'
sys.path.insert(0,str(FROZEN/'code'))
import numpy as np
import radio15 as radio, spatial17 as sp, replay17 as rp, study17
from compact7 import apply
from rates import score
from temporal import K,N
from continuous11 import WIDTH
SEEDS=[(seed,first,i//7+1) for i,(seed,first) in enumerate(study17.plan()[::2])]
def slices(net,seed,f,aps):
    last=None
    for start,y,truth in radio.blocks(net,seed):
        pilots=y if last is None else np.concatenate((last,y))
        last=y[-3:].copy()
        idx=np.arange(len(pilots)-3)
        w=pilots[idx[:,None]+np.arange(3)]
        x=np.take_along_axis(w.reshape(len(idx),-1,N),f[0].reshape(1,-1,1),axis=1).reshape(len(idx),80,24)
        data=truth[-len(idx):].transpose(0,2,3,1)[:,aps].reshape(len(idx),K,WIDTH,K)
        yield x,data

def direct(h,mat,matched=False):
    r=h if matched else (mat@h[...,None])[...,0]
    mag=np.linalg.norm(r,axis=-1)
    v=r/np.where(mag>0,mag,1.)[...,None]
    v[mag==0,0]=1.
    if matched:
        s=(v.conj()*(mat@v[...,None])[...,0]).sum(-1).real
        return v,mag/(mag**2+s),s/(mag**2+s)
    q=1/(1+(h.conj()*r).sum(-1).real)
    return v,mag*q,q
def value(data,out):
    v,b,q=out
    a=(v.conj()[...,None,:]@data)[...,0,:]
    return score(a.diagonal(axis1=-2,axis2=-1),1+(abs(a)**2).sum(-1),b,q).sum(-1)
def hybrid(x,f):
    forecast=apply(f[-1],x)
    z=np.concatenate((forecast.reshape(len(x),-1),np.zeros((len(x),1))),axis=1)
    return z[:,f[5]]+f[6]
def rank1(R,z):
    u=(R@z[...,None])[...,0]
    return R-(u/(1+(z.conj()*u).sum(-1).real)[...,None])[...,None]*u.conj()[...,None,:]

def records(args,path):
    seed,first,batch=args
    rp.DATA=Path(path)
    d,(f,a),s,labels,onsets=rp.inputs(seed,first)
    assert (labels=='base').all()==(seed in study17.QUIET)
    m,w,x=rp.schedule(d,f,'M'),rp.schedule(d,f,'W'),rp.schedule(d,a,'A')
    assert not x.used[0] and x.spent[-1]==0 and not x.attempt[-1]
    return s,m,w,x

def restore(args,path):
    seed=args[0]
    stored,m,w,x=records(args,path)
    net=radio.c.layout(seed)
    f,_,_,aps=sp.profile(net)
    history=f[3]
    rows=[]
    for pilots,data in slices(net,seed,f,aps):
        h=apply(f[1],pilots)
        new=rank1(f[4],hybrid(pilots,f))
        P=np.concatenate((history[None],new[:-1]))
        history=new[-1]
        rows.append(np.stack([value(data,direct(h,mat,is_m)) for mat,is_m in [(f[2],True),(f[3],False),(P,False)]],axis=1))
    arr=np.vstack(rows)
    assert arr.shape==(3069,3) and arr[0,1]==arr[0,2]
    np.testing.assert_allclose(arr,stored,atol=2e-8,rtol=1e-10)
    totals=[arr[m.ok,0].sum(),arr[w.ok,1].sum(),np.where(x.used,arr[:,2],arr[:,1])[x.ok].sum()]
    with (FROZEN/'results/pairs.csv').open() as stream:
        row=next(z for z in csv.DictReader(stream) if int(z['seed'])==seed)
    assert args[2]==int(row['batch'])
    np.testing.assert_allclose(np.array(totals)*rp.SCALE,[float(row[k]) for k in ('matched_filter','whitened','adaptive')],rtol=1e-10)
    return float(abs(arr-stored).max())

def run(fn,workers):
    assert __debug__ and 1<=workers<=16
    with tempfile.TemporaryDirectory(prefix='replay18-') as name:
        path=Path(name)/'data'
        shutil.copytree(FROZEN/'data',path)
        (path/'probes').rename(path/'aux')
        study17.DATA=rp.DATA=path
        for lock in [study17.LOCK,rp.RLOCK,rp.SEAL]:
            import json
            for key,ref in json.loads(lock.read_text())['files'].items():
                p=Path(name)/key if key.startswith("data/") else FROZEN/key
                assert study17.sha(p)==ref,key
        with ProcessPoolExecutor(max_workers=workers) as pool:
            values=[]
            for n,val in enumerate(pool.map(fn,SEEDS,[path]*len(SEEDS)),1):
                values.append(val)
                if n%8==0:print(n,'of',len(SEEDS),flush=True)
        return values
if __name__=='__main__':
    errors=run(restore,int(sys.argv[1]) if len(sys.argv)>1 else 2)
    print('All WL vectors and three scheduled scores verified for 112 layouts. Max absolute error',max(errors))

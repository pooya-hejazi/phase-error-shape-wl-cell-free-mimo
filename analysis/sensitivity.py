"""Conditional CPU service and link serialization counterfactuals, with unchanged host recordings."""
from pathlib import Path
import sys,os,shutil,tempfile,csv,json
from types import SimpleNamespace
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'stage18/code'))
import holdout18 as h
from reconstruct import np,sp,rp,radio,FROZEN,SEEDS
from service9 import RELEASE,fifo
def layout(seed):
    net=radio.c.layout(seed)
    panels,_,aps=radio.c.serving(net)
    panels=panels.ravel()
    bins=np.unique(panels[:,None]//50*100+net.ap[panels])
    u,n=np.unique(aps,return_counts=True)
    b,m=np.unique(bins%100,return_counts=True)
    np.testing.assert_array_equal(b,u)
    assert n.sum()==160 and m.sum()==len(bins)
    return 64+64*m,64+80*n
def frame(B):
    # Synthetic link-layer payloads, untagged, no TCP/IP.
    return B+38*((B+1499)//1500)
def paths(seed):
    up,down=layout(seed)
    with np.load(rp.DATA/'radio'/f'{seed}.npz') as raw:
        assert up.sum()==64*(int(raw['aps'])+int(raw['bins']))
        assert down.sum()==12800+64*int(raw['aps'])
    return {'original':(up.sum(),down.sum()),'framed':(frame(up.sum()),frame(down.sum())),
        'fanout':(frame(up.sum()),frame(down).max()),'parallel':(frame(up).max(),frame(down).max())}
def arrivals(seed,key,up):
    with np.load(rp.DATA/'wire'/f'{seed}_{key}.npz') as w:
        ready=RELEASE+(w['core'][:,1]-w['release'])*1.e-6
        return fifo(ready,up*rp.UNIT)[2:]+rp.LAG
def estimate(z,v):
    return float(v[z.ok].sum()*rp.SCALE)
def stats(x):
    means=np.asarray(x).reshape(16,-1).mean(1)
    se=means.std(ddof=1)/4
    return [means.mean(),se,*(means.mean()+np.array([-1,1])*2.131449545559323*se)]
def link(seed,first):
    d,(f,a),s,_,_=rp.inputs(seed,first)
    sizes=paths(seed)
    row={}
    for name,(u,v) in sizes.items():
        arr=arrivals(seed,1,u)
        if name=='original': np.testing.assert_allclose(arr,a,atol=1.e-8)
        obj=SimpleNamespace(**vars(d))
        obj.down=d.down+(v-sizes['original'][1])*rp.UNIT
        w=rp.schedule(obj,arr,'W')
        x=rp.schedule(obj,arr,'A')
        score=estimate(x,np.where(x.used,s[:,2],s[:,1]))
        base=estimate(w,s[:,1])
        row[name]=[u*.0008,v*.0008,base,score,score-base,(~x.ok).sum(),(~w.ok).sum()]
    other=rp.schedule(d,f,'A')
    ow=rp.schedule(d,f,'W')
    delta=estimate(other,np.where(other.used,s[:,2],s[:,1]))-estimate(ow,s[:,1])
    row['balanced']=[delta,(delta+row['original'][4])/2]
    return row
def compute(seed,first):
    d,(zero,_),s,_,_=rp.inputs(seed,first)
    with np.load(h.D/'radio'/f'{seed}.npz') as f:
        perf=f['extra_ns']; v=f['extra_score']; extra=f['extra_setup']
    row={}
    for divisor in [1,2,4,8]:
        vals=[]
        for key in ('fixed','F1','Fall','R1','R3common'):
            obj=SimpleNamespace(**vars(d))
            obj.ns=d.ns.copy()
            obj.setup=d.setup.copy()
            bg=key.startswith('R')
            if key=='R3common':
                obj.setup[3]=extra[0];obj.ns[:,3:5]=perf[:,[0,2]]
            if key in ('F1','Fall'):
                obj.setup[2]=extra[1 if key=='F1' else 2]
                obj.ns[:,2]=d.ns[:,1] if key=='F1' else perf[:,1]
            obj.ns=(obj.ns+divisor-1)//divisor
            z=rp.schedule(obj,zero,'A' if bg else 'W')
            candidate=s[:,1]
            if bg: candidate=np.where(z.used,s[:,2] if key=='R1' else v[:,0],candidate)
            elif key=='F1':candidate=s[:,0]
            elif key=='Fall':candidate=v[:,1]
            vals.append(estimate(z,candidate))
        row[str(divisor)]=vals
    return row
def replay(src,items,fn):
    with tempfile.TemporaryDirectory() as name:
        rp.DATA=Path(name)/'input'
        shutil.copytree(src,rp.DATA)
        (rp.DATA/'probes').rename(rp.DATA/'aux')
        rows=[fn(seed,first) for seed,first in items]
        return {key:np.array([row[key] for row in rows]) for key in rows[0]}
def main():
    if '--run' in sys.argv:
        x=replay(FROZEN/'data',[(s,f) for s,f,b in SEEDS if s not in radio.QUIET],link)
        y=replay(h.D,h.plan()[::2],compute)
        for k,r in [('links',x),('compute',y)]:
            p=root/f'evidence/{k}.npz'
            if p.exists():
                with np.load(p) as saved:
                    for key,v in r.items():np.testing.assert_allclose(v,saved[key],atol=1.e-8)
            else: np.savez_compressed(p,**r)
    with np.load(root/'evidence/links.npz') as z:
        print('Mean serialization us up/down, W, A, difference, misses A/W. Common A arrivals')
        for k in z.files:
            if k!='balanced': print(k,z[k].mean(0),'delta, SE, 95%',stats(z[k][:,4]))
        print('common W arrivals',stats(z['balanced'][:,0]),'balanced',stats(z['balanced'][:,1]))
        np.testing.assert_allclose(z['original'].mean(0)[[3,4]],[128.37308,2.77406],atol=.00001,rtol=0.)
    with np.load(root/'evidence/compute.npz') as z:
        print('Speed factor, W, one-step 1/all, two-step 1/3')
        for k in z.files:print(k,z[k].mean(0))
        np.testing.assert_allclose(z['1'].mean(0),[122.30983,116.42692,81.65172,124.66247,125.42567],atol=.00001,rtol=0.)
if __name__=='__main__':main()


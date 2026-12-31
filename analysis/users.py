"""Post-hoc user distributions and full cross-AP W. Recompute from the locked seeds and masks."""
from pathlib import Path
import sys,os,importlib.util,json
from dataclasses import replace
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'stage18/code'))
import reconstruct as r
from reconstruct import np,sp,rp,radio,K,N,WIDTH,apply,direct
from temporal import adj
import residual16 as res
import temporal
# Separate copy of the nominal moment equations. Four APs in the moment
# calculation only. We keep the original two disjoint two-AP prediction maps.
spec=importlib.util.spec_from_file_location('panel4', temporal.__file__)
p4=importlib.util.module_from_spec(spec)
sys.modules['panel4']=p4
spec.loader.exec_module(p4)
p4.B=4
p4.D=16
p4.NX=64
p4.PANEL_SIZE=K
users=np.arange(K)
def full_w(net,aps,f):
    panels,pos,a=radio.c.serving(net)
    np.testing.assert_array_equal(a,aps)
    four=replace(net,ap=aps,ue=net.ue[panels[:,0]])
    law=sp.nominal()
    p=p4.Panel(four,0,*law)
    ix=pos[:,None]*16+np.arange(16)
    B=p.xy(1,3)[users[:,None],ix]
    M=p.history(3)
    w,off=res.affine(f[1][None])
    W=np.zeros_like(B)
    for pair in range(2):
        col=np.arange(96).reshape(6,2,8)[:,pair].ravel()
        W[:,pair*8:pair*8+8,:][:,:,col]=w[0,pair::2]
    y=np.tile(p.my,(1,3))
    bias=p.mu[users[:,None],ix]-off.reshape(K,16)-(W@np.hstack((y,y.conj()))[...,None])[...,0]
    np.testing.assert_allclose(bias,0,atol=2e-10)
    # Across distinct APs only the terminal phase is shared. Noise,
    # diffuse fading and the remaining phase components are independent.
    u,b,e=law[0]
    mu=net.ell[:,aps]*np.exp(-.5*(u[:,None,None]+b[aps]+e[:,aps]))[...,None]
    mu=mu.reshape(K,K,16)
    C=np.einsum('ukj,ukl,u->kjl',mu,mu.conj(),np.expm1(u))
    term=B@adj(W)
    V=np.eye(16)+np.einsum('ukj,ukl->kjl',mu,mu.conj())+C
    mk=mu[users,users]
    V-=mk[:,:,None]*mk[:,None,:].conj()
    V+=W@M@adj(W)-term-adj(term)+bias[:,:,None]*bias[:,None,:].conj()
    for i in range(4):
        sl=slice(4*i,4*i+4)
        l=aps[:,i]
        E=net.ell[:,l]
        raw=np.einsum('ukj,ukl->kjl',E,E.conj())+net.diff[:,l].sum(0)[:,None,None]*np.eye(4)
        V[:,sl,sl]+=raw-np.einsum('ukj,ukl,u->kjl',mu[:,:,sl],mu[:,:,sl].conj(),np.exp(u))
        np.testing.assert_allclose(V[:,sl,sl],f[2][:,sl,sl],rtol=1.e-8,atol=2.e-8)
    np.testing.assert_allclose(V,adj(V),atol=2.e-8)
    assert np.linalg.eigvalsh(V).min()>1-1.e-7
    return np.linalg.inv(V)
def per_user(data,out):
    v,b,q=out
    a=(v.conj()[...,None,:]@data)[...,0,:]
    return r.score(a.diagonal(axis1=-2,axis2=-1),1+(abs(a)**2).sum(-1),b,q)
def one(args,path):
    seed,first,batch=args
    s,m,w,x=r.records(args,path)
    net=radio.c.layout(seed)
    f,_,_,aps=sp.profile(net)
    V=full_w(net,aps,f)
    prev=f[3]
    rows=[]
    for pilots,data in r.slices(net,seed,f,aps):
        h=apply(f[1],pilots)
        pp=r.rank1(f[4],r.hybrid(pilots,f))
        P=np.concatenate((prev[None],pp[:-1]))
        prev=pp[-1]
        rows.append(np.stack([per_user(data,direct(h,mat,is_m)) for mat,is_m in [(f[2],True),(f[3],False),(P,False),(V,False)]],axis=1))
    vals=np.vstack(rows)
    np.testing.assert_allclose(vals[:,:3].sum(-1),s,atol=2e-8,rtol=1e-10)
    vals[~x.used,2]=vals[~x.used,1]
    mask=np.stack([m.ok,w.ok,x.ok,w.ok],1)
    vals*=mask[:,:,None]
    totals=vals.sum(0)*rp.SCALE
    np.testing.assert_allclose(totals[:3].sum(1),[s[m.ok,0].sum()*rp.SCALE,s[w.ok,1].sum()*rp.SCALE,np.where(x.used,s[:,2],s[:,1])[x.ok].sum()*rp.SCALE],rtol=1e-9)
    return totals,(vals<0).sum((0,2)),mask.sum(0)*K
def report(arr,neg,n):
    summary={}
    for i,key in enumerate(('M','W','A','full-W')):
        s=arr[:,i]
        summary[key]=dict(signed=s.sum(1).mean(),floored=np.maximum(s,0).sum(1).mean(),
            q05=np.quantile(s,.05),median=np.median(s),negS=int((s<0).sum()),nS=s.size,
            negI=int(neg[:,i].sum()),totalI=s.size*3069,timelyI=int(n[:,i].sum()))
    d=(arr[:,3]-arr[:,1]).sum(1)
    se=d.reshape(16,6).mean(1).std(ddof=1)/4
    summary['delta']=dict(mean=d.mean(),se=se,interval=(d.mean()+np.array([-1,1])*2.131449545559323*se).tolist())
    return summary
if __name__=='__main__':
    dest=root/'evidence/users.npz'
    if '--run' in sys.argv:
        r.SEEDS[:]=[a for a in r.SEEDS if a[0] not in radio.QUIET]
        assert len(r.SEEDS)==96 and [a[2] for a in r.SEEDS]==list(np.repeat(np.arange(1,17),6))
        rows=r.run(one,int(sys.argv[-1]))
        arr,neg,n=map(np.stack,zip(*rows))
        if dest.exists():
            with np.load(dest) as z:
                np.testing.assert_allclose(z['S'],arr,atol=2e-8)
                for k,v in [('neg',neg),('n',n)]:np.testing.assert_array_equal(z[k],v)
        else:np.savez_compressed(dest,S=arr,neg=neg,n=n,seeds=np.array(r.SEEDS))
    with np.load(dest) as z:stats=report(z['S'],z['neg'],z['n'])
    np.testing.assert_allclose([stats[i]['signed'] for i in 'MWA'],[101.19188,125.57016,128.37308],rtol=0,atol=.000005)
    print(json.dumps(stats,indent=2))


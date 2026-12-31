from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import ablation18 as a
import ranks18 as ranks

np=a.np

def close(actual,expected):
    np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=2e-10,equal_nan=False)

def test_maps():
    net=a.radio.c.layout(a.radio.SMOKE)
    serve=a.radio.c.serving(net)
    f=a.sp.profile(net)[0]
    pilots=next(a.radio.blocks(net,a.radio.SMOKE))[1]
    x=a.sp.gather(f,pilots[:3])
    aug=np.concatenate((x,x.conj()),axis=1)
    for d in (1,2):
        B,M,mean,target,V0,bg,cov=a.res.endpoint(a.res.geometry(net,serve),1,delay=d)
        fits=a.fit(net,serve,d)
        close(fits['W'][0],f[1] if d==1 else f[-1])
        if d==1:
            close(fits['W'][1],f[2])
        for key,n in [('C',24),('W',48)]:
            maps,V,errors=fits[key]
            w=a.res.affine(maps[None])[0][0]
            close((w@M)[:,:,:n],B[:,:,:n])
            if key=='C':
                close(w[:,:,24:],0.)
            else:
                assert np.linalg.norm(w[:,:,24:])>1e-6
            close(a.apply(maps,mean[:,:24]).reshape(80,8),target)
            pred=target+(w@(aug-mean)[...,None])[...,0]
            close(a.apply(maps,x).reshape(80,8),pred)
            # Evaluate the full quadratic error independently of any optimality shortcut.
            wh=w.conj().swapaxes(-1,-2)
            cross=B@wh
            change=(w@M@wh-cross-cross.conj().swapaxes(-1,-2)).reshape(40,2,8,8)
            expected=V0.copy()
            assert errors.shape==(40,4,4,4)
            for l in range(4):
                j=4*(l%2)
                err=cov[:,l]+change[:,l//2,j:j+4,j:j+4]
                close(errors[:,l],err)
                expected[:,4*l:4*l+4,4*l:4*l+4]=bg[:,l]+err
            close(V,expected)

def test_no_overlap():
    net=a.radio.c.layout(a.radio.SMOKE)
    serve=a.radio.c.serving(net)
    aps=serve[2]
    loc,order,count=a.selection(net,aps)
    assert (count<39).all()
    j=order[np.arange(40),count]
    one,two=[a.fit(net,serve,d) for d in (1,2)]
    for key in 'CW':
        c=a.change(net,aps,loc,j,two[key][2])
        assert not c.shared.any()
        z=a.forecast(np.ones((1,40,16),complex),c)
        V=one[key][1]
        close(a.rank1(np.linalg.inv(V+c.delta),z)[0],np.linalg.inv(V))

def test_ranks():
    net=a.radio.c.layout(a.radio.SMOKE)
    serve=a.radio.c.serving(net)
    aps=serve[2]
    f=a.sp.profile(net)[0]
    pilots=next(a.radio.blocks(net,a.radio.SMOKE))[1]
    x=np.stack([a.sp.gather(f,pilots[i:i+3]) for i in range(3)])
    h=a.apply(f[1],x[1:])
    u,p,e=a.sp.nominal()[0]
    slots=[{ap:l for l,ap in enumerate(row)} for row in aps]
    for d in (1,2):
        maps,_,errors=a.fit(net,serve,d)['W']
        pred=a.apply(maps,x[2-d:4-d])
        got={r:ranks.woodbury(ranks.prepare(net,serve,f[2],errors,r),h,pred)
             for r in (1,2,3,0)}
        # Isolate one user to exercise zero padding alongside nonempty updates.
        isolated=aps.copy()
        isolated[0]=np.setdiff1d(np.arange(100),aps)[:4]
        model=ranks.prepare(net,(*serve[:2],isolated),f[2],errors,0)
        close(ranks.woodbury(model,h,pred)[:,0],np.linalg.solve(f[2][0],h[:,0].T).T)
        for k,row in enumerate(aps):
            power={j:sum(net.power[j,ap] for ap in row if ap in slots[j])
                   for j in range(40) if j!=k}
            order=sorted((j for j in power if power[j]>0),key=lambda j:(-power[j],j))
            for t in range(len(h)):
                V=f[2][k].copy()
                for rank,j in enumerate(order,1):
                    ell=net.ell[j,row]
                    mu=ell*np.exp(-.5*(u[j]+p[row]+e[j,row]))[:,None]
                    z=mu.copy()
                    V-=np.outer(mu,mu.conj())
                    for l,ap in enumerate(row):
                        if ap not in slots[j]:continue
                        i=slots[j][ap]
                        z[l]=pred[t,j,4*i:4*i+4]
                        block=slice(4*l,4*l+4)
                        C=np.outer(ell[l],ell[l].conj())+net.diff[j,ap]*np.eye(4)-np.outer(mu[l],mu[l].conj())
                        V[block,block]+=errors[j,i]-C
                    V+=np.outer(z,z.conj())
                    if rank<=3:
                        close(got[rank][t,k],np.linalg.solve(V,h[t,k]))
                np.linalg.cholesky(V)
                for r in got:
                    if r==0 or r>len(order):
                        close(got[r][t,k],np.linalg.solve(V,h[t,k]))

if __name__=='__main__':
    assert __debug__
    test_maps()
    test_no_overlap()
    test_ranks()
    print('Smoke layout passed both CL and WL horizons and direct spatial solves.')

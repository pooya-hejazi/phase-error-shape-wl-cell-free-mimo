"""Causal spatial update with a two-step prediction of a co-served interferer."""
from continuous11 import np, K, N, WIDTH, TAU, L, tick, serving, real_maps, BASE, spatial, apply, metric, nominal
import residual16 as res
from compact7 import pack
from temporal import solve_right

U=np.arange(K)
AP=WIDTH//N
EYE=np.eye(N)

def profile(net):
    t=tick()
    serve=serving(net)
    panels=serve[0].ravel()
    local=panels[:,None]//(L//2)*L+net.ap[panels]
    loc=local[:,None,:]+TAU*L*np.arange(2,-1,-1)[None,:,None]
    bins=np.unique(local)
    a=tick()
    model=real_maps(spatial(net,serve),BASE[None])[0]
    endpoint=res.endpoint(res.geometry(net,serve),1)
    V=res.corrected(endpoint,res.affine(model[None]))[0]
    b=tick()
    fixed=np.linalg.inv(V)
    f=tick()
    # The next-block interferer is two lags from the last pilot now in hand.
    future=res.endpoint(res.geometry(net,serve),1,delay=2)
    B,M,ybar,hbar=future[:4]
    W2=solve_right(B,M)
    maps2=pack(W2,hbar-(W2@ybar[...,None])[...,0],np.float64)
    V2=res.corrected(future,res.affine(maps2[None]))[0]
    # Candidate with maximal mean received power on shared APs.
    aps=serve[2]
    invslot=np.full((K,L),-1)
    invslot[U[:,None],aps]=np.arange(AP)
    coverage=invslot[:,aps]>=0
    weights=(net.power[:,aps]*coverage).sum(2)
    weights[U,U]=-1
    j=weights.argmax(0)
    other=invslot[j[:,None],aps]
    same=other>=0
    source=j[:,None]*AP+np.maximum(0,other)
    ell=net.ell[j[:,None],aps]
    diff=net.diff[j[:,None],aps]
    u,p,e=nominal()[0]
    mu=ell*np.exp(-.5*(u[j,None]+p[aps]+e[j[:,None],aps]))[...,None]
    m=mu.reshape(K,WIDTH)
    S=V-m[:,:,None]*m[:,None,:].conj()
    diag=V2.reshape(K,AP,N,AP,N)
    errors=np.stack([diag[:,l,:,l,:]-future[5][:,l] for l in range(AP)],1)
    for l in range(AP):
        row=slice(l*N,(l+1)*N)
        C=ell[:,l,:,None]*ell[:,l,None,:].conj()+diff[:,l,None,None]*EYE-mu[:,l,:,None]*mu[:,l,None,:].conj()
        S[:,row,row]+=same[:,l,None,None]*(errors[j,other[:,l]]-C)
    R=np.linalg.inv(S)
    residual=np.where(same[...,None],0.,mu).reshape(K,WIDTH)
    indices=(source[...,None]*N+np.arange(N)).reshape(K,WIDTH)
    indices[~np.repeat(same,N,axis=1)]=K*WIDTH
    d=tick()
    assert np.linalg.eigvalsh(S).min()>=1-1.e-7
    return (loc,model,V,fixed,R,indices,residual,maps2),(a-t,b-a,f-b,d-f),bins,aps

def gather(f,window):
    return np.take(window.reshape(-1,N),f[0],axis=0).reshape(80,24)

def whiten(h,P):
    r=(P@h[...,None])[...,0]
    q=1/(1+np.einsum("ki,ki->k",h.conj(),r).real)
    # The score routine assumes unit noise after combining.
    mag=np.sqrt(np.einsum("ki,ki->k",r.conj(),r).real)
    v=r/np.where(mag>0,mag,1.)[:,None]
    v[mag==0,0]=1.
    return v,mag*q,q

def update(x,f):
    R,idx,offset,maps2=f[4:]
    z=np.take(np.append(apply(maps2,x),0.),idx)+offset
    u=(R@z[...,None])[...,0]
    den=1+np.einsum("ki,ki->k",z.conj(),u).real
    return R-(u/den[:,None])[:,:,None]*u.conj()[:,None,:]

def trace(seed):
    from radio15 import c,blocks,schedules
    net=c.layout(seed)
    f,setup,bins,aps=profile(net)
    order,onsets,*_=schedules(seed)
    times=np.empty((c.T-c.FIRST,5),np.int64)
    values=np.empty((len(times),3))
    pilots=np.empty((c.W+3,TAU,L,N),complex)
    previous=f[3]
    for start,y,truth in blocks(net,seed):
        pilots[3:]=y
        for i in range(c.W):
            k=start+i-c.FIRST
            if k<0:continue
            w=pilots[i:i+3]
            t=tick()
            x=gather(f,w)
            h=apply(f[1],x)
            times[k,0]=tick()-t
            out=[None]*3
            # Rotate evaluation order. Only the chosen path enters any one queue.
            for j in range(3):
                arm=(seed+k+j)%3
                if arm==0:
                    t=tick()
                    r=metric(h,f[2],None,0.)
                else:
                    P=f[3] if arm==1 else previous
                    t=tick()
                    r=whiten(h,P)
                times[k,arm+1]=tick()-t
                out[arm]=r
            t=tick()
            previous=update(x,f)
            times[k,4]=tick()-t
            data=truth[i].transpose(1,2,0)[aps].reshape(K,WIDTH,K)
            values[k]=[c.signed(data,r) for r in out]
        pilots[:3]=pilots[-3:]
    assert (times>0).all() and np.isfinite(values).all() and values[0,1]==values[0,2]
    return dict(seed=seed,aps=np.unique(aps).size,bins=len(bins),setup=setup,ns=times,score=values,order=order,onsets=onsets)

"""Time-varying WL predictor. Homogeneous design powers, heterogeneous geometry."""
from alarms6 import REF,LOOPS
from episode import np,N,Q,D,ALPHA,K,WIDTH,HISTORY,FIRST,solve_right
from temporal import B,NOISE

assert (HISTORY,FIRST,D,WIDTH,B)==(3,3,8,16,2)
LAG=abs(np.subtract.outer(np.arange(4),np.arange(4)))


def histories(flags,times):
    """flags[t] reports the innovation into t-1. Forecast continuation at t."""
    assert min(times)>=FIRST and max(times)<len(flags) and not any(flags[:FIRST])
    out=[]
    for scale,(a,q,pi,_) in zip(REF[0],LOOPS):
        # Store only excess over nominal. Do not reset the loop after an alarm.
        extra=np.zeros((len(flags),2,2))
        for t in range(FIRST,len(flags)):
            extra[t]=a@extra[t-1]@a.T+(3*q if flags[t] else 0)
        old=extra[times[:,None]-np.arange(3)]
        target=a@old[:,0]@a.T+flags[times,None,None]*(3*q)
        p=pi+np.concatenate((target[:,None],old),axis=1)
        powers=np.stack([np.linalg.matrix_power(a,n)[0] for n in range(4)])
        earlier=p[...,0][:,np.maximum.outer(np.arange(4),np.arange(4))]
        out.append(scale.flat[0]*np.einsum("ijz,nijz->nij",powers[LAG],earlier))
    out.append(np.broadcast_to(REF[0][2].flat[0]*.70**LAG,out[0].shape))
    return np.stack(out,axis=-1)


def spatial(net,serve):
    """Four spatial bases for each cross block (self, same UE, same AP, diffuse)."""
    panel,pos,_=serve
    idx=panel.ravel()
    users,aps=net.ue[idx],net.ap[idx]
    h=net.ell[users[:,:,None],aps[:,None,:]].reshape(-1,Q,D)
    diff=np.repeat(net.diff[users[:,:,None],aps[:,None,:]],N,axis=-1)
    group=np.arange(D)//N
    mask=group[:,None]==group[None,:]
    rows=np.arange(len(idx)),pos.repeat(2)
    def basis(conj):
        other=h.conj() if conj else h
        own=h[:,:,:,None]*other[:,:,None,:]
        co=h[:,:,:,None]*(other.sum(1,keepdims=True)-other)[:,:,None,:]
        blocks=np.stack([own*mask,own*(~mask),co*mask,diff[:,:,:,None]*np.eye(D)],axis=-1)
        return blocks[rows],blocks.sum(1)
    return h[rows],h.sum(1),basis(True),basis(False)


def coefficients(basis,cov):
    """Solve for the two serving panels per UE, stacking times newest first."""
    H,Y,ordinary,complement=basis
    total=cov.sum(-1)
    m=np.exp(-.5*np.diagonal(total,axis1=-2,axis2=-1))
    base=m[:,:,None]*m[:,None,:]
    factors=np.stack((total,cov[...,0],cov[...,1]),axis=-1)
    def blocks(sign,forms):
        f=base[...,None]*np.expm1(sign*factors)
        d=base*np.exp(total)*ALPHA**LAG if sign==1 else np.zeros_like(base)
        v=np.concatenate((f,d[...,None]),axis=-1)
        cross=np.einsum("btq,rijq->britj",v[:,0,1:],forms[0],optimize=True).reshape(len(m),-1,D,3*D)
        pilot=np.einsum("btuq,rijq->brtiuj",v[:,1:,1:],forms[1],optimize=True).reshape(len(m),-1,3*D,3*D)
        return cross,pilot
    c,y=blocks(1,ordinary)
    p,z=blocks(-1,complement)
    y+=NOISE*np.eye(3*D)
    hist=np.concatenate([np.concatenate((y,z),-1),np.concatenate((z.conj(),y.conj()),-1)],-2)
    w=solve_right(np.concatenate([c,p],-1),hist)
    center=(m[:,None,1:,None]*Y[None,:,None,:]).reshape(len(m),-1,3*D)
    b=m[:,0,None,None]*H-np.einsum("brij,brj->bri",w,np.concatenate((center,center.conj()),-1))
    return w,b


def moving(net,serve,ys,flags,tail):
    # Compute only blocks eligible for a changed predictor. All other blocks use hold.
    times=np.flatnonzero(np.convolve(flags.astype(int),np.ones(tail+1,dtype=int))[:len(flags)])
    if not len(times):
        return times,np.empty((0,K,WIDTH),complex)
    cov=histories(flags,times)
    basis=spatial(net,serve)
    values=[]
    for i in range(0,len(times),6):
        w,b=coefficients(basis,cov[i:i+6])
        x=ys[:,:,times[i:i+6]-FIRST,:].transpose(2,0,1,3).reshape(len(w),-1,6*D)
        values.append((b+np.einsum("brij,brj->bri",w,x)).reshape(len(w),K,WIDTH))
    return times,np.concatenate(values)

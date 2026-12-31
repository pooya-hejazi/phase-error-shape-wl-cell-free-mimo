"""Causal linear state and a geometry-independent nearest-prototype rule."""
from history6 import LOOPS,REF,np,LAG,coefficients
from episode import K,WIDTH,FIRST

def transition():
    # z_t stores the two symmetric excess/variance matrices at t-3 and flags t-1,t.
    mat=np.zeros((8,8))
    tri=np.triu_indices(2)
    unit=np.eye(3)[:,[0,1,1,2]].reshape(3,2,2)
    for k,(a,q,_,_) in enumerate(LOOPS):
        sl=slice(3*k,3*k+3)
        mat[sl,sl]=(a@unit@a.T)[:,tri[0],tri[1]].T
        mat[sl,6]=3*q[tri]
    mat[6,7]=1.
    return mat

STEP=transition()


def states(flags):
    out=np.zeros((len(flags),8))
    for t,d in enumerate(flags):
        out[t]=STEP@out[t-1]
        out[t,7]=d
    return out


def kernel(z):
    """Build the 4-time kernel in newest-first order before projection to the antennas."""
    out=[]
    for k,(a,q,pi,_) in enumerate(LOOPS):
        p=pi+z[:,3*k+np.array([[0,1],[1,2]])]
        past=[p]
        for j in (6,7,7):
            p=a@p@a.T+(1+3*z[:,j,None,None])*q
            past.append(p)
        ps=np.stack(past[::-1],axis=1)
        earlier=ps[...,0][:,np.maximum.outer(np.arange(4),np.arange(4))]
        rows=np.stack([np.linalg.matrix_power(a,n)[0] for n in range(4)])
        out.append(REF[0][k].flat[0]*np.einsum("ijt,nijt->nij",rows[LAG],earlier))
    out.append(np.broadcast_to(REF[0][2].flat[0]*.70**LAG,out[0].shape))
    return np.stack(out,axis=-1)


BASE=kernel(np.zeros((1,8)))[0]
LINEAR=(kernel(np.eye(8))-BASE).reshape(8,-1)


def lift(z):
    return BASE+(z@LINEAR).reshape(-1,4,4,3)


def library():
    cloud=[np.zeros(8)]
    for length in range(1,25):
        path=states(np.r_[np.ones(length),np.zeros(16)])
        cloud.extend(path[length-1:])
    cloud=np.array(cloud)
    diff=np.eye(4)-np.eye(4,k=1)
    pieces=[]
    for k in range(2):
        scale=np.sqrt(np.diag(diff@BASE[:,:,k]@diff.T))
        t=diff/scale[:,None]
        pieces.append(t@LINEAR.reshape(8,4,4,3)[:,:,:,k]@t.T)
    design=np.stack(pieces,1).reshape(8,-1)
    obs=cloud@design
    keep=[0]
    dist=np.full(len(cloud),np.inf)
    for _ in range(31):
        dist=np.minimum(dist,((obs-obs[keep[-1]])**2).sum(1))
        keep.append(int(dist.argmax()))
    centers=cloud[keep]
    x=obs[keep]
    index=np.column_stack((2*x@design.T,-(x*x).sum(1)))
    assert np.array_equal((centers@index[:,:8].T+index[:,8]).argmax(1),np.arange(len(keep)))
    return centers,index,design,cloud

CENTERS,INDEX,DESIGN,CLOUD=library()


def ids(z,count):
    assert 1<=count<=len(INDEX)
    return (z@INDEX[:count,:8].T+INDEX[:count,8]).argmax(-1)


def pack(w,b,dtype=np.float32):
    """[A,B][x;x*]+b = (A+B) Re(x)+i(A-B) Im(x)+b, represented in real coordinates."""
    a,c=np.split(w,2,axis=-1)
    p=np.concatenate((a+c,1j*(a-c),b[...,None]),axis=-1)
    return np.ascontiguousarray(np.concatenate((p.real,p.imag),axis=-2),dtype=dtype)


def vector(y,dtype=np.float32):
    u=np.empty((*y.shape[:-1],49),dtype)
    u[...,:24]=y.real
    u[...,24:48]=y.imag
    u[...,48]=1.
    return u


def product(mat,x):
    val=(mat@x[...,None])[...,0]
    return (val[...,:8]+1j*val[...,8:]).reshape(*val.shape[:-2],K,WIDTH)


def apply(mat,y):
    return product(mat,vector(y,mat.dtype))


def build(basis,count=16,dtype=np.float32):
    buf=np.empty((count,80,16,49),dtype)
    for first in range(0,count,4):
        sl=slice(first,min(count,first+4))
        w,b=coefficients(basis,lift(CENTERS[sl]))
        buf[sl]=pack(w,b,dtype)
    return buf


if __name__=="__main__":
    from history6 import histories,spatial
    from episode import layout,serving
    f=np.random.default_rng(37001).random(512)>.45
    f[:3]=False
    z=states(f)
    np.testing.assert_allclose(lift(z[3:]),histories(f,np.arange(3,512)),atol=2e-15,rtol=0.)
    net=layout(37001)
    p=build(spatial(net,serving(net)))
    for n in (4,8,16,32):
        ix=ids(CLOUD,n)
        d=((CLOUD-CENTERS[ix])@DESIGN)
        print(n,"covering radius on design cloud",np.linalg.norm(d,axis=1).max())
    print("Nonclock bytes",p.nbytes)

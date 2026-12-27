"""Population moments and conditional MSE for the delayed panel experiment."""
from dataclasses import dataclass
import numpy as np

L, K, N, TAU, B = 100, 40, 4, 10, 2
Q = K // TAU
D = B*N
NX = D*Q
HISTORY = 3
HORIZONS = (0, 1, 4, 8)
REF = (.96, .92, .72)
FAST = (.35, .25, .10)
ALPHA = .93
NOISE = 1/TAU
PANELS = L//B*TAU
PANEL_SIZE = 50
assert L % B == 0 and K % TAU == 0 and PANELS % PANEL_SIZE == 0

def cn(rng, shape):
    return (rng.normal(size=shape) + 1j*rng.normal(size=shape)) / np.sqrt(2.)

def adj(x):
    return x.conj().swapaxes(-1,-2)

def trprod(x,y):
    return np.einsum("...ij,...ij->...i", x.conj(), y).real

def solve_right(x,m):
    return adj(np.linalg.solve(m,adj(x)))

@dataclass
class Layout:
    ap: np.ndarray
    ue: np.ndarray
    ell: np.ndarray
    diff: np.ndarray
    power: np.ndarray
    variances: tuple

    def panel_edges(self):
        # Flattened physical link order is UE-major, AP-minor.
        return (self.ue[:,:,None]*L + self.ap[:,None,:]).reshape(PANELS,Q*B)

def layout(seed):
    rng = np.random.default_rng([8041,seed])
    ap = rng.uniform(0,1000,(L,2))
    ue = rng.uniform(0,1000,(K,2))
    delta = (ue[:,None]-ap[None,:]+500)%1000-500
    r = np.sqrt((delta**2).sum(axis=2)+15**2)
    beta = (100/r)**3.1 * 10**(rng.normal(0,4,r.shape)/10)
    rician = 2+8*np.exp(-r/150)
    diff = beta/(rician+1)
    psi = rng.uniform(-np.pi,np.pi,r.shape)
    phase = psi[...,None]+np.pi*(delta[...,1]/r)[...,None]*np.arange(N)
    ell = np.sqrt(beta-diff)[...,None]*np.exp(1j*phase)
    # A greedy one-to-one AP pairing and a balanced random pilot assignment.
    left = list(range(L))
    pairs = []
    while left:
        k = left.pop(0)
        gap = (ap[left]-ap[k]+500)%1000-500
        idx = int(np.argmin(np.sum(gap**2,axis=1)))
        pairs.append([k,left.pop(idx)])
    ap_indices = np.tile(np.array(pairs),(TAU,1))
    users = np.repeat(rng.permutation(K).reshape(TAU,Q),L//B,axis=0)
    v = tuple(rng.uniform(a,b,shape)**2 for a,b,shape in
              [(.19,.33,(K,)),(.22,.38,(L,)),(.06,.16,(K,L))])
    data = Layout(ap_indices,users,ell,diff,beta,v)
    assert np.array_equal(np.sort(data.panel_edges().ravel()),np.arange(L*K))
    return data

class Panel:
    """All arrays are batched over disjoint UE/AP groups in a given topology."""
    def __init__(self,net,start,variances,rho,independent=False):
        sl = slice(start,start+PANEL_SIZE)
        k = np.repeat(net.ue[sl],B,axis=1)
        l = np.tile(net.ap[sl],(1,Q))
        self.ell = net.ell[k,l]
        self.diff = net.diff[k,l]
        self.rho = rho  # Each entry now stores the normalized covariance sequence.
        self.independent = independent
        vu,va,ve = variances
        self.v = (vu[k],va[l],ve[k,l])
        self.shared = (k[...,None]==k[:,None,:],l[...,None]==l[:,None,:],np.eye(Q*B,dtype=bool))
        self.m = np.exp(-sum(self.v)/2)
        self.mu = (self.ell*self.m[...,None]).reshape(-1,NX)
        self.my = self.mu.reshape(-1,Q,D).sum(axis=1)
        self.power = np.repeat(net.power[k,l],N,axis=1)
        self.var = self.power-abs(self.mu)**2
        self.cache = {}

    def cross(self,d):
        """Target to summed pilot at age d, plus pilot autocovariances before noise."""
        if d in self.cache:
            return self.cache[d]
        cov = sum((x*r[d])[...,None]*mask for x,r,mask in zip(self.v,self.rho,self.shared))
        if self.independent:
            cov *= self.shared[-1]
        base = self.m[...,None]*self.m[:,None,:]
        cu, pu = base*np.expm1(cov),base*np.expm1(-cov)
        # Diffuse fading is multiplied by the same phasor as the specular component.
        raw_self = (base+cu).diagonal(axis1=-2,axis2=-1)
        dc = self.diff * raw_self * ALPHA**d
        def target_to_pilot(factor,ell):
            reduced = np.einsum("bijh,bjhn->bihn",factor.reshape(-1,Q*B,Q,B),ell.reshape(-1,Q,B,N))
            return (self.ell[:,:,:,None]*reduced.reshape(-1,Q*B,1,D)).reshape(-1,NX,D)
        c = target_to_pilot(cu,self.ell.conj())
        c += np.repeat(dc,N,axis=1)[...,None]*np.tile(np.eye(D),(Q,1))
        p = target_to_pilot(pu,self.ell)
        self.cache[d] = c,p,c.reshape(-1,Q,D,D).sum(axis=1),p.reshape(-1,Q,D,D).sum(axis=1)
        return self.cache[d]

    def history(self,depth):
        # Reversible stationary phase processes give identical blocks at ±lag.
        items = [self.cross(d) for d in range(depth)]
        def stitch(i):
            return np.concatenate([np.concatenate([items[abs(a-b)][i] for b in range(depth)],axis=2)
                                   for a in range(depth)],axis=1)
        c,p = stitch(2)+NOISE*np.eye(depth*D),stitch(3)
        return np.concatenate([np.concatenate([c,p],2),np.concatenate([p.conj(),c.conj()],2)],1)

    def xy(self,delay,depth):
        parts = [self.cross(delay+d) for d in range(depth)]
        return np.concatenate([x[i] for i in (0,1) for x in parts],axis=2)

def filters(xy,m):
    n = m.shape[-1]//2
    both = solve_right(xy,m)
    ordinary = np.zeros_like(both)
    ordinary[...,:n] = solve_right(xy[...,:n],m[:,:n,:n])
    return ordinary,both

def bias_error(truth,assumed,w,depth):
    dy = np.tile(truth.my-assumed.my,(1,depth))
    dy_aug = np.concatenate((dy,dy.conj()),axis=1)
    return truth.mu-assumed.mu-np.einsum('bij,bj->bi',w,dy_aug)

def risk(truth,xy,m,w,assumed,depth):
    err = truth.var-2*trprod(w,xy)+trprod(w @ m,w)
    if assumed is not truth:
        err += abs(bias_error(truth,assumed,w,depth))**2
    assert np.isfinite(err).all() and err.min() > -1.e-8
    return err

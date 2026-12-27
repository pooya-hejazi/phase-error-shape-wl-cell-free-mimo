"""Development only. Check both horizons, signal scaling and the rank-one identity."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
from spatial17 import profile,update,whiten,gather,apply,U,WIDTH,K,np,nominal,metric
import radio15
from temporal import Panel,solve_right
from continuous11 import signed

def smoke():
    seed=radio15.SMOKE
    net=radio15.c.layout(seed)
    f,setup,bins,aps=profile(net)
    old=radio15.Profile(net)
    np.testing.assert_array_equal(f[1],old.nom)
    np.testing.assert_array_equal(f[2],old.v0)
    assert (len(bins),len(np.unique(aps)))==(old.bins,old.aps)
    _,pilots,real=next(radio15.blocks(net,seed))
    w=pilots[:3]
    x=gather(f,w)
    h=apply(f[1],x)
    data=real[3].transpose(1,2,0)[aps].reshape(K,WIDTH,K)
    np.testing.assert_allclose(signed(data,metric(h,f[2],None,0)),signed(data,old.nominal(w)[1]),atol=1.e-10)
    panel,pos,_=old.serve
    z=np.empty((80,8),complex)
    for start in range(0,500,50):
        p=Panel(net,start,*nominal())
        ids=np.flatnonzero((panel.ravel()>=start)&(panel.ravel()<start+50))
        if not len(ids):continue
        row=panel.ravel()[ids]-start
        rows=pos.repeat(2)[ids,None]*8+np.arange(8)
        B=p.xy(2,3)[row[:,None],rows]
        W=solve_right(B,p.history(3)[row])
        centered=x[ids]-np.tile(p.my[row],(1,3))
        z[ids]=p.mu[row[:,None],rows]+(W@np.hstack((centered,centered.conj()))[...,None])[...,0]
    np.testing.assert_allclose(z.reshape(40,16),apply(f[-1],x),rtol=1.e-10,atol=1.e-10)
    z=np.take(np.append(z,0.),f[5])+f[6]
    P=update(x,f)
    Q=np.linalg.inv(f[4])+z[:,:,None]*z[:,None,:].conj()
    assert np.linalg.eigvalsh(Q).min()>=1-1.e-7
    np.testing.assert_allclose(Q@P,np.broadcast_to(np.eye(16),P.shape),rtol=1.e-8,atol=1.e-8)
    for S,J in ((f[2],f[3]),(Q,P)):
        r,b,q=whiten(h,J)
        direct=np.linalg.solve(S,h[...,None])[...,0]
        v=direct/np.linalg.norm(direct,axis=1)[:,None]
        np.testing.assert_allclose(v,r,rtol=1.e-8,atol=1.e-8)
        np.testing.assert_allclose(np.linalg.norm(r,axis=1),1.,atol=1.e-12)
        np.testing.assert_allclose((b/q)[:,None]*r,direct,rtol=1.e-9,atol=1.e-9)
        gain=(v.conj()*h).sum(1)
        var=np.einsum("bi,bij,bj->b",v.conj(),S,v).real
        ref=(v,gain.conj()/(abs(gain)**2+var),var/(abs(gain)**2+var))
        np.testing.assert_allclose(signed(data,(r,b,q)),signed(data,ref),rtol=1.e-9,atol=1.e-9)
    altered=pilots.copy()
    altered[3:]=0.
    np.testing.assert_array_equal(update(gather(f,altered[:3]),f),P)
    print("Both prediction horizons, old weights, direct solves, score scaling and pilot causality verified.")

if __name__=="__main__":
    assert __debug__
    smoke()

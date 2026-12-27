"""Alternative residual powers for the saved Stage 15 maps. No timing claims."""
from dataclasses import replace
from temporal import np, Panel, PANEL_SIZE, K, N, D, HISTORY, adj
from episode import nominal
from compact7 import pack, apply
from stream7 import metric

def matrices(net, s):
    # Read each real affine map as a complex weight on augmented pilots.
    maps = np.concatenate((s.nom[None], s.fast[None], s.book))
    z = maps[:, :, :D] + 1j * maps[:, :, D:]
    a, b = np.split(z[..., :-1], 2, axis=-1)
    w = np.concatenate((a-1j*b, a+1j*b), axis=-1)/2
    offset = z[..., -1]
    np.testing.assert_allclose(pack(w, offset, np.float64), maps, rtol=0, atol=1e-10)
    panel, pos, aps = s.serve
    selected = replace(net, ap=net.ap[panel.ravel()], ue=net.ue[panel.ravel()])
    users = np.arange(K)
    ell = net.ell[:, aps].transpose(1,2,0,3).copy()
    h = ell[users,:,users].copy()
    diff = net.diff[:,aps].transpose(1,2,0).copy()
    diffuse = diff[users,:,users,None,None] * np.eye(N)
    outer = h[...,None] * h[...,None,:].conj()
    ell[users,:,users] = 0
    diff[users,:,users] = 0
    interference = np.einsum("klun,klum->klnm",ell,ell.conj()) + diff.sum(2)[...,None,None]*np.eye(N)
    result = []
    for scale, original in ((1,s.v0),(4,s.v0+s.delta)):
        # W, B and M refer to the current pair only. Cross-AP terms in V stay frozen.
        pieces = []
        law = nominal(scale)
        for start in range(0,panel.size,PANEL_SIZE):
            p = Panel(selected,start,*law)
            rows = pos.repeat(2)[start:start+PANEL_SIZE,None]*D+np.arange(D)
            i = np.arange(len(rows))[:,None]
            mu = np.tile(p.my,(1,HISTORY))
            pieces.append((p.xy(1,HISTORY)[i,rows], p.history(HISTORY),
                           np.hstack((mu,mu.conj())), p.mu[i,rows]))
        B, M, mean, target = map(np.concatenate,zip(*pieces))
        bias = target - offset - (w @ mean[...,None])[...,0]
        if scale == 1:
            np.testing.assert_allclose(w[0] @ M, B, rtol=2e-8, atol=2e-9)
            assert abs(bias[0]).max()<1e-9
        cross = B @ adj(w)
        change = (w @ M @ adj(w) - cross - adj(cross) + bias[...,None] * bias[...,None,:].conj())
        change = change.reshape(len(maps), K, 2, D, D)
        variance = sum(x.flat[0] for x in law[0])
        centered = diffuse - np.expm1(-variance)*outer
        corrected = np.broadcast_to(original, (len(maps),*original.shape)).copy()
        for l in range(aps.shape[1]):
            block = slice(l*N,(l+1)*N)
            local = slice((l%2)*N,(l%2+1)*N)
            error = centered[:,l] + change[:,:,l//2,local,local]
            assert np.linalg.eigvalsh(error).min()>-1e-8
            corrected[:,:,block,block] = np.eye(N) + interference[:,l] + error
            np.testing.assert_allclose(original[:,block,block].diagonal(axis1=1,axis2=2),
                1+(interference[:,l]+centered[:,l]).diagonal(axis1=1,axis2=2), atol=1e-9)
        np.testing.assert_allclose(corrected, adj(corrected), rtol=1e-9,atol=1e-8)
        assert np.linalg.eigvalsh(corrected).min() >= 1-1e-8
        result.append(corrected)
    return result[0],result[1]-result[0]

def decoder(mats, index, weights, x, blend):
    v, delta = mats
    estimate = apply(weights, x).astype(np.complex128)
    return metric(estimate, v[index], delta[index], blend)

"""Map-specific AP residual blocks. The off-AP design stays fixed at each endpoint."""
from dataclasses import replace
from temporal import np, Panel, PANEL_SIZE, K, N, D, HISTORY, adj
from episode import nominal
from rates import noise_model


def geometry(net, serve):
    panel, pos, aps = serve
    selected = replace(net, ap=net.ap[panel.ravel()], ue=net.ue[panel.ravel()])
    rows = pos.repeat(panel.shape[1])[:, None]*D + np.arange(D)
    users = np.arange(K)
    ell = net.ell[:, aps].transpose(1, 2, 0, 3)
    diff = net.diff[:, aps].transpose(1, 2, 0)
    h = ell[users, :, users]
    diffuse = diff[users, :, users, None, None]*np.eye(N)
    outer = h[..., None]*h[..., None, :].conj()
    ell[users, :, users] = 0
    diff[users, :, users] = 0
    interference = np.einsum("klun,klum->klnm", ell, ell.conj()) + diff.sum(2)[..., None, None]*np.eye(N)
    return selected, rows, aps, diffuse, outer, interference


def endpoint(geometry, scale, delay=1):
    selected, rows, aps, diffuse, outer, interference = geometry
    law = nominal(scale)
    pieces = []
    for start in range(0, len(rows), PANEL_SIZE):
        p = Panel(selected, start, *law)
        r = rows[start:start+PANEL_SIZE]
        i = np.arange(len(r))[:, None]
        mu = np.tile(p.my, (1, HISTORY))
        pieces.append((p.xy(delay, HISTORY)[i, r], p.history(HISTORY),
                       np.hstack((mu, mu.conj())), p.mu[i, r]))
    B, M, mean, target = map(np.concatenate, zip(*pieces))
    variance = sum(x.flat[0] for x in law[0])
    centered = diffuse - np.expm1(-variance)*outer
    return B, M, mean, target, noise_model(selected, aps, law[0]), np.eye(N)+interference, centered


def affine(maps):
    # Use the deployed coefficients, including the prototype book's float32 rounding.
    z = maps[:, :, :D].astype(np.complex128)
    z.imag = maps[:, :, D:]
    a, b = np.split(z[..., :-1], 2, axis=-1)
    return np.concatenate((a-1j*b, a+1j*b), axis=-1)/2, z[..., -1]


def corrected(endpoint, affine):
    B, M, mean, target, original, background, centered = endpoint
    w, offset = affine
    bias = target - offset - (w @ mean[..., None])[..., 0]
    wh = adj(w)
    cross = B @ wh
    change = w @ M @ wh - cross - adj(cross) + bias[..., None]*bias[..., None, :].conj()
    change = change.reshape(len(w), K, 2, D, D)
    result = np.broadcast_to(original, (len(w), *original.shape)).copy()
    for l in range(centered.shape[1]):
        block = slice(l*N, (l+1)*N)
        local = slice((l%2)*N, (l%2+1)*N)
        error = centered[:, l] + change[:, :, l//2, local, local]
        result[:, :, block, block] = background[:, l] + error
    return result

"""Independent algebra and population checks for the TSP working draft. NumPy only."""
from fractions import Fraction as F
import json
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
ATOL = 3e-11


def adj(a):
    return a.conj().T


def right(a, b):
    """a @ inv(b), using a solve."""
    return np.linalg.solve(b.T, a.T).T


def aug(c, p):
    return np.block([[c, p], [p.conj(), c.conj()]])


def realify(a):
    return np.vstack((a.real, a.imag))


def matched(cov, pseudo, h, noise):
    """All channels estimated. Return the doubled filter, attained MSE and Schur gain."""
    a = aug(cov, pseudo)
    g = aug(h, np.zeros_like(h))
    n = aug(noise, np.zeros_like(noise))
    m = g @ a @ adj(g) + n
    f = right(a @ adj(g), m)
    risk = np.trace(a - f @ g @ a).real / 2
    cy = h @ cov @ adj(h) + noise
    p = h @ pseudo @ h.T
    b = right(cov @ adj(h), cy)
    s = cy.conj() - adj(p) @ np.linalg.solve(cy, p)
    q = pseudo @ h.T - b @ p
    gain = np.trace(right(q, s) @ adj(q)).real
    assert np.linalg.eigvalsh(a).min() >= -ATOL
    assert min(np.linalg.eigvalsh(m).min(), np.linalg.eigvalsh(s).min()) > 0
    assert abs(np.trace(cov - b @ h @ cov).real - risk - gain) < ATOL
    return f, risk, gain, m


def loss(f, cov, pseudo, h, noise):
    g = aug(h, np.zeros_like(h))
    d = np.eye(2 * len(cov)) - f @ g
    n = aug(noise, np.zeros_like(noise))
    return np.trace(d @ aug(cov, pseudo) @ adj(d) + f @ n @ adj(f)).real / 2


def gain(a, t):
    """Two users, unit channel variances, unit receiver noise, unrotated test pilot."""
    return (5 * (a*a + t*t) - 8*a*t) / (3 * (9 - (a+t)**2))


def slope(a, t):
    return 6 * (5*t - 4*a + a**3 - a*t*t) / (9 - (a+t)**2)**2


def stationary(a):
    return 2*a*(4-a*a) / (5 + np.sqrt(25 - 4*a*a*(4-a*a)))


def box_solution(lo, hi):
    """Exact minimizer on a rectangle within [-.75,.75]^2. Vectorized over rows."""
    assert np.all(lo <= hi) and np.all(lo >= -.75) and np.all(hi <= .75)
    candidates = []
    for edge in (lo, hi):
        for i in (0, 1):
            t = np.clip(stationary(edge[..., i]), lo[..., 1-i], hi[..., 1-i])
            candidates.append(np.stack((edge[..., i], t) if i == 0 else (t, edge[..., i]), axis=-1))
    candidates = np.stack(candidates, axis=-2)
    ix = np.argmin(gain(candidates[..., 0], candidates[..., 1]), axis=-1)
    point = np.take_along_axis(candidates, ix[..., None, None], axis=-2)[..., 0, :]
    return np.where(np.all((lo <= 0) & (hi >= 0), axis=-1)[..., None], 0., point)


def tangent_gain(c, truth):
    a, t = c[..., 0], c[..., 1]
    return gain(a, t) + slope(t, a)*(truth[..., 0]-a) + slope(a, t)*(truth[..., 1]-t)


def check_counterexample(rng):
    a = F(1, 2)
    for t, val in [(F(1, 4), F(1, 45)), (F(3, 8), F(29, 1581)), (a, F(1, 48))]:
        assert gain(a, t) == val
    for j in range(65):
        t = F(1, 4) + F(j, 256)
        n, d = 5*(a*a+t*t)-8*a*t, 3*(9-(a+t)**2)
        assert ((10*t-8*a)*d+6*n*(a+t))/(d*d) == slope(a, t)
    t0 = (10-np.sqrt(85))/2
    assert .25 < t0 < .5 and abs(slope(.5, t0)) < 1e-14
    cov, h, noise = np.eye(2), np.ones((1, 2)), np.eye(1)
    f, r, g, _ = matched(cov, np.diag([-.5, -t0]), h, noise)
    for t in np.linspace(.25, .5, 65):
        p = np.diag([-.5, -t])
        assert abs(loss(f, cov, p, h, noise)-r) < ATOL
        assert abs(matched(cov, p, h, noise)[2]-gain(.5, t)) < ATOL
    assert abs(matched(cov, np.array([[0, 1], [1, 0]]), h, noise)[2]-2/15) < ATOL
    bounds = np.sort(rng.uniform(-.75, .75, size=(2, 1024, 2)), axis=0)
    lo, hi = bounds
    c = box_solution(lo, hi)
    assert np.all((lo <= c) & (c <= hi))
    worst = np.minimum.reduce([tangent_gain(c, np.stack((x[:, 0], y[:, 1]), axis=1))
                               for x in bounds for y in bounds])
    err = np.max(np.abs(worst - gain(*c.T)))
    assert err < ATOL
    for ci, truth in zip(c[:32], hi[:32]):
        w = matched(cov, np.diag(ci), h, noise)[0]
        assert abs(4/3-loss(w, cov, np.diag(truth), h, noise)-tangent_gain(ci, truth)) < ATOL
    return dict(t_star=t0, guaranteed_gain=g, minimax_mse=r, endpoint_rule_guarantee=tangent_gain(
        np.array([-.5, -.25]), np.array([-.5, -.5])), box_cases=len(c), max_box_gap=err)


def check_arrays(rng):
    def z(shape):
        return (rng.normal(size=shape) + 1j*rng.normal(size=shape))/np.sqrt(2)
    errors = []
    for rep in range(96):
        k, n = 2+rep % 4, 2+rep % 3
        ell = np.zeros((k*n, k), complex)
        h = np.zeros((n, k*n), complex)
        diffuse = np.zeros((k*n, k*n), complex)
        for i in range(k):
            block = slice(i*n, (i+1)*n)
            ell[block, i] = z(n)
            h[:, block] = z(1)[0]*np.eye(n)
            d = z((n, n))
            diffuse[block, block] = d @ adj(d) / n
        mu = rng.uniform(.1, .95, k)
        v = 1 - mu**2
        cov = ell @ np.diag(v) @ adj(ell) + diffuse
        d = z((n, n))
        noise = .3*np.eye(n) + d @ adj(d) / n
        p1, p2 = [ell @ np.diag(rng.uniform(-v, v)) @ ell.T for _ in range(2)]
        f1, r1, g1, m1 = matched(cov, p1, h, noise)
        f2, r2, g2, _ = matched(cov, p2, h, noise)
        a1, a2 = aug(cov, p1), aug(cov, p2)
        ga = aug(h, np.zeros_like(h))
        u = (np.eye(2*k*n)-f2 @ ga) @ (a1-a2) @ adj(ga)
        excess = loss(f2, cov, p1, h, noise) - r1
        assert excess > 0
        errors += [abs(excess - np.trace(right(u, m1) @ adj(u)).real/2),
                   abs(r1-loss(f1, cov, p1, h, noise)), abs(r1+g1-r2-g2)]
        assert matched(cov, .5*(p1+p2), h, noise)[2] < .5*(g1+g2)
        assert matched(cov, -.5*p1, h, noise)[2] < g1
    assert max(errors) < ATOL
    return dict(cases=96, max_abs_error=max(errors))


def check_codes(rng):
    cond, initial = [], []
    for k in range(1, 33):
        j = (k+1)//2
        r = np.arange(j)[:, None]
        q = np.arange(k)[None, :]//2
        angle = np.pi*r*q/j + np.pi/4*(np.arange(k) % 2)
        initial.append(np.linalg.cond(realify(np.exp(1j*angle))))
        b = (-1.)**(r*q) * np.exp(1j*angle)
        a, d = realify(b), realify(b**2)
        assert np.linalg.matrix_rank(a) == np.linalg.matrix_rank(d) == k
        assert np.max(np.abs(d.T @ d - j*np.eye(k))) < ATOL
        cond.append(np.linalg.cond(a))
        m = rng.uniform(.15, .95, k)
        c = rng.uniform(m*m-1, 1-m*m)
        for x, u in [(a, m), (d, c)]:
            assert np.linalg.norm(np.linalg.lstsq(x, x@u, rcond=None)[0]-u) < ATOL
    return dict(users_1_through_32='passed', mean_condition_K32=cond[-1],
                max_mean_condition=max(cond), unsigned_mean_condition_K32=initial[-1])


def check_grouping():
    """Compare every partition against the exact stacked risk at a fixed topology."""
    m = np.array([.2, .3, .4, .5, .55, .6])
    c = np.array([-.60, -.54, -.48, -.22, -.16, -.10])
    prior = np.array([-.53, -.55, -.45, -.25, -.19, -.11])
    k = len(c)
    h, cov, noise = np.ones((1, k)), np.eye(k), np.eye(1)
    cy = k+1
    s = cy-c.sum()**2/cy
    _, r, oracle, _ = matched(cov, np.diag(c), h, noise)
    assert max(abs(c)) < min(1-m**2)

    def partitions(n):
        if n == 1:
            yield [[0]]
            return
        for groups in partitions(n-1):
            yield groups + [[n-1]]
            for idx, part in enumerate(groups):
                yield groups[:idx] + [part+[n-1]] + groups[idx+1:]

    checks = {i: [] for i in range(1, k+1)}
    for parts in partitions(k):
        z = np.zeros((k,k))
        for group in parts:
            z[np.ix_(group,group)] = 1/len(group)
        fitted = z @ c
        f, _, g, _ = matched(cov, np.diag(fitted), h, noise)
        gap = np.linalg.norm(c-fitted)**2/s
        assert abs(oracle - g - gap) < ATOL
        assert abs(loss(f, cov, np.diag(c), h, noise) - r - gap) < ATOL
        contiguous = all(max(q)-min(q)+1 == len(q) for q in parts)
        checks[len(parts)].append((np.linalg.norm(c-fitted), np.linalg.norm(prior-z@prior), contiguous))
    result = []
    for groups, cases in checks.items():
        best = min(a for a,_,_ in cases)
        assert abs(best - min(a for a,_,ordered in cases if ordered)) < ATOL
        chosen = min(cases, key=lambda x:x[1])[0]
        assert chosen <= best+2*np.linalg.norm(c-prior)+ATOL
        result.append(dict(groups=groups, designs=(groups+1)//2, partitions=len(cases),
                           gain=float(oracle-best**2/s), pooling_cost=float(best**2/s)))
    assert sum(x["partitions"] for x in result) == 203
    return result


def check_unknown_means():
    """Enumerate all samples of an asymmetric two-link mixture, without Gaussian noise."""
    # Link 1 has a phase pair, link 2 a real sign. Both have a nonzero mean.
    u = np.array([.5+1j*np.sqrt(.75), .5-1j*np.sqrt(.75)])
    a = .8*np.exp(.37j)
    points = (u[:,None]+a*np.array([1.,-1.])).ravel()
    probs = np.array([.4,.1,.4,.1])
    mu = probs @ points
    centered = points-mu
    p = probs @ centered**2
    cy = probs @ abs(centered)**2
    var = probs @ abs(centered**2-p)**2
    ms, cs = np.array([.5,.6]), np.array([-.75,.64])
    vs = 1-ms**2
    f = -vs**2-cs**2+2*ms**2*(vs+cs)
    assert abs(var - 2*cy**2 - np.array([1.,abs(a)**4]) @ f) < ATOL
    errors = []
    for m in range(2, 8):
        ix = np.indices((4,)*m).reshape(m,-1)
        weight = np.prod(probs[ix], axis=0)
        sample = points[ix]
        mean = sample.mean(axis=0)
        p_hat = ((sample-mean)**2).sum(axis=0)/(m-1)
        errors.extend([abs(weight @ p_hat-p), abs(weight @ abs(mean-mu)**2 - cy/m),
                       abs(m*(weight @ abs(p_hat-p)**2)-var-2*cy**2/(m-1))])
    assert max(errors) < ATOL
    return dict(blocks='2-7', max_abs_error=float(max(errors)))


def check_anchors():
    # Enumerate 2^8 states of independent symmetric two-point phase factors.
    from itertools import product
    k, l = 2, 2
    angles = np.array([.22, .58, .37, .44, .36, .14, .63, .28])
    bits = np.array(list(product([-1, 1], repeat=8)))
    t = bits * angles
    u = np.exp(1j*(t[:, :k, None]-t[:, None, k:k+l]+t[:, k+l:].reshape(-1,k,l))).reshape(-1,4)
    m = u.mean(axis=0).real
    g, p = u.T @ u.conj()/len(u), u.T @ u/len(u)
    e = 0.
    for i, j in product(range(4), repeat=2):
        fields = {i//2, 2+i%2, 4+i}
        other = {j//2, 2+j%2, 4+j}
        common = list(fields & other)
        ordinary = np.prod(np.cos(angles[list(fields ^ other)]))
        comp = ordinary * np.prod(np.cos(2*angles[common]))
        e = max(e, abs(g[i,j]-ordinary), abs(p[i,j]-comp))
    # Transfer from one pair to another with unequal means at a shared AP.
    theta = np.array([.41, .32, .51, .67])
    a = np.array(list(product([-1, 1], repeat=4))) * theta
    paths = np.exp(1j*(a[:,1:]-a[:,:1]))
    means = paths.mean(axis=0).real
    for matrix in [paths.T @ paths, paths.T @ paths.conj()]:
        e = max(e, abs(matrix[0,2] - matrix[0,1]*means[2]/means[1])/len(paths))
    assert e < ATOL
    # Compare joint and diagonal-only estimators on simultaneous AP pilots.
    cy = g - np.outer(m, m) + .1*np.eye(4)
    py = p - np.outer(m, m)
    h = np.array([[1, 0, 1, 0], [0, 1, 0, 1]])
    n = .2*np.eye(2)
    _, r, _, _ = matched(cy, py, h, n)
    w = matched(np.diag(cy.diagonal()), np.diag(py.diagonal()), h, n)[0]
    bad = loss(w, cy, py, h, n)
    assert r < bad
    return dict(states=len(u), max_abs_error=e, joint_sum_mse=r, marginal_only_sum_mse=bad)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    rng = np.random.default_rng(411)
    result = dict(counterexample=check_counterexample(rng), arrays=check_arrays(rng),
                  phase_codes=check_codes(rng), anchors=check_anchors(), unknown_means=check_unknown_means(),
                  grouping=check_grouping())
    data = json.dumps(result, indent=2, allow_nan=False)
    (OUT / "checks.json").write_text(data + "\n", encoding="utf-8")
    print(data)

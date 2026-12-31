"""Exact ordinary-pilot monitor checks. NumPy only, no files written.

Run python -B astra_monitor.py. The optional flags --first and --count select
layout IDs. The default 64 through 95 are historical design checks.
"""
import argparse
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import numpy as np
from oscillator import LOOPS
from temporal import ALPHA, B, K, L, N, NOISE, Q, REF, TAU, layout


NOM_SHARED = .25**2 + .30**2
NOM_PRIVATE = .10**2
MAX_SCALE2 = .5/.30**2


def projection(ell, diffuse, groups, noise=NOISE):
    """Return q[pilot,AP,antenna] for a real coherent projection."""
    assert groups.shape == (TAU, Q)
    np.testing.assert_array_equal(np.sort(groups.ravel()), np.arange(K))
    b = ell[groups].sum(axis=1)
    power = np.sum(abs(b)**2, axis=-1)
    nuisance = noise + diffuse[groups].sum(axis=1)
    assert noise > 0 and np.all(diffuse >= 0)
    normalizer = np.sum(power/(power+nuisance))
    if normalizer <= 0:
        raise ValueError("No coherent group signature")
    return b/((power+nuisance)*normalizer)[..., None]


def score(y, q):
    """Input ordinary pilot observations [time, pilot, AP, antenna]."""
    assert y.ndim == 4 and y.shape[1:] == q.shape
    return float(np.einsum("tpla,pla->t", y, q.conj()).real.mean())


def scalar_refit(z):
    """Shared variance multiplier under the homogeneous nominal approximation."""
    if not np.isfinite(z):
        raise ValueError("Nonfinite monitor")
    lo = np.exp(-.5*(NOM_PRIVATE+NOM_SHARED*MAX_SCALE2))
    hi = np.exp(-.5*NOM_PRIVATE)
    x = (-2*np.log(np.clip(z, lo, hi))-NOM_PRIVATE)/NOM_SHARED
    return float(np.clip(x, 0., MAX_SCALE2))


def direct_phase_cov(c, m, u, a, private):
    """Independent check using the ordinary and complementary double sums."""
    mu = (c*m).ravel()
    users, aps = np.divmod(np.arange(K*L), L)
    value = 0.
    for edge, (k, l) in enumerate(zip(users, aps)):
        d = (users == k)*u[k]+(aps == l)*a[l]
        d[edge] += private[k, l]
        partners = np.expm1(d)*mu.conj()+np.expm1(-d)*mu
        value += .5*(mu[edge]*partners.sum()).real
    return value


def moments(net, scale=1., length=32, direct=False):
    """Offline analytical oracle, never used for the monitor or refit."""
    groups = net.ue[::L//B]
    q = projection(net.ell, net.diff, groups)
    pilot = np.argsort(groups.ravel())//Q
    q2 = np.sum(abs(q)**2, axis=-1)
    c = (net.ell*q[pilot].conj()).sum(-1)
    np.testing.assert_allclose(c.sum(), 1., atol=1e-13)
    vu, va, ve = net.variances
    vu, va = vu*scale**2, va*scale**2
    variance = vu[:, None]+va+ve
    m = np.exp(-variance/2)
    x, y = m*c.real, m*c.imag
    coherent = (m[..., None]*net.ell)[groups].sum(1)
    np.testing.assert_allclose(score(coherent[None], q), x.sum(), atol=1e-13)

    def covariance(d):
        # The local predictor stores only the first ten lags. Extend with the
        # full state matrix for every lag in the monitoring history.
        ku, ka = [(np.linalg.matrix_power(mat, d)@cov)[0, 0]/cov[0, 0]
                  for mat, _, cov, _ in LOOPS]
        u, a, private = vu*ku, va*ka, ve*REF[2]**d
        diag = u[:, None]+a+private

        def grouped(z, fun):
            user = (z.sum(1)**2*fun(u)).sum()
            ap = (z.sum(0)**2*fun(a)).sum()
            correction = (z*z*(fun(diag)-fun(u)[:, None]-fun(a))).sum()
            return user+ap+correction

        phase = grouped(x, lambda v: 2*np.sinh(v/2)**2)+grouped(y, np.sinh)
        if direct and d in (0, 1, length//2, length-1):
            check = direct_phase_cov(c, m, u, a, private)
            np.testing.assert_allclose(phase, check, rtol=2e-12, atol=1e-14)
        diffuse = (q2[pilot]*net.diff*ALPHA**d*np.exp(diag-variance)).sum()
        thermal = NOISE*q2.sum() if d == 0 else 0.
        return phase+.5*(diffuse+thermal)

    gamma = np.array([covariance(d) for d in range(length)])
    var = (length*gamma[0]+2*np.arange(length-1, 0, -1)@gamma[1:])/length**2
    cov = gamma[abs(np.subtract.outer(np.arange(length), np.arange(length)))]
    np.testing.assert_allclose(var, cov.mean(), rtol=1e-13)
    assert np.linalg.eigvalsh(cov).min() > -1e-14 and var > 0
    return np.array([x.sum(), np.sqrt(gamma[0]), np.sqrt(var), gamma[0]/var,
                     length*var/gamma[0], (c.real < 0).mean(),
                     c.real[c.real < 0].sum(), scalar_refit(x.sum())])


def verify_stream(seed):
    """Compare the deployed statistics with independent historical calculations."""
    import stream
    net = layout(seed)
    _, pilots, _ = stream.physical(net, seed, "steady", record=False)
    groups = net.ue[::L//B]
    q = projection(net.ell, net.diff, groups)
    z, jump = stream.monitor(net.ell, net.diff, net.ue, pilots)
    windows = pilots[:-32].reshape(-1, 32, TAU, L, N)
    assert len(windows) == 15
    ref = np.array([score(window, q) for window in windows])
    delta = net.diff[groups].sum(1)
    power = N*net.power[groups].sum(1)
    norm = power+N*NOISE
    expected = []
    for window in windows:
        inc = np.zeros_like(delta)
        for t in range(1, 32):
            inc += (abs(window[t]-window[t-1])**2).sum(-1)/62
        excess = inc-N*(NOISE+(1-ALPHA)*delta)
        expected.append((excess/norm).sum()/(power/norm).sum())
    gap = max(abs(scalar_refit(t)-stream.scaled(t)) for t in np.linspace(-1, 2, 1000))
    errors = abs(z-ref).max(), abs(jump-np.array(expected)).max(), gap
    assert max(errors) < 1.e-12
    print("Maximum errors for stream score, jump and scalar multiplier", *errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=int, default=64)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--check-stream", action="store_true")
    args = parser.parse_args()
    assert args.count > 0 and args.first >= 0
    if args.check_stream:
        verify_stream(args.first)
    for x in (0., .0625, 1., 4., MAX_SCALE2):
        z = np.exp(-.5*(NOM_PRIVATE+NOM_SHARED*x))
        np.testing.assert_allclose(scalar_refit(z), x, atol=1e-13)
    np.testing.assert_allclose([scalar_refit(1.1), scalar_refit(-.5)], [0., MAX_SCALE2])
    names = ("score mean", "single-block SD", "32-block SD", "effective blocks",
             "variance inflation", "negative fraction", "negative signed mass",
             "scalar multiplier at mean")
    for scale in (.25, 1., 2.):
        values = np.array([moments(layout(seed), scale,
                                   direct=(seed == args.first and scale == 1.))
                           for seed in range(args.first, args.first+args.count)])
        print(f"UE/AP scale {scale:g}, layouts {args.first} to {args.first+args.count-1}")
        print(f"{'quantity':<27} {'minimum':>12} {'mean':>12} {'maximum':>12}")
        for name, vec in zip(names, values.T):
            print(f"{name:<27} {vec.min():12.8f} {vec.mean():12.8f} {vec.max():12.8f}")
    print("All checks passed.")


if __name__ == "__main__":
    main()

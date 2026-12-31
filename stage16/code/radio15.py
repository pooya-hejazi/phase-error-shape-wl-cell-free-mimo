"""Stage 16. Timed pilot-only receiver with corrected AP residual blocks."""
from types import FunctionType
import continuous11 as c
from continuous11 import (np, T, FIRST, TAU, L, N, K, W, WIDTH, ALPHA, NOISE, tick,
                          COMPONENTS, SETUP, NAMES, real_maps, lift, apply, metric, signed)
from stream7 import geometry
import residual16 as residual

SMOKE = 1599900
CHANGED = range(1600000, 1600096)
QUIET = range(1600096, 1600112)
SEEDS = range(CHANGED.start, QUIET.stop)


def schedules(seed):
    if seed != SMOKE and seed not in SEEDS:
        raise ValueError("Unexpected stage 16 radio seed")
    order, onsets, scale, speed = c.schedules(seed)
    if seed in QUIET:
        order = np.array(["base"] * 6)
        scale.fill(1.)
        speed.fill(1)
    return order, onsets, scale, speed


blocks = FunctionType(c.blocks.__code__, dict(vars(c), schedules=schedules))


def inputs(seed):
    """Release i supplies pilots[i] for payload i+1, in the nominal bin layout."""
    schedules(seed)
    net = c.layout(seed)
    panel = c.serving(net)[0].ravel()
    indices = np.unique((panel[:, None] // (L // c.B))*L + net.ap[panel])
    pilots = np.empty((T-1, TAU, L, N), dtype=np.complex128)
    for start, batch, _ in blocks(net, seed):
        rows = pilots[start:start+len(batch)]
        rows[:] = batch[:len(rows)]
    return pilots, indices


class Summary(c.Summary):
    def __init__(self, net, indices):
        _, _, diff, los, power, q = geometry(net.ell, net.diff, net.ue)
        floor = NOISE + (1-ALPHA)*diff.ravel()
        p = los.ravel() + ALPHA*diff.ravel()
        w = p / (floor + .1*p)**2
        score = p*w
        self.selected = sel = indices[np.lexsort((indices, -score[indices]))[:64]]
        den = score[sel].sum()
        self.w = w[sel] / (2*N*den)
        self.bias = (floor[sel]*w[sel]).sum() / den
        norm = (power/(power+diff+NOISE)).ravel()[sel].sum()
        self.q = (q.reshape(-1, N)[sel]/norm).conj()
        self.reset()

    def local(self, t, older, latest):
        if (t-FIRST) % 2 and self.age > 16:
            return None, None
        y = latest.reshape(-1, N)[self.selected]
        d = y - older.reshape(-1, N)[self.selected]
        energy = (d.real*d.real + d.imag*d.imag).sum(-1)
        return self.w @ energy, np.einsum("bn,bn->", self.q, y).real

    def merge(self, j, z):
        if j is None:
            self.age += 1
            return "hold", 0.
        return super().merge(j, z)


class Profile(c.Setup):
    def __init__(self, net):
        start = tick()
        self.serve = c.serving(net)
        r = self.serve[0].ravel()
        local = (r[:, None] // (L // c.B))*L + net.ap[r]
        self.loc = local[:, None, :] + TAU*L*np.arange(2, -1, -1)[None, :, None]
        indices = np.unique(local)
        self.bins = int(indices.size)
        self.aps = int(np.unique(self.serve[2]).size)
        route = tick()
        basis = c.spatial(net, self.serve)
        self.nom = real_maps(basis, c.BASE[None])[0]
        nominal_map = tick()
        spatial = residual.geometry(net, self.serve)
        low = residual.endpoint(spatial, 1)
        self.v0 = residual.corrected(low, residual.affine(self.nom[None]))[0]
        self.delta = None  # The inherited nominal kernel never blends.
        base = tick()
        self.gate = Summary(net, indices)
        self.z = np.zeros(8)
        gate = tick()
        high = residual.endpoint(spatial, 4)
        delta = tick()
        self.fast = real_maps(basis, c.clock_cov()[None])[0]
        clock_map = tick()
        self.clock_v = residual.corrected(low, residual.affine(self.fast[None]))[0]
        clock = tick()
        self.book = np.empty((32, *self.nom.shape), np.float32)
        a = tick()
        self.book_v = np.empty((32, *self.v0.shape), complex)
        self.book_delta = np.empty_like(self.book_v)
        subtotal = tick()-a
        levels, residual_levels = [], []
        for i in range(0, 32, 4):
            batch = slice(i, i+4)
            self.book[batch] = real_maps(basis, lift(c.CENTERS[batch]))
            a = tick()
            affine = residual.affine(self.book[batch])
            self.book_v[batch] = residual.corrected(low, affine)
            self.book_delta[batch] = residual.corrected(high, affine) - self.book_v[batch]
            end = tick()
            subtotal += end-a
            if i+4 in (4, 8, 16, 32):
                levels.append(end-clock)
                residual_levels.append(subtotal)
        # Only the largest prefix is charged in full. Earlier levels mark readiness.
        self.costs = np.array([route-start, gate-base, base-route, delta-gate,
                               clock-delta, 0, *levels], dtype=np.int64)
        # These subtotals include endpoint preparation and are already in costs.
        self.residual_ns = np.array([base-nominal_map, delta-gate, clock-clock_map,
                                     *residual_levels], dtype=np.int64)
        assert len(self.costs) == len(SETUP)

    def clock(self, x):
        return metric(apply(self.fast, x), self.clock_v, None, 0.)

    def compressed(self, x, weight, n):
        index = c.INDEX[:n]
        j = (index[:, :8] @ self.z + index[:, 8]).argmax()
        est = apply(self.book[j], x).astype(np.complex128)
        return metric(est, self.book_v[j], self.book_delta[j], weight)


def trace(seed):
    order, onsets, _, _ = schedules(seed)
    net = c.layout(seed)
    s = Profile(net)
    features = np.zeros((T, 2))
    sampled = np.zeros(T, bool)
    ns = np.zeros((T, len(COMPONENTS)), np.int64)
    vals = np.zeros((T, len(NAMES)))
    acts = np.zeros((T, 3), np.uint8)
    pilots = np.empty((W+3, TAU, L, N), complex)
    for start, y, truth in blocks(net, seed):
        pilots[3:] = y
        for j in range(W):
            i = j + start
            if i < FIRST:
                continue
            window = pilots[j:j+3]
            a = tick()
            x, nom = s.nominal(window)
            b = tick()
            energy, z = s.gate.local(i, window[1], window[2])
            d = tick()
            branch, weight = s.gate.merge(energy, z)
            e = tick()
            s.update(branch)
            f = tick()
            ns[i, :5] = d-b, b-a, 0, e-d, f-e
            if energy is not None:
                sampled[i] = True
                features[i] = s.gate.j, z
            active=s.gate.age==0
            clock=branch=="clock"
            history=branch in ("active","return")
            track=s.gate.age<=16
            acts[i]=active,clock,track
            data=truth[j].transpose(1,2,0)[s.serve[2]].reshape(K,WIDTH,K)
            vals[i]=signed(data,nom)
            if clock:
                a = tick()
                alt = s.clock(x)
                ns[i, 5] = tick()-a
                vals[i, 1] = signed(data, alt)
            if history:
                # Rotate candidate order to spread cache effects across prefix sizes.
                for k in range(4):
                    m = (seed+i+k) % 4
                    n = 4 << m
                    a = tick()
                    alt = s.compressed(x, weight, n)
                    ns[i, 10+m] = tick()-a
                    vals[i, 7+m] = signed(data, alt)
        pilots[:3]=pilots[-3:]
    assert np.isfinite(vals).all() and np.isfinite(features).all()
    assert np.array_equal(ns[:, 5] > 0, acts[:, 1])
    assert ((ns[:, 10:] > 0) == (ns[:, 10:11] > 0)).all()
    return dict(seed=seed, aps=s.aps, bins=s.bins, setup=s.costs, residual_ns=s.residual_ns, ns=ns, flags=acts,
                payload=vals, order=order, onsets=onsets, selected=s.gate.selected,
                features=features, sampled=sampled)

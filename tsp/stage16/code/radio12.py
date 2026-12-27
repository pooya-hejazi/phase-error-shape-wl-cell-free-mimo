"""Serving-AP detector, with the frozen receiver and one continuous radio path."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from types import FunctionType
import continuous11 as c
from continuous11 import np, T, FIRST, TAU, L, N, ALPHA, NOISE, tick
from stream7 import geometry

SMOKE = 1199900
CHANGED = range(1200000, 1200080)
QUIET = range(1200080, 1200096)
SEEDS = range(CHANGED.start, QUIET.stop)


def schedules(seed):
    if seed != SMOKE and seed not in SEEDS:
        raise ValueError("Unexpected stage 12 radio seed")
    order, onsets, scale, speed = c.schedules(seed)
    if seed in QUIET:
        order = np.array(["base"] * 6)
        scale.fill(1.)
        speed.fill(1)
    return order, onsets, scale, speed


# Bind the two frozen loops to private namespaces so concurrent traces never patch c.
blocks = FunctionType(c.blocks.__code__, dict(vars(c), schedules=schedules))


class Summary(c.Summary):
    def __init__(self, net, serving_aps):
        self.ap = ap = np.unique(serving_aps)
        _, _, diff, los, power, q = geometry(net.ell, net.diff, net.ue)
        floor = NOISE + (1-ALPHA) * diff[:, ap]
        p = los[:, ap] + ALPHA * diff[:, ap]
        w = p / (floor + .1*p)**2
        den = (p*w).sum()
        self.w = w / (2*N*den)
        self.bias = (floor*w).sum() / den
        norm = (power[:, ap] / (power[:, ap] + diff[:, ap] + NOISE)).sum()
        self.q = (q[:, ap] / norm).conj()
        self.reset()

    def local(self, older, latest):
        # Row t-1 carries the two sums available for payload t, sorted by AP.
        out = self.summary[self.row]
        self.row += 1
        y = latest[:, self.ap]
        d = y - older[:, self.ap]
        x = (d.real*d.real + d.imag*d.imag).sum(-1)
        out[:, 0] = (self.w*x).sum(0)
        out[:, 1] = np.einsum("pan,pan->a", self.q, y).real
        return (out,)

    def merge(self, packed):
        return super().merge(packed[:, 0], packed[:, 1])


class Profile(c.Profile):
    def __init__(self, net):
        super().__init__(net)
        start = tick()
        self.gate = Summary(net, self.serve[2])
        self.costs[c.SETUP.index("gate")] = tick() - start
        assert self.aps == len(self.gate.ap)
        self.gate.summary = np.zeros((T-1, self.aps, 2), dtype="<f8")
        self.gate.row = FIRST-1

        # Independent flat gate from monitor_probe.py, outside the service budget.
        mask = np.zeros((TAU, L))
        mask[:, np.unique(net.ap[self.serve[0].ravel()])] = 1
        _, _, diff, los, power, q = geometry(net.ell, net.diff, net.ue)
        floor = NOISE + (1-ALPHA)*diff
        p = los + ALPHA*diff
        w = p / (floor + .1*p)**2
        den = (p*w*mask).sum()
        self.raw.w = (w*mask / (2*N*den)).ravel()
        self.raw.bias = (floor*w*mask).sum() / den
        self.raw.q = (q*mask[..., None] / (power*mask/(power+diff+NOISE)).sum()).ravel()


def trace(seed):
    schedules(seed)
    gate = None

    def profile(net):
        nonlocal gate
        receiver = Profile(net)
        gate = receiver.gate
        return receiver

    env = dict(vars(c), Profile=profile, schedules=schedules, blocks=blocks)
    run = FunctionType(c.trace.__code__, env)
    result = run(seed, seed == SMOKE)
    assert gate.row == T-1 and not gate.summary[:2].any()
    assert gate.summary.flags.c_contiguous and np.isfinite(gate.summary).all()
    result["summary"] = gate.summary
    return result


def check_smoke(result):
    """Reconstruct every transmitted row before reading the next pilot."""
    net = c.layout(SMOKE)
    receiver = Profile(net)
    gate = receiver.raw
    ap = np.unique(receiver.serve[2])
    summary = result["summary"]
    assert summary.shape == (T-1, len(ap), 2) and summary.dtype.str == "<f8"
    expected = np.zeros_like(summary)
    flags = np.zeros_like(result["flags"])
    w = gate.w.reshape(TAU, L)
    q = gate.q.reshape(TAU, L, N).conj()
    for start, batch, _ in c.blocks(net, SMOKE):
        for offset, pilot in enumerate(batch):
            t = start + offset + 1
            if t == T:
                break
            if t >= FIRST:
                energy = (abs(pilot - previous)**2).sum(-1)
                expected[t-1, :, 0] = (energy*w).sum(0)[ap]
                expected[t-1, :, 1] = (pilot*q).real.sum((0, 2))[ap]
                action, _ = gate.step(previous, pilot)
                flags[t] = gate.age == 0, action == "clock", gate.age <= 16
            previous = pilot
    np.testing.assert_allclose(summary, expected, rtol=1.e-12, atol=1.e-14)
    np.testing.assert_array_equal(result["flags"], flags)


if __name__ == "__main__":
    import sys
    if not __debug__ or sys.argv[1:] != ["smoke"]:
        raise SystemExit("Run with assertions enabled and argument smoke")
    start = tick()
    result = trace(SMOKE)
    print("seconds", (tick()-start)*1.e-9, "summary", result["summary"].shape,
          "flags", result["flags"].sum(0), "median us",
          np.median(result["ns"][FIRST:, :5], axis=0)*.001)
    check_smoke(result)

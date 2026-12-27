"""Compare all deployed maps and smoke payloads to the exploratory residual audit."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import radio15 as r
from radio15 import np, FIRST, K, WIDTH, W, SMOKE
from residual import matrices, decoder


def test_receiver16():
    net = r.c.layout(SMOKE)
    old = r.c.Profile(net)
    mats = matrices(net, old)
    new = r.Profile(net)
    for name in ("loc", "nom", "fast", "book"):
        np.testing.assert_array_equal(getattr(new, name), getattr(old, name))
    for got, want in ((new.v0, mats[0][0]), (new.clock_v, mats[0][1]),
                      (new.book_v, mats[0][2:]), (new.book_delta, mats[1][2:])):
        np.testing.assert_allclose(got, want, atol=1e-10, rtol=1e-12)

    trace = r.trace(SMOKE)
    costs, subtotals = trace["setup"], trace["residual_ns"]
    assert costs[5] == 0 and (costs[[0, 1]] > 0).all()
    assert (subtotals > 0).all() and (subtotals <= costs[[2, 3, 4, 6, 7, 8, 9]]).all()
    assert subtotals[1] == costs[3] and (np.diff(subtotals[3:]) > 0).all()
    assert (np.diff(costs[6:]) > np.diff(subtotals[3:])).all()
    ns = trace["ns"]
    assert not ns[:, [2, 6, 7, 8, 9]].any() and not ns[:FIRST].any()
    assert (ns[FIRST:, 1] > 0).all()
    pilots = np.empty((W+FIRST, r.TAU, r.L, r.N), complex)
    expected = np.zeros_like(trace["payload"])
    for start, y, truth in r.blocks(net, SMOKE):
        pilots[FIRST:] = y
        for j in range(W):
            t = start+j
            if t < FIRST:
                continue
            window = pilots[j:j+FIRST]
            x, _ = old.nominal(window)
            branch, weight = new.gate.merge(*new.gate.local(t, window[1], window[2]))
            old.update(branch)
            data = truth[j].transpose(1, 2, 0)[old.serve[2]].reshape(K, WIDTH, K)
            expected[t] = r.signed(data, decoder(mats, 0, old.nom, x, 0.))
            assert (ns[t, 5] > 0) == (branch == "clock")
            assert ((ns[t, 10:] > 0) == (branch in ("active", "return"))).all()
            if branch == "clock":
                expected[t, 1] = r.signed(data, decoder(mats, 1, old.fast, x, 0.))
            elif branch in ("active", "return"):
                for m, n in enumerate((4, 8, 16, 32)):
                    idx = r.c.INDEX[:n]
                    p = (idx[:, :8] @ old.z + idx[:, 8]).argmax()
                    alt = decoder(mats, p+2, old.book[p], x, weight)
                    expected[t, 7+m] = r.signed(data, alt)
        pilots[:FIRST] = pilots[-FIRST:]
    np.testing.assert_allclose(trace["payload"], expected, atol=1e-10, rtol=0.)
    print("Smoke maximum absolute score error", abs(trace["payload"]-expected).max())
    print("Clock and history targets", (ns[:, [5, 10]] > 0).sum(0))


if __name__ == "__main__":
    assert __debug__
    test_receiver16()

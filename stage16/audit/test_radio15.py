"""Independent prefix replay of the central monitor, development geometry only."""
from io import BytesIO
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import radio15 as r
import service9
from radio15 import np, FIRST, T, N, ALPHA, NOISE, SMOKE
from stream7 import Gate


def test_radio15():
    trace = r.trace(SMOKE)
    y, indices = r.inputs(SMOKE)
    assert y.shape == (3071, 10, 100, 4) and y.dtype == np.complex128
    assert y.flags.c_contiguous and len(indices) == trace["bins"]
    assert np.all(np.diff(indices) > 0)
    net = r.c.layout(SMOKE)
    np.testing.assert_array_equal(indices, np.unique(r.c.Profile(net).loc[:, -1]))
    _, _, diff, los, power, q = r.geometry(net.ell, net.diff, net.ue)
    floor = NOISE + (1-ALPHA)*diff
    p = los + ALPHA*diff
    w = p/(floor+.1*p)**2
    rank = (p*w).ravel()
    selected = sorted(indices, key=lambda a: (-rank[a], a))[:64]
    np.testing.assert_array_equal(trace["selected"], selected)

    # Reference the original full gate with zero mass outside the selected bins.
    mask = np.zeros_like(w)
    mask.flat[selected] = 1.
    den = (mask*p*w).sum()
    ref = Gate(net)
    ref.w = (mask*w/(2*N*den)).ravel()
    ref.bias = (mask*w*floor).sum()/den
    ref.q = (mask[..., None]*q/(mask*power/(power+diff+NOISE)).sum()).ravel()
    expected = np.zeros((T, 2))
    flags = np.zeros((T, 3), bool)
    sampled = np.zeros(T, bool)
    for t in range(FIRST, T):
        if (t-FIRST) % 2 == 0 or ref.age <= 16:
            sampled[t] = True
            older, latest = y[t-2:t]
            action, _ = ref.step(older, latest)
            expected[t] = ref.j, np.vdot(ref.q, latest.ravel()).real
            flags[t] = ref.age == 0, action == "clock", ref.age <= 16
        else:
            ref.age += 1
    assert sampled[FIRST] and not sampled[FIRST:].all() and flags[:, 0].any()
    np.testing.assert_array_equal(trace["sampled"], sampled)
    np.testing.assert_allclose(trace["features"], expected, rtol=1.e-12, atol=1.e-14)
    np.testing.assert_array_equal(trace["flags"], flags)
    assert not trace["ns"][:, 2].any()
    timed = trace["ns"][FIRST:, [0, 1, 3, 4]]
    assert (timed >= 0).all() and (timed[:, 1] > 0).all()
    assert np.all(timed[sampled[FIRST:], 0] > 0)

    with BytesIO() as data:
        np.savez(data, **trace)
        data.seek(0)
        with patch.object(service9.np, "load", return_value=np.load(data, allow_pickle=False)):
            d = service9.read(SMOKE)
    np.testing.assert_array_equal(d.score, trace["payload"][FIRST:].T)


if __name__ == "__main__":
    assert __debug__
    test_radio15()
    print("Stage 16 radio smoke replay passed")

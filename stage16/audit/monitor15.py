"""Rebuild nominal bin ranks and causal decisions from seeds and recorded features."""
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ENTRY = json.loads((ROOT / "code/limits6.json").read_text())["one"]
QUIET = range(1600096, 1600112)


def geometry(seed):
    rng = np.random.default_rng([8041, seed])
    ap = rng.uniform(0, 1000, (100, 2))
    ue = rng.uniform(0, 1000, (40, 2))

    def distance(x, y):
        gap = np.abs(x - y)
        return (np.minimum(gap, 1000-gap)**2).sum(-1)

    r = np.sqrt(distance(ue[:, None], ap) + 225)
    power = (100/r)**3.1 * 10**(rng.normal(0, 4, r.shape)/10)
    diff = power / (3 + 8*np.exp(-r/150))
    rng.random(r.shape)  # Skip specular phases. Their squared magnitudes are known.
    groups = rng.permutation(40).reshape(10, 4)
    left = list(range(100))
    pairs = []
    while left:
        a = left.pop(0)
        pairs.append((a, left.pop(distance(ap[a], ap[left]).argmin())))
    pairs = np.asarray(pairs)
    scores = power[:, pairs].sum(-1)
    best = pairs[np.argsort(scores, axis=1)[:, -2:]]
    indices = np.unique(100*np.arange(10)[:, None] + best[groups].reshape(10, -1))
    diffuse = diff[groups].sum(1)
    p = power[groups].sum(1) - .07*diffuse
    merit = (p / (.1 + .07*diffuse + .1*p))**2
    chosen = sorted(indices, key=lambda x: (-merit.flat[x], x))[:64]
    return len(np.unique(best)), len(indices), chosen


def decisions(features):
    # Hold the last clock decision through any recovery interval.
    active = np.zeros(3072, bool)
    sampled = np.zeros_like(active)
    last = -17
    for t in range(3, 3072):
        sampled[t] = t % 2 == 1 or t-last <= 17
        if sampled[t] and features[t, 0] > ENTRY*(.85 if active[t-1] else 1.):
            last = t
            active[t] = True
    j, z = features.T
    clock = active & np.roll(active, 1) & (j + np.roll(j, 1) > .084) & (z > .888)
    times = np.arange(3072)
    last = np.maximum.accumulate(np.where(active, times, -17))
    track = times-last <= 16
    history = track & ~clock[np.maximum(0, last)]
    return sampled, np.column_stack((active, clock, track)), history


def check_radio(seed, radio):
    assert set(radio.files) == {"seed", "aps", "bins", "setup", "residual_ns", "ns", "flags", "payload",
                                "order", "onsets", "selected", "features", "sampled"}
    assert int(radio["seed"]) == seed
    aps, bins, chosen = geometry(seed)
    assert (int(radio["aps"]), int(radio["bins"])) == (aps, bins)
    np.testing.assert_array_equal(radio["selected"], chosen)
    rng = np.random.default_rng([110480, seed])
    order = rng.permutation(["rise8", "rise16", "mild8", "mild16", "pulse8", "pulse16"])
    np.testing.assert_array_equal(radio["order"], ["base"]*6 if seed in QUIET else order)
    np.testing.assert_array_equal(radio["onsets"], rng.integers(64, 352, 6) + 512*np.arange(6))
    features = radio["features"]
    assert features.shape == (3072, 2) and features.dtype == np.float64 and np.isfinite(features).all()
    assert radio["sampled"].dtype == bool and radio["flags"].dtype == np.uint8
    sampled, flags, history = decisions(features)
    assert radio["sampled"].shape == (3072,) and radio["flags"].shape == (3072, 3)
    assert not features[~sampled].any()
    np.testing.assert_array_equal(radio["sampled"], sampled)
    np.testing.assert_array_equal(radio["flags"], flags)
    ns = radio["ns"]
    assert ns.shape == (3072, 14) and ns.dtype == np.int64 and (ns >= 0).all()
    assert not ns[:3].any() and not ns[:, 2].any() and (ns[3:, 1] > 0).all()
    assert (ns[sampled, 0] > 0).all()
    cost, sub = radio["setup"], radio["residual_ns"]
    assert sub.shape == (7,) and sub.dtype == np.int64 and (sub>0).all()
    assert (sub <= cost[[2,3,4,6,7,8,9]]).all() and sub[1] == cost[3]
    assert (np.diff(sub[3:])>0).all() and (np.diff(cost[6:])>np.diff(sub[3:])).all()
    assert not ns[:,6:10].any()
    np.testing.assert_array_equal(ns[:,5]>0,flags[:,1])
    for col in range(10,14):
        np.testing.assert_array_equal(ns[:,col]>0,history)
    return flags[3:], history[3:]


def check_payload(payload, flags, history):
    assert payload.shape == (3072, 11) and payload.dtype == np.float64
    assert not payload[:3].any() and np.isfinite(payload).all()
    scores = payload[3:]
    clock = flags[:,1].astype(bool)
    np.testing.assert_array_equal(scores[~clock,1],scores[~clock,0])
    for col in range(2,7):
        np.testing.assert_array_equal(scores[:,col],scores[:,0])
    for col in range(7,11):
        np.testing.assert_array_equal(scores[~history,col],scores[~history,0])
    return scores


def audit():
    if not __debug__:
        raise RuntimeError("Enable assertions for this audit")
    from independent import check_lock
    plan = check_lock()
    events = {8: [0, 0, 0], 16: [0, 0, 0]}
    quiet_flags = 0
    for seed, _ in plan[::2]:
        with np.load(ROOT/f"data/radio/{seed}.npz") as r, np.load(ROOT/f"results/decisions/{seed}.npz") as d:
            flags, _ = check_radio(seed, r)
            if seed in QUIET:
                quiet_flags += int(flags[:, 0].sum())
                continue
            applied = d["adaptive_applied"]
            for t, kind in zip(r["onsets"], r["order"]):
                n = 8 if kind.endswith("8") else 16
                # Count overlaps after the first changed pilot while the payload is still disturbed.
                window = slice(t+1-3, t+n-3)
                events[n][0] += 1
                events[n][1] += int(flags[window, 0].any())
                events[n][2] += int(applied[window].any())
    assert events[8][0] == events[16][0] == 288
    print("Serving sets, selected bins, sample cadence, flags, votes and memory checked on", 112*3069, "targets")
    print("Window counts [events, with an active flag, with an applied revision]", events)
    print("Quiet active blocks", quiet_flags)


if __name__ == "__main__":
    audit()

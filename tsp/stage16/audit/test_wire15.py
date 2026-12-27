"""Read-only upload audit. Direct invocation uses only the development layout."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import wire15
import numpy as np


def verify(plan, wire_folder, radio_folder):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert plan and len(plan) % 2 == 0
    last, seen = -1, set()
    for rank, (seed, mode) in enumerate(plan):
        if rank % 2 == 0:
            assert seed not in seen and mode in (0, 1)
            assert tuple(plan[rank+1]) == (seed, 1-mode)
            seen.add(seed)
            with np.load(Path(radio_folder) / f"{seed}.npz") as r:
                aps, bins = int(r["aps"]), int(r["bins"])
                assert 0 < aps <= 100 and aps <= bins <= 10*aps
        with np.load(Path(wire_folder) / f"{seed}_{mode}.npz") as r:
            assert (int(r["seed"]), int(r["mode"]), int(r["rank"])) == (seed, mode, rank)
            assert int(r["size"]) == 64*(bins + aps)
            route = int(r["route_ns"])
            assert route >= 0
            if rank % 2 == 0:
                first_route = route
            else:
                assert route == first_route
            due, core = r["release"], r["core"]
            assert due.shape == (3071,) and core.shape == (3071, 2)
            assert due.dtype == core.dtype == np.int64
            assert due[0] > last and (np.diff(due) == 1_000_000).all()
            assert (core[:, 0] >= np.maximum(due, due[0]+route)).all()
            assert (core[:, 0] < core[:, 1]).all() and (np.diff(core, axis=0) > 0).all()
            last = core[-1, 1]


def smoke():
    from radio15 import SMOKE, Profile, c
    assert SMOKE == 1599900
    plan = [(SMOKE, 1), (SMOKE, 0)]
    setup = {SMOKE: 5_000_000}
    with TemporaryDirectory(dir=ROOT / "tmp", prefix="wire15-") as work:
        radio = Path(work)
        out = radio / "wire"
        wire15.collect(plan, out, setup)
        profile = Profile(c.layout(SMOKE))
        np.savez(radio / f"{SMOKE}.npz", bins=profile.bins, aps=profile.aps)
        verify(plan, out, radio)
        for _, mode in plan:
            with np.load(out / f"{SMOKE}_{mode}.npz") as r:
                assert int(r["route_ns"]) == setup[SMOKE]
        try:
            wire15.collect(plan, out, setup)
        except FileExistsError:
            print("Passed both pilot-only uploads and overwrite check")
        else:
            raise AssertionError("Existing trial was overwritten")


if __name__ == "__main__":
    smoke()

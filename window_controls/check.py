"""Reproduce the two window controls from saved decisions or from pilot seeds."""
from concurrent.futures import ProcessPoolExecutor
import csv
from statistics import median
import sys
from detectors import ROOT, layout, physical, load_fit, features, geometry, discriminants, output, TIMES
from stream import monitor, alarm
from regime import DURATION

def rows(name):
    with (ROOT/name).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))

def threshold(file, key):
    values = sorted(float(r[key]) for r in rows(file))
    assert len(values) == 99
    return values[94]

def regenerate(job):
    seed, scene, band, expected = job
    net = layout(seed)
    t, y, _ = physical(net, seed, (scene, False), record=False)
    args = net.ell, net.diff, net.ue
    a = alarm(*monitor(*args, y), band)[0]
    fit, bands = load_fit()
    scores, _ = discriminants(features(geometry(*args), y), fit)
    c = output(scores, bands["short"])
    assert (t, min(512, t+DURATION.get(scene, 512)), str(a), "".join(map(str,c))) == expected, seed

if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] in ([], ["--simulate"])
    band = threshold("null.csv", "peak")
    entry = threshold("null6.csv", "one")
    assert threshold("null5.csv","short") == load_fit()[1]["short"] == 0
    assert round(band,6) == 0.020776 and round(entry,11) == 0.02647201654
    print("Slow, short and online thresholds", band, 0, entry)
    records, table = rows("held_alarms.csv"), rows("held_timing.csv")
    jobs = []
    for scene in ("base","memory","rise16","pulse32"):
        paired = {}
        for mode in ("prior","short"):
            part = [r for r in records if r["scene"] == scene and r["mode"] == mode]
            assert len(part) == len({r["seed"] for r in part}) == 48
            pre, delays, clean = 0, [], 0
            for r in part:
                seed, t, end = (int(r[k]) for k in ("seed","onset","end"))
                codes = r["codes"]
                if mode == "prior":
                    paired[seed] = t,end,codes
                    ids = [int(codes)] if int(codes)<512 else []
                else:
                    assert len(codes) == len(TIMES) and paired[seed][:2] == (t,end)
                    jobs.append((seed,scene,band,(*paired[seed],codes)))
                    ids = [i for i,c in zip(TIMES,codes) if int(c)>0]
                early = any(i<=t for i in ids)
                delay = next((i-t for i in ids if t<i<end),-1)
                assert [int(r[k]) for k in ("pre","hit","delay")] == [int(early),int(delay>0),delay]
                pre += early
                if delay>0:
                    delays.append(delay)
                    clean += int(not early)
            ref, = (r for r in table if r["scene"]==scene and r["mode"]==mode)
            assert [int(ref[k]) for k in ("pre","hit","clean")] == [pre,len(delays),clean]
            assert (float(ref["delay"]) if ref["delay"] else None) == (median(delays) if delays else None)
            print(scene,mode,"pre",pre,"hits",len(delays),"clean",clean,"median",ref["delay"] or "NA")
    assert len(jobs)==192
    if "--simulate" in sys.argv:
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(regenerate,jobs))
        print("Regenerated all 192 pairs from seeds.")

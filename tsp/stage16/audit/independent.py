"""Read-only Stage 16 audit. Run python -B audit/independent.py after analysis."""
import csv
import hashlib
import json
import math
import statistics
from bisect import bisect_left
from itertools import accumulate, product
from pathlib import Path

import numpy as np

from monitor15 import check_radio, check_payload, QUIET


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RELEASE = np.arange(3071) + .05
DEADLINE = RELEASE[2:] + 1
BYTE_MS = 8 / 10_000_000
PROP_MS = .01233


def close(actual, expected, label, tol=1e-9):
    assert np.shape(actual) == np.shape(expected), label
    assert np.isfinite(actual).all() and np.isfinite(expected).all(), label
    np.testing.assert_allclose(actual, expected, rtol=0, atol=tol, err_msg=label)


def grants(seed):
    rng = np.random.default_rng([90482, seed + 100000])
    states = np.searchsorted([.5, .7, .9], rng.random(192), side="right")
    redraw = rng.random(192)
    rate = []
    for i, state in enumerate(states):
        if i == 0 or redraw[i] < .125:
            share = .4 if state % 2 else 1.
        rate.append(share)

    def finish_by_segments(t, work):
        i = min(int(t // 16), 191)
        while i < 191:
            edge = 16 * (i + 1)
            capacity = (edge - t) * rate[i]
            if work <= capacity:
                break
            work -= capacity
            t = edge
            i += 1
        return t + work / rate[i]

    # Strict arrival comparisons use the locked binary64 cumulative clock.
    levels = list(accumulate(16*r for r in rate))

    def finish(t, work):
        i = min(int(t // 16), 191)
        tick = (levels[i-1] if i else 0.) + (t - 16*i)*rate[i] + work
        j = min(191, bisect_left(levels, tick))
        end = 16*j + (tick - (levels[j-1] if j else 0.))/rate[j]
        assert abs(end - finish_by_segments(t, work)) < 1e-9
        return end

    def capacity(t, end, conservative=False):
        work = 0.
        while t < end:
            i = int(t // 16)
            stop = min(end, 16 * (i+1))
            work += (stop-t) * rate[min(i, 191)]
            if conservative:
                return work + (end-stop)*.4
            t = stop
        return work

    return finish, capacity


def monitor_budget(setup_ns, ns, requests, windows):
    # Cumulative work cannot exceed released demand, the burst limit, or unexpired grants.
    demand = ns[:, [0, 3, 4]].sum(1) + 2000*requests
    thresholds = setup_ns + np.cumsum(demand)
    rounds = np.arange(1, len(ns)+1)
    grants = 39000 * rounds
    dispatch = 1000 * (windows >= 1000)
    room = np.clip(windows - 1000, 0, 99000)
    progress = np.empty_like(thresholds)
    credits = np.empty_like(progress)
    spent = expired = 0
    for i, total in enumerate(grants):
        expired = max(expired, total-spent-624000)
        spent = min(thresholds[i], spent+room[i], total-expired)
        progress[i] = spent
        credits[i] = total - expired - spent
    assert (credits >= 0).all() and (credits <= 624000).all()
    charged = dispatch + np.diff(np.r_[0, progress])
    assert (charged >= dispatch).all() and (charged <= np.minimum(windows, 100000)).all()
    excess = charged.cumsum() - 40000*rounds
    assert (excess <= 0).all()
    # Every interval also has at most 624000 - 39000 ns from prior savings.
    assert (excess - np.minimum.accumulate(np.r_[0, excess[:-1]]) <= 585000).all()
    assert (progress <= thresholds).all()
    completed = np.minimum(rounds, np.searchsorted(thresholds, progress, side="right"))
    pending = thresholds - progress
    np.testing.assert_array_equal(completed == rounds, pending == 0)
    assert charged.sum() + pending[-1] == thresholds[-1] + dispatch.sum()
    return charged, pending, completed, credits


def upload(seed, mode, rank, size, routed):
    with np.load(DATA/f"wire/{seed}_{mode}.npz") as rec:
        assert set(rec.files) == {"seed", "mode", "rank", "size", "route_ns", "release", "core"}
        assert (int(rec["seed"]), int(rec["mode"]), int(rec["rank"])) == (seed, mode, rank)
        assert int(rec["size"]) == size
        route = int(rec["route_ns"])
        assert route == math.ceil(max(0., routed+PROP_MS-.05)*1e6)
        release, core = rec["release"], rec["core"]
        assert release.shape == (3071,) and core.shape == (3071, 2)
        assert release.dtype == core.dtype == np.int64
        assert (np.diff(release) == 1_000_000).all() and (np.diff(core, axis=0) > 0).all()
        assert (core[:, 0] >= np.maximum(release, release[0]+route)).all()
        assert (core[:, 1] > core[:, 0]).all()
        latency = core[:, 1] - release
    # Serialize all pilots, including the two that fill the history, in fifths of a ns.
    end = np.empty(3071, dtype=np.int64)
    free = 0
    for i, dt in enumerate(latency):
        free = end[i] = max(free, i*5_000_000 + 5*dt) + 4*size
    # Keep binary64 cumulative rounding for integer window cutoffs after the exact FIFO check.
    air = size * BYTE_MS
    cumulative = np.cumsum(np.full(3071, air))
    ready = RELEASE + latency*1e-6
    clock = cumulative + np.maximum.accumulate(ready - (cumulative - air))
    close(clock, end / 5_000_000 + .05, "pilot FIFO")
    return clock[2:] + PROP_MS, latency, (release[0], core[-1, 1])


def auxiliary(seed):
    with np.load(DATA/f"aux/{seed}.npz") as aux:
        assert set(aux.files) == {"seed", "rank", "packet", "trigger"}
        assert int(aux["seed"]) == seed
        packet, trigger = aux["packet"], aux["trigger"]
        assert packet.shape == (6144, 4) and trigger.shape == (3069, 2, 5)
        assert packet.dtype == trigger.dtype == np.int64
        assert (np.diff(packet.ravel()) > 0).all()
        release, signal, start, end, progress = trigger.T
        assert (release <= signal).all() and (signal < start).all() and (start < end).all()
        assert (release[:, 1:] > end[:, :-1]).all() and (np.diff(progress) >= 0).all()
        down = (packet[:, 3] - packet[:, 2]) * 1e-6
        wake = (start - signal).T * 1e-6
        return down, wake, int(aux["rank"])


def nominal(cpu, setup, ns, wake, down, aps, routed, arrival):
    finish, _ = cpu
    now = finish(0., (setup[0]*1e-6) + (setup[2]*1e-6))
    link = routed
    air = (12800 + 64*aps)*BYTE_MS
    start, core, tx = np.empty((3, len(arrival)))
    for i, pilot in enumerate(arrival):
        start[i] = max(now, pilot) + wake[i, 0]
        now = core[i] = finish(start[i], ns[i, 1]*1e-6)
        link = tx[i] = max(now, link) + (down[6+2*i] + air)
    assert (arrival[1:] >= DEADLINE[:len(arrival)-1]).all()
    # As for uploads, retain the locked cumulative rounding for strict comparisons.
    frames = down[6:6+2*len(arrival):2] + air
    total = frames.cumsum()
    rounded = total + np.maximum.accumulate(np.maximum(routed, core) - (total - frames))
    close(tx, rounded, "nominal FIFO")
    tx = rounded
    return dict(start=start, core=core, tx=tx, done=tx+PROP_MS)


def check_costs(setup, ns, requests, choice, windows, debit, backlog, spent, expired):
    # Derive the entire spare-work ledger again from the admitted classes.
    jobs = np.flatnonzero(choice)
    cost = np.zeros_like(windows)
    for j, k in ((1, 5), (7, 10), (8, 11), (10, 13)):
        mask = choice == j
        cost[mask] = ns[mask, k]
    np.testing.assert_array_equal(cost > 0, choice > 0)
    cost[jobs] += 3000 * (choice[jobs] != np.r_[0, choice[:-1]][jobs])
    revision = np.minimum(cost, windows - debit)
    np.testing.assert_array_equal(expired, revision < cost)
    # Only the largest cumulative prefix is paid, including all shorter prefixes.
    common = setup[3] + setup[4]
    required = common + setup[9]
    spare = windows - debit - revision
    ready = np.minimum(required, np.cumsum(np.maximum(0, spare - 5000)))
    before = np.r_[0, ready[:-1]]
    for j, prefix in ((1, 0), (7, setup[6]), (8, setup[7]), (10, setup[9])):
        assert (before[choice == j] >= common + prefix).all()
    restart = np.where(before < required, np.minimum(5000, spare), 0)
    demand = setup[1] + np.cumsum(ns[:, [0, 3, 4]].sum(1) + 2000*requests)
    paid = demand - backlog + np.cumsum(1000 * (windows >= 1000))
    np.testing.assert_array_equal(paid, debit.cumsum())
    np.testing.assert_array_equal(spent.cumsum(), paid + ready + np.cumsum(restart + revision))
    return ready[-1], restart.sum(), revision.sum()


def priority(cpu, setup, ns, down, aps, latency, baseline, requests, vote):
    finish, capacity = cpu
    core, tx, done = (baseline[k] for k in ("core", "tx", "done"))
    n = len(core)
    due = DEADLINE[:n]
    cutoff = due - .005
    guaranteed = [capacity(t, stop, conservative=True) for t, stop in zip(core, cutoff)]
    windows = np.floor(np.array(guaranteed)*1e6 + 1e-5).astype(np.int64)
    debit, backlog, completed, credits = monitor_budget(setup[1], ns, requests, windows)
    eligible = requests & (backlog == 0) & (debit > 0)
    assert not eligible[completed[-1]:].any()
    air = (12800 + 64*aps)*BYTE_MS
    wire = air + .0369
    common = setup[3] + setup[4]
    target = common + setup[9]
    built = 0
    admit, begin, end, issued, work_end = np.zeros((5, n))
    blocked, expired, timeout = np.zeros((3, n), dtype=bool)
    choice = np.zeros(n, dtype=int)
    spent = debit.copy()
    starts = []
    for i in range(n):
        if eligible[i]:
            t = admit[i] = finish(core[i], debit[i]*1e-6)
            observed = max(0., latency[i+2]*1e-6 + PROP_MS - .0838)
            reserve = 0. if observed < .020 else .144 if observed > .100 else .040
            latest = due[i] - wire - reserve - .0006
            budget = capacity(t, latest, conservative=True) - .003
            standby = t + (wire if tx[i] > t else 0.)
            if standby <= latest and budget >= .080 and built >= common:
                if vote[i]:
                    choice[i] = 1
                elif built >= target and budget >= .095:
                    choice[i] = 10
                elif built >= common + setup[7]:
                    choice[i] = 8
                elif built >= common + setup[6]:
                    choice[i] = 7
        # A seventeenth staging start requires a gap of at least 256 from the oldest.
        if choice[i] and len(starts) >= 16 and i - starts[-16] < 256:
            blocked[i] = True
            choice[i] = 0
        j = choice[i]
        if j:
            cost = ns[i, {1: 5, 7: 10, 8: 11, 10: 13}[j]]
            assert cost > 0
            if i == 0 or choice[i-1] != j:
                cost += 3000
            used = min(cost, windows[i]-spent[i])
            spent[i] += used
            expired[i] = used < cost
            if not expired[i]:
                release = max(tx[i], finish(core[i], spent[i]*1e-6))
                if release <= due[i] - air:
                    starts.append(i)
                    begin[i] = release
                    staged = release + down[7+2*i]
                    timeout[i] = staged > due[i]-air
                    if timeout[i]:
                        end[i] = due[i]-air
                    else:
                        end[i] = staged + air
                        issued[i] = end[i] + PROP_MS
        if built < target:
            room = windows[i] - spent[i]
            fee = min(room, 5000)
            made = min(target-built, room-fee)
            built += made
            spent[i] += made + fee
        work_end[i] = finish(core[i], spent[i]*1e-6) if spent[i] else core[i]
    attempted = begin > 0
    sent = issued > 0
    no_slot = (choice > 0) & ~expired & ~attempted
    applied = sent & (done <= due) & (issued <= due)
    peak = np.convolve(attempted.astype(int), np.ones(256, dtype=int), "full").max()
    assert peak <= 16
    prepared, restart, revision = check_costs(setup, ns, requests, choice, windows, debit, backlog, spent, expired)
    assert prepared == built and (spent <= windows).all()
    assert (work_end[spent > 0] <= cutoff[spent > 0]+1e-10).all()
    assert (begin[attempted] >= tx[attempted]).all() and (end[attempted] <= due[attempted]+1e-10).all()
    assert (issued[sent] > done[sent]).all() and not (sent & ~eligible).any()
    np.testing.assert_array_equal(choice > 0, expired | no_slot | timeout | sent)
    np.testing.assert_array_equal(spent[expired], windows[expired])
    close(end[timeout], due[timeout] - air, "cancel before serialization")
    close((end-begin)[sent], down[7:7+2*n:2][sent] + air, "full return service")
    # Check that neither resource occupies any later nominal service interval.
    assert (work_end[:-1] <= baseline["start"][1:]+1e-10).all()
    assert (end[:-1] <= core[1:]+1e-10).all()
    load = (setup[0]+setup[2]+ns[:, 1].sum()+spent.sum())*1e-6 / capacity(0., 3072.)
    assert np.array_equal(sent, attempted & ~timeout)
    return dict(**baseline, admit=admit, choice=choice*sent, no_slot=no_slot, issued=issued, sent=sent,
                applied=applied, peak=peak, left=(target-built)*1e-6, built=built*1e-6, restart=restart*1e-6,
                revision_ms=revision*1e-6, load=load, capacity_ns=windows, spent_ns=spent, work_end=work_end,
                return_begin=begin, return_end=end, attempted=attempted, expired_cpu=expired,
                stage_timeout=timeout, credits_ns=credits, debit_ns=debit, backlog_ns=backlog,
                cpu_limited=requests & ~eligible, band_limited=blocked)


def score(payload, fixed, adaptive):
    assert payload.shape == (3069, 11) and np.isfinite(payload).all()
    ok0, ok = (arm["done"] <= DEADLINE for arm in (fixed, adaptive))
    use = adaptive["applied"]
    base = payload[:, 0]
    delivered = np.where(ok, base, 0.)
    delivered[use] = payload[use, adaptive["choice"][use]]

    def net(values):
        return math.fsum(values) * 190 / (3072 * 200)

    a, b = net(base[ok0]), net(delivered)
    revision = net(delivered[use] - base[use])
    displacement = net(base[ok & ~ok0]) - net(base[ok0 & ~ok])
    close(b-a, revision+displacement, "decomposition")
    return dict(fixed=a, adaptive=b, delta=b-a, revision=revision, displacement=displacement,
                fixed_missed=(~ok0).sum(), adaptive_missed=(~ok).sum(), lost=(ok0 & ~ok).sum(),
                restored=(ok & ~ok0).sum(), timely=use.sum(), sent=adaptive["sent"].sum())


def pair(seed, rank, first, aux_rank, row):
    with np.load(DATA/f"radio/{seed}.npz") as radio:
        flags, history = check_radio(seed, radio)
        aps, bins = int(radio["aps"]), int(radio["bins"])
        setup_ns, ns = radio["setup"], radio["ns"][3:]
        assert setup_ns.shape == (10,) and setup_ns.dtype == np.int64
        assert setup_ns[5] == 0 and (np.delete(setup_ns, 5) > 0).all()
        assert (np.diff(setup_ns[6:]) > 0).all()
        sampled = radio["sampled"][3:]
    size = 64*(aps+bins)
    down, wake, recorded_rank = auxiliary(seed)
    assert recorded_rank == aux_rank
    cpu = grants(seed)
    setup = setup_ns*1e-6
    routed = cpu[0](0., setup[0]) + down[0] + 7040*BYTE_MS
    a0, latency0, times0 = upload(seed, 0, rank+first, size, routed)
    a1, latency1, times1 = upload(seed, 1, rank+1-first, size, routed)
    requests = flags[:, 1] | history
    inputs = cpu, setup_ns, ns, wake, down, aps, routed
    fixed = nominal(*inputs, a0)
    swapped_fixed = nominal(*inputs, a1)
    args = cpu, setup_ns, ns, down, aps
    adaptive = priority(*args, latency1, swapped_fixed, requests, flags[:, 1])
    swapped_adaptive = priority(*args, latency0, fixed, requests, flags[:, 1])
    charged, pending = adaptive["debit_ns"], adaptive["backlog_ns"]
    limited = adaptive["cpu_limited"]
    expected = dict(fixed_arr=a0, adaptive_arr=a1, busy=np.zeros_like(requests))
    for k in ("start", "core", "tx", "done"):
        expected["fixed_"+k] = expected["swap_"+k] = fixed[k]
        expected["matched_"+k] = expected["adaptive_"+k] = swapped_fixed[k]
    for k in ("issued", "choice", "applied", "sent", "admit"):
        expected["adaptive_"+k] = adaptive[k]
        expected["swap_"+k] = swapped_adaptive[k]
    for k in ("capacity_ns", "spent_ns", "work_end", "return_begin", "return_end", "attempted",
              "expired_cpu", "stage_timeout", "no_slot", "credits_ns", "debit_ns", "backlog_ns", "band_limited", "cpu_limited"):
        expected[k] = adaptive[k]
        expected["swap_"+k] = swapped_adaptive[k]
    with np.load(RESULTS/f"decisions/{seed}.npz") as log:
        assert int(log["seed"]) == seed
        assert set(log.files) == set(expected) | {"seed"}, set(log.files) ^ (set(expected) | {"seed"})
        for key in ("start", "core", "tx", "done"):
            np.testing.assert_array_equal(log["adaptive_"+key], log["matched_"+key])
            np.testing.assert_array_equal(log["swap_"+key], log["fixed_"+key])
        for key, times in expected.items():
            saved = log[key]
            assert saved.shape == times.shape and saved.dtype.kind == times.dtype.kind, key
            if times.dtype.kind in "bi":
                np.testing.assert_array_equal(saved, times, err_msg=f"{seed} {key}")
            else:
                close(saved, times, f"{seed} {key}")
            if key.endswith(("done", "issued")):
                np.testing.assert_array_equal(saved <= DEADLINE, times <= DEADLINE)
    with np.load(DATA/f"radio/{seed}.npz") as radio:
        payload = check_payload(radio["payload"], flags, history)
    values = score(payload, fixed, adaptive)
    swapped = score(payload, swapped_fixed, swapped_adaptive)
    close(values["displacement"], swapped["fixed"]-values["fixed"], "arrival effect")
    close(values["revision"], values["adaptive"]-swapped["fixed"], "timely revisions")
    controlled = (values["revision"]+swapped["revision"])/2
    close(controlled, (values["delta"]+swapped["delta"])/2, "controlled contrast")
    values.update(aps=aps, bins=bins, selected=min(64, bins), baseline_bytes=size, extra_uplink=0,
                  batch=rank//14+1, quiet=int(seed in QUIET), sampled=sampled.sum(),
                  adaptive_first=first, flags=flags[:, 0].sum(), gate_setup_ms=setup[1],
                  matched=swapped["fixed"], swap_adaptive=swapped["adaptive"], swap_delta=swapped["delta"],
                  symmetric=controlled, matched_missed=swapped["fixed_missed"],
                  arrival_effect=swapped["fixed"]-values["fixed"], post_arrival=values["adaptive"]-swapped["fixed"],
                  requests=requests.sum(), monitor_us=charged.mean()/1000, max_monitor_ns=charged.max(),
                  backlogged=(pending>0).sum(), tail_ns=pending[-1], cpu_blocked=limited.sum(),
                  band_blocked=adaptive["band_limited"].sum(), peak256=adaptive["peak"],
                  extra_return_bytes=values["sent"]*(12800+64*aps), return_ratio=values["sent"]/len(ns),
                  map_ms=adaptive["built"], restart_ms=adaptive["restart"], revision_ms=adaptive["revision_ms"],
                  left_ms=adaptive["left"], control_load=adaptive["load"], interrupts=0,
                  attempts=adaptive["attempted"].sum(), stage_timeout=adaptive["stage_timeout"].sum(),
                  expired_cpu=adaptive["expired_cpu"].sum(), no_slot=adaptive["no_slot"].sum(),
                  available_ms=adaptive["capacity_ns"].sum()*1e-6, spent_ms=adaptive["spent_ns"].sum()*1e-6,
                  empty=(adaptive["capacity_ns"]==0).sum(), swap_revision=swapped["revision"])
    for arm, latency in (("fixed", latency0), ("adaptive", latency1)):
        values[arm+"_median_us"] = np.median(latency)/1000
        values[arm+"_p99_us"] = np.quantile(latency, .99)/1000
        values[arm+"_late"] = (latency > 1_000_000).sum()
    assert set(row) == set(values) | {"seed"}, set(row) ^ (set(values) | {"seed"})
    for key, value in values.items():
        close(float(row[key]), value, f"{seed} {key}")
    return values, (times0, times1)


def inference(deltas, reported, name):
    assert len(deltas) == 96
    batches = [statistics.mean(deltas[j:j+6]) for j in range(0, 96, 6)]
    mean = statistics.mean(batches)
    se = statistics.stdev(batches) / 4
    margin = 2.131449545559323 * se
    low, high = mean - margin, mean + margin
    half = 2.4898797034798834 * se
    family = [mean - half, mean + half]
    decision = "superior" if family[0] > 0 else "lower" if family[1] < 0 else "unresolved"
    assert reported["decision"] == decision
    index = np.random.default_rng(160613).integers(16, size=(100000, 16))
    boot = np.sort(np.asarray(batches)[index].sum(axis=1) / 16)
    limits = np.interp([.025 * 99999, .975 * 99999], np.arange(100000), boot)
    loo = [statistics.mean(batches[:i] + batches[i+1:]) for i in range(16)]
    adjacent = [statistics.mean(batches[i:i+2]) for i in range(0, 16, 2)]
    if len(set(batches[:-1])) > 1 and len(set(batches[1:])) > 1:
        close(reported["lag1"], statistics.correlation(batches[:-1], batches[1:]), "lag1")
    for key, value in dict(mean=mean, se=se, low=low, high=high, interval975=family, batch_means=batches,
                           bootstrap=limits, loo=[min(loo), max(loo)], sd_layout=statistics.stdev(deltas),
                           adjacent_pairs=adjacent,
                           wins=sum(x > 0 for x in deltas), losses=sum(x < 0 for x in deltas),
                           ties=deltas.count(0.)).items():
        close(reported[key], value, key)
    print(f"{name} {mean:.10f}, SE {se:.10f}, 95% interval [{low:.10f}, {high:.10f}], {decision}")
    print(f"97.5% interval [{family[0]:.10f}, {family[1]:.10f}]")
    print("Paired batch bootstrap", limits)


def check_order(plan):
    rng = np.random.default_rng(160612)
    changed = rng.permutation(96) + 1600000
    quiet = rng.permutation(16) + 1600096
    quiet_order = rng.permutation([0, 1] * 8)
    expected = []
    for j in range(16):
        seeds = [*changed[6*j:6*j+6], quiet[j]]
        first = [*rng.permutation([0, 1] * 3), quiet_order[j]]
        for i in rng.permutation(7):
            expected.extend([[seeds[i], first[i]], [seeds[i], 1-first[i]]])
    assert plan == expected


def diagnostics(report, changed):
    for name, key in (("primary", "delta"), ("controlled", "symmetric")):
        sample = np.array([r[key] for r in changed]).reshape(8, 12).mean(1)
        half = 2.3646242515927844 * statistics.stdev(sample) / math.sqrt(8)
        center = statistics.mean(sample)
        close(report["coarse"][name], [center-half, center+half], name+" adjacent batches")

    delta = np.array([r["delta"] for r in changed]).reshape(16, 6)
    se = statistics.stdev(delta.mean(1)) / 4
    # Check the reported effect by integrating Pr(N(effect/SE,1) > t sqrt(X/15)), X ~ chi-square(15).
    assert se > 0 and report["mde80"] > 0
    u = (np.arange(4096)+.5) / 512
    density = 2 * 7.5**7.5 * u**14 * np.exp(-7.5*u*u) / math.gamma(7.5)
    tails = [math.erfc(z/math.sqrt(2))/2 for z in 2.4898797034798834*u - report["mde80"]/se]
    close(np.dot(density, tails)/512, .8, "power at detectable effect")

    # Fix scores by measurement period. Enumerate balanced signs in order of adaptive-first indices.
    period = delta * np.array([2*r["adaptive_first"]-1 for r in changed]).reshape(16, 6)
    balanced = [s for s in product((1, -1), repeat=6) if sum(s) == 0]
    sums = np.array(balanced) @ period.T
    draws = np.random.default_rng(160614).choice(20, (100000, 16))
    randomized = sums[draws, np.arange(16)].sum(1)
    extreme = np.count_nonzero(np.abs(randomized) >= abs(delta.sum()))
    close(report["sharp_null_p"], (extreme+1)/100001, "balanced period randomization")


def check_summary(summary, rows):
    changed = [r for r in rows if not r["quiet"]]
    inference([r["delta"] for r in changed], summary["primary"], "Standalone")
    inference([r["symmetric"] for r in changed], summary["controlled"], "Controlled")
    diagnostics(json.loads((RESULTS / "cost16.json").read_text(encoding="utf-8")), changed)
    assert summary["limits"] == {key: max(r[key] for r in rows)
                                 for key in ("peak256", "max_monitor_ns", "selected", "tail_ns")}

    def describe(report, group):
        assert report["n"] == len(group)
        assert report["wins"] == sum(r["delta"] > 0 for r in group)
        close(report["median_delta"], statistics.median(r["delta"] for r in group), "median_delta")
        for key in group[0].keys() - {"batch", "quiet", "adaptive_first"}:
            close(report[key], statistics.mean(float(r[key]) for r in group), key)

    describe(summary["changed"], changed)
    describe(summary["quiet"], [r for r in rows if r["quiet"]])
    for i, key in enumerate(("fixed_first", "adaptive_first")):
        describe(summary[key], [r for r in changed if r["adaptive_first"] == i])
    assert len(summary["by_batch"]) == 16
    for j, report in enumerate(summary["by_batch"], 1):
        describe(report, [r for r in changed if r["batch"] == j])
    assert set(summary["dispersion"]) == {"delta", "revision", "displacement", "arrival_effect",
                                           "post_arrival", "monitor_us", "return_ratio", "symmetric"}
    for key, report in summary["dispersion"].items():
        sample = [float(r[key]) for r in changed]
        for k, fn in dict(sd=statistics.stdev, min=min, median=statistics.median, max=max).items():
            close(report[k], fn(sample), key+" "+k)


def check_lock():
    if not __debug__:
        raise RuntimeError("Enable assertions for this audit")
    lock = (ROOT / "audit/lock16.json").read_bytes()
    design = json.loads(lock)
    plan = design["plan"]
    check_order(plan)
    replay = json.loads((ROOT / "audit/replay_lock16.json").read_text(encoding="utf-8"))
    seal = json.loads((ROOT / "audit/records16.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(lock).hexdigest() == seal["plan_sha"] == replay["plan_sha"]
    assert design["utc"] < replay["utc"] < seal["utc"]
    data = {p.relative_to(ROOT).as_posix() for p in (ROOT / "data").rglob("*") if p.is_file()}
    required = {"data/host.json", "data/aux/system.json", "data/aux/69005.npz"}
    for seed, mode in plan:
        required.update((f"data/radio/{seed}.npz", f"data/aux/{seed}.npz", f"data/wire/{seed}_{mode}.npz"))
    assert data == set(seal["files"]) == required
    assert {"protocol16.md", "code/study15.py", "code/radio15.py", "code/acquire15.py",
            "code/setup15.py", "code/limits6.json", "code/residual16.py", "code/transport11.csv",
            "code/service9.py", "code/dispatch10.py", "code/select9.py", "code/measure10.py",
            "audit/test_radio15.py", "audit/test_receiver16.py", "audit/residual.py"} <= set(design["files"])
    assert {"code/replay15.py", "code/analyze15.py", "code/wire15.py",
            "audit/test_replay15.py", "audit/test_wire15.py", "audit/cost16.py"} <= set(replay["files"])
    for manifest in (design, replay, seal):
        for name, digest in manifest["files"].items():
            assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    return plan


def main():
    plan = check_lock()
    host = json.loads((DATA / "host.json").read_text(encoding="utf-8"))
    assert host["cohort"] == 112 and host["threads"] == 1 and host["radio_cores"] == [6, 8, 10, 12]
    system = json.loads((DATA / "aux/system.json").read_text(encoding="utf-8"))
    order = (np.random.default_rng(10844).permutation(112) + 1600000).tolist()
    assert system["order"] == order and system["trigger_cpu"] == 2 and system["worker_cpu"] == 4
    assert system["threads"] == 1 and system["bg_priority"] == "below normal"
    assert system["clock"]["monotonic"] and not system["clock"]["adjustable"]
    assert auxiliary(69005)[2] == 0
    with (RESULTS / "pairs.csv").open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    assert [int(r["seed"]) for r in rows] == [seed for seed, _ in plan[::2]]
    assert {p.name for p in (RESULTS/"decisions").glob("*.npz")} == {f"{s}.npz" for s, _ in plan}
    checked = []
    previous = 0
    for i, (seed, first) in enumerate(plan[::2]):
        values, intervals = pair(seed, 2*i, first, order.index(seed)+1, rows[i])
        for mode in (first, 1-first):
            begin, end = intervals[mode]
            assert previous < begin < end
            previous = end
        checked.append(values)
    check_summary(json.loads((RESULTS / "summary.json").read_text(encoding="utf-8")), checked)
    print("PASS 112 pairs, 343728 targets per recording mode, 16 batches, 100000 draws per contrast")


if __name__ == "__main__":
    main()

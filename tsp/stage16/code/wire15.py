"""Pilot-only loopback. Both arms use the same persistent TCP stream and QPC clock."""
from pathlib import Path
from types import SimpleNamespace

from measure10 import WAIT, fill, mp, np, pin, socket, socket_setup, tick, worker

N, PERIOD = 3071, 1_000_000
PILOTS = (N, 10, 100, 4)


def _run(cpu, sock, shared, trials):
    pin(cpu)
    socket_setup(sock)
    pilots = np.frombuffer(shared.pilots, "<c16").reshape(N, 1000, 4)
    pilots.setflags(write=False)
    times = np.frombuffer(shared.times, "<i8").reshape(2, N)
    with sock:
        for _, _, n, route in trials:
            shared.barrier.wait(WAIT)
            count, aps = shared.layout[:2]
            indices = np.array(shared.layout[2:2+count], dtype=np.intp)
            packet = memoryview(bytearray(64 * (aps + count)))
            allowance = packet[:64*aps]
            body = packet[64*aps:]
            payload = np.frombuffer(body, "<c16").reshape(count, 4)
            zeros = bytes(len(allowance))
            shared.barrier.wait(WAIT)
            shared.barrier.wait(WAIT)
            if cpu == 2:
                epoch = shared.epoch.value
                for i in range(n):
                    due = epoch + max(route, i*PERIOD)
                    while tick() < due:
                        pass
                    begin = tick()
                    np.take(pilots[i], indices, axis=0, out=payload)
                    sock.sendall(packet)
                    times[0, i] = begin
            else:
                for i in range(n):
                    times[1, i] = fill(sock, packet)
                    assert allowance == zeros
                    assert body == memoryview(pilots[i, indices]).cast("B")
            shared.barrier.wait(WAIT)


def collect(plan, folder, setup):
    """Measure consecutive arm pairs. Route offsets are in ns relative to pilot zero."""
    if not __debug__ or not plan or len(plan) % 2:
        raise ValueError("Enable assertions and supply complete trial pairs")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    trials, seen = [], set()
    for i in range(0, len(plan), 2):
        (seed, a), (other, b) = plan[i:i+2]
        if seed != other or seed in seen or {a, b} != {0, 1}:
            raise ValueError(f"Bad trial pair at {i}")
        seen.add(seed)
        route = setup[seed]
        if not isinstance(route, (int, np.integer)) or route < 0:
            raise ValueError("Invalid route offset")
        for mode in (a, b):
            path = folder / f"{seed}_{mode}.npz"
            if path.exists():
                raise FileExistsError(path)
            trials.append((seed, mode, N, int(route)))
    trials = [(s, m, 128, r) for s, m, _, r in trials[:2]] + trials
    from radio15 import inputs
    shared = SimpleNamespace(
        barrier=mp.Barrier(3), epoch=mp.RawValue("q"),
        pilots=mp.RawArray("d", 2 * int(np.prod(PILOTS))),
        layout=mp.RawArray("i", 1002), times=mp.RawArray("q", 2*N))
    pilots = np.frombuffer(shared.pilots, "<c16").reshape(PILOTS)
    times = np.frombuffer(shared.times, "<i8").reshape(2, N)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(WAIT)
        sender = socket.create_connection(listener.getsockname(), WAIT)
        receiver = listener.accept()[0]
    with sender, receiver, worker(_run, 2, sender, shared, trials), worker(_run, 4, receiver, shared, trials):
        previous = None
        for rank, (seed, mode, n, route) in enumerate(trials, -2):
            if seed != previous:
                source, indices = inputs(seed)
                assert source.shape == PILOTS and source.dtype == "<c16"
                assert 0 < len(indices) <= 1000 and indices.dtype.kind in "iu"
                assert indices[0] >= 0 and indices[-1] < 1000 and (indices[1:] > indices[:-1]).all()
                count, aps = len(indices), len(np.unique(indices % 100))
                pilots[:] = source
                del source
                shared.layout[:2] = count, aps
                shared.layout[2:2+count] = indices
                previous = seed
            times.fill(0)
            shared.barrier.wait(WAIT)
            shared.barrier.wait(WAIT)
            shared.epoch.value = tick() + 20_000_000
            shared.barrier.wait(WAIT)
            shared.barrier.wait(WAIT)
            release = shared.epoch.value + np.arange(n, dtype=np.int64)*PERIOD
            core = times[:, :n].T
            assert (core[:, 0] >= np.maximum(release, release[0]+route)).all()
            assert (core[:, 1] > core[:, 0]).all() and (np.diff(core, axis=0) > 0).all()
            if rank >= 0:
                with (folder / f"{seed}_{mode}.npz").open("xb") as f:
                    np.savez_compressed(f, seed=seed, mode=mode, rank=rank, size=64*(count+aps),
                                        route_ns=route, release=release, core=core)

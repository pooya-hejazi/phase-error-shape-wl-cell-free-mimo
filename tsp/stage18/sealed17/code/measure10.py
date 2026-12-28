"""Windows. Local measurements only. Both loopback peers use the host QPC."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
from continuous10 import ROOT,np,T,FIRST,SEEDS,layout,blocks,json,sys,hashlib
from radio15 import Profile
import multiprocessing as mp
import ctypes as w
import socket,struct,time,platform
from time import perf_counter_ns as tick
from contextlib import contextmanager

K=w.WinDLL("kernel32",use_last_error=True)
K.GetCurrentProcess.restype=w.c_void_p
THIS=w.c_void_p(K.GetCurrentProcess())
WAIT=60
HEADER=struct.Struct("<IIQ")
N=T-FIRST
DIR=ROOT/"timing10"


def pin(index,low=False):
    mask=w.c_size_t(1<<index)
    cur,system=w.c_size_t(),w.c_size_t()
    assert K.SetProcessAffinityMask(THIS,mask)
    assert K.GetProcessAffinityMask(THIS,w.byref(cur),w.byref(system)) and cur.value==mask.value
    if low:
        assert K.SetPriorityClass(THIS,0x4000) and K.GetPriorityClass(THIS)==0x4000


@contextmanager
def worker(target,*args):
    p=mp.Process(target=target,args=args)
    p.start()
    try:
        yield
        p.join(WAIT)
        assert p.exitcode==0,(target,p.exitcode)
    finally:
        if p.is_alive():
            p.terminate()
            p.join(5)


def lengths(seed):
    with np.load(ROOT/f"traces10/{seed}.npz") as f:
        ap=int(f["aps"])
        return 64*(int(f["bins"])+ap),12800+64*ap


def socket_setup(s):
    s.settimeout(WAIT)
    s.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)


def fill(s,b):
    v=memoryview(b)
    while len(v):
        count=s.recv_into(v)
        if not count:raise EOFError
        v=v[count:]
    return tick()


def exchange(s,spec,client):
    socket_setup(s)
    sizes={32,7040,78400,8000}
    for _,u,r,n in spec:sizes.update((u,r))
    buffers={n:bytearray([n%251])*n for n in sizes}
    seq=0
    for seed,u,r,n in spec:
        data=np.empty((2+2*n,4),np.int64)
        for i,row in enumerate(data):
            if i<2:up,down=32,(7040,78400)[i]
            else:up,down=(u,r) if i%2==0 else (8000,r)
            a,b=buffers[up],buffers[down]
            if client:
                t=tick()
                HEADER.pack_into(a,0,seq,up,t)
                s.sendall(a)
                end=fill(s,b)
                k,size,sent=HEADER.unpack_from(b)
                assert k==seq and size==down and b[-1]==down%251
                row[:]=t,0,sent,end
            else:
                recv=fill(s,a)
                k,size,t=HEADER.unpack_from(a)
                assert k==seq and size==up and a[-1]==up%251
                sent=tick()
                HEADER.pack_into(b,0,seq,down,sent)
                s.sendall(b)
                row[:]=t,recv,sent,0
            seq+=1
        if client:
            s.sendall(data.tobytes())
        else:
            remote=np.empty_like(data)
            fill(s,remote.view(np.uint8).ravel())
            assert np.array_equal(remote[:,::2],data[:,::2])
            data[:,3]=remote[:,3]
            intervals=np.diff(data)
            assert np.all(intervals>0) and np.all(intervals.sum(1)==data[:,3]-data[:,0])
            assert (data[1:,0]>data[:-1,3]).all()
            if seed:yield seed,data


def peer(port,spec):
    pin(4)
    with socket.create_connection(("127.0.0.1",port),timeout=WAIT) as s:
        assert not list(exchange(s,spec,True))


def background(awake,flag,ack,done,steps):
    pin(4,True)
    p=Profile(layout(69003))
    x=np.ones((80,24),complex)
    ack.set()
    while True:
        assert awake.wait(WAIT)
        awake.clear()
        if done.value:return
        while flag.value:
            p.compressed(x,.2,8 if steps.value%2 else 32)
            steps.value+=1
        ack.set()


def foreground(ready,go,results,count):
    pin(4)
    net=layout(69004)
    p=Profile(net)
    y=next(blocks(net,69004))[1]
    a=np.frombuffer(results,dtype=np.int64).reshape(-1,3)
    sample=[y[i:i+3] for i in range(len(y)-2)]
    expected=[p.nominal(x)[1][0][0,0] for x in sample]
    for i in range(count):
        j=i%len(sample)
        ready.set()
        assert go.wait(WAIT)
        start=tick()
        go.clear()
        assert a[i,0]==i+1
        out=p.nominal(sample[j])
        end=tick()
        a[i,1:]=start,end
        assert out[1][0][0,0]==expected[j]
    ready.set()


def interrupts(spec):
    rng=np.random.default_rng(10843)
    count=sum(2*m for _,m in spec)
    ready,go,awake,ack=[mp.Event() for _ in range(4)]
    flag,done,steps=[mp.RawValue("i") for _ in range(3)]
    result=mp.RawArray("q",count*3)
    a=np.frombuffer(result,dtype=np.int64).reshape(-1,3)
    k=0
    with worker(background,awake,flag,ack,done,steps),worker(foreground,ready,go,result,count):
        assert ack.wait(WAIT) and ready.wait(WAIT)
        ack.clear()
        for seed,m in spec:
            raw=np.empty((m,2,5),np.int64)
            for x in range(0,m,32):
                order=rng.permutation(2)
                for busy in order:
                    if busy:
                        before=steps.value
                        flag.value=1
                        awake.set()
                        stop=tick()+2_000_000_000
                        while steps.value==before:
                            if tick()>stop:raise TimeoutError("background")
                    for i in range(x,min(m,x+32)):
                        assert ready.wait(WAIT)
                        ready.clear()
                        a[k,0]=k+1
                        release=tick()+int(rng.integers(45_000,110_001))
                        while tick()<release:pass
                        progress=steps.value
                        signal=tick()
                        go.set()
                        assert ready.wait(WAIT)
                        start,end=a[k,1:]
                        assert release<=signal<start<end
                        raw[i,busy]=release,signal,start,end,progress
                        k+=1
                    if busy:
                        flag.value=0
                        assert ack.wait(WAIT) and steps.value>before
                        ack.clear()
            if seed:yield seed,raw
        assert k==count
        done.value=1
        awake.set()


def seal():
    return {f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in
            ("plan10.md","trace_lock10.json","measure10.py")}


def collect(smoke):
    pin(2)
    order=[int(i) for i in np.random.default_rng(10844).permutation(list(SEEDS))] if not smoke else []
    spec=[(0,*lengths(70000),128),(69005,*lengths(70000),160 if smoke else T-1)]
    spec.extend((s,*lengths(s),T-1) for s in order)
    origin=tick()
    records={}
    with socket.socket() as l:
        l.bind(("127.0.0.1",0))
        l.listen(1)
        l.settimeout(WAIT)
        with worker(peer,l.getsockname()[1],spec):
            with l.accept()[0] as s:
                for seed,d in exchange(s,spec,False):
                    records[seed]=d
                    if seed==69005:print("TCP leg us",np.percentile(np.diff(d)[:,::2],[50,95],axis=0)*.001)
    print("TCP seconds",round((tick()-origin)*1.e-9,1),flush=True)
    for idx,(seed,a) in enumerate(interrupts([(s,n-2) for s,u,r,n in spec])):
        if seed==69005:print("wake us",np.percentile(a[:,:,2]-a[:,:,1],[50,95],axis=0)*.001)
        if not smoke:
            with (DIR/f"{seed}.npz").open("xb") as f:
                np.savez_compressed(f,seed=seed,packet=records.pop(seed),trigger=a,rank=idx)
        if idx%8==0:print("wake",idx,round((tick()-origin)*1.e-9,1),flush=True)
    if not smoke:
        assert not records
        with (DIR/"system.json").open("x") as f:
            json.dump(dict(order=order,clock=vars(time.get_clock_info("perf_counter")),
                host=platform.platform(),cpu=platform.processor(),trigger_cpu=2,worker_cpu=4,
                bg_priority="below normal",threads=1),f,indent=2)


if __name__=="__main__":
    assert __debug__
    if sys.argv[1:]==["smoke"]:
        from radio15 import SMOKE
        dev=Profile(layout(SMOKE))
        lengths=lambda _: (64*(dev.bins+dev.aps),12800+64*dev.aps)
        collect(True)
    elif sys.argv[1:]==["freeze"]:
        with (ROOT/"timing_lock10.json").open("x") as f:json.dump(seal(),f,indent=2)
    else:
        assert not sys.argv[1:] and json.loads((ROOT/"timing_lock10.json").read_text())==seal()
        DIR.mkdir()
        collect(False)

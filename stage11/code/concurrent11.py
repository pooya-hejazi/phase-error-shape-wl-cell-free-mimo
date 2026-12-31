"""Two open-loop TCP sources using a common release clock. Loopback only."""
from setup11 import ROOT,SEEDS,sizes,sys,np,json,hashlib
from measure10 import worker,mp,pin,fill,HEADER,socket,tick,socket_setup,WAIT
from contextlib import ExitStack
from time import get_clock_info

FOLDER=ROOT/"queues11"
PERIOD=1_000_000


def schedule(smoke=False):
    rng=np.random.default_rng(110522)
    ids=rng.permutation(list(SEEDS)).tolist()
    paths=[(0,128),(79005,128 if smoke else 3071)]
    if not smoke:paths.extend((seed,3071) for seed in ids)
    trials=[]
    for seed,n in paths:
        for busy in rng.permutation(2):
            trials.append((seed,int(busy),n,sizes(seed)[0]))
    return trials


def send(port,side,plan,barrier,epoch):
    pin(2+side*4)
    with socket.create_connection(("127.0.0.1",port),timeout=WAIT) as s:
        socket_setup(s)
        for k,(_,loaded,n,b) in enumerate(plan):
            size=8000 if side else b
            packet=bytearray([size%251])*size
            barrier.wait(timeout=WAIT)
            start=epoch.value
            for i in range(n):
                due=start+i*PERIOD
                while tick()<due:pass
                if side and not loaded:continue
                HEADER.pack_into(packet,0,4096*k+i,size,tick())
                s.sendall(packet)
            barrier.wait(timeout=WAIT)


def sink(port_out,side,plan,barrier,data):
    pin(4+side*4)
    with socket.socket() as l:
        l.bind(("127.0.0.1",0))
        l.listen(1)
        l.settimeout(WAIT)
        port_out.send(l.getsockname()[1])
        result=np.frombuffer(data,dtype=np.int64).reshape(-1,3071,2)
        with l.accept()[0] as s:
            socket_setup(s)
            for k,(_,loaded,n,b) in enumerate(plan):
                size=8000 if side else b
                packet=bytearray(size)
                barrier.wait(timeout=WAIT)
                if loaded or not side:
                    for i in range(n):
                        end=fill(s,packet)
                        j,length,beg=HEADER.unpack_from(packet)
                        assert j==4096*k+i and length==size and packet[-1]==size%251
                        result[k,i]=beg,end
                barrier.wait(timeout=WAIT)


def seal():
    names=["concurrent11.py","setup_lock11.json","host11.json","plan11.md","traffic11.md"]
    return {f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in names}


def collect(smoke):
    plan=schedule(smoke)
    barrier=mp.Barrier(5)
    epoch=mp.RawValue("q")
    buf=[mp.RawArray("q",len(plan)*3071*2) for _ in range(2)]
    raw=[np.frombuffer(a,dtype=np.int64).reshape(-1,3071,2) for a in buf]
    with ExitStack() as stack:
        for side in range(2):
            client,server=mp.Pipe(False)
            stack.enter_context(worker(sink,server,side,plan,barrier,buf[side]))
            assert client.poll(WAIT)
            port=client.recv()
            stack.enter_context(worker(send,port,side,plan,barrier,epoch))
        for k,(seed,busy,n,b) in enumerate(plan):
            until=tick()+WAIT*1_000_000_000
            while barrier.n_waiting<4:
                if tick()>until:raise TimeoutError("workers not ready")
            epoch.value=tick()+20_000_000
            barrier.wait(timeout=WAIT)
            barrier.wait(timeout=WAIT)
            due=epoch.value+np.arange(n)*PERIOD
            a,s=[x[k,:n].copy() for x in raw]
            for jobs in ([a,s] if busy else [a]):
                assert (jobs[:,0]>=due).all() and (jobs[:,1]>jobs[:,0]).all()
                assert np.all(np.diff(jobs,axis=0)>0)
            if not busy:assert not s.any()
            if smoke:
                print(seed,busy,"us",np.percentile((a[:,1]-due)*.001,[50,99,100]),flush=True)
            elif seed:
                with (FOLDER/f"{seed}_{busy}.npz").open("xb") as f:
                    np.savez_compressed(f,seed=seed,loaded=busy,rank=k,size=b,release=due,core=a,side=s)
                if k%8==3:print("completed pair",k//2,flush=True)
    if not smoke:
        with (FOLDER/"manifest.json").open("x") as f:
            json.dump(dict(plan=plan,period_ns=PERIOD,source=[2,6],sink=[4,8],
                           clock=vars(get_clock_info("perf_counter"))),f,indent=2)


if __name__=="__main__":
    assert __debug__
    sig=ROOT/"traffic_lock11.json"
    if sys.argv[1:]==["smoke"]:collect(True)
    elif sys.argv[1:]==["freeze"]:
        with sig.open("x") as f:json.dump(seal(),f,indent=2)
    else:
        assert not sys.argv[1:] and json.loads(sig.read_text())==seal()
        FOLDER.mkdir()
        collect(False)

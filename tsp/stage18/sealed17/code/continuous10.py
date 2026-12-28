"""A single oscillator and diffuse trajectory per geometry. Truth is scored only after selection."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
from stream import np,ROOT,W,LOOPS,loop_path,layout,NOISE,ALPHA,K,L,B,TAU,N,Q,cn,save
from stream7 import (Setup,Gate,ENTRY,tick,nominal,serving,noise_model,spatial,metric)
from compact7 import BASE,CENTERS,INDEX,lift,apply
from live.receiver7 import real_maps
from rates import score,WIDTH,TOTAL
from regime import template
from episode import PAYLOAD,FIRST
import json,sys,hashlib,platform

T=3072
EPOCH=512
SEEDS=range(70000,70056)
SCENES=("rise8","rise16","mild8","mild16","pulse8","pulse16")
NAMES=("hold","clock_only","clock_gate","bank","full","path","strength","c4","c8","c16","c32")
COMPONENTS=("local","nom","raw","merge","state","clock","bank","solve","dec","path","c4","c8","c16","c32")
SETUP=("route","gate","base","delta","clock","stationary","c4","c8","c16","c32")
assert (T,EPOCH,TAU,N,FIRST)==(6*512,512,10,4,3)


def schedules(seed):
    rng=np.random.default_rng([100480,seed])
    order=rng.permutation(SCENES)
    onsets=np.arange(6)*EPOCH+rng.integers(64,352,6)
    if 70048<=seed<=70055:
        order=np.array(["base"]*6)
    scale=np.ones(T)
    speed=np.ones(T,int)
    for t,name in zip(onsets,order):
        if name=="base":continue
        region=slice(t,t+(8 if name.endswith("8") else 16))
        if name.startswith("pulse"):speed[region]=4
        else:scale[region]=2 if name.startswith("rise") else 1.5
    if seed in SEEDS:
        quiet=seed>=70048
        assert (scale!=1.).sum()==(0 if quiet else 48)
        assert (speed!=1).sum()==(0 if quiet else 24)
    return order,onsets,scale,speed


def blocks(net,seed):
    _,_,amp,step=schedules(seed)
    rng=np.random.default_rng([100481,seed])
    u,a,e=net.variances
    ue=loop_path(rng,LOOPS[0],amp[:,None]*np.sqrt(u),step)
    ap=loop_path(rng,LOOPS[1],amp[:,None]*np.sqrt(a),step)
    users=net.ue[::L//B].reshape(-1)
    sigma=np.sqrt(net.diff[...,None])
    rho=.72
    for start in range(0,T,W):
        sl=slice(start,start+W)
        priv=rng.normal(size=(W,K,L))*np.sqrt(e)
        diffuse=cn(rng,(W,K,L,N))
        if start:
            priv[0]=rho*last_e+np.sqrt(1-rho*rho)*priv[0]
            diffuse[0]=ALPHA*last_g+np.sqrt(1-ALPHA**2)*diffuse[0]
        priv[1:]*=np.sqrt(1-rho*rho)
        diffuse[1:]*=np.sqrt(1-ALPHA**2)
        for t in range(1,W):
            priv[t]+=rho*priv[t-1]
            diffuse[t]+=ALPHA*diffuse[t-1]
        last_e=priv[-1].copy()
        last_g=diffuse[-1].copy()
        angle=ue[sl,:,None]-ap[sl,None,:]+priv
        h=(net.ell+sigma*diffuse)*np.exp(1j*angle)[...,None]
        y=h[:,users].reshape(W,TAU,Q,L,N).sum(2)+np.sqrt(NOISE)*cn(rng,(W,TAU,L,N))
        yield start,y,h


class Summary(Gate):
    def local(self,older,latest):
        d=latest-older
        x=(d.real*d.real+d.imag*d.imag).sum(-1)
        j=(self.w.reshape(TAU,L)*x).sum(0)
        z=np.einsum("pan,pan->a",self.q.reshape(TAU,L,N).conj(),latest).real
        return j,z

    def merge(self,j,z):
        j=j.sum()-self.bias
        consecutive=self.age==0
        active=bool(j>(.85*ENTRY if consecutive else ENTRY))
        value=(j+self.j)*.5 if consecutive else j
        self.j=j
        self.age=0 if active else self.age+1
        if active:
            self.clock=bool(consecutive and value>.042 and z.sum()>.888)
        if self.clock:return ("clock" if active else "hold"),0.
        if active:return "active",.25*max(0.,min(1.,(value-.028)/.010))
        return ("return" if self.age<=16 else "hold"),0.


def clock_cov():
    v,profile=template("clock")
    lag=abs(np.subtract.outer(np.arange(4),np.arange(4)))
    return np.stack([x.flat[0]*p[lag] for x,p in zip(v,profile)],-1)


class Profile(Setup):
    def __init__(self,net):
        t=tick()
        self.serve=s=serving(net)
        r=s[0].ravel()
        local=(r[:,None]//(L//B))*L+net.ap[r]
        self.loc=local[:,None,:]+TAU*L*np.arange(2,-1,-1)[None,:,None]
        self.bins=int(np.unique(local).size)
        self.aps=int(np.unique(s[2]).size)
        a=tick()
        self.gate=Summary(net)
        b=tick()
        self.basis=spatial(net,s)
        self.nom=real_maps(self.basis,BASE[None])[0]
        self.v0=noise_model(net,s[2],nominal()[0])
        c=tick()
        self.delta=noise_model(net,s[2],nominal(4)[0])-self.v0
        d=tick()
        self.fast=real_maps(self.basis,clock_cov()[None])[0]
        e=tick()
        cov=np.stack((BASE,BASE))
        cov[0,:,:,:2]*=2.25
        cov[1,:,:,:2]*=4
        self.mid,self.high=real_maps(self.basis,cov)
        f=tick()
        levels=[]
        self.book=np.empty((32,80,16,49),np.float32)
        for i in range(0,32,4):
            self.book[i:i+4]=real_maps(self.basis,lift(CENTERS[i:i+4]))
            if i+4 in (4,8,16,32):
                levels.append(tick()-f)
        self.costs=np.r_[np.diff([t,a,b,c,d,e,f]),levels]
        assert len(self.costs)==len(SETUP)
        self.raw=Gate(net)
        self.reset()

    def compressed(self,x,weight,n):
        C=INDEX[:n]
        j=(C[:,:8]@self.z+C[:,8]).argmax()
        est=apply(self.book[j],x).astype(np.complex128)
        return metric(est,self.v0,self.delta,weight)


def signed(data,result):
    v,b,q=result
    ch=(v.conj()[:,None,:]@data)[:,0]
    return score(ch.diagonal(),1+(abs(ch)**2).sum(1),b,q).sum()


def trace(seed,check=False):
    net=layout(seed)
    s=Profile(net)
    if check:
        from episode import receiver
        from compact7 import pack
        for model,mat in ((template("clock"),s.fast),(nominal(4),s.high),(nominal(2.25),s.mid),(nominal(),s.nom)):
            rec=receiver(net,s.serve,*model)
            np.testing.assert_allclose(mat,pack(rec["w"].reshape(80,8,-1),rec["b"].reshape(80,8),np.float64),atol=2.e-10,rtol=0.)
    ns=np.zeros((T,len(COMPONENTS)),np.int64)
    vals=np.zeros((T,len(NAMES)))
    acts=np.zeros((T,3),np.uint8)
    pilots=np.empty((W+3,TAU,L,N),complex)
    for start,y,truth in blocks(net,seed):
        pilots[3:]=y
        for j in range(W):
            i=j+start
            if i<FIRST:continue
            older,latest=pilots[j+1],pilots[j+2]
            a=tick()
            local=s.gate.local(older,latest)
            b=tick()
            x,nom=s.nominal(pilots[j:j+3])
            c=tick()
            raw,ref=s.raw.step(older,latest)
            d=tick()
            branch,weight=s.gate.merge(*local)
            e=tick()
            s.update(branch)
            f=tick()
            ns[i,:5]=np.diff([a,b,c,d,e,f])
            assert raw==branch and abs(weight-ref)<1.e-12 and s.gate.age==s.raw.age
            active=s.gate.age==0
            clock=branch=="clock"
            history=branch in ("active","return")
            track=s.gate.age<=16
            acts[i]=active,clock,track
            data=truth[j].transpose(1,2,0)[s.serve[2]].reshape(K,WIDTH,K)
            vals[i]=signed(data,nom)
            if not track:continue
            if active:
                a=tick()
                alt=s.clock(x)
                ns[i,5]=tick()-a
                vals[i,1]=signed(data,alt)
                if clock:
                    vals[i,[2,3,4,7,8,9,10]]=vals[i,1]
            # Non-switching history policies may continue while the mixed selector holds.
            a=tick()
            w=real_maps(s.basis,lift(s.z[None]))[0]
            est=apply(w,x)
            b=tick()
            full=metric(est,s.v0,s.delta,.25 if clock else weight)
            c=tick()
            path=metric(est,s.v0,s.delta,.25 if active else 0.)
            d=tick()
            ns[i,7:10]=b-a,c-b,d-c
            vals[i,5]=signed(data,path)
            vals[i,6]=signed(data,full)
            if clock:assert vals[i,6]==vals[i,5]
            if not history:continue
            vals[i,4]=vals[i,6]
            # Rotate candidate order so no bank always follows the dense solve.
            for k in range(5):
                m=(seed+i+k)%5
                a=tick()
                alt=s.stationary(x,branch,weight) if m==0 else s.compressed(x,weight,2**(m+1))
                elapsed=tick()-a
                ns[i,6 if m==0 else 9+m]=elapsed
                vals[i,3 if m==0 else 6+m]=signed(data,alt)
        pilots[:3]=pilots[-3:]
    assert np.isfinite(vals).all() and (ns[3:,:5]>0).all()
    assert np.all((ns[:,5]>0)==(acts[:,0]>0)) and np.all((ns[:,7]>0)==(acts[:,2]>0))
    return dict(seed=seed,aps=s.aps,bins=s.bins,setup=s.costs,ns=ns,
                flags=acts,payload=vals,order=schedules(seed)[0],onsets=schedules(seed)[1])


def manifest():
    files=["plan10.md","continuous10.py","compact7.py","stream7.py","live/receiver7.py",
           "regime.py","temporal.py","oscillator.py","stream.py","episode.py","rates.py",
           "evidence.py","alarms6.py","limits6.json","history6.py","actions6.py","calibrate.py","train5.py","detectors.py"]
    return {f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}


if __name__=="__main__":
    assert __debug__
    if sys.argv[1:]==["smoke"]:
        result=trace(69001,True)
        print(result["setup"]*1.e-6,result["flags"].sum(0))
        print("scratch solve ms",np.median(result["ns"][result["ns"][:,7]>0,7])/1.e6)
        sys.exit(0)
    if sys.argv[1:]==["freeze"]:
        with (ROOT/"trace_lock10.json").open("x") as f:json.dump(manifest(),f,indent=2)
        sys.exit(0)
    assert not sys.argv[1:] and manifest()==json.loads((ROOT/"trace_lock10.json").read_text())
    part=ROOT/"traces10"
    part.mkdir(exist_ok=True)
    before=tick()
    trace(69002,True)
    for seed in SEEDS:
        path=part/f"{seed}.npz"
        if path.exists():
            raise FileExistsError(path)
        res=trace(seed)
        np.savez_compressed(path,**res)
        print(seed,round((tick()-before)*1.e-9,1),flush=True)
    (ROOT/"host10.json").write_text(json.dumps(dict(system=platform.platform(),cpu=platform.processor(),
        python=platform.python_version(),numpy=np.__version__,threads=os.environ["OPENBLAS_NUM_THREADS"],
        timer="perf_counter_ns",modes=NAMES,time_columns=COMPONENTS,setup_columns=SETUP),indent=2))

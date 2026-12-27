"""Known stationary receiver templates and hidden time-varying truth."""
from stream import np,F,REF,LOOPS,K,L
from episode import nominal

STATES=("base","quiet","medium","high","clock","ue","ap","memory","private","split")
MAIN=("base","rise16","rise32","rise64","pulse32","clock","ue","ap","memory","medium","split","private")
EXTRA=("rise8","double","twice")
# Additional, separately tested short pulses.
DURATION={"rise"+str(k):k for k in (8,16,32,64)}
DURATION.update(pulse32=32,twice=32,pulse8=8,pulse16=16,mild8=8,mild16=16)
# All template design quantities are fixed population choices, never test variances.
U,A,E=[(a*a+a*b+b*b)/3 for a,b in ((.19,.33),(.22,.38),(.06,.16))]
FAST={"clock":(4,4),"ap":(1,4),"ue":(4,1),"double":(2,2)}
SCALE={"quiet":.25,"medium":1.5,"high":2.}


def switched(net,seed,scene,stationary=False):
    rng=np.random.default_rng([550001,seed])
    t=0 if stationary else int(rng.integers(64,352))
    if scene=="base":
        t=F
    windows=[slice(t,t+DURATION.get(scene,F))]
    if scene=="twice":
        windows.append(slice(t+80,t+112))
    name="high" if scene.startswith("rise") or scene=="twice" else "clock" if scene.startswith("pulse") else "medium" if scene.startswith("mild") else scene
    assert name in STATES+("double",)
    u,a,e=net.variances
    su=np.tile(np.sqrt(u),(F,1))
    sa=np.tile(np.sqrt(a),(F,1))
    se=np.ones(F)
    rho=np.full(F,REF[2])
    ku,ka=np.ones((2,F),int)
    for sl in windows:
        ku[sl],ka[sl]=FAST.get(name,(1,1))
        if name in SCALE:
            su[sl]*=SCALE[name]
            sa[sl]*=SCALE[name]
        if name=="split":
            for arr in (su,sa):
                arr[sl]*=np.where(rng.permutation(arr.shape[1])<arr.shape[1]//2,.25,2.2)
        if name=="memory":
            rho[sl]=.1
        if name=="private":
            rho[sl]=.2
            se[sl]=3.8
    return t,su,sa,se[:,None,None]*np.sqrt(e),rho,ku,ka


def loop_kernel(which,step):
    a,_,p,_=LOOPS[which]
    return np.array([(np.linalg.matrix_power(a,step*d)@p)[0,0] for d in range(11)])


def template(key):
    if key=="base":
        return nominal()
    su,sa=FAST.get(key,(1,1))
    if key in FAST or key=="memory":
        return nominal()[0],(loop_kernel(0,su),loop_kernel(1,sa),(.10 if key=="memory" else .70)**np.arange(11))
    power=((.25**2+2.2**2)/2 if key=="split" else SCALE.get(key,1.)**2)
    ve=E*(3.8**2 if key=="private" else 1.)
    r={"private":.2,"memory":.10}.get(key,REF[2])
    return ((np.full(K,U*power),np.full(L,A*power),np.full((K,L),ve)),
            (loop_kernel(0,su),loop_kernel(1,sa),r**np.arange(11)))

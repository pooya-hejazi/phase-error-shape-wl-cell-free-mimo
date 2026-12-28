"""Frozen-mask spatial comparisons. No new timing is assigned by this analysis."""
import ablation18 as a
from ablation18 import np,sys,K,WIDTH,rp,adj
from types import SimpleNamespace
OPTIONS=((2,1),(2,2),(2,3),(2,0),(1,1),(1,0))
def tag(d,r):
    return 'd%d_'%d+('all' if r==0 else 'r%d'%r)
def prepare(net,serve,V,E,limit,check=True):
    aps=serve[2]
    loc,order,count=a.selection(net,aps)
    r=min(limit or K-1,int(count.max()))
    bg=V.copy()
    slots=[]
    means=[]
    for i in range(r):
        sel=a.change(net,aps,loc,order[:,i],E)
        use=count>i
        bg[use]+=sel.delta[use]
        slots.append(np.where(sel.shared,sel.slots,K*WIDTH))
        means.append(np.where(sel.shared|~use[:,None],0.,sel.m))
    if check:assert np.linalg.eigvalsh(bg).min()>=1-1.e-7
    return SimpleNamespace(R=np.linalg.inv(bg),r=r,
        slots=np.stack(slots,-1) if r else None,means=np.stack(means,-1) if r else None)

def woodbury(model,h,pred):
    R=model.R
    y=R@h[...,None]
    if model.r==0:return y[...,0]
    padded=np.concatenate((pred.reshape(len(pred),-1),np.zeros((len(pred),1))),axis=1)
    z=padded[:,model.slots]+model.means
    u=R@z
    M=np.eye(model.r)+adj(z)@u
    rhs=adj(z)@y
    t=rhs/M if model.r==1 else np.linalg.solve(M,rhs)
    return (y-u@t)[...,0]
def from_r(h,r):
    mag=np.linalg.norm(r,axis=-1)
    v=r/np.where(mag>0,mag,1.)[...,None]
    v[mag==0,0]=1.
    q=1/(1+(h.conj()*r).sum(-1).real)
    return v,mag*q,q
def rank_scores(args,path):
    seed,first,batch=args
    s,_,_,x=a.records(args,path)
    net=a.radio.c.layout(seed)
    serve=a.radio.c.serving(net)
    f,_,_,aps=a.sp.profile(net)
    E={d:a.fit(net,serve,d)['W'][2] for d in (1,2)}
    models={tag(d,r):prepare(net,serve,f[2],E[d],r) for d,r in OPTIONS}
    total={k:0. for k in models}
    previous=np.zeros((1,K,WIDTH),complex)
    offset=0
    for pilots,data in a.slices(net,seed,f,aps):
        stop=offset+len(pilots)
        mask=x.ok[offset:stop]&x.used[offset:stop]
        future=a.apply(f[-1],pilots)
        past=np.concatenate((previous,future[:-1]))[mask]
        previous=future[-1:]
        if mask.any():
            h=a.apply(f[1],pilots[mask])
            val=s[offset:stop][mask]
            data=data[mask]
            for (d,r),(key,model) in zip(OPTIONS,models.items(),strict=True):
                z=woodbury(model,h,past if d==2 else h)
                variant=a.value(data,from_r(h,z))
                if (d,r)==(2,1):np.testing.assert_allclose(variant,val[:,2],rtol=1.e-9,atol=2.e-7)
                total[key]+=float((variant-val[:,1]).sum())
        offset=stop
    assert offset==len(s)
    base=s[x.ok,1].sum()*rp.SCALE
    row=dict(seed=seed,batch=batch,quiet=int(seed in a.studyquiet),rank0=base)
    for k,g in total.items():
        row[k]=base+rp.SCALE*g
        row['gain_'+k]=rp.SCALE*g
        row['vs_one_'+k]=(g-total['d2_r1'])*rp.SCALE
    counts=a.selection(net,aps)[2]
    row['mean_eligible']=counts.mean()
    row['max_eligible']=int(counts.max())
    row['joint_us']=np.median(np.load(a.FROZEN/'data/radio'/f'{seed}.npz')['ns'][:,[0,2]].sum(axis=1))/1000
    return row

if __name__=='__main__':
    a.save(a.run(rank_scores,int(sys.argv[1]) if len(sys.argv)>1 else 2),'ranks18')

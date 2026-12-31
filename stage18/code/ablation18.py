"""Post-hoc contrasts on the fixed Stage 17 calendars. C=CL, W=WL."""
from reconstruct import (np,sys,ROOT,FROZEN,SEEDS,radio,sp,rp,apply,run,records,slices,
                         direct,rank1,value,K,N,WIDTH)
from temporal import filters,L,adj
from compact7 import pack
import residual16 as res
import csv,json
from types import SimpleNamespace
U=np.arange(K)
AP=WIDTH//N
KEYS='CW'
def fit(net,serve,d):
    e=res.endpoint(res.geometry(net,serve),1,delay=d)
    B,M,y,h=e[:4]
    result={}
    for key,w in zip(KEYS,filters(B,M)):
        mat=pack(w,h-(w@y[...,None])[...,0],np.float64)
        V=res.corrected(e,res.affine(mat[None]))[0]
        Re=np.stack([V[:,i*N:(i+1)*N,i*N:(i+1)*N] for i in range(AP)],1)-e[5]
        assert np.linalg.eigvalsh(Re).min()>-1e-8
        result[key]=mat,V,Re
    return result

def selection(net,aps):
    loc=np.full((K,L),-1)
    loc[U[:,None],aps]=np.arange(AP)
    coverage=loc[:,aps]>=0
    p=(coverage*net.power[:,aps]).sum(-1)
    p[U,U]=-1
    return loc,np.argsort(-p,axis=0,kind='stable').T,(p>0).sum(axis=0)

def change(net,aps,loc,j,errors):
    other=loc[j[:,None],aps]
    shared=other>=0
    ell=net.ell[j[:,None],aps]
    diff=net.diff[j[:,None],aps]
    u,p,e=sp.nominal()[0]
    mu=ell*np.exp(-.5*(u[j,None]+p[aps]+e[j[:,None],aps]))[...,None]
    m=mu.reshape(K,WIDTH)
    delta=-m[:,:,None]*m[:,None,:].conj()
    for i in range(AP):
        part=slice(i*N,(i+1)*N)
        C=ell[:,i,:,None]*ell[:,i,None,:].conj()+diff[:,i,None,None]*np.eye(N)-mu[:,i,:,None]*mu[:,i,None,:].conj()
        delta[:,part,part]+=shared[:,i,None,None]*(errors[j,other[:,i]]-C)
    slots=((j[:,None]*AP+np.maximum(0,other))[...,None]*N+np.arange(N)).reshape(K,WIDTH)
    return SimpleNamespace(delta=delta,slots=slots,shared=np.repeat(shared,N,axis=1),m=m,other=other,j=j)

def forecast(pred,c):
    return np.where(c.shared,pred.reshape(len(pred),-1)[:,c.slots],c.m)

def diag_error(net,aps,sel,one,two):
    j=sel.j
    powers=[N*net.power[U[:,None],aps].sum(),N*(net.power[j[:,None],aps]*(sel.other>=0)).sum()]
    out={}
    for a in KEYS:
        for i,E in enumerate([one[a][2],two[a][2]]):
            ms=np.trace(E,axis1=-2,axis2=-1).real
            num=ms.sum() if i==0 else (ms[j[:,None],sel.other]*(sel.other>=0)).sum()
            out[f'nom{i+1}_{a}']=num/powers[i]
    return out

def target(data,j):
    return data[:,U,:,j].transpose(1,0,2)

def ablate(args,path):
    seed,first,batch=args
    s,m,w,x=records(args,path)
    net=radio.c.layout(seed)
    serve=radio.c.serving(net)
    aps=serve[2]
    f=sp.profile(net)[0]
    one,two=[fit(net,serve,d) for d in [1,2]]
    loc,order,count=selection(net,aps)
    j=order[:,0]
    c={a:change(net,aps,loc,j,two[a][2]) for a in KEYS}
    row=dict(seed=seed,batch=batch,quiet=int(seed in studyquiet),no_shared=int((count==0).sum()),
             cross_pilot=int(((count>0)&(serve[0][:,0]//50!=serve[0][j,0]//50)).sum()))
    row.update(diag_error(net,aps,c['W'],one,two))
    inv={a:np.linalg.inv(one[a][1]) for a in KEYS}
    R={a+b:np.linalg.inv(one[a][1]+c[b].delta) for a in KEYS for b in KEYS}
    np.testing.assert_allclose(R['WW'],f[4],atol=1e-8,rtol=1e-8)
    prev={a:np.zeros((1,K,WIDTH),complex) for a in KEYS}
    den=np.zeros(2)
    num={a:np.zeros(2) for a in KEYS}
    scores=[]
    for pilots,data in slices(net,seed,f,aps):
        skip=0 if scores else 1
        true1=target(data,U)
        true2=target(data,j)[skip:]*c['W'].shared
        den+=[(abs(h)**2).sum() for h in (true1,true2)]
        H,Z={},{}
        for a in KEYS:
            H[a]=apply(one[a][0],pilots)
            pred=apply(two[a][0],pilots)
            Z[a]=forecast(np.concatenate((prev[a],pred[:-1])),c[a])
            prev[a]=pred[-1:]
            num[a]+=[(abs(H[a]-true1)**2).sum(),(abs(Z[a][skip:]*c[a].shared-true2)**2).sum()]
        vals={}
        for a in KEYS:
            vals['M'+a]=value(data,direct(H[a],one[a][1],True))
            vals['W'+a]=value(data,direct(H[a],inv[a]))
            for b in KEYS:
                v=value(data,direct(H[a],rank1(R[a+b],Z[b])))
                if skip:v[0]=vals['W'+a][0]
                vals['A'+a+b]=v
        scores.append(vals)
    assert (den>0).all()
    score={k:np.concatenate([v[k] for v in scores]) for k in scores[0]}
    np.testing.assert_allclose(np.column_stack([score[i] for i in ('MW','WW','AWW')]),s,atol=2e-7,rtol=1e-9)
    for a in KEYS:
        row['emp1_'+a],row['emp2_'+a]=num[a]/den
        row['M'+a]=score['M'+a][m.ok].sum()*rp.SCALE
        row['W'+a]=score['W'+a][w.ok].sum()*rp.SCALE
        row['B'+a]=score['W'+a][x.ok].sum()*rp.SCALE
        for b in KEYS:
            k='A'+a+b
            row[k]=np.where(x.used,score[k],score['W'+a])[x.ok].sum()*rp.SCALE
    for a in KEYS:
        row['desired_given_'+a]=row['AW'+a]-row['AC'+a]
        row['interferer_given_'+a]=row['A'+a+'W']-row['A'+a+'C']
        for b in KEYS:row['gain_'+a+b]=row['A'+a+b]-row['B'+a]
    row['interaction']=row['interferer_given_W']-row['interferer_given_C']
    for suffix in ('nom1_','nom2_','emp1_','emp2_','M','W'):
        row['delta_'+suffix]=row[suffix+'W']-row[suffix+'C']
    row['delta_A']=row['AWW']-row['ACC']
    row['delta_gain']=row['gain_WW']-row['gain_CC']
    assert np.isclose(row['delta_A'],row['desired_given_C']+row['interferer_given_W'])
    return row

studyquiet=radio.QUIET
def summarize(rows):
    assert [r['seed'] for r in rows]==[x[0] for x in SEEDS]
    assert all(r['batch']==s[2] and r['quiet']==int(s[0] in studyquiet) for r,s in zip(rows,SEEDS))
    report={}
    for key in list(rows[0])[3:]:
        data=np.array([r[key] for r in rows if not r['quiet']])
        quiet=np.array([r[key] for r in rows if r['quiet']])
        assert len(data)==96 and len(quiet)==16
        groups=data.reshape(16,6).mean(1)
        se=groups.std(ddof=1)/4
        mean=groups.mean()
        report[key]=dict(mean=mean,se=se,ci95=(mean+np.array([-1,1])*2.131449545559323*se).tolist(),
                         quiet=quiet.mean(),positive=int((data>0).sum()))
    return report

def save(rows,name):
    report=summarize(rows)
    dest=ROOT/'results'
    dest.mkdir(exist_ok=True)
    csvfile=dest/(name+'.csv')
    jfile=dest/(name+'.json')
    if csvfile.exists() or jfile.exists():
        with csvfile.open() as stream:old=list(csv.DictReader(stream))
        assert len(old)==len(rows)
        for actual,stored in zip(rows,old):
            assert actual.keys()==stored.keys()
            np.testing.assert_allclose(list(actual.values()),list(map(float,stored.values())),atol=1e-8,rtol=1e-9)
        saved=json.loads(jfile.read_text())
        assert saved.keys()==report.keys()
        for key,summary in report.items():
            assert saved[key].keys()==summary.keys()
            for k,val in summary.items():
                np.testing.assert_allclose(val,saved[key][k],atol=1.e-8,rtol=1.e-9)
        print(name,'reproduced from all 112 layouts')
        return
    with csvfile.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with jfile.open('x') as f:json.dump(report,f,indent=2,allow_nan=False)
    print(name,'saved')
if __name__=='__main__':
    save(run(ablate,int(sys.argv[1]) if len(sys.argv)>1 else 2),'ablation18')

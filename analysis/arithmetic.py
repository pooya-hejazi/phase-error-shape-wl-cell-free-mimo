"""Reference operation counts, not a reconstruction of BLAS micro-operations."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'stage18/code'))
import ablation18 as a
from ablation18 import np
n=16
maps=80*16*(48+48)
matvec=n*(8*n-2)
decoder=10*n+2
fixed=matvec+decoder
step=matvec+4*n+2*n+8*n*n
last=matvec+4*n+2*n+8*n-2+8*n
chol=sum(4*k+1+(n-1-k)*(8*k+2) for k in range(n))
solve=8*n*(n-1)+4*n
def one(count):
    return fixed+np.where(count,last+step*(count-1),0)
def direct(count):return 4*n*(n+1)*count+chol+solve+decoder
def ranks(seed):
    net=a.radio.c.layout(seed)
    aps=a.radio.c.serving(net)[2]
    return a.selection(net,aps)[2]
if __name__=='__main__':
    c=np.stack([ranks(s) for s,_,_ in a.SEEDS if s not in a.radio.QUIET])
    assert c.shape==(96,40) and (c==0).sum()==209
    print('W, update, last, Cholesky, triangular solves, prediction',fixed,step,last,chol,solve,maps)
    print('Counts by eligibility',np.bincount(c.ravel()),'mean',c.mean(),'max',c.max())
    print('per layout per block, variable count. cap, W, 1-step, 2-step, dense 1-step')
    for cap in [1,3,39]:
        r=np.minimum(c,cap)
        print(cap,maps+40*fixed,maps+one(r).sum(1).mean(),2*maps+40*fixed+step*r.sum(1).mean(),maps+direct(r).sum(1).mean())
    print('If padded to fixed rank for all 40 users')
    for r in [1,3,16]:print(r,maps+40*one(r),2*maps+40*(fixed+step*r),maps+40*direct(r))


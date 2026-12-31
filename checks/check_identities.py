"""Independent deterministic examples. These do not replace general proofs."""
import numpy as np

from math import sqrt,pi,erfc
from fractions import Fraction


if not __debug__: raise RuntimeError("Enable assertions")
rng=np.random.default_rng(180612)
def equal(x,y,atol=2e-10):
    np.testing.assert_allclose(x,y,atol=atol,rtol=2e-10)
def mat(n,m):
    return rng.normal(size=(n,m))+1j*rng.normal(size=(n,m))
def aug(c,p):
    return np.block([[c,p],[p.conj(),c.conj()]])
def adj(x):return x.conj().T

for trial in range(75):
    n,m=4,3
    h=mat(m,n)
    g=aug(h,np.zeros_like(h))
    r=np.diag(rng.uniform(.25,1.25,m))
    noise=aug(r,0*r)
    l=mat(n,n)
    c=l@adj(l)+np.eye(n)
    u=mat(n,n); p=(u+u.T)/30
    sig=aug(c,p)
    sig2=aug(c,-.7*p)
    assert np.linalg.eigvalsh(sig).min()>0 and np.linalg.eigvalsh(sig2).min()>0
    M=g@sig@adj(g)+noise
    cy=M[:m,:m]; z=M[:m,m:]
    w=c@adj(h)@np.linalg.inv(cy)
    q=p@h.T-w@z
    s=cy.conj()-adj(z)@np.linalg.solve(cy,z)
    f=sig@adj(g)@np.linalg.inv(M)
    f2=sig2@adj(g)@np.linalg.inv(g@sig2@adj(g)+noise)
    def loss(A):
        b=np.eye(2*n)-A@g
        return np.trace(b@sig@adj(b)+A@noise@adj(A)).real/2
    equal(loss(aug(w,0*w))-loss(f),np.trace(q@np.linalg.solve(s,adj(q))))
    D=(np.eye(2*n)-f2@g)@(sig-sig2)@adj(g)
    equal(loss(f2)-loss(f),np.trace(D@np.linalg.solve(M,adj(D)))/2)
    a=mat(n,n)
    V=a@adj(a)+np.eye(n)
    U=np.linalg.inv(V)
    for k in [1,3]:
        y=mat(n,k)
        equal(np.linalg.inv(V+y@adj(y)),U-U@y@np.linalg.solve(np.eye(k)+adj(y)@U@y,adj(y)@U))
    hc=mat(n,1).ravel()
    hf=mat(n,1).ravel()
    h0=mat(n,1).ravel()
    eig=np.linalg.eigvalsh(V)
    ell,up=eig[0],eig[-1]
    C=np.eye(n)+np.outer(h0,h0.conj())+c
    def score(x):
        norm=np.linalg.norm(x)
        v=x/norm
        s=np.vdot(v,V@v).real
        w=x/s
        tau=1+np.vdot(x,w).real
        d=w/tau
        lnI=1+np.log(tau)-tau+2*np.vdot(w,h0).real-np.vdot(w,C@w).real/tau
        return w,d,tau,lnI
    wc,dc,tc,ic=score(hc)
    wf,df,tf,iff=score(hf)
    equal(ic-iff,np.vdot(wc-wf,2*h0-C@(dc+df)).real+np.log(tc/tf)+(tc-tf)*(np.vdot(dc,C@df).real-1))
    e=np.linalg.norm(hc-hf)
    assert np.linalg.norm(wc-wf)<=up*e/ell**2
    assert abs(tc-tf)<=(up+ell)*(np.linalg.norm(hc)+np.linalg.norm(hf))*e/(2*ell**2)
print('75 numerical cases for mismatch, WL gain, rank-1 and rank-3 updates, score identity and decoder bounds passed.')
a=Fraction(1,2)
g=lambda t:(5*(a*a+t*t)-8*a*t)/(3*(9-(a+t)**2))
dg=lambda t:6*(5*t-4*a+a**3-a*t*t)/(9-(a+t)**2)**2
opt=(10-sqrt(85))/2
assert [g(t) for t in (Fraction(1,4),Fraction(3,8),a)]==[Fraction(1,45),Fraction(29,1581),Fraction(1,48)]
equal(dg(opt),0)
print('Interior example: t*, robust gain, lower-end fit guaranteed gain',opt,g(opt),g(.25)+.25*dg(.25))
for L in [2,3,7]:
    for d in range(1,7):
        r=.45**d
        s=.1
        b,c=16*r*r/81,4*r/81
        eye=np.eye(L); off=np.ones((L,L))-eye
        D0=80/81+s; D=D0*eye+8/81*off
        theta=-32*r/(80+81*s)
        P=-b*eye+theta*c*off
        equal(P@np.linalg.inv(D),-b*eye/D0)
        equal(np.trace(P@np.linalg.solve(D,P.T)),L*b*b/D0)
print('Observation-schedule identities at 3 AP counts and 6 lags passed.')
for K in range(1,33):
    J=(K+1)//2
    q,b=np.divmod(np.arange(K),2)
    r=np.arange(J)[:,None]
    plain=np.exp(1j*pi*(r*q/J+b/4))
    signed=(-1)**(r*q)*plain
    rv=lambda z:np.vstack([z.real,z.imag])
    equal(rv(signed**2).T@rv(signed**2),J*np.eye(K))
    assert np.linalg.matrix_rank(rv(signed))==K
print('Full real rank and Gram matrix at K = 1 to 32. Condition numbers at K=32',np.linalg.cond(rv(plain)),np.linalg.cond(rv(signed)))
for rr,phi,c1 in [(.94,.09,.96),(.88,.16,.92)]:
    t=2*rr*np.cos(phi); a=rr**2
    p=2-t; i=1-t+a; C=i*(2*c1+1-t-a); D=t-(1+a)*c1
    v=.2*min(C/(i*i),(D+C/6)/(i*i/6+p*(p-i)))
    f=C-i*i*v
    w=D+f/6-p*(p-i)*v
    A=np.array([[1-p,1],[-i,1]])
    Q=np.diag([w,0])+f*np.array([[1/3,.5],[.5,1]])+v*np.outer([p,i],[p,i])
    P=np.linalg.solve(np.eye(4)-np.kron(A,A),Q.reshape(4)).reshape(2,2)
    equal(P[0,0],1);equal((A@P)[0,0],c1)
    for r in [8,16]:
        Z=P.copy()
        for j in range(1,r+1):
            Z=A@Z@A.T+4*Q
            Aj=np.linalg.matrix_power(A,j)
            equal(Z-P,3*(P-Aj@P@Aj.T))
        t=Z-P
        for j in range(1,12):
            Z=A@Z@A.T+Q
            Aj=np.linalg.matrix_power(A,j)
            equal(Z-P,Aj@t@Aj.T)
print('Loop calibration, isolated burst and recovery recursions passed. Two-sided normal tail at SD 0.755:',erfc(pi/(2*.755*sqrt(2))))
print('All numerical examples passed.')


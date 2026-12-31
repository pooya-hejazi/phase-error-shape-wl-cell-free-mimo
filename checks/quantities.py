"""Independent arithmetic and table checks specific to the revised paper."""
from pathlib import Path
import numpy as np
import sys,math
base=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(base/'analysis'),str(base/'stage18/code')]
from users import report,radio,r
from oscillator import LOOPS
def check(actual,expected,decimals):
    np.testing.assert_allclose(actual,expected,rtol=0,atol=.500001*10**(-decimals))
def run():
    for length,expected in [(8,[.489,.672,.847,.370,.531]),(16,[.594,.755,.974,.450,.596])]:
        S=[]
        for a,q,p,_ in LOOPS:
            v=p.copy()
            trajectory=[]
            for t in range(length+64):
                v=a@v@a.T+q*(4 if t<length else 1)
                trajectory.append(v[0,0])
            assert np.argmax(trajectory)==length-1
            S.append(np.array(trajectory))
        u,b=S
        high=np.sqrt(u.max())*.33,np.sqrt(b.max())*.38
        numbers=[*high,np.sqrt((u*.33**2+b*.38**2+.16**2).max()),np.sqrt(u.max())*.25,np.sqrt(b.max())*.30]
        check(numbers,expected,3)
        print(length,'blocks, upper terminal/AP/link, nominal terminal/AP',numbers)
    print('AP tail percentage',100*math.erfc(math.pi/2/high[1]/math.sqrt(2)))
    with np.load(base/'evidence/users.npz') as z:
        assert np.array_equal(z['seeds'],[k for k in r.SEEDS if k[0] not in radio.QUIET])
        stats=report(z['S'],z['neg'],z['n'])
        assert z['S'].shape==(96,4,40)
    def vec(key):return [stats[arm][key] for arm in 'MWA']
    check(vec('floored'),[101.19188,125.57016,128.37308],5)
    check(vec('q05'),[.427,1.291,1.367],3)
    check(vec('median'),[2.567,3.251,3.330],3)
    assert vec('negS')==[0,0,0] and vec('negI')==[87298,99653,102402]
    assert vec('nS')==[3840]*3 and vec('totalI')==[11784960]*3
    assert vec('timelyI')==[11161880,11173080,11179440]
    check(stats['full-W']['signed'],125.61804,5)
    check([stats['delta']['mean'],*stats['delta']['interval']],[.04788,.03111,.06466],5)
    with np.load(base/'evidence/compute.npz') as z:
        check([z[str(k)].mean(0) for k in [1,2,4,8]],[
          [122.310,116.427,81.652,124.662,125.426],
          [127.735,130.699,127.568,130.692,132.194],
          [128.481,132.121,133.824,131.496,133.128],
          [128.766,132.552,134.704,131.790,133.433]],3)
    with np.load(base/'evidence/links.npz') as z:
        check([z[k].mean(0)[4] for k in ('original','framed','fanout','parallel')],[2.77406,2.77363,2.76796,2.77839],5)
        x=z['balanced'][:,1].reshape(16,6).mean(1)
        w=2.131449545559323*x.std(ddof=1)/4
        check([x.mean(),x.mean()-w,x.mean()+w],[2.776,2.664,2.888],3)
    with np.load(base/'evidence/compiled.npz') as z:
        t=z['ns']
        assert np.array_equal(z['seeds'],[k[0] for k in r.SEEDS if k[0] not in radio.QUIET])
        check([np.median(t[:,:,j]+(t[:,:,0] if j in (1,2,3) else 0),axis=1).mean()/1000 for j in range(6)],
            [28.56,39.66,62.65,93.87,40.52,60.62],2)
        assert np.max(z['err'])<6.4e-14
    print('Verified user quantiles, signed and floored scores, full covariance, paired arrivals, link variants, Table VII and compiled kernel statistics.')
if __name__=='__main__':run()


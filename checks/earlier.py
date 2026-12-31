"""Trace pre-holdout controls to their paired records and reproduce endpoint and service summaries."""
from pathlib import Path
import sys,os,csv
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'stage11/audit'),str(root/'stage11/code')]
import results11 as audit
from statistics11 import endpoints_report, summarize, rows, np
from concurrent.futures import ProcessPoolExecutor
def check():
    out,latency,joint=endpoints_report()
    audit.close(out,rows('endpoints11.csv'))
    audit.close(latency,rows('latency11.csv'))
    audit.close(joint,rows('dependence11.csv'))
    q=joint[0]
    assert (q['observed'],q['null95'],q['total'])==(32,25,147408)
    streams=rows('streams11.csv')
    if '--all' in sys.argv:
        with ProcessPoolExecutor(max_workers=4) as pool:
            audit.close([v for block in pool.map(audit.net.one,audit.SEEDS) for v in block],streams)
        print('Replayed all 48 network traces from the locked inputs.')
    means,pairs=summarize(streams)
    audit.close(means,rows('means11.csv'))
    audit.close(pairs,rows('paired11.csv'))
    for k,target in [('loaded',.02066),('idle_wake',-.04261),('mixed',-.93920)]:
        r,=[v for v in means if v['case']==k and v['rule']=='run' and not v['quiet']]
        assert r['n']==40 and round(r['gain'],5)==target
    acc=rows('access11.csv')
    assert [sum(int(v[k]) for v in acc) for k in ('valid','unmatched','nonpositive','under_1ms')]==[399054,200005,4,0]
    assert round(min(float(v['min_ms']) for v in acc),3)==2.048
    print('Reproduced 32 overlaps, 25 under the shift control (95th percentile), 147408 releases, 40-layout path controls and the access counts.')
    def read(rel):
        with (root/rel).open(encoding='utf-8-sig',newline='') as f:
            return [r for r in csv.DictReader(f) if not int(r['quiet'])]
    def test(rel,n,columns,expected):
        a=read(rel)
        assert len(a)==n and len({r['seed'] for r in a})==n
        x=np.array([[float(r[c]) for c in columns.split()] for r in a])
        print(rel,columns,x.mean(0))
        np.testing.assert_allclose(x.mean(0),expected,rtol=0.,atol=.00000501)
        return a
    test('evidence/control12/pairs.csv',80,'fused fixed',[94.27930,96.97275])
    test('evidence/control13/pairs.csv',80,'adaptive fixed',[98.06993,98.20212])
    test('stage16/results/pairs.csv',96,'adaptive fixed matched symmetric',[99.98420,99.85114,99.92271,.06162])
    a=test('stage18/sealed17/results/pairs.csv',96,'matched_filter whitened adaptive delta original upload delivery spatial identical_service doubled',
        [101.19188,125.57016,128.37308,2.80292,27.18120,.02886,.04858,2.72548,2.71518,2.06783])
    for first,expected in [(0,3.26492),(1,2.34092)]:
        assert round(np.mean([float(r['delta']) for r in a if int(r['adaptive_first'])==first]),5)==expected
    test('stage18/results/ablation18.csv',96,'delta_A desired_given_C interferer_given_W gain_CC gain_WW delta_gain',
        [.18899,.17334,.01565,2.70352,2.72548,.02197])
    # joint foreground median is taken after adding the two per-target components
    joint=[]
    for row in a:
        with np.load(root/'stage18/sealed17/data/radio'/(row['seed']+'.npz')) as z:
            joint.append(np.median(z['ns'][:,[0,2]].sum(axis=1))/1000)
    print('Joint prediction and whitening median, us',np.mean(joint))
    assert round(np.mean(joint),1)==142.5
if __name__=='__main__':check()


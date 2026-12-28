"""Independent paired checks. Run after the diagnostics, with no simulation."""
from pathlib import Path
import math,csv,json,statistics as st,sys
ROOT=Path(__file__).resolve().parents[1]
def read(path):
    with path.open(encoding='utf-8') as f:
        rows=[{k:float(v) for k,v in row.items()} for row in csv.DictReader(f)]
    assert len(rows)==len(set(r['seed'] for r in rows))==112
    return rows

def close(a,b):
    assert math.isfinite(a) and math.isclose(a,b,abs_tol=1.e-8,rel_tol=1.e-10),(a,b)

def check(name,locked):
    rows=read(ROOT/'results'/(name+'.csv'))
    summary=json.loads((ROOT/'results'/(name+'.json')).read_text())
    assert set(summary)==set(rows[0])-{'seed','batch','quiet'}
    for r,l in zip(rows,locked):
        assert all(r[k]==l[k] for k in ('seed','batch','quiet'))
        if name=='ablation18':
            for key,ref in [('MW','matched_filter'),('WW','whitened'),('AWW','adaptive'),('gain_WW','spatial')]:
                close(r[key],l[ref])
            assert r['delta_nom1_']<=1.e-9 and r['delta_nom2_']<=1.e-9
            assert 0<=r['cross_pilot']<=40-r['no_shared']
            close(r['delta_A'],r['AWW']-r['ACC'])
            close(r['interaction'],r['desired_given_W']-r['desired_given_C'])
            close(r['delta_gain'],r['delta_A']-(r['BW']-r['BC']))
        if name=='ranks18':
            close(r['rank0']+l['spatial'],l['adaptive'])
            close(r['d2_r1'],l['adaptive'])
            assert 0<r['mean_eligible']<=r['max_eligible']<40
            for col in ('d2_r1','d2_r2','d2_r3','d2_all','d1_r1','d1_all'):
                close(r['gain_'+col],r[col]-r['rank0'])
                close(r['vs_one_'+col],r[col]-r['d2_r1'])
    for k,item in summary.items():
        groups=[[v[k] for v in rows if v['batch']==i and not v['quiet']] for i in range(1,17)]
        assert all(len(g)==6 for g in groups)
        vals=list(map(st.mean,groups))
        se=st.stdev(vals)/4
        m=st.mean(vals)
        close(item['mean'],m)
        close(item['quiet'],st.mean(v[k] for v in rows if v['quiet']))
        close(item['se'],se)
        assert item['positive']==sum(x>0 for g in groups for x in g)
        for limit,sign in zip(item['ci95'],(-1,1),strict=True):close(limit,m+sign*2.131449545559323*se)
    print(name,len(summary),'columns, paired checks passed')
if __name__=='__main__':
    assert __debug__
    ref=read(ROOT/'sealed17/results/pairs.csv')
    check('ablation18',ref)
    check('ranks18',ref)

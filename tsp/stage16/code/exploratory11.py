"""Descriptive comparisons chosen after sorting the changed-layout means."""
from statistics11 import rows,interval,np,save,archive,SEEDS

def report():
    data=rows('streams11.csv')
    def scores(rule,case):
        a=[r for r in data if r['rule']==rule and r['case']==case and int(r['seed'])<80040]
        assert [int(r['seed']) for r in a]==list(range(80000,80040))
        return np.array([float(r['net']) for r in a])
    res=[]
    ix=np.random.default_rng(110525).integers(40,size=(50000,40))
    for case in ('loaded','idle_wake'):
        for rule in ('fixed','reserve','blind','open','select','cpu_only','prio_c32'):
            if case=='idle_wake' and rule=='prio_c32':continue
            res.append(dict(case=case,control=rule,**interval(scores('run',case)-scores(rule,case),ix,1)))
    return res

if __name__=="__main__":
    save('exploratory11.csv',report())
    print(np.percentile(np.concatenate([archive(k).wake for k in SEEDS])*1000,[50,95,99],axis=0))

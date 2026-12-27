"""Rebuild block decisions in a temporary directory, using the sealed measurements."""
from pathlib import Path
import contextlib, io, json, os, sys, tempfile
ROOT=Path(__file__).resolve().parent
os.environ["OPENBLAS_NUM_THREADS"]="1"
sys.path[:0]=[str(ROOT/"audit"),str(ROOT/"code")]
import analyze15 as study
import independent, cost16_checked

if __name__=="__main__":
    assert __debug__
    with tempfile.TemporaryDirectory() as work:
        study.RESULT=independent.RESULTS=cost16_checked.RESULT=Path(work)
        with contextlib.redirect_stdout(io.StringIO()):
            study.run()
        cost16_checked.main()
        independent.main()
        for name in ("summary.json","cost16.json"):
            prior=json.loads((ROOT/"results"/name).read_text())
            regenerated=json.loads((Path(work)/name).read_text())
            def check(a,b):
                if isinstance(a,dict):
                    assert a.keys()==b.keys()
                    for k in a:check(a[k],b[k])
                elif isinstance(a,(list,float)):
                    study.np.testing.assert_allclose(a,b,rtol=1.e-10,atol=1.e-10)
                else: assert a==b
            if name=="summary.json":
                for left,right in zip(prior.pop('by_batch'),regenerated.pop('by_batch'),strict=True):
                    check(left,right)
            check(prior,regenerated)
        print("Stage 16 results and timing summaries verified.")

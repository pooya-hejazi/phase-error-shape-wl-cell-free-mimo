"""Calibration of serial transfers and absolute CPU dispatch for the new cohort."""
from continuous11 import ROOT,SEEDS,manifest,hashlib,json,np,sys
def seal():
    assert manifest()==json.loads((ROOT/"trace_lock11.json").read_text())
    return {f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in
           ("setup11.py","measure10.py","continuous10.py","trace_lock11.json")}

def sizes(seed):
    if seed not in SEEDS:seed=min(SEEDS)
    with np.load(ROOT/f"traces11/{seed}.npz") as f:
        ap=int(f["aps"])
        return 64*(int(f["bins"])+ap),12800+64*ap

if __name__=="__main__":
    assert __debug__
    sig=ROOT/"setup_lock11.json"
    if sys.argv[1:]==["freeze"]:
        with sig.open("x") as f:json.dump(seal(),f,indent=2)
    else:
        import measure10 as meter
        assert sig.is_file() and json.loads(sig.read_text())==seal()
        meter.DIR=ROOT/"timing11"
        meter.DIR.mkdir()
        meter.SEEDS=SEEDS
        meter.lengths=sizes
        meter.collect(False)

"""Fresh follow-up after the initial comparison. CPython under Windows for collection."""
from continuous10 import ROOT,trace,np,sys,hashlib,json,tick
from evaluate10 import seal

HERE=ROOT/"confirm"
NEW=range(71000,71032)


def signature():
    assert seal()==json.loads((ROOT/"policy_lock10.json").read_text())
    return {f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in
           ("policy_lock10.json","validation10.md","confirm10.py")}


def sizes(seed):
    directory=HERE/"traces" if seed in NEW else ROOT/"traces10"
    with np.load(directory/f"{seed}.npz") as f:
        ap=int(f["aps"])
        return 64*(int(f["bins"])+ap),12800+64*ap


if __name__=="__main__":
    assert __debug__
    sig=ROOT/"followup_lock10.json"
    if sys.argv[1:]==["freeze"]:
        with sig.open("x") as f:json.dump(signature(),f,indent=2)
        sys.exit()
    assert json.loads(sig.read_text())==signature()
    if sys.argv[1:]==["radio"]:
        (HERE/"traces").mkdir(parents=True)
        start=tick()
        trace(69006,True)
        for i in NEW:
            rec=trace(i)
            assert len(set(rec["order"]))==6
            with (HERE/f"traces/{i}.npz").open("xb") as f:np.savez_compressed(f,**rec)
            if i%4==3:print(i,round((tick()-start)*1.e-9,1),flush=True)
    elif sys.argv[1:]==["timing"]:
        import measure10 as meter
        meter.DIR=HERE/"timing10"
        meter.DIR.mkdir()
        meter.SEEDS=NEW
        meter.lengths=sizes
        meter.collect(False)
    else:raise ValueError(sys.argv)

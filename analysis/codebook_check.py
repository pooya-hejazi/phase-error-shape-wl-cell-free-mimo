"""Run with python codebook_check.py [path/to/stage16/code]. Offline matched check only."""
import os
import sys
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/"stage16"/"code"))
import numpy as np
from compact7 import CLOUD, CENTERS, DESIGN, ids, lift, coefficients, pack, apply
from history6 import spatial
from episode import nominal
from rates import layout, serving, noise_model, test_windows, score

seed = 37001
net = layout(seed)
serve = serving(net)
basis = spatial(net,serve)
V = noise_model(net,serve[2],nominal()[0])
sizes = (4,8,16,32)
books = {}
for n in sizes:
    chosen = ids(CLOUD,n)
    dist = np.linalg.norm((CLOUD-CENTERS[chosen])@DESIGN,axis=1)
    brute = np.linalg.norm((CLOUD[:,None]-CENTERS[None,:n])@DESIGN,axis=2).min(axis=1)
    np.testing.assert_allclose(dist,brute,atol=1e-12)
    maps = pack(*coefficients(basis,lift(CENTERS[:n])))
    books[n] = maps,chosen
    print(n,dist.max(),maps.nbytes/2**20)

def evaluate(maps,pilots,data):
    est = apply(maps,pilots).astype(np.complex128)
    g = np.linalg.norm(est,axis=2)
    assert g.min()>0
    v = est/g[...,None]
    actual = (v.conj()[:,:,None,:]@data).squeeze(2)
    a = actual.diagonal(axis1=1,axis2=2)
    power = 1+(abs(actual)**2).sum(axis=2)
    s = np.einsum("bki,kij,bkj->bk",v.conj(),V,v).real
    total = g*g+s
    return score(a,power,g/total,s/total)

deltas = {n:[] for n in sizes}
for start,(y,data) in enumerate(test_windows(net,serve,seed,1,416,batch=8)):
    sl = slice(start*8,start*8+8)
    states = CLOUD[sl]
    count = len(states)
    pilots = y[:,:,:count,:24].transpose(2,0,1,3).reshape(count,80,24)
    exact = evaluate(pack(*coefficients(basis,lift(states))),pilots,data[:count])
    for n,(maps,chosen) in books.items():
        deltas[n].append(evaluate(maps[chosen[sl]],pilots,data[:count])-exact)
for n in sizes:
    d = np.concatenate(deltas[n])
    assert d.shape == (409,40)
    print(n,'mean signed, mean absolute, maximum absolute (per user)',d.mean(),abs(d).mean(),abs(d).max())

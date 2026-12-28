"""Reconstruct local gain learning from channel activations and audit response curves."""
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import median
import sys
import numpy as np
from amplitude import A, B, FREQ, HERE, TOTALS, check_graph, contacts, counts, population, read, splitmix

SEEDS = range(15631, 15671)
ARMS = ("delayed", "delayed-e", "delayed-i", "together", "together-e", "together-i",
        "fixed", "nominal", "calibrated", "swapped")


def sigmoid(u):
    return 1/(1+np.exp(.5*u-2))


def release(u):
    return u*sigmoid(u)


def presentations(s, p, q):
    gen = splitmix(s ^ (p << 36) ^ (q << 48) ^ 0x842e8077)
    levels = np.fromiter((next(gen) >> 62 for _ in range(4*8192)), dtype=np.uint8).reshape((8192,2,2))
    return levels < [p,q]


def reconstruction(s, p, q):
    rng = splitmix(s ^ 0xD415196B)
    d = .4 + 1.2*np.array([next(rng) >> 40 for _ in range(2)], np.float32)/16777216.
    series = presentations(s,p,q)
    accept = (series[:,0] != series[:,1]).all(axis=1)
    # Each active sample contributes the same x and u in this window.
    rate = series.reshape((-1,16,2)).mean(axis=1)
    x = release(d)
    w = np.ones(2, np.float32)
    first = None
    for i, freq in enumerate(rate):
        u = (w*sigmoid(d))*d
        g = sigmoid(u)
        slope = g*(1-.5*u*(1-g))
        w = np.clip(w + freq*x*slope/(freq*x*x+np.float32(.01)), 0, 32).astype(np.float32)
        if i == 31:
            first = w.copy()
    return d, accept, first, w


def audit(group, seed, p, q):
    d, accept, first, end = reconstruction(seed,p,q)
    signs, a, b, t = population(seed)
    expected = {"fixed": [1.,1.], "nominal": [4 / release(1.)]*2,
                "calibrated": 4/release(d), "swapped": first[::-1], "delayed":first, "together":first}
    assert tuple(r["arm"] for r in group) == ARMS
    by = {r["arm"]:r for r in group}
    for r in group:
        arm, _, block = r["arm"].partition("-")
        n = accept[0 if arm == "together" else 256:].sum()
        assert int(r["accepted"]) == n and int(r["cycles"]) == n//16 and float(r["rate"]) == .1
        def pair(prefix):
            return np.array([r[prefix+"1"], r[prefix+"2"]], np.float32)
        assert np.array_equal(pair("d"), d)
        w = pair("w")
        assert np.allclose(pair("first"), expected[arm], rtol=2e-6, atol=1e-6)
        assert np.allclose(w, end if arm=="together" else expected[arm], rtol=2e-6, atol=1e-6)
        if block:
            base = contacts(by[arm])
            assert [(b,s,i,0 if s.lower()==block else z) for b,s,i,z in base] == contacts(r)
        u = (w[0]*sigmoid(d[0]*A))*(d[0]*A)
        v = (w[1]*sigmoid(d[1]*B))*(d[1]*B)
        x = (a[:,None]/2*sigmoid(u))*u + (b[:,None]/2*sigmoid(v))*v
        check_graph(r, signs, release(np.maximum(0,x-t[:,None])))
    return d, first*release(d), end*release(d)


def check(directory):
    groups, results = defaultdict(list), defaultdict(list)
    for r in read("sensitivity",directory):
        k = tuple(int(r[key]) for key in ("seed","p4","q4"))
        groups[k].append(r)
        results[k[1:],r["arm"]].append(r)
    gains=[]
    for seed, (p,q) in product(SEEDS, FREQ):
        gains.append(audit(groups.pop((seed,p,q)),seed,p,q))
    assert not groups
    scales, early, late = np.array(gains).transpose(1,0,2)
    print("ranges", *( (y.min(),y.max()) for y in (scales,early,late)))
    print("max activity error", np.abs(early-4).max(), np.abs(late-4).max())
    decision = {"delayed": True, "together":True}
    for freq in FREQ:
        solved = {}
        for arm in ARMS:
            samples = results[freq,arm]
            solved[arm] = sum(counts(r)==TOTALS for r in samples)
            margins = [float(r["margin"]) for r in samples]
            rates=np.sum([counts(r) for r in samples],axis=0)/np.array(TOTALS)/len(samples)
            print(freq,arm,solved[arm],round(rates.mean(),6),rates.round(6),
                  "median",round(median(margins),5),"min",round(min(margins),5))
        for k in decision:
            decision[k] &= (solved[k] >= 32 and solved[k] >= 8+max(solved[u] for u in ("fixed","nominal","swapped"))
                            and solved[k] >= solved["calibrated"]-4 and solved[k+"-e"]==solved[k+"-i"]==0)
    print("criteria", decision)


if __name__ == "__main__":
    check(Path(sys.argv[1]) if len(sys.argv)>1 else HERE)

"""Reconstruct local pairing, post-switch updates and the complete stimulus grid."""
from collections import defaultdict
import csv
from itertools import product
import lzma
from pathlib import Path
import sys
import numpy as np
from sensitivity import sigmoid, release
from amplitude import A, B, FREQ, HERE, TOTALS, check_graph, contacts, counts, population, splitmix

SEEDS = range(15671, 15711)
PANELS = ("strong", "random")
PHASES = ("shift", "return")
ARMS = ("frozen", "slope", "fast", "relative")
GRID = (0, 8, 32, 64, 128, 256, 512)


def batches(s, p, q):
    gen = splitmix(s ^ (p << 36) ^ (q << 48) ^ 0x842e8077)
    values = np.fromiter((next(gen) >> 62 for _ in range(4*9216)), dtype=np.uint8).reshape((9216,2,2))
    seq = values < [p, q]
    accepted = (seq[:8192,0] != seq[:8192,1]).all(axis=1).sum()
    return accepted//16, seq.reshape((-1,16,2)).mean(axis=1)


def gains(s, panel):
    if panel == "strong":
        d = np.array([.4,1.6] if s%2==0 else [1.6,.4], dtype=np.float32)
        return d, d[::-1]
    rng = splitmix(s ^ 0xD415196B)
    d = .4 + 1.2*np.array([next(rng) >> 40 for _ in range(2)], np.float32)/16777216.
    return d, 2-d


def step(w, d, freq, arm):
    if arm == "frozen":
        return w
    x = release(d)
    u = (w*sigmoid(d))*d
    g = sigmoid(u)
    rel = 1-.5*u*(1-g)
    scale = .5 if arm == "relative" else (4 if arm == "fast" else 1)*g
    return np.clip(w + freq*x*(rel*scale)/(freq*x*x+np.float32(.01)), 0, 32).astype(np.float32)


def trace(rates, d, jump):
    w = np.ones(2, np.float32)
    for freq in rates[:1024]:
        w = step(w, d, freq, "slope")
    yield "before", "learned", 0, d, w
    for arm in ARMS:
        temp = w.copy()
        for i, (phase,v) in enumerate(zip(PHASES,(jump,d))):
            for k in range(65):
                if k*8 in GRID:
                    yield phase, arm, k*8, v, temp
                    if k == 16 and arm == "relative":
                        for block in ("block-e","block-i"):
                            yield phase, block, k*8, v, temp
                if k < 64:
                    temp = step(temp, v, rates[1024+i*64+k], arm)


def audit(directory):
    source = directory / "recovery.tsv"
    f = source.open() if source.exists() else lzma.open(source.with_suffix(".tsv.xz"), "rt")
    results = defaultdict(list)
    with f:
        rows = csv.DictReader(f, delimiter="\t")
        for s,(p,q) in product(SEEDS,FREQ):
            cycles, rates = batches(s,p,q)
            signs, a, b, t = population(s)
            for panel in PANELS:
                initial = None
                for phase, arm, n, v, w in trace(rates, *gains(s,panel)):
                    r = next(rows)
                    key = (s,p,q,panel,phase,arm,n)
                    assert (int(r["seed"]),int(r["p4"]),int(r["q4"]),r["panel"],r["phase"],
                            r["arm"],int(r["pairs"])) == key
                    assert int(r["cycles"]) == cycles and float(r["rate"]) == .1
                    d = np.array([r["d1"], r["d2"]], np.float32)
                    trial = np.array([r["w1"],r["w2"]], np.float32)
                    assert np.array_equal(v, d)
                    assert np.allclose(trial,w,atol=2e-6,rtol=3e-6), (key, w, trial)
                    if initial is None:
                        initial = contacts(r)
                    expected = [(birth,sign,i,0 if arm=="block-"+sign.lower() else z)
                                for birth,sign,i,z in initial]
                    assert contacts(r) == expected
                    u = (trial[0]*sigmoid(d[0]*A))*(d[0]*A)
                    y = (trial[1]*sigmoid(d[1]*B))*(d[1]*B)
                    x = (a[:,None]/2*sigmoid(u))*u + (b[:,None]/2*sigmoid(y))*y
                    check_graph(r, signs, release(np.maximum(0,x-t[:,None])))
                    error = np.max(np.abs(trial*release(d)-4))
                    results[panel,(p,q),phase,arm,n].append((counts(r)==TOTALS,error,float(r["margin"])))
        assert next(rows,None) is None
    return results


def report(results):
    def stats(i):
        done, errors, margins = zip(*results[i])
        assert len(done) == 40
        return sum(done), max(errors), np.median(margins)
    passed = True
    for panel, freq in product(PANELS, FREQ):
        before = stats((panel,freq,"before","learned",0))[0]
        print(panel,freq,"before",before)
        for phase in PHASES:
            def at(arm,n=128):
                return stats((panel,freq,phase,arm,n))
            for a in ARMS:
                print(phase,a,[at(a,n)[0] for n in GRID],"max error, median margin at 128",*at(a)[1:])
            solves = at("relative")[0]
            advantage = solves - max(at(a)[0] for a in ("frozen","slope"))
            lesions = [at(a)[0] for a in ("block-e","block-i")]
            changed = sum(first[0] != last[0] for first, last in zip(
                results[panel,freq,"before","learned",0],results[panel,freq,phase,"relative",128],strict=True))
            print("lesions", lesions, "changed success at 128", changed)
            if panel == "strong":
                passed &= (solves >= max(32,before-4) and (phase=="return" or advantage>=8)
                           and lesions == [0,0])
    print("primary", passed, "curves", sum(map(len, results.values())))


if __name__ == "__main__":
    report(audit(Path(sys.argv[1]) if len(sys.argv)>1 else HERE))

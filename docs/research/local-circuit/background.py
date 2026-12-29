"""Recompute the admission decisions from each physical channel and local window."""
from collections import defaultdict
import csv
from itertools import product
import lzma
from pathlib import Path
import sys
import numpy as np
from sensitivity import sigmoid, release, presentations
from amplitude import A, B, FREQ, HERE, TOTALS, check_graph, contacts, counts, population, splitmix
from recovery import gains

SEEDS = range(15711,15751)
ARMS = ("local","block-e","block-i","raw","bits","known","positive","all","random","fixed","slope")
OFF = (0,4,8)


def compare(trace):
    matrix = trace.reshape((-1,64,2))
    above = matrix[1:] > matrix[:-1].mean(axis=1,keepdims=True,dtype=np.float64).astype(np.float32)
    return (above[:,::2] != above[:,1::2]).all(axis=2).ravel()


def adapt(inputs,slope=False,*,drives=None, enabled=None):
    x = release(inputs)
    values = np.empty_like(x)
    w = np.ones(2,dtype=np.float32)
    for start in range(0,len(x),16):
        h = slice(start,start+16)
        u = (w*sigmoid(inputs[h]))*inputs[h]
        if drives is not None:
            drives[h] = u
        a = sigmoid(u)
        values[h] = (u*a) / 2
        scale = a if slope else .5
        adjust = scale*(1-.5*u*(1-a))
        z = x[h].astype(np.float64)
        if enabled is not None:
            z *= enabled[h]
        w = np.clip(w + (z*adjust).mean(axis=0)/((z*z).mean(axis=0)+np.float32(.01)), 0,32).astype(np.float32)
    return w, compare(values)


def certificate(bits, drives):
    """Sufficient bands from LocalSeparation.lean, counted for each cell."""
    actual = bits.reshape((-1, 64, 2))
    u = drives.reshape(actual.shape)
    released = release(u)/2
    threshold = released.mean(axis=1, dtype=np.float64).astype(np.float32)[:-1,None,:]
    in_band = np.where(actual, (u>=2.8) & (u<=5.2), (u>=0) & (u<=.5)).all(axis=1)
    n = actual[:-1].sum(axis=1)
    valid = in_band[:-1] & in_band[1:] & (18<=n) & (n<=55)
    mismatch = ((released[1:]>threshold) != actual[1:]).any(axis=1)
    assert not (mismatch & valid).any()
    return valid.size, int(valid.sum()), int(mismatch.sum())


def source(seed,p,q, coverage):
    d = gains(seed,"random")[0]
    bits = presentations(seed,p,q)
    known = (bits[32:,0] != bits[32:,1]).all(axis=1)
    rng = splitmix(seed ^ 0xb24b3d147fd1)
    noise = np.fromiter((next(rng)>>40 for _ in range(bits.size)), np.float32).reshape((-1,2))/16777216.
    inputs = d*np.where(bits.reshape((-1,2)), .7+.6*noise, .01+.07*noise)
    drives = np.empty_like(inputs)
    w, local = adapt(inputs,drives=drives)
    coverage[p,q].append(certificate(bits,drives))
    slope_w, slope = adapt(inputs,True)
    fixed = compare(release(release(inputs))/2)
    random = np.arange(len(known)) < local.sum()
    rng = splitmix(seed ^ 0xb28c7b0e)
    for i in reversed(range(1, len(random))):
        j = next(rng) % (i+1)
        random[i], random[j] = random[j], random[i]
    masks = dict(raw=compare(inputs), positive=np.zeros_like(local), known=known,
                 all=np.ones_like(local), random=random, fixed=fixed, slope=slope)
    for a in ARMS:
        m = masks.get(a,local)
        weight = slope_w if a=="slope" else np.ones(2) if a=="fixed" else w
        yield a, d, weight, (int(m.sum()), int((m & ~known).sum()), int((known & ~m).sum()))


def verify_grid(r, graph, bg, d, w):
    signs, left, right, t = graph
    s1, s2 = d[0]*np.where(A==0,bg/100,A), d[1]*np.where(B==0,bg/100,B)
    u = (w[0]*sigmoid(s1))*s1
    y = (w[1]*sigmoid(s2))*s2
    z = (left[:,None]/2*sigmoid(u))*u + (right[:,None]/2*sigmoid(y))*y
    x = np.maximum(0,z-t[:,None])
    check_graph(r, signs, x, gates=sigmoid(x))


def audit(directory):
    source_file = directory / "background.tsv"
    f = source_file.open() if source_file.exists() else lzma.open(source_file.with_suffix(".tsv.xz"),"rt")
    results = defaultdict(list)
    coverage = defaultdict(list)
    with f:
        rows = csv.DictReader(f, delimiter="\t")
        for seed,(p,q) in product(SEEDS,FREQ):
            signs, left, right, t = population(seed)
            for a,d,v,selection in source(seed,p,q,coverage):
                case = []
                first = None
                for bg in OFF:
                    r = next(rows)
                    key = (seed,p,q,bg,a)
                    assert (*(int(r[k]) for k in ("seed","p4","q4","background")),r["arm"]) == key
                    assert np.array_equal(d,np.array([r["d1"],r["d2"]],np.float32))
                    w = np.array([r["w1"],r["w2"]],np.float32)
                    assert np.allclose(v,w,atol=2e-6,rtol=3e-6), (key,v,w)
                    observed = tuple(int(r[k]) for k in ("accepted","extra","missed"))
                    assert observed == selection, (key,observed,selection)
                    assert int(r["cycles"]) == selection[0]//16 and float(r["rate"])==.1
                    if bg == 0:
                        first = contacts(r)
                    assert first == contacts(r)
                    if a == "local":
                        intact = first
                    elif a.startswith("block-"):
                        assert first == [(k,s,i,0 if a=="block-"+s.lower() else z) for k,s,i,z in intact]
                    verify_grid(r, (signs,left,right,t), bg, d, w)
                    case.append(counts(r))
                results[(p,q),a].append((case, selection))
        assert next(rows,None) is None
    for freq in FREQ:
        print(freq, "channel windows, certified, any error",np.sum(coverage[freq],axis=0))
    return results


def report(results):
    passed = True
    for freq in FREQ:
        solved = {}
        for arm in ARMS:
            samples = results[freq,arm]
            assert len(samples)==40
            scores, admissions = map(np.array,zip(*samples))
            success = (scores==TOTALS).all(axis=2)
            solved[arm] = int(success.all(axis=1).sum())
            avg = (scores/np.array(TOTALS)).mean(axis=(0,1))
            print(freq,arm,solved[arm],success.sum(axis=0).tolist(),round(avg.mean(),6),avg.round(6),
                  "accepted/extra/missed",admissions.sum(axis=0).tolist())
        n = solved["local"]
        passed &= (n>=max(32,solved["known"]-4,solved["positive"]+8,solved["fixed"]+8)
                   and (freq==(2,2) or n>=solved["random"]+8)
                   and solved["block-e"]==solved["block-i"]==0)
    print("primary", passed)


if __name__ == "__main__":
    report(audit(Path(sys.argv[1]) if len(sys.argv)>1 else HERE))

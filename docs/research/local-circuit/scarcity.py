"""Reconstruct local selection for rare events and every frozen response."""
from collections import defaultdict
import csv
from itertools import product
import lzma
from pathlib import Path
import sys
import numpy as np
from amplitude import HERE, TOTALS, contacts, counts, population, splitmix
from background import OFF, adapt, verify_grid
from recovery import gains
from sensitivity import release

SEEDS = range(15751, 15791)
FREQ = ((8,8), (2,2), (14,14), (2,14), (1,1), (15,15), (1,15))
ARMS = ("selective","block-e","block-i","local","mid","raw-mid","long-mid","oracle")
WARM = 256


def signals(seed, p, q):
    gen = splitmix(seed ^ (p << 36) ^ (q << 48) ^ 0x842e8077)
    levels = np.fromiter((next(gen) >> 60 for _ in range(4*8192)), dtype=np.uint8).reshape((-1,2))
    bits = levels < [p, q]
    d = gains(seed,"random")[0]
    rng = splitmix(seed ^ 0xb24b3d147fd1)
    draws = np.fromiter((next(rng)>>40 for _ in range(bits.size)), np.float32).reshape((-1,2))/16777216.
    inputs = d*np.where(bits, .7+.6*draws, .01+.07*draws)
    return d, bits, inputs


def above(trace, length, *, mid=True):
    windows = trace.reshape((-1,length,2))
    if mid:
        level = (windows.max(axis=1).astype(np.float64)+windows.min(axis=1))/2
    else:
        level = windows.mean(axis=1, dtype=np.float64)
    warm = np.ones((length, 2), dtype=bool)
    test = windows[1:] > level[:-1,None,:].astype(np.float32)
    return np.concatenate([warm, test.reshape((-1,2))])


def pairs(side):
    return (side[WARM::2] != side[WARM+1::2]).all(axis=1)


def certificate(bits, inputs, side, d, length):
    state = bits.reshape((-1, length, 2))
    both = state[:-1].any(axis=1) & ~state[:-1].all(axis=1)
    correct = (state[1:] == side.reshape(state.shape)[1:]).all(axis=1)
    x = inputs.astype(np.float64)/d
    in_band = np.where(bits, (x>=.699999) & (x<=1.300001),
                       (x>=.009999) & (x<=.080001)).reshape(state.shape).all(axis=1)
    assert (in_band[:-1] & in_band[1:]).all()
    assert not (both & ~correct).any()
    return both.size, int(both.sum()), int((~correct).sum())


def settings(seed, p, q, coverage):
    d,bits,inputs = signals(seed,p,q)
    known = pairs(bits)
    small = above(inputs,64)
    wide = above(inputs,256)
    for n, s in [(64,small),(256,wide)]:
        coverage[p,q,n].append(certificate(bits,inputs,s,d,n))
    oracle = bits.copy()
    oracle[:WARM] = True
    drives = np.empty_like(inputs)
    base,_ = adapt(inputs,drives=drives)
    response = release(drives)/2
    tuned,_ = adapt(inputs,enabled=wide)
    target = tuned if np.array_equal(oracle,wide) else adapt(inputs,enabled=oracle)[0]
    masks = {"local":pairs(above(response,64,mid=False)), "mid":pairs(above(response,64)),
             "raw-mid":pairs(small), "oracle":known}
    for arm in ARMS:
        m = masks.get(arm, pairs(wide))
        w = tuned if arm in ARMS[:3] else target if arm=="oracle" else base
        yield arm,d,w,(int(m.sum()),int((m & ~known).sum()),int((known & ~m).sum()))


def read(key, directory):
    path = directory / (key+".tsv")
    return path.open() if path.exists() else lzma.open(path.with_suffix(".tsv.xz"),"rt")


def check_case(rows, graph, seed, freq, arm, d, w, selection, intact=None, window=16, extra=None, *, cycles=None):
    (p,q) = freq
    case = []
    for bg in OFF:
        r = next(rows)
        key = seed,p,q,bg,arm
        assert (*(int(r[k]) for k in ("seed","p16","q16","background")),r["arm"]) == key
        assert np.array_equal(d,np.array([r["d1"],r["d2"]],np.float32))
        out = np.array([r["w1"],r["w2"]],np.float32)
        assert np.allclose(w,out,atol=2e-6,rtol=3e-6), (key,w,out)
        actual = tuple(int(r[k]) for k in ("accepted","extra","missed"))
        assert actual == selection, (key,actual,selection)
        if extra is not None:
            assert all(int(r[k]) == v for k,v in extra.items()), (key,extra)
        assert int(r["cycles"]) == (selection[0]//window if cycles is None else cycles) and float(r["rate"])==.1
        if bg == 0:
            first = contacts(r)
        assert first == contacts(r)
        if arm.startswith("block-"):
            assert first == [(k,s,i,0 if arm=="block-"+s.lower() else z) for k,s,i,z in intact]
        verify_grid(r, graph, bg, d, out)
        case.append(counts(r))
    return case, first


def audit(directory):
    results, coverage = defaultdict(list), defaultdict(list)
    with read("scarcity", directory) as file:
        rows = csv.DictReader(file,delimiter="\t")
        for seed,(p,q) in product(SEEDS,FREQ):
            graph = population(seed)
            intact = None
            for arm,d,w,selection in settings(seed,p,q,coverage):
                case, links = check_case(rows, graph, seed, (p,q), arm, d, w, selection, intact)
                if arm == "selective":
                    intact = links
                results[(p,q),arm].append((case, selection, len(links)))
        assert next(rows,None) is None
    for n in (64,256):
        print(n,"windows, certified, any error",
              np.sum([example for (p,q,k), items in coverage.items() if k==n for example in items],axis=0))
    return results


def report(results):
    detected = functional = True
    for freq in FREQ:
        solved = {}
        for arm in ARMS:
            samples = results[freq,arm]
            assert len(samples)==40
            scores, admissions, links = map(np.array,zip(*samples))
            success = (scores==TOTALS).all(axis=2)
            solved[arm] = int(success.all(axis=1).sum())
            avg = (scores/np.array(TOTALS)).mean(axis=(0,1))
            n, extra, missed = admissions.sum(axis=0)
            print(freq,arm,solved[arm],round(avg.mean(),6),avg.round(6),n,extra,missed,
                  "links", round(links.mean(),3), "windows",round((admissions[:,0]//16).mean(),3))
            if arm == "selective":
                detected &= n>0 and 100*(n-extra) >= 99*max(n,n-extra+missed)
        functional &= solved["selective"] >= max(30,25+max(solved["block-e"],solved["block-i"]))
    print("detected", detected,"functional", functional)


if __name__ == "__main__":
    report(audit(Path(sys.argv[1]) if len(sys.argv)>1 else HERE))

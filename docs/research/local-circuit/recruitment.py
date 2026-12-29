"""Reconstruct every matched E/I choice and check the held timing contrasts."""
import csv
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import sys
import numpy as np
from run import measure
from scarcity import (FREQ, HERE, TOTALS, WARM, above, adapt, check_case,
                      population, read, signals)
from check import splitmix
from eligibility import BLOCK, summarize
from lags import matches

SEEDS = range(15991,16071)
PRIMARY = "current-2"
ARMS = [PRIMARY,"replay","only-e","only-i","neither",*BLOCK,"last-2","current-1"]


def random_assignments(seed, signs, local):
    order = list(range(64))
    rng = splitmix(seed ^ 0x98a0b347)
    for i in reversed(range(1,64)):
        j = next(rng) % (i+1)
        order[i],order[j] = order[j],order[i]
    out = []
    for birth, sign, src, _ in local:
        assert signs[src] == sign
        index = next(k for k,x in enumerate(order) if signs[x]==sign)
        out.append((birth,sign,order.pop(index)))
    return out


def history(seed, freq):
    d,bits,inputs = signals(seed,*freq)
    side = above(inputs,256)
    weights,_ = adapt(inputs,enabled=side)
    single = side[WARM:,0] != side[WARM:,1]
    actual = matches(side,4,"all")
    true = matches(bits,4,"all")
    common = int(np.minimum(actual,true).sum())
    count = int(actual.sum())
    selection = count, count-common, int(true.sum())-common
    gaps = int(np.arange(1,5) @ actual.sum(axis=1))
    singles = int(actual[:,single].sum())
    return d, weights, selection, dict(gaps=gaps,singles=singles)


def audit(path, seeds=SEEDS, *, filename="recruitment"):
    results = defaultdict(list)
    totals, differences = Counter(), Counter()
    with read(filename,path) as file:
        rows = csv.DictReader(file,delimiter="\t")
        for seed,freq in product(seeds,FREQ):
            graph = population(seed)
            d,w,selection,extra = history(seed,freq)
            original = None
            for arm in ARMS:
                case, links = check_case(rows,graph,seed,freq,arm,d,w,selection,original,16,extra)
                actual = [v[:3] for v in links]
                if arm == PRIMARY:
                    original, initial = links,case
                    local = actual
                    mixed = random_assignments(seed,graph[0],links)
                    totals.update(sign for _,sign,_ in local)
                    differences.update(x[1] for x,y in zip(local,mixed,strict=True) if x!=y)
                if arm == "replay":
                    assert links == original and case == initial
                if arm in ("only-e","only-i","neither"):
                    keep = {"only-e":"E","only-i":"I","neither":None}[arm]
                    assert actual == [x if x[1]==keep else y for x,y in zip(local,mixed,strict=True)]
                if arm == "current-1":
                    assert [x for x in actual if x[0]<=16] == [x for x in local if x[0]<=16]
                results[freq,arm].append((case,*selection,extra["gaps"],extra["singles"],
                                          len(links),selection[0]//16))
        assert next(rows,None) is None
    print("counts",dict(totals),"changed partners",dict(differences))
    return results


def contrast(name, diff):
    totals = diff.sum(axis=0)
    effect = totals.sum()
    wins, losses = int((totals>0).sum()), int((totals<0).sum())
    print(name, "by condition", diff.sum(axis=1), "sum", effect, "wins", wins, "losses", losses,
          "positive", effect >= 40 and wins >= 40, "negative", effect <= -40 and losses >= 40)


def report(results):
    full, solved = {}, {}
    for a in ARMS:
        full[a],_,_ = summarize(results,a)
        scores = np.array([[x[0] for x in results[f,a]] for f in FREQ])
        solved[a] = (scores==TOTALS).all(axis=(2,3)).astype(int)
        print(a,"sum",int(full[a].sum()),"all seven",int(solved[a].all(axis=0).sum()))
    n = full[PRIMARY]
    print("functional",min(n)>=60 and sum(n)>=480 and all(min(n-full[block])>=50 for block in BLOCK))
    a,b,c,d = (solved[x] for x in (PRIMARY,"only-e","only-i","neither"))
    contrast("E", (a-c+b-d)/2)
    contrast("I", (a-b+c-d)/2)
    contrast("interaction", a-b-c+d)
    for ref in ("only-e","only-i","neither","last-2","current-1"):
        contrast(PRIMARY+" minus "+ref,a-solved[ref])


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv)>1 else HERE/"recruitment"
    if "--run" in sys.argv[2:]:
        measure("recruitment",path,[])
    report(audit(path))

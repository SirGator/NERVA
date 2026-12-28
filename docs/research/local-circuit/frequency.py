"""Derive the two pairing schedules and select between them before confirmation."""
from collections import defaultdict
import csv
from itertools import product
from pathlib import Path
import sys
import numpy as np
from run import measure
from scarcity import (FREQ, HERE, TOTALS, WARM, above, adapt, check_case,
                      population, read, signals)

DEV, TEST = range(15791,15801),range(15801,15841)
GRID = [f"{kind}-{n}" for kind,n in product(("separate","sliding"),(1,2,4,8,16))]
BASE = "separate-16"
BLOCK = ["block-e", "block-i"]


def admissions(states, sliding):
    x = states[WARM:]
    changes = (x[1:] != x[:-1]).all(axis=1)
    return changes if sliding else changes[::2]


def settings(seed, freq, arms):
    d,bits,inputs = signals(seed,*freq)
    side = above(inputs,256)
    weights,_ = adapt(inputs,enabled=side)
    for arm in arms:
        kind,length = arm.split("-")
        sliding = kind=="sliding"
        m,t = admissions(side,sliding), admissions(bits,sliding)
        yield arm,d,weights,(int(m.sum()),int((m & ~t).sum()),int((~m & t).sum())),int(length)


def options(best):
    if best is None:
        return GRID
    assert best in GRID and best != BASE
    return [best] + [arm for arm in GRID if arm != best and arm.split("-")[1] in ("16",best.split("-")[1])]


def audit(path, best=None):
    results = defaultdict(list)
    arms = options(best)
    with read("frequency",path) as file:
        rows = csv.DictReader(file,delimiter="\t")
        for seed,freq in product(DEV if best is None else TEST,FREQ):
            graph = population(seed)
            for arm,d,w,selection,window in settings(seed,freq,arms):
                intact = None
                for a in [arm] + (BLOCK if arm==best else []):
                    case, links = check_case(rows,graph,seed,freq,a,d,w,selection,intact,window)
                    if a == arm:
                        intact=links
                    results[freq,a].append((case,selection,len(links),selection[0]//window))
        assert next(rows,None) is None
    return results


def report(results, best=None):
    keys, full = {}, {}
    for arm in options(best) + (BLOCK if best else []):
        values = [results[f,arm] for f in FREQ]
        scores = np.array([[s[0] for s in row] for row in values])
        solved = (scores==TOTALS).all(axis=(2,3))
        full[arm] = solved.sum(axis=1)
        macro = (scores/np.array(TOTALS)).mean(axis=(1,2,3))
        contacts = np.array([[s[2] for s in row] for row in values]).mean(axis=1)
        windows = np.array([[s[3] for s in row] for row in values]).mean(axis=1)
        masks = np.array([[s[1] for s in row] for row in values]).sum(axis=1)
        print(arm, full[arm].tolist(), macro.round(5), "links",contacts.round(2),
              "windows",windows.round(2), "accepted", masks[:,0], "extra/missed",masks[:,1:].sum(axis=0))
        if arm in GRID:
            keys[arm] = (min(full[arm]),sum(full[arm]),macro.mean(),
                         arm.startswith("separate"),int(arm.split("-")[1]))
    if best is None:
        choice = max((a for a in GRID if a!=BASE),key=keys.get)
        print("selected",choice,flush=True)
        return choice
    n = full[best]
    print("gain against previous",n-full[BASE])
    print("primary", min(n)>=30 and all(min(n-full[block])>=25 for block in BLOCK)
          and min((n-full[BASE])[-3:])>=16 and n[0]>=full[BASE][0]-4)


if __name__ == "__main__":
    directory = Path(sys.argv[1]) if len(sys.argv)>1 else HERE
    best = None
    for stage in ("development","confirmation"):
        folder = directory / ("frequency-"+stage if directory==HERE else stage)
        if "--run" in sys.argv[2:]:
            measure("frequency",folder,[best] if best else [])
        best = report(audit(folder,best),best)

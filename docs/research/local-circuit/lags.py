"""Reconstruct per-observation counts of distinct or repeated eligible presynaptic lags."""
from collections import defaultdict
import csv
from itertools import product
from pathlib import Path
import sys
import numpy as np
from run import measure
from scarcity import (FREQ, HERE, WARM, above, adapt, check_case,
                      population, read, signals)
from eligibility import BLOCK, summarize

DEV, TEST = range(15891,15901),range(15901,15941)
GRID = [f"all{n}-{w}" for n,w in product((2,4,8),(8,16,32))]


def plans(best):
    if best is None:
        return GRID
    assert best in GRID
    return list(dict.fromkeys([best,best.replace("all","h"),"repeat","h1-8","h4-16"]))


def matches(states, horizon, arm):
    labels = states[WARM:] @ np.array([2,1],np.int8)
    mask = np.zeros((horizon,len(labels)),dtype=bool)
    for lag,row in enumerate(mask,1):
        row[lag:] = labels[lag:]+labels[:-lag] == 3
    if arm.startswith("all"):
        return mask
    counts = mask.sum(axis=0)
    out = np.zeros_like(mask,dtype=np.int16)
    out[mask.argmax(axis=0), np.arange(len(labels))] = counts if arm=="repeat" else counts>0
    return out


def audit(path, best=None):
    results = defaultdict(list)
    with read("lags",path) as file:
        rows = csv.DictReader(file,delimiter="\t")
        for seed,freq in product(DEV if best is None else TEST,FREQ):
            graph = population(seed)
            d,bits,inputs = signals(seed,*freq)
            side = above(inputs,256)
            weights,_ = adapt(inputs,enabled=side)
            single = side[WARM:,0] != side[WARM:,1]
            for arm in plans(best):
                h,w = (best if arm=="repeat" else arm).split("-")
                horizon, window = int(h.lstrip("alh")), int(w)
                actual = matches(side,horizon,arm)
                true = matches(bits,horizon,arm)
                common = int(np.minimum(actual,true).sum())
                count = int(actual.sum())
                selection = count, count-common, int(true.sum())-common
                gaps = int(np.arange(1,horizon+1) @ actual.sum(axis=1))
                singles = int(actual[:,single].sum())
                extra = dict(gaps=gaps,singles=singles)
                if arm==best:
                    updates = actual.sum(axis=0).cumsum()//window
                    ratio = singles
                elif arm=="repeat":
                    assert np.array_equal(updates,actual.sum(axis=0).cumsum()//window) and singles==ratio
                intact = None
                for a in [arm] + (BLOCK if arm==best else []):
                    case, links = check_case(rows,graph,seed,freq,a,d,weights,selection,intact,window,extra)
                    if a == arm:
                        intact=links
                    results[freq,a].append((case,*selection,gaps,singles,len(links),count//window))
        assert next(rows,None) is None
    return results


def report(results, best=None):
    keys, full, share = {}, {}, {}
    for arm in plans(best) + (BLOCK if best else []):
        full[arm],macro,share[arm] = summarize(results,arm)
        if arm in GRID:
            h,win=arm.split("-")
            keys[arm] = min(full[arm]),sum(full[arm]),macro.mean(),-int(h[3:]),int(win)
    if best is None:
        choice = max(GRID,key=keys.get)
        print("selected",choice,flush=True)
        return choice
    n = full[best]
    delta = n-full["h4-16"]
    print("gain against previous",delta,"vs repeated",n-full["repeat"])
    print("mass", np.all(np.abs(share[best]-.5)<=.03))
    print("functional", min(n)>=30 and all(min(n-full[block])>=25 for block in BLOCK)
          and min(delta[-3:])>=4 and min(delta[:4])>=-4)
    print("distinct",sum((n-full["repeat"])[-3:])>=15)


if __name__ == "__main__":
    directory = Path(sys.argv[1]) if len(sys.argv)>1 else HERE
    best = None
    for stage in ("development","confirmation"):
        folder = directory / ("lags-"+stage if directory==HERE else stage)
        if "--run" in sys.argv[2:]:
            measure("lags",folder,[best] if best else [])
        best = report(audit(folder,best),best)

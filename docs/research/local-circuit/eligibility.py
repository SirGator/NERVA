"""Reconstruct local pairing, contact timing and decisions with finite eligibility."""
from collections import defaultdict
import csv
from itertools import product
from pathlib import Path
import sys
import numpy as np
from run import measure
from scarcity import (FREQ, HERE, TOTALS, WARM, above, adapt, check_case,
                      population, read, signals)

DEV, TEST = range(15841,15851),range(15851,15891)
GRID = [f"h{n}-{w}" for n,w in product((1,2,3,4,6,8,12,16),(8,16))]
BLOCK = ["block-e", "block-i"]


def plans(best):
    if best is None:
        return GRID
    h,_ = best.split("-")
    assert h!="h1" and best in GRID
    return [best] + [a for a in GRID if a!=best and a.split("-")[0] in ("h1",h)] + ["once","clear"]


def pairings(states, horizon, window, arm):
    """Integer complement test and availability mask, independent of the Rust deque."""
    x = states[WARM:] @ np.array([2,1],np.int8)
    gap = np.zeros(len(x),np.int32)
    if arm not in ("clear","once"):
        for age in reversed(range(1,horizon+1)):
            gap[age:][(x[age:]+x[:-age])==3] = age
    else:
        ready = [True]*len(x)
        floor = count = 0
        labels = x.tolist()
        for i,k in enumerate(labels):
            for j in range(i-1,max(i-horizon,floor)-1,-1):
                if ready[j] and k+labels[j]==3:
                    gap[i] = i-j
                    count += 1
                    if arm == "once":
                        ready[i] = ready[j] = False
                    elif count % window == 0:
                        floor = i+1
                    break
    return gap, int(((gap>0) & ((x==1)|(x==2))).sum())


def audit(path, best=None):
    results = defaultdict(list)
    with read("eligibility",path) as file:
        rows = csv.DictReader(file,delimiter="\t")
        for seed,freq in product(DEV if best is None else TEST,FREQ):
            graph = population(seed)
            d,bits,inputs = signals(seed,*freq)
            side = above(inputs,256)
            weights,_ = adapt(inputs,enabled=side)
            for arm in plans(best):
                h,w = (best if arm in ("once","clear") else arm).split("-")
                horizon, window = int(h[1:]),int(w)
                gap,singles = pairings(side,horizon,window,arm)
                true,_ = pairings(bits,horizon,window,arm)
                selection = (int((gap>0).sum()), int(((gap>0)&(gap!=true)).sum()),
                             int(((true>0)&(gap!=true)).sum()))
                extra = dict(gaps=int(gap.sum()),singles=singles)
                intact = None
                for a in [arm] + (BLOCK if arm==best else []):
                    case, links = check_case(rows,graph,seed,freq,a,d,weights,selection,intact,window,extra)
                    if a == arm:
                        intact=links
                    results[freq,a].append((case,*selection,extra["gaps"],singles,len(links),selection[0]//window))
        assert next(rows,None) is None
    return results


def summarize(results,arm):
    values = [results[f,arm] for f in FREQ]
    scores = np.array([[s[0] for s in row] for row in values])
    solved = (scores==TOTALS).all(axis=(2,3))
    solved = solved.sum(axis=1)
    macro = (scores/np.array(TOTALS)).mean(axis=(1,2,3))
    n, extra, missed, gaps, singles, links, windows = np.array(
        [[s[1:] for s in row] for row in values]).sum(axis=1).T
    size = len(values[0])
    print(arm, solved.tolist(), macro.round(5), "links", (links/size).round(2),
          "windows", (windows/size).round(2), "accepted", n, "errors", extra.sum(), missed.sum(),
          "gap", (gaps/n).round(3), "singles", (singles/n).round(4))
    return solved,macro,singles/n


def report(results, best=None):
    keys, full = {}, {}
    for arm in plans(best) + (BLOCK if best else []):
        full[arm],macro,_ = summarize(results,arm)
        if arm in GRID:
            h,win=arm.split("-")
            keys[arm] = (min(full[arm]),sum(full[arm]),macro.mean(),-int(h[1:]),int(win))
    if best is None:
        choice = max((a for a in GRID if not a.startswith("h1-")),key=keys.get)
        print("selected",choice,flush=True)
        return choice
    n = full[best]
    delta = n-full["h1-8"]
    print("gain against previous",delta)
    print("primary", min(n)>=30 and all(min(n-full[block])>=25 for block in BLOCK)
          and min(delta[-3:])>=8 and min(delta[:4])>=-4)


if __name__ == "__main__":
    directory = Path(sys.argv[1]) if len(sys.argv)>1 else HERE
    best = None
    for stage in ("development","confirmation"):
        folder = directory / ("eligibility-"+stage if directory==HERE else stage)
        if "--run" in sys.argv[2:]:
            measure("eligibility",folder,[best] if best else [])
        best = report(audit(folder,best),best)

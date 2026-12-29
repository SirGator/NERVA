"""Audit one trajectory with final weight averaging and crossed polarity controls."""
import argparse
import csv
from itertools import product
from pathlib import Path
import numpy as np
from run import measure
from recruitment import history, BLOCK
from scarcity import FREQ, HERE, TOTALS, check_case, population, read

ACTIVE = "online-2"
DIVISORS = [2,4,8,16,32,64]
DEV, HELD = range(16111,16131), range(16131,16231)
E, I = "average-e", "average-i"


def verify(path, selected=None):
    if selected is not None and selected not in DIVISORS:
        raise ValueError("unexpected selection")
    seeds = DEV if selected is None else HELD
    both = f"average-{selected}"
    arms = [ACTIVE]+([f"average-{d}" for d in DIVISORS] if selected is None else [E,I,both,*BLOCK])
    scores = {a:np.zeros((len(seeds),len(FREQ),3,4),int) for a in arms}
    with read("consolidation",path) as file:
        rows = csv.DictReader(file,delimiter="\t")
        for (u,s),(j,f) in product(enumerate(seeds), enumerate(FREQ)):
            graph = population(s)
            d,w,selection,extra = history(s,f)
            plans, receptors = {}, None
            for a in arms:
                cohort = [next(rows) for _ in range(3)]
                fixed = [(r["w1"],r["w2"]) for r in cohort]
                if receptors is None:
                    receptors = fixed[0]
                assert fixed == [receptors]*3
                grid,links = check_case(iter(cohort),graph,s,f,a,d,w,selection,plans.get(both),16,extra)
                scores[a][u,j] = grid
                plans[a] = links
                assert [v[:3] for v in links] == [v[:3] for v in plans[ACTIVE]]
            if selected is not None:
                for x,y,z,joint in zip(plans[ACTIVE],plans[E],plans[I],plans[both],strict=True):
                    assert (y,z) == ((joint,x) if x[1]=="E" else (x,joint))
        assert next(rows,None) is None
    with read("consolidation-resources",path) as file:
        [r] = csv.DictReader(file,delimiter="\t")
    assert 0 < float(r["elapsed_s"]) < np.inf and int(r["peak_KiB"]) > 0
    print("seconds",r["elapsed_s"],"peak KiB",r["peak_KiB"])
    return scores


def contrast(label, difference):
    by_seed = difference.sum(axis=1)
    by_freq = difference.sum(axis=0)
    net = int(by_seed.sum())
    wins,losses = int((by_seed>0).sum()), int((by_seed<0).sum())
    print(label, net, "wins",wins, "losses",losses, "by condition",by_freq)
    return net >= 28 and wins>=30 and by_freq.min()>=-3


def report(path,selected=None):
    scores = verify(path,selected)
    solved = {}
    for a,v in scores.items():
        solved[a] = (v == TOTALS).all(axis=(2,3)).astype(int)
        print(a,solved[a].sum(axis=0), int(solved[a].sum()), "all seven", int(solved[a].all(axis=1).sum()),
              "errors",(TOTALS-v).sum(axis=(0,1,2)), "mean", v.sum()/v.shape[0]/7/3072)
    if selected is None:
        def key(d):
            a = solved[f"average-{d}"]
            return int(a.sum()), int(a.sum(axis=0).min()), -d
        winner = max(DIVISORS,key=key)
        if key(winner)[0] <= solved[ACTIVE].sum():
            print("no independent confirmation")
            return None
        print("selected",winner, key(winner))
        return winner
    deficits = (TOTALS - scores[f"average-{selected}"]).sum(axis=(0,1))
    print("errors by background", deficits.tolist())
    x,e,i,r = (solved[a] for a in [f"average-{selected}",E,I,ACTIVE])
    with read("consolidation",path) as file:
        records = [r for r in csv.DictReader(file,delimiter="\t")
                   if r["arm"]==f"average-{selected}" and int(r["background"])==0]
    cycles = np.array([int(r["cycles"]) for r in records]).reshape(x.shape)
    born = [int(r["contacts"].split(",")[-1].split(":")[0]) for r in records if r["contacts"]]
    print("last birth", (min(born),max(born)) if born else None)
    for group in (0,1):
        times = cycles[:,4:][x[:,4:]==group]
        print("rare",group,len(times),"windows",times.mean() if len(times) else None)
    ok = contrast("joint minus active", x-r)
    contrast("joint minus E", x-e)
    contrast("joint minus I", x-i)
    contrast("interaction", x-e-i+r)
    print("rescued",int((x>r).sum()), "lost",int((x<r).sum()), "primary",ok,
          "strict", x.sum() >= 665 and x.sum(axis=0).min() >= 90)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection",type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--run",type=Path)
    group.add_argument("--report",type=Path,default=HERE/"consolidation")
    args = parser.parse_args()
    if args.run:
        selected = report(args.selection) if args.selection else None
        if args.selection and selected is None:
            parser.error("the selection did not meet its threshold")
        measure("consolidation",args.run,[str(selected)] if selected is not None else [])
        report(args.run,selected)
    else:
        selected = report(args.report/"selection")
        if selected is not None:
            report(args.report/"confirmation",selected)

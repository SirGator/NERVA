"""Control the update rate per admitted pair after the local growth stage."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from practice import HERE, MEAN, TOTALS, contrast, measure, verify

SEEDS = range(16331,16431)
PLANS = dict(short=("4",16,"practice-all4-16"), long=("16",16,"practice-all16-16"),
             small=("16",16,"online-8-all16-16"), wide=("16",64,"practice-all16-64"),
             middle=("16",32,"online-4-all16-32"))


def effect(a, b):
    d = a - b
    total, wins = d.sum(), (d.sum(axis=1)>0).sum()
    print("total", total, "wins", wins, "losses", (d.sum(axis=1)<0).sum(),
          "cells", d.sum(axis=0))
    return total, wins


def report(root):
    scores = verify(root, plans=PLANS, seeds=SEEDS, lesions="wide", name="grouping")
    final, active = {}, {}
    for (arm, name), grid in scores.items():
        solved = (grid == TOTALS).all(axis=(2,3)).astype(int)
        print(arm, name, solved.sum(axis=0), solved.sum(), "all seven", solved.all(axis=1).sum(),
              "errors", (TOTALS-grid).sum(axis=(0,1,2)))
        if name == MEAN:
            final[arm] = solved
        elif name == PLANS[arm][2]:
            active[arm] = solved
    print("wide versus long")
    gain, wins = effect(final["wide"], final["long"])
    print("recovery", gain>=70 and wins>=45)
    print("wide versus small")
    gain, wins = effect(final["wide"], final["small"])
    before, _ = effect(active["wide"], active["small"])
    print("beyond nominal rate", gain>=20 and wins>=20 and before>0)
    print("wide versus short")
    diff, wins, common, _ = contrast(final["wide"]-final["short"])
    print("advance", diff>=15 and wins>=12 and common>=-2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--run", type=Path)
    group.add_argument("--report", type=Path, default=HERE/"grouping")
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    if args.run:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(lambda a: measure("grouping", args.run/a, [a]), PLANS))
    report(args.run or args.report)

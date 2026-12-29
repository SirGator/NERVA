"""Check delays and stabilization on the same receptor and pairing histories."""
from collections import defaultdict
import csv
from itertools import product
from pathlib import Path
import sys
import numpy as np
from run import measure
from scarcity import (FREQ, HERE, TOTALS, WARM, above, adapt, check_case,
                      population, read, signals)
from eligibility import BLOCK, summarize
from lags import matches

DEV, TEST = range(15941, 15951), range(15951, 15991)
GRID = [f"{m}-{v}" for m, v in product(("last", "current"), (1, 2, 4, 8))]


def plans(best):
    if best is None:
        return GRID
    assert best in GRID
    divisor = best.split("-")[1]
    if divisor == "1":
        divisor = "4"
    return [best] + [a for a in GRID if a != best and a.split("-")[1] in ("1", divisor)]


def audit(path, best=None):
    results = defaultdict(list)
    with read("timing", path) as file:
        rows = csv.DictReader(file, delimiter="\t")
        for seed, freq in product(DEV if best is None else TEST, FREQ):
            graph = population(seed)
            d, bits, inputs = signals(seed, *freq)
            side = above(inputs, 256)
            weights, _ = adapt(inputs, enabled=side)
            single = side[WARM:, 0] != side[WARM:, 1]
            actual = matches(side, 4, "all")
            true = matches(bits, 4, "all")
            common = int(np.minimum(actual, true).sum())
            count = int(actual.sum())
            selection = count, count-common, int(true.sum())-common
            gaps = int(np.arange(1, 5) @ actual.sum(axis=1))
            singles = int(actual[:, single].sum())
            extra = dict(gaps=gaps, singles=singles)
            early = {}
            for arm in plans(best):
                intact = None
                for a in [arm] + (BLOCK if arm == best else []):
                    case, links = check_case(rows, graph, seed, freq, a, d, weights, selection,
                                             intact, 16, extra)
                    if a == arm:
                        stable = [(n, p, x) for n, p, x, _ in links if n <= 16]
                        assert stable == early.setdefault(a.split("-")[0], stable)
                        intact = links
                    results[freq, a].append((case, *selection, gaps, singles, len(links), count//16))
        assert next(rows, None) is None
    return results


def report(results, best=None):
    keys, full, solved = {}, {}, {}
    for arm in plans(best) + (BLOCK if best else []):
        full[arm], macro, _ = summarize(results, arm)
        scores = np.array([[x[0] for x in results[f, arm]] for f in FREQ])
        solved[arm] = (scores == TOTALS).all(axis=(2, 3))
        print(arm, "sum", int(full[arm].sum()), "all seven", int(solved[arm].all(axis=0).sum()))
        if arm in GRID:
            label, divisor = arm.split("-")
            keys[arm] = min(full[arm]), sum(full[arm]), macro.mean(), -int(divisor), label == "last"
    if best is None:
        winner = max(GRID, key=keys.get)
        print("selected", winner, flush=True)
        return winner
    n = full[best]
    delta = n-full["last-1"]
    print("gain against previous", delta)
    print("functional", min(n) >= 30 and sum(delta) >= 25 and min(delta) >= -4
          and all(min(n-full[block]) >= 25 for block in BLOCK))

    def compare(a, b):
        diff = solved[a].astype(int) - solved[b].astype(int)
        won = int((diff.sum(axis=0) > 0).sum())
        print(a, "-", b, int(diff.sum()), "gained", int((diff > 0).sum()),
              "lost", int((diff < 0).sum()), "net positive graphs", won,
              "contrast", diff.sum() >= 20 and won >= 20)

    divisor = next(a.split("-")[1] for a in plans(best) if not a.endswith("-1"))
    for v in ("1", divisor):
        compare("current-"+v, "last-"+v)
    for m in ("current", "last"):
        compare(f"{m}-{divisor}", m+"-1")
    compare(best, "last-1")


if __name__ == "__main__":
    directory = Path(sys.argv[1]) if len(sys.argv)>1 else HERE
    best = None
    for stage in ("development", "confirmation"):
        folder = directory / ("timing-"+stage if directory == HERE else stage)
        if "--run" in sys.argv[2:]:
            measure("timing", folder, [best] if best else [])
        best = report(audit(folder, best), best)

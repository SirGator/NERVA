"""Recompute the contrasts, disjoint ranges and configuration coverage."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import csv
import gzip
import math
import sys

CELLS = ("linear", "tanh", "relu", "silu", "opening", "closing", "slow")
BIAS = (-3, -2, -1, -.5, 0, .5, 1, 2, 3)
AMPLITUDES = (.25, .5, .75, 1, 1.5, 2)
CORNERS = ("00", "10", "01", "11")


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def expected():
    for lag in (0, 1, 2, 4, 8, 16):
        for cell, bias, memory, strength in product(CELLS, BIAS, (0, .3, .85, .98) if lag else (.3,),
                                                    AMPLITUDES):
            yield cell, lag, "ticks", bias, memory, strength
    for lag, strength in product((0, 1, 5, 10, 20, 50), AMPLITUDES):
        yield "lif", lag, "ms", "-", "-", strength


def scores(r):
    y, lo, hi = [[float(r[k+i]) for i in CORNERS] for k in ("y", "min", "max")]
    require(all(math.isfinite(x) for x in y+lo+hi), "non-finite response")
    require(all(a <= b <= c for a, b, c in zip(lo, y, hi)) and lo[0] == hi[0], "invalid range")
    delta = y[3] - y[1] - y[2] + y[0]
    equal = min(lo[0], lo[3]) - max(hi[1], hi[2])
    single = min(lo[1], lo[2]) - max(hi[0], hi[3])
    for key, x in zip(("delta", "gap_equal", "gap_single"), (delta, equal, single)):
        require(abs(float(r[key])-x) <= 3e-12, "invalid " + key)
    if r["cell"] == "linear":
        require(abs(delta) < 1e-5, "identity should have no interaction")
    if r["cell"] == "lif":
        require(set(y+lo+hi) <= {0., 1.}, "invalid spike count")
    if r["lag"] == "0":
        require(y[1] == y[2] and lo[1] == lo[2] and hi[1] == hi[2], "asymmetric simultaneous input")
    return delta, min(y[1:3]) > y[0], equal, single


def summarize(path):
    missing = set(expected())
    results = defaultdict(list)
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as file:
        for r in csv.DictReader(file, delimiter="\t"):
            cell, lag = r["cell"], int(r["lag"])
            params = [x if x == "-" else float(x) for x in (r["bias"], r["memory"])]
            key = cell, lag, r["unit"], *params, float(r["strength"])
            require(key in missing, f"unmatched trial {key}")
            missing.remove(key)
            results[cell, lag > 0].append(scores(r))
    require(not missing, "incomplete grid")
    print("cell delayed count positive_delta supralinear equal_gap single_gap max_gap")
    for (cell, delayed), values in results.items():
        print(cell, delayed, len(values), sum(d >= .05 for d, *_ in values),
              sum(d >= .05 and both for d, both, *_ in values),
              sum(e >= .05 for _, _, e, _ in values), sum(s >= .05 for _, _, _, s in values),
              f"{max(max(e,s) for _,_,e,s in values):.7f}")


if __name__ == "__main__":
    summarize(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("results.tsv.gz"))

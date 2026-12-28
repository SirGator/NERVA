"""Recompute the deferred decision grid and verify its original zero-coupling cases."""
from collections import Counter
import csv
import gzip
from itertools import product
import math
from pathlib import Path
import sys

from audit import expected, require, scores

GAINS = (0, -2, 2, -4, 4, -8, 8, -16, 16)


def recurrent(directory):
    def group(row):
        cell = row["cell"].partition("@")[0]
        return cell, int(row["lag"]), row["unit"], float(row["bias"]), float(row["memory"]), float(row["strength"])

    trials = {key for key in expected() if key[0] in ("opening", "closing") and key[1]}
    with gzip.open(directory / "results.tsv.gz", "rt") as source:
        original = {group(r): r for r in csv.DictReader(source, delimiter="\t") if r["cell"] in ("opening", "closing") and r["lag"] != "0"}
    require(original.keys() == trials, "baseline is incomplete")
    missing = set(product(trials, GAINS))
    passed, peak = Counter(), {}
    with gzip.open(directory / "recurrent.tsv.gz", "rt") as file:
        for r in csv.DictReader(file, delimiter="\t"):
            cell, k = r["cell"].split("@")
            k = int(k)
            key = group(r)
            require((key, k) in missing, "missing or repeated gate setting")
            missing.remove((key, k))
            if k == 0:
                require(dict(r, cell=cell) == original[key], "zero-coupling baseline changed")
            _, _, g1, g2 = scores(r)
            gap = max(g1, g2)
            passed[cell] += gap >= .05
            peak[cell] = max(peak.get(cell, -math.inf), gap)
    require(not missing, "incomplete feedback grid")
    print("gate profiles", len(trials) * len(GAINS), "repeated", len(trials), "passes", passed, "best", peak)


def paths(directory):
    missing = set(product(("true", "false"), (0., .3, .85, .98, 1.), (0, 1, 2, 4, 8, 16)))
    observations = (0., *(s/100 for s in range(90, 111)))
    passed = Counter()
    worst = 0.
    with (directory / "paths.tsv").open() as source:
        for row in csv.DictReader(source, delimiter="\t"):
            active, m, d = row["inhibition"], float(row["memory"]), int(row["lag"])
            require((active, m, d) in missing, "unexpected graph")
            missing.remove((active, m, d))
            n = int(row["observations"])
            require(n == len(observations)**2, "wrong grid size")
            w = m**d
            require(abs(w-float(row["retained"])) < 1e-6, "retention mismatch")
            single, same = [], []
            for a, b in product(observations, repeat=2):
                x = w*a+b
                y = max(0., min(x, 1.3-x)) if active == "true" else x
                (single if (a == 0) != (b == 0) else same).append(y)
            low, high = min(single), max(same)
            gap, margin = low-high, min(low-.165, .165-high)
            for field, value in zip(("min_single", "max_equal", "gap", "min_margin"), (low,high,gap,margin)):
                require(abs(float(row[field])-value) < 2e-6, "response outside bound")
            correct = int(row["correct"])
            lower = sum(y > .165+2e-6 for y in single) + sum(y < .165-2e-6 for y in same)
            upper = sum(y > .165-2e-6 for y in single) + sum(y < .165+2e-6 for y in same)
            require(lower <= correct <= upper, "wrong decisions")
            passed[active] += correct == n
            if active == "true" and w >= .3:
                require(margin >= .035-2e-6 and correct == n, "violates the guaranteed margin")
                passed["guaranteed"] += 1
            require(0 <= float(row["max_error"]) < 2e-6, "path replay differs")
            worst = max(worst, float(row["max_error"]))
    require(not missing, "incomplete path grid")
    print("fully solved", passed, "maximum absolute error", worst)


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
    recurrent(root)
    paths(root)
